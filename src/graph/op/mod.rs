//! A node's **inside** — the thing that holds weights and turns `x` into `y`.
//!
//! eli5: until now every node's inside was hardcoded to be a plain `Linear`,
//! and twenty-odd places in `network.rs` reached into `.weight` / `.bias`
//! directly. That is fine while there is only one kind of inside. The moment
//! attention exists there are two, and every one of those places has to decide
//! what it means — all at once, in the same commit, where a mistake shows up as
//! "the model does not learn" rather than a compile error.
//!
//! So this module is the wall socket: `NodeBody` owns the inside, and the
//! network asks it instead of poking at a `Linear`. Today the only case is
//! [`NodeBody::Linear`], which is why the refactor is behaviour-free — the
//! golden hashes in `graph::golden` must come out byte-identical.

pub mod attn;
pub mod embedding;

use flodl::nn::{Linear, Parameter};
use flodl::tensor::Result;
use flodl::{DType, Device, Module, Tensor, Variable};

use attn::AttnBody;
use embedding::EmbeddingBody;

/// What sits inside one node.
///
/// Deliberately an `enum` and not `Box<dyn Trait>`: the gene that picks a body
/// lives on `Node` (so the spec hash and the JSON stay untouched), and every
/// weight walk stays a plain `match` over concrete fields instead of a vtable.
/// A trait object would also hide the very weights the eight sites exist to
/// enumerate.
pub enum NodeBody {
    /// The plain affine map every node has today: `x·Wᵀ + b`.
    Linear(Linear),
    /// Multi-head self-attention with rope, `d -> d`, causal.
    Attn(AttnBody),
    /// A lookup table: `Int64` token ids in, one table row per id out. Input-node only.
    Embedding(EmbeddingBody),
}

impl NodeBody {
    /// Wrap an already-constructed `Linear` (the builder owns seeding/inventory).
    pub fn from_linear(layer: Linear) -> Self {
        NodeBody::Linear(layer)
    }

    /// Wrap a built attention body.
    pub fn from_attn(body: AttnBody) -> Self {
        NodeBody::Attn(body)
    }

    /// Wrap a built embedding table.
    pub fn from_embedding(body: EmbeddingBody) -> Self {
        NodeBody::Embedding(body)
    }

    /// The embedding inside, when this body is one.
    pub fn as_embedding(&self) -> Option<&EmbeddingBody> {
        match self {
            NodeBody::Embedding(body) => Some(body),
            _ => None,
        }
    }

    /// The body's one computation. Acts on the LAST axis, so a rank-3 token
    /// batch `[batch, time, width]` passes through unchanged in rank.
    pub fn forward(&self, x: &Variable) -> Result<Variable> {
        match self {
            NodeBody::Linear(layer) => layer.forward(x),
            NodeBody::Attn(body) => body.forward(x),
            NodeBody::Embedding(body) => body.forward(x),
        }
    }

    /// Every learnable tensor, in a stable order (weight, then bias).
    pub fn parameters(&self) -> Vec<Parameter> {
        match self {
            NodeBody::Linear(layer) => layer.parameters(),
            NodeBody::Attn(body) => body.parameters(),
            NodeBody::Embedding(body) => body.parameters(),
        }
    }

    /// The same tensors, named relative to their node (e.g. `weight`, `attn.q_proj.weight`).
    /// The order matches [`Self::parameters`], so export and import walk one list.
    pub fn named_parameters(&self) -> Vec<(String, Parameter)> {
        match self {
            NodeBody::Linear(layer) => layer
                .parameters()
                .into_iter()
                .map(|p| (p.name.clone(), p))
                .collect(),
            NodeBody::Attn(body) => body.named_parameters(),
            NodeBody::Embedding(body) => {
                vec![("embedding.weight".to_string(), body.table.clone())]
            }
        }
    }

    /// Precision the weights are stored at — the net's dtype, read off a body.
    pub fn dtype(&self) -> DType {
        match self {
            NodeBody::Linear(layer) => layer.weight.variable.data().dtype(),
            NodeBody::Attn(body) => body.dtype(),
            NodeBody::Embedding(body) => body.dtype(),
        }
    }

    /// Device the weights live on.
    pub fn device(&self) -> Device {
        match self {
            NodeBody::Linear(layer) => layer.weight.variable.data().device(),
            NodeBody::Attn(body) => body.device(),
            NodeBody::Embedding(body) => body.device(),
        }
    }

    /// Append every weight/bias value to a flat blob (the `export_weights` form).
    pub fn export_into(&self, out: &mut Vec<f32>, count: &mut usize) -> Result<()> {
        match self {
            NodeBody::Linear(_) => {
                for var in self.variables() {
                    let values = var.data().to_f32_vec()?;
                    *count += 1;
                    out.extend_from_slice(&values);
                }
                Ok(())
            }
            NodeBody::Attn(body) => body.export_into(out, count),
            NodeBody::Embedding(body) => body.export_into(out, count),
        }
    }

    /// Read this body's tensors back out of a flat blob, in the same order
    /// [`Self::export_into`] wrote them.
    ///
    /// eli5: the values adopt the DESTINATION parameter's shape and dtype, so an
    /// f32 blob from an older run can seed a bf16 net without silent widening.
    pub fn import_from(
        &mut self,
        blob: &[f32],
        cursor: &mut usize,
        seen: &mut usize,
    ) -> Result<()> {
        match self {
            NodeBody::Attn(body) => return body.import_from(blob, cursor, seen),
            // eli5: a table imports through the same one-tensor path as a Linear's
            // weights, so the generic walk below is exactly right for it.
            NodeBody::Embedding(_) | NodeBody::Linear(_) => {}
        }
        for var in self.variables() {
            let data = var.data();
            let shape = data.shape();
            let n: usize = shape.iter().product::<i64>() as usize;
            let chunk = blob
                .get(*cursor..*cursor + n)
                .ok_or_else(|| flodl::tensor::TensorError::new("import_weights: blob truncated"))?;
            let fresh = tensor_at(chunk, &shape, data.device(), data.dtype())?;
            var.set_data(fresh);
            *cursor += n;
            *seen += 1;
        }
        Ok(())
    }

    /// Copy another body's weights into this one in place (leaf tensors only, so
    /// no gradient ever flows between the two nets).
    pub fn copy_from(&mut self, src: &NodeBody) -> Result<()> {
        match (self, src) {
            (NodeBody::Linear(dst), NodeBody::Linear(src)) => {
                copy_var(&dst.weight.variable, &src.weight.variable)?;
                match (&mut dst.bias, &src.bias) {
                    (Some(db), Some(sb)) => copy_var(&db.variable, &sb.variable),
                    (None, None) => Ok(()),
                    _ => Err(flodl::tensor::TensorError::new(
                        "copy_from: bias presence mismatch",
                    )),
                }
            }
            (NodeBody::Attn(dst), NodeBody::Attn(src)) => dst.copy_from(src),
            (NodeBody::Embedding(dst), NodeBody::Embedding(src)) => dst.copy_from(src),
            // eli5: copying a Linear's weights into an attention body (or back)
            // is not a merge, it is a different model — refuse it by name.
            _ => Err(flodl::tensor::TensorError::new(
                "copy_from: body kinds differ (linear / attn / embedding)",
            )),
        }
    }

    /// The `Linear` inside, when this body is one.
    ///
    /// Used only where the *naming or the math* is genuinely `Linear`-shaped
    /// (safetensors tensor names, the width-merge in transplant). A second body
    /// must decide what those mean for itself rather than be skipped silently.
    pub fn as_linear(&self) -> Option<&Linear> {
        match self {
            NodeBody::Linear(layer) => Some(layer),
            NodeBody::Attn(_) | NodeBody::Embedding(_) => None,
        }
    }

    /// Mutable [`Self::as_linear`].
    pub fn as_linear_mut(&mut self) -> Option<&mut Linear> {
        match self {
            NodeBody::Linear(layer) => Some(layer),
            NodeBody::Attn(_) | NodeBody::Embedding(_) => None,
        }
    }

    /// The body's tensors as `Variable`s, in export order.
    fn variables(&self) -> Vec<&Variable> {
        match self {
            NodeBody::Linear(layer) => {
                let mut out = vec![&layer.weight.variable];
                if let Some(b) = &layer.bias {
                    out.push(&b.variable);
                }
                out
            }
            // eli5: an attention body's tensors come in a different order and
            // count, so it walks its own list in export/import above. A table
            // holds exactly one tensor, so the Linear walk fits it.
            NodeBody::Attn(_) => Vec::new(),
            NodeBody::Embedding(body) => vec![&body.table.variable],
        }
    }
}

/// Copy one leaf tensor's values into another, refusing a shape change.
fn copy_var(dst: &Variable, src: &Variable) -> Result<()> {
    let (dw, sw) = (dst.data(), src.data());
    if dw.shape() != sw.shape() {
        return Err(flodl::tensor::TensorError::new(&format!(
            "copy_from: weight shape mismatch {:?} vs {:?}",
            dw.shape(),
            sw.shape()
        )));
    }
    dst.set_data(sw);
    Ok(())
}

/// Build a tensor from f32 values at the requested dtype.
///
/// eli5: f32 in, destination dtype out — the one place a blob becomes weights.
pub(crate) fn tensor_at(
    vals: &[f32],
    shape: &[i64],
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let t = Tensor::from_f32(vals, shape, device)?;
    if dtype == DType::Float32 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(in_dim: i64, out_dim: i64) -> NodeBody {
        NodeBody::from_linear(Linear::new(in_dim, out_dim).unwrap())
    }

    /// One body, one width: `forward` keeps the rank and the last axis.
    #[test]
    fn a_linear_body_acts_on_the_last_axis() {
        let b = body(4, 3);
        let x = Variable::new(
            Tensor::from_f32(&vec![0.5; 2 * 5 * 4], &[2, 5, 4], Device::CPU).unwrap(),
            false,
        );
        assert_eq!(b.forward(&x).unwrap().data().shape(), &[2, 5, 3]);
    }

    /// Export → import round-trips every value; the blob's element count is what
    /// `param_estimate` predicts, which is why the two must agree.
    #[test]
    fn export_and_import_round_trip() {
        let src = body(4, 3);
        let mut out = Vec::new();
        let mut count = 0;
        src.export_into(&mut out, &mut count).unwrap();
        assert_eq!(count, 2, "weight + bias");
        assert_eq!(out.len(), 4 * 3 + 3);

        let mut dst = body(4, 3);
        let (mut cursor, mut seen) = (0, 0);
        dst.import_from(&out, &mut cursor, &mut seen).unwrap();
        assert_eq!(seen, 2);
        assert_eq!(cursor, out.len());

        let mut again = Vec::new();
        let mut count2 = 0;
        dst.export_into(&mut again, &mut count2).unwrap();
        assert_eq!(again, out);
    }

    /// Copy is a value copy, not a shared handle — two nets stay independent.
    #[test]
    fn copy_from_replaces_the_destination_values() {
        let mut dst = body(2, 2);
        let src = body(2, 2);
        dst.copy_from(&src).unwrap();
        let read = |b: &NodeBody| {
            let mut v = Vec::new();
            let mut c = 0;
            b.export_into(&mut v, &mut c).unwrap();
            v
        };
        assert_eq!(read(&dst), read(&src));
    }
}
