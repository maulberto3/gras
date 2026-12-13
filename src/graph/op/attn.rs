//! Multi-head self-attention with rotary positions — a node's inside that can
//! look BACKWARDS along the time axis.
//!
//! eli5: a `Linear` body sees one token at a time; it cannot know what came
//! before. This body lets every position ask "what did the earlier positions
//! say?" and mix their answers in — which is the only way a language model can
//! predict a character from context rather than from that character alone.
//!
//! Three rules make it fit the rest of gras:
//!
//! 1. **`d -> d`.** The width in equals the width out, so `node_dims` stays
//!    consistent and the existing `recur` gate can reuse the same weights.
//! 2. **Causal.** Position `t` may attend to `0..=t` and nothing later — the
//!    answer it has to predict sits at `t+1`. The mask is a constant table, not
//!    a gene.
//! 3. **`T` is fixed at build.** Rope rows and the mask are sized once from
//!    `TopologyOptions::seq_len`, so a different time axis is a loud error, not
//!    a silent reshape.

use flodl::nn::{Linear, Module, Parameter};
use flodl::nn::{MultiheadAttention, rope::RotaryEmbedding};
use flodl::tensor::{Result, Tensor};
use flodl::{DType, Device, TensorOptions, Variable};

use crate::graph::op::tensor_at;

/// Gated feed-forward: `down(silu(gate(x)) * up(x))`, the MLP half of a transformer
/// block.
///
/// eli5: two wider projections are multiplied so one can gate the other, then a
/// third narrows back to `d`. `m` (the inner width) is ~8/3·d — the ratio that keeps
/// a SwiGLU's parameter count close to a plain `4·d` ReLU MLP.
struct SwiGlu {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl SwiGlu {
    fn new(d: i64, device: Device) -> Result<Self> {
        let m = ffn_width(d);
        Ok(Self {
            gate: Linear::on_device(d, m, device)?,
            up: Linear::on_device(d, m, device)?,
            down: Linear::on_device(m, d, device)?,
        })
    }

    fn forward(&self, x: &Variable) -> Result<Variable> {
        let gated = self.gate.forward(x)?.silu()?;
        let up = self.up.forward(x)?;
        self.down.forward(&gated.mul(&up)?)
    }

    fn parameters(&self) -> Vec<Parameter> {
        let mut out = self.gate.parameters();
        out.extend(self.up.parameters());
        out.extend(self.down.parameters());
        out
    }

    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        for (label, layer) in [("gate", &self.gate), ("up", &self.up), ("down", &self.down)] {
            for p in layer.parameters() {
                out.push((format!("ffn.{label}.{}", p.name), p));
            }
        }
        out
    }
}

/// Inner width of a gated MLP at node width `d`: `8/3·d` rounded up to a multiple
/// of 8, never below 16.
fn ffn_width(d: i64) -> i64 {
    let raw = ((d as f64 * 8.0 / 3.0).ceil() as i64).max(16);
    (raw + 7) / 8 * 8
}

/// Attention backed by four `d -> d` projections, rope, and a causal mask.
pub struct AttnBody {
    /// Q/K/V/out projections plus the rope table (the table is a buffer, not a
    /// parameter, so it is never exported).
    attn: MultiheadAttention,
    /// `in -> d` adapter, present only when the node's wires arrive at a width other
    /// than `d`.
    ///
    /// eli5: attention keeps the width it is given, but in a random net a node's
    /// inputs can be any width (92 characters, an 8-wide neighbour). Rather than
    /// refusing to be an attention node there, the body buys itself a plain dense
    /// layer in front — the rerun of the plan's hand-built `V -> d` projection, now
    /// owned by the body so the search never has to wire one.
    proj: Option<Linear>,
    /// `[T, T]`, 1.0 ABOVE the diagonal = "not allowed to look here".
    mask: Tensor,
    /// Time axis this body was built for.
    seq_len: i64,
    /// Width `d` (heads divide it evenly).
    embed_dim: i64,
    /// Heads, for error messages and the JSON round-trip.
    heads: usize,
    /// Optional residual SwiGLU after the attention: `x + attn(x) + ffn(x + attn(x))`.
    /// `None` is the historical body (`attn(x)` only).
    ffn: Option<SwiGlu>,
}

impl AttnBody {
    /// Build for an input width `in_dim`, width `d`, `heads` heads, and a time axis
    /// of `seq_len`. `in_dim != d` adds the `in_dim -> d` adapter.
    ///
    /// eli5: every rejection here is a misconfiguration that would otherwise
    /// surface as a shape error in the middle of a race — say it at build time.
    pub fn new(
        in_dim: i64,
        d: i64,
        heads: usize,
        seq_len: i64,
        device: Device,
        dtype: DType,
        ffn: bool,
    ) -> Result<Self> {
        if d <= 0 {
            return Err(flodl::tensor::TensorError::new(
                "hidden_attn: width must be positive",
            ));
        }
        if heads == 0 || d % heads as i64 != 0 {
            return Err(flodl::tensor::TensorError::new(&format!(
                "hidden_attn: heads ({heads}) must divide the node width ({d})"
            )));
        }
        let head_dim = d / heads as i64;
        // eli5: rope rotates PAIRS of dimensions, so an odd per-head width has
        // nothing to pair up and cannot be built at all.
        if head_dim % 2 != 0 {
            return Err(flodl::tensor::TensorError::new(&format!(
                "hidden_attn: per-head width ({head_dim}) must be even for rope \
                 (width {d} ÷ heads {heads})"
            )));
        }
        if seq_len <= 0 {
            return Err(flodl::tensor::TensorError::new(
                "hidden_attn: seq_len must be positive — set TopologyOptions::seq_len",
            ));
        }
        // eli5: bf16 attention would need a bf16 rope table; that is a separate
        // piece of work, so say no instead of building something half-typed.
        if dtype != DType::Float32 {
            return Err(flodl::tensor::TensorError::new(&format!(
                "hidden_attn: built at f32 only today (got {dtype:?})"
            )));
        }

        let attn = MultiheadAttention::on_device(d, heads as i64, device)?
            .rotary(RotaryEmbedding::on_device(head_dim, seq_len, device)?)?;
        // The adapter is the ONLY way a differently-wired node can still attend.
        let proj = if in_dim == d {
            None
        } else {
            Some(Linear::on_device(in_dim, d, device)?)
        };
        let opts = TensorOptions { dtype, device };
        // eli5: ones everywhere above the diagonal, zero elsewhere — the mask's
        // convention is true/non-zero = "blocked".
        let mask = Tensor::ones(&[seq_len, seq_len], opts)?.triu(1)?;

        Ok(AttnBody {
            attn,
            proj,
            mask,
            seq_len,
            embed_dim: d,
            heads,
            ffn: if ffn {
                Some(SwiGlu::new(d, device)?)
            } else {
                None
            },
        })
    }

    /// Overwrite every projection with the run's SEEDED draw.
    ///
    /// eli5: flodl's own init is unseeded, so leaving it would make the same
    /// blueprint produce different attention weights on every run — a replay
    /// would no longer rebuild the same net. Same rule as a Linear node: a normal
    /// truncated at ±2σ, σ = `init_std(fan_in)` (variance-matched to the old
    /// uniform ±1/√fan_in), drawn in parameter order.
    pub fn seed_parameters_from(&mut self, mut rng: Option<&mut fastrand::Rng>) -> Result<()> {
        let Some(rng) = rng.as_deref_mut() else {
            // No seed supplied: keep flodl's init, exactly like `Linear` does.
            return Ok(());
        };
        for p in self.parameters() {
            let var = &p.variable;
            let data = var.data();
            let shape = data.shape();
            let fan_in = *shape.last().unwrap_or(&1) as usize;
            let std = crate::utils::seed::init_std(fan_in);
            let n: usize = shape.iter().product::<i64>() as usize;
            let values: Vec<f32> = (0..n)
                .map(|_| crate::utils::seed::trunc_normal(rng, std) as f32)
                .collect();
            var.set_data(Tensor::from_f32(&values, &shape, data.device())?);
        }
        Ok(())
    }

    /// Width this body expects (in and out).
    pub fn embed_dim(&self) -> i64 {
        self.embed_dim
    }

    /// Heads it was built with.
    pub fn heads(&self) -> usize {
        self.heads
    }

    /// Time axis it was built for.
    pub fn seq_len(&self) -> i64 {
        self.seq_len
    }

    /// Self-attention over `[batch, T, in_dim]`, causal; returns `[batch, T, d]`.
    pub fn forward(&self, x: &Variable) -> Result<Variable> {
        // The adapter first, so every check below sees the width the tables are for.
        let projected;
        let x = match &self.proj {
            Some(proj) => {
                projected = proj.forward(x)?;
                &projected
            }
            None => x,
        };
        let shape = x.data().shape();
        if shape.len() != 3 {
            return Err(flodl::tensor::TensorError::new(&format!(
                "hidden_attn: expects [batch, time, width], got {shape:?}"
            )));
        }
        // eli5: the mask and rope table are sized once, so a different T is a
        // different model — refuse it instead of letting a broadcast hide it.
        if shape[1] != self.seq_len {
            return Err(flodl::tensor::TensorError::new(&format!(
                "hidden_attn: built for T={} but got T={} — rebuild with that seq_len",
                self.seq_len, shape[1]
            )));
        }
        if shape[2] != self.embed_dim {
            return Err(flodl::tensor::TensorError::new(&format!(
                "hidden_attn: built for width {} but got {}",
                self.embed_dim, shape[2]
            )));
        }
        let attended = self.attn.forward_ext(x, x, x, Some(&self.mask))?;
        let Some(ffn) = &self.ffn else {
            return Ok(attended);
        };
        // Two identity paths, MiniMind's block order: residual around attention,
        // then residual around the MLP. Both live INSIDE the body (same width in and
        // out), so the rest of gras still sees one `d -> d` node.
        let after_attn = x.add(&attended)?;
        let mlp = ffn.forward(&after_attn)?;
        after_attn.add(&mlp)
    }

    /// The adapter's weight/bias (when present), then the four projections in
    /// `q, k, v, out` order — one order for export, import, copy and seeding.
    pub fn parameters(&self) -> Vec<Parameter> {
        let mut out = match &self.proj {
            Some(proj) => proj.parameters(),
            None => Vec::new(),
        };
        out.extend(self.attn.parameters());
        if let Some(ffn) = &self.ffn {
            out.extend(ffn.parameters());
        }
        out
    }

    /// Every parameter under a node-relative name, matching [`Self::parameters`] order.
    ///
    /// The adapter is named `attn.proj.*`; the four core projections keep flodl's
    /// `q_proj` / `k_proj` / `v_proj` / `out_proj` names.
    pub fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        if let Some(proj) = &self.proj {
            for p in proj.parameters() {
                out.push((format!("attn.proj.{}", p.name), p));
            }
        }
        for p in self.attn.parameters() {
            out.push((format!("attn.{}", p.name), p));
        }
        if let Some(ffn) = &self.ffn {
            out.extend(ffn.named_parameters());
        }
        out
    }

    /// Total learnable elements — `4d² + 4d` at width `d`, plus `in·d + d` when the
    /// input width differs; rope adds none.
    pub fn n_params(&self) -> usize {
        self.parameters()
            .iter()
            .map(|p| p.variable.data().numel() as usize)
            .sum()
    }

    /// Precision of the stored weights.
    pub fn dtype(&self) -> DType {
        self.embed_dim_dtype().unwrap_or(DType::Float32)
    }

    fn embed_dim_dtype(&self) -> Option<DType> {
        self.parameters().first().map(|p| p.variable.data().dtype())
    }

    /// Device the weights live on.
    pub fn device(&self) -> Device {
        self.parameters()
            .first()
            .map(|p| p.variable.data().device())
            .unwrap_or(Device::CPU)
    }

    /// Append every projection weight/bias to a flat blob.
    pub fn export_into(&self, out: &mut Vec<f32>, count: &mut usize) -> Result<()> {
        for p in self.parameters() {
            let values = p.variable.data().to_f32_vec()?;
            *count += 1;
            out.extend_from_slice(&values);
        }
        Ok(())
    }

    /// Read the projections back out of a flat blob, in export order.
    pub fn import_from(
        &mut self,
        blob: &[f32],
        cursor: &mut usize,
        seen: &mut usize,
    ) -> Result<()> {
        for p in self.parameters() {
            let var = &p.variable;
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

    /// Copy another attention body's projections in place.
    pub fn copy_from(&mut self, src: &AttnBody) -> Result<()> {
        let (dst_params, src_params) = (self.parameters(), src.parameters());
        if dst_params.len() != src_params.len() {
            return Err(flodl::tensor::TensorError::new(
                "hidden_attn copy_from: parameter count mismatch",
            ));
        }
        for (dst, src) in dst_params.iter().zip(src_params.iter()) {
            let (dw, sw) = (dst.variable.data(), src.variable.data());
            if dw.shape() != sw.shape() {
                return Err(flodl::tensor::TensorError::new(&format!(
                    "hidden_attn copy_from: shape mismatch {:?} vs {:?}",
                    dw.shape(),
                    sw.shape()
                )));
            }
            dst.variable.set_data(sw);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(d: i64, heads: usize, t: i64) -> AttnBody {
        AttnBody::new(d, d, heads, t, Device::CPU, DType::Float32, false).unwrap()
    }

    fn block(d: i64, heads: usize, t: i64) -> AttnBody {
        AttnBody::new(d, d, heads, t, Device::CPU, DType::Float32, true).unwrap()
    }

    /// `4d² + 4d`: four `d -> d` projections, each with a bias, and nothing for
    /// the rope table.
    #[test]
    fn parameter_count_is_four_projections() {
        for d in [4i64, 8, 16] {
            let b = body(d, 2, 4);
            assert_eq!(b.n_params(), (4 * d * d + 4 * d) as usize, "d={d}");
        }
    }

    /// A residual FFN block adds `3dm + 2m + d` parameters (`gate` and `up` are
    /// `d -> m`, `down` is `m -> d`, each with a bias) and still hands back `d -> d`, so gras can wire it anywhere
    /// an attention node fits.
    #[test]
    fn a_ffn_block_adds_the_mlp_parameters() {
        for d in [4i64, 8, 16] {
            let plain = body(d, 2, 4).n_params();
            let with_ffn = block(d, 2, 4);
            let m = ffn_width(d);
            assert_eq!(
                with_ffn.n_params(),
                plain + (3 * d * m + 2 * m + d) as usize,
                "d={d} m={m}"
            );
            assert!(
                with_ffn
                    .named_parameters()
                    .iter()
                    .any(|(name, _)| name == "ffn.gate.weight"),
                "the MLP is exported under its own names"
            );
            let x = Variable::new(
                Tensor::from_f32(&vec![0.3; 4 * d as usize], &[1, 4, d], Device::CPU).unwrap(),
                false,
            );
            assert_eq!(
                with_ffn.forward(&x).unwrap().data().shape(),
                vec![1, 4, d],
                "a block keeps the node's width"
            );
        }
    }

    /// The mask works: position 0's output cannot depend on position 1.
    /// eli5: change ONLY the last token and the first output bit-for-bit stays.
    #[test]
    fn a_position_cannot_see_the_future() {
        let b = body(4, 2, 3);
        let make = |last: f32| {
            let mut xs = vec![0.1f32; 3 * 4];
            for v in xs[8..12].iter_mut() {
                *v = last;
            }
            Variable::new(
                Tensor::from_f32(&xs, &[1, 3, 4], Device::CPU).unwrap(),
                false,
            )
        };
        let a = b.forward(&make(0.0)).unwrap().data().to_f32_vec().unwrap();
        let c = b.forward(&make(9.0)).unwrap().data().to_f32_vec().unwrap();
        // Position 0 occupies the first 4 values.
        assert_eq!(a[..4], c[..4], "position 0 must not see position 2");
        // Position 2 DOES see its own new input, so the vector must move.
        assert_ne!(a[8..], c[8..], "position 2 must react to its own value");
    }

    /// A head count that does not divide the width is an error, never a panic.
    #[test]
    fn bad_heads_is_an_error() {
        assert!(AttnBody::new(8, 8, 3, 4, Device::CPU, DType::Float32, false).is_err());
        assert!(AttnBody::new(8, 8, 0, 4, Device::CPU, DType::Float32, false).is_err());
        // 8/2 = 4 per head is even and fine; 6/2 = 3 is odd, so rope refuses it.
        assert!(AttnBody::new(6, 6, 2, 4, Device::CPU, DType::Float32, false).is_err());
    }

    /// A node whose wires arrive at another width still attends: the body buys an
    /// `in -> d` adapter, and that adapter is a parameter like any other.
    #[test]
    fn a_different_input_width_adds_an_adapter() {
        let same = AttnBody::new(8, 8, 2, 4, Device::CPU, DType::Float32, false).unwrap();
        let wider = AttnBody::new(12, 8, 2, 4, Device::CPU, DType::Float32, false).unwrap();
        assert_eq!(same.n_params(), 4 * 64 + 4 * 8);
        assert_eq!(
            wider.n_params(),
            4 * 64 + 4 * 8 + (12 * 8 + 8),
            "the adapter is one dense layer in front"
        );
        // [1, 4, 12] in, [1, 4, 8] out — the width is the node's, not the wires'.
        let x = Variable::new(
            Tensor::from_f32(&vec![0.25; 4 * 12], &[1, 4, 12], Device::CPU).unwrap(),
            false,
        );
        let y = wider.forward(&x).unwrap();
        assert_eq!(y.data().shape(), vec![1, 4, 8]);
        assert!(
            same.forward(&x).is_err(),
            "a bare body refuses the wide input"
        );
    }

    /// A different time axis is refused, not silently broadcast.
    #[test]
    fn a_wrong_seq_len_is_refused() {
        let b = body(4, 2, 3);
        let x = Variable::new(
            Tensor::from_f32(&vec![0.5; 4 * 4], &[1, 4, 4], Device::CPU).unwrap(),
            false,
        );
        assert!(b.forward(&x).is_err());
    }

    /// Export → import round-trips every projection value.
    #[test]
    fn export_and_import_round_trip() {
        let src = body(4, 2, 3);
        let mut blob = Vec::new();
        let mut count = 0;
        src.export_into(&mut blob, &mut count).unwrap();
        assert_eq!(count, 8, "four projections × (weight + bias)");
        assert_eq!(blob.len(), src.n_params());

        let mut dst = body(4, 2, 3);
        let (mut cursor, mut seen) = (0, 0);
        dst.import_from(&mut blob, &mut cursor, &mut seen).unwrap();
        assert_eq!(cursor, blob.len());
        assert_eq!(seen, 8);

        let mut again = Vec::new();
        let mut count2 = 0;
        dst.export_into(&mut again, &mut count2).unwrap();
        assert_eq!(again, blob);
    }
}
