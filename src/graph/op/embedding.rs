//! A lookup-table body: token ids in, vectors out.
//!
//! eli5: the old token model fed the Input node a **one-hot** row per position —
//! `[batch, time, vocab]` where all but one number is zero — and the first
//! `Linear(vocab → d)` multiplied that row by a `[d, vocab]` matrix. Multiplying
//! a one-hot by a matrix is just *picking one row of it*, at the cost of reading
//! the whole matrix. So the table holds those rows directly (`[vocab, d]`) and we
//! gather the `time` rows the batch asks for. Same numbers, a fraction of the work
//! and of the memory — which is what makes a 50k-token vocabulary possible at all.
//!
//! The gene that picks this body is [`crate::graph::node::NodeBodyGene::Embedding`],
//! and it is legal only on the Input node: a hidden node has no ids to look up.

use flodl::nn::Parameter;
use flodl::{DType, Device, Tensor, Variable};

use super::tensor_at;

/// One input node's embedding table.
pub struct EmbeddingBody {
    /// The learnable table, `[vocab, dim]` — row `id` is the vector for token `id`.
    pub table: Parameter,
    /// Number of rows (the vocabulary size the net was built for).
    pub vocab: usize,
    /// Width of one row (the node's output width).
    pub dim: usize,
}

impl EmbeddingBody {
    /// Build a table and draw its initial values from flodl's own RNG.
    ///
    /// eli5: the fallback used when no seeded RNG is handed in (tests, tools).
    pub fn new(
        vocab: usize,
        dim: usize,
        device: Device,
        dtype: DType,
    ) -> flodl::tensor::Result<Self> {
        let (v, d) = (vocab as i64, dim as i64);
        let t = Tensor::randn(&[v, d], flodl::TensorOptions { dtype, device })?;
        let table = Parameter::new(t.mul_scalar(0.02)?, "weight");
        Ok(Self { table, vocab, dim })
    }

    /// Build a table from flat values already drawn elsewhere (the layer inventory).
    ///
    /// eli5: the drawing code hands `vocab·dim` unit-scale normal draws; scaling them
    /// by `init_std(vocab)` keeps the initial activation the same size as the `Linear`
    /// this body replaces.
    pub fn from_values(
        vals: &[f64],
        vocab: usize,
        dim: usize,
        device: Device,
        dtype: DType,
    ) -> flodl::tensor::Result<Self> {
        let n = vocab * dim;
        if vals.len() < n {
            return Err(flodl::tensor::TensorError::new(&format!(
                "embedding inventory: piece holds {} values, {n} needed for {vocab}x{dim}",
                vals.len()
            )));
        }
        let std = crate::utils::seed::init_std(vocab);
        let shape = [vocab as i64, dim as i64];
        let weighted: Vec<f64> = vals[..n].iter().map(|v| v * std).collect();
        let t = match dtype {
            DType::Float64 => Tensor::from_f64(&weighted, &shape, device)?,
            _ => {
                let f: Vec<f32> = weighted.iter().map(|&v| v as f32).collect();
                tensor_at(&f, &shape, device, dtype)?
            }
        };
        Ok(Self {
            table: Parameter::new(t, "weight"),
            vocab,
            dim,
        })
    }

    /// Redraw the table's values from a seeded RNG.
    ///
    /// eli5: flodl's init is unseeded; the builder overwrites it so the same
    /// blueprint always rebuilds the same weights.
    pub fn seed_from(&mut self, rng: &mut fastrand::Rng) -> flodl::tensor::Result<()> {
        let n = self.vocab * self.dim;
        let std = crate::utils::seed::init_std(self.vocab);
        let data = self.table.variable.data();
        let (device, dtype) = (data.device(), data.dtype());
        let shape = [self.vocab as i64, self.dim as i64];
        let t = if dtype == DType::Float64 {
            let vals: Vec<f64> = (0..n)
                .map(|_| crate::utils::seed::trunc_normal(rng, std))
                .collect();
            Tensor::from_f64(&vals, &shape, device)?
        } else {
            let vals: Vec<f32> = (0..n)
                .map(|_| crate::utils::seed::trunc_normal(rng, std) as f32)
                .collect();
            tensor_at(&vals, &shape, device, dtype)?
        };
        self.table.variable.set_data(t);
        Ok(())
    }

    /// Ids in, rows out: `[..., time]` → `[..., time, dim]`.
    ///
    /// eli5: this is the one body whose input is a set of INDICES rather than a
    /// vector of numbers, which is why it insists on `Int64` and refuses a float
    /// batch by name instead of rounding it and training on nonsense.
    pub fn forward(&self, x: &Variable) -> flodl::tensor::Result<Variable> {
        let data = x.data();
        if data.dtype() != DType::Int64 {
            return Err(flodl::tensor::TensorError::new(&format!(
                "embedding body expects Int64 token ids, got {:?} shape {:?}",
                data.dtype(),
                data.shape()
            )));
        }
        flodl::autograd::embedding(&self.table.variable, &data, -1)
    }

    /// Every learnable tensor, in export order (one table, no bias).
    pub fn parameters(&self) -> Vec<Parameter> {
        vec![self.table.clone()]
    }

    /// Precision the table is stored at.
    pub fn dtype(&self) -> DType {
        self.table.variable.data().dtype()
    }

    /// Device the table lives on.
    pub fn device(&self) -> Device {
        self.table.variable.data().device()
    }

    /// Append the table's values to a flat blob (the `export_weights` form).
    pub fn export_into(&self, out: &mut Vec<f32>, count: &mut usize) -> flodl::tensor::Result<()> {
        let values = self.table.variable.data().to_f32_vec()?;
        *count += 1;
        out.extend_from_slice(&values);
        Ok(())
    }

    /// Copy another table's values in, refusing a shape change.
    pub fn copy_from(&mut self, src: &Self) -> flodl::tensor::Result<()> {
        let (dst_data, src_data) = (self.table.variable.data(), src.table.variable.data());
        if dst_data.shape() != src_data.shape() {
            return Err(flodl::tensor::TensorError::new(&format!(
                "embedding copy_from: table shape mismatch {:?} vs {:?}",
                dst_data.shape(),
                src_data.shape()
            )));
        }
        self.table.variable.set_data(src_data);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(vals: &[i64], shape: &[i64]) -> Tensor {
        Tensor::from_i64(vals, shape, Device::CPU).unwrap()
    }

    /// A lookup is exactly the row it names — the whole point of the body.
    #[test]
    fn forward_picks_the_row_each_id_names() {
        let body = EmbeddingBody::new(5, 3, Device::CPU, DType::Float32).unwrap();
        let table = body.table.variable.data().to_f32_vec().unwrap();
        let out = body
            .forward(&Variable::new(ids(&[4, 0], &[2]), false))
            .unwrap();
        let got = out.data().to_f32_vec().unwrap();
        assert_eq!(out.data().shape(), &[2, 3]);
        assert_eq!(&got[0..3], &table[12..15], "id 4 is row 4");
        assert_eq!(&got[3..6], &table[0..3], "id 0 is row 0");
    }

    /// A time axis keeps its shape: `[batch, time]` ids become `[batch, time, dim]`.
    #[test]
    fn a_token_batch_keeps_its_time_axis() {
        let body = EmbeddingBody::new(4, 2, Device::CPU, DType::Float32).unwrap();
        let x = Variable::new(ids(&[1, 2, 3, 0], &[2, 2]), false);
        assert_eq!(body.forward(&x).unwrap().data().shape(), &[2, 2, 2]);
    }

    /// Float "ids" are a bug, not something to round silently.
    #[test]
    fn a_float_batch_is_refused_by_name() {
        let body = EmbeddingBody::new(4, 2, Device::CPU, DType::Float32).unwrap();
        let x = Variable::new(
            Tensor::from_f32(&[1.0, 2.0], &[2], Device::CPU).unwrap(),
            false,
        );
        assert!(body.forward(&x).is_err());
    }
}
