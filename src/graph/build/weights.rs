//! Weights — the seeded initialisation and every move of a finished net's pieces:
//! clone, transplant, merge, export and import.

//! Materialization of a gras graph — the flodl [`Module`].

use flodl::nn::{Linear, Parameter};
use flodl::{DType, Device, Tensor, Variable};

// ── NetworkOptions — execution knobs ──────────────────────────────────────

use super::network::Network;

impl Network {
    /// Build a `Linear` from an INVENTORY piece — `in*out` weight values followed
    pub(crate) fn linear_from_piece(
        vals: &[f64],
        in_dim: i64,
        out_dim: i64,
        device: Device,
        dtype: DType,
    ) -> flodl::tensor::Result<Linear> {
        let n = (out_dim * in_dim) as usize;
        let need = n + out_dim as usize;
        if vals.len() < need {
            return Err(flodl::tensor::TensorError::new(&format!(
                "layer inventory: piece holds {} values, {need} needed for {in_dim}->{out_dim}",
                vals.len()
            )));
        }
        // The inventory holds unit-scale draws, so every net reads its own fan-in scale here.
        let std = crate::utils::seed::init_std(in_dim as usize);
        let w: Vec<f64> = vals[..n].iter().map(|v| v * std).collect();
        let b: Vec<f64> = vals[n..need].iter().map(|v| v * std).collect();
        let (weight, bias) = match dtype {
            DType::Float64 => (
                Tensor::from_f64(&w, &[out_dim, in_dim], device)?,
                Tensor::from_f64(&b, &[out_dim], device)?,
            ),
            _ => {
                let w32: Vec<f32> = w.iter().map(|&v| v as f32).collect();
                let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
                (
                    Self::tensor_at(&w32, &[out_dim, in_dim], device, dtype)?,
                    Self::tensor_at(&b32, &[out_dim], device, dtype)?,
                )
            }
        };
        Ok(Linear {
            weight: Parameter::new(weight, "weight"),
            bias: Some(Parameter::new(bias, "bias")),
        })
    }

    /// Create a `Linear(in → out)` layer from the seeded RNG; `None` falls back to
    /// flodl's internal RNG.
    ///
    /// Every initial value — weight and bias — is a normal truncated at ±2σ around zero,
    /// with σ = [`init_std`](crate::utils::seed::init_std) of the fan-in. This is the one
    /// place the Gaussian rule is spelled for a `Linear`; attention and embedding bodies
    /// call the same helper.
    pub(crate) fn create_linear_with_seed(
        in_dim: i64,
        out_dim: i64,
        device: Device,
        dtype: DType,
        rng: Option<&mut fastrand::Rng>,
    ) -> flodl::tensor::Result<Linear> {
        let Some(rng) = rng else {
            // flodl's own init is f32; adopt the run's width on the way out so this
            // fallback cannot hand a run a layer at the wrong precision.
            let mut layer = Linear::on_device(in_dim, out_dim, device)?;
            if dtype != DType::Float32 {
                let w = layer.weight.variable.data().to_dtype(dtype)?;
                layer.weight.variable.set_data(w);
                if let Some(bias) = &mut layer.bias {
                    let b = bias.variable.data().to_dtype(dtype)?;
                    bias.variable.set_data(b);
                }
            }
            return Ok(layer);
        };
        let n = (out_dim * in_dim) as usize;
        let std = crate::utils::seed::init_std(in_dim as usize);
        let mut draw = || crate::utils::seed::trunc_normal(rng, std);
        let w = match dtype {
            DType::Float64 => {
                let data: Vec<f64> = (0..n).map(|_| draw()).collect();
                Tensor::from_f64(&data, &[out_dim, in_dim], device)?
            }
            _ => {
                let data: Vec<f32> = (0..n).map(|_| draw() as f32).collect();
                Self::tensor_at(&data, &[out_dim, in_dim], device, dtype)?
            }
        };
        let b = match dtype {
            DType::Float64 => {
                let data: Vec<f64> = (0..out_dim as usize).map(|_| draw()).collect();
                Tensor::from_f64(&data, &[out_dim], device)?
            }
            _ => {
                let data: Vec<f32> = (0..out_dim as usize).map(|_| draw() as f32).collect();
                Self::tensor_at(&data, &[out_dim], device, dtype)?
            }
        };
        Ok(Linear {
            weight: Parameter::new(w, "weight"),
            bias: Some(Parameter::new(b, "bias")),
        })
    }

    /// The loop's own curve: per sweep `(mean |y|, max |y|, mean |Δ| vs the previous
    /// sweep)` on a batch-1 ZERO probe. One row for a single-sweep net, two for a
    /// recurrent one — `Δ` is how far the loop moved the output, `mean |y|` whether it is
    /// contracting (`<` the last sweep) or growing. Deterministic: eval mode, no masks.
    pub fn recurrence_curve(&self) -> flodl::tensor::Result<Vec<(f32, f32, f32)>> {
        let device = self
            .layers
            .first()
            .map(|body| body.device())
            .unwrap_or(Device::CPU);
        // The probe rides the NET's width: a zero tensor at f32 meeting a bf16 layer
        // is a matmul dtype error, not a reading.
        let opts = flodl::TensorOptions {
            dtype: self.dtype(),
            device,
        };
        // eli5: an embedding net's input is ids, so the zero probe is `Int64`
        // (a single token) rather than a zero row of `input_dim` floats.
        let mut probe = if self.input_is_embedding() {
            Variable::new(Tensor::from_i64(&[0], &[1, 1], device)?, false)
        } else {
            Variable::new(Tensor::zeros(&[1, self.input_dim as i64], opts)?, false)
        };
        let sweeps = 1 + usize::from(self.recur_outer);
        let mut prev: Option<Vec<f32>> = None;
        let mut curve = Vec::with_capacity(sweeps);
        for _ in 0..sweeps {
            let (ports, feedback) = self.forward_pass(&probe)?;
            let y = ports
                .get(&(self.output_node, 0))
                .cloned()
                .expect("output node port 0 must exist");
            let vals = y.data().to_f32_vec()?;
            let n = vals.len().max(1) as f32;
            let mean = vals.iter().map(|v| v.abs()).sum::<f32>() / n;
            let max = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let delta = prev.as_ref().map_or(0.0, |p| {
                vals.iter()
                    .zip(p.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f32>()
                    / n
            });
            curve.push((mean, max, delta));
            prev = Some(vals);
            probe = feedback;
        }
        Ok(curve)
    }

    /// Copy the weights of `other` into `self`, layer by layer — architectures must
    /// match (asserted). Leaf weights only; gradients never flow across the pair.
    pub fn clone_weights_from(&mut self, other: &Network) -> flodl::tensor::Result<()> {
        if self.layers.len() != other.layers.len() {
            return Err(flodl::tensor::TensorError::new(&format!(
                "clone_weights_from: architecture mismatch ({} vs {} layers)",
                self.layers.len(),
                other.layers.len()
            )));
        }
        // eli5: the body copies itself, so this stays correct the day a node's
        // inside is not a Linear — the shape/bias checks live in one method.
        for (dst, src) in self.layers.iter_mut().zip(other.layers.iter()) {
            dst.copy_from(src).map_err(|e| {
                flodl::tensor::TensorError::new(&format!("clone_weights_from: {e}"))
            })?;
        }
        // Port projections: iterate in lockstep, copying the Some(...) pairs.
        for (dst_ports, src_ports) in self
            .port_projections
            .iter_mut()
            .zip(other.port_projections.iter())
        {
            for (dst_proj, src_proj) in dst_ports.iter_mut().zip(src_ports.iter()) {
                match (dst_proj, src_proj) {
                    (Some(dp), Some(sp)) => {
                        let sw = sp.weight.variable.data();
                        dp.weight.variable.set_data(sw.clone());
                        match (&mut dp.bias, &sp.bias) {
                            (Some(db), Some(sb)) => {
                                let sbt = sb.variable.data();
                                db.variable.set_data(sbt.clone());
                            }
                            (None, None) => {}
                            _ => {
                                return Err(flodl::tensor::TensorError::new(
                                    "clone_weights_from: projection bias mismatch",
                                ));
                            }
                        }
                    }
                    (None, None) => {}
                    _ => {
                        return Err(flodl::tensor::TensorError::new(
                            "clone_weights_from: projection presence mismatch",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
    /// Copy `donor`'s TRAINED leaf weights into the nodes `map` pairs up, leaving every unmatched
    /// node (and every bridge whose shape no longer matches) at its own init.
    pub fn transplant_weights_from(
        &mut self,
        donor: &Network,
        map: &[(usize, usize)],
    ) -> flodl::tensor::Result<usize> {
        let mut copied = 0usize;
        for &(child, parent) in map {
            if child >= self.layers.len() || parent >= donor.layers.len() {
                continue;
            }
            let (child_dims, donor_dims) = (self.node_dims[child], donor.node_dims[parent]);
            // A different OUTPUT width is a different piece; a different INPUT width
            // changed set of sources, and the donor's rows (its output neurons) still carry
            if child_dims.1 != donor_dims.1 {
                continue;
            }
            {
                // eli5: the column-merge below is Linear math (rows are output
                // neurons), so a body that is not one is skipped rather than
                // half-copied — N4 decides what a transplant means for it.
                let (Some(dst), Some(src)) = (
                    self.layers[child].as_linear_mut(),
                    donor.layers[parent].as_linear(),
                ) else {
                    continue;
                };
                let (dw, sw) = (dst.weight.variable.data(), src.weight.variable.data());
                if dw.shape() == sw.shape() {
                    dst.weight.variable.set_data(sw);
                } else {
                    // Merge by input COLUMN: copy the donor's first `in_dim` columns row by row
                    // leave the columns the child gained at their inventory init.
                    let (c_in, c_out) = (child_dims.0, child_dims.1);
                    let d_in = donor_dims.0;
                    let (merged, donor_w) = (dw.to_f32_vec()?, sw.to_f32_vec()?);
                    if merged.len() != c_in * c_out || donor_w.len() != d_in * c_out {
                        continue;
                    }
                    let merged = Self::merge_input_columns(merged, c_in, &donor_w, d_in);
                    let device = dst.weight.variable.data().device();
                    // Inherited weights keep the CHILD's width — a merge must never
                    // hand a bf16 child an f32 parameter.
                    let dtype = dst.weight.variable.data().dtype();
                    let merged =
                        Self::tensor_at(&merged, &[c_out as i64, c_in as i64], device, dtype)?;
                    dst.weight.variable.set_data(merged);
                }
                if let (Some(db), Some(sb)) = (&mut dst.bias, &src.bias) {
                    let sbt = sb.variable.data();
                    if db.variable.data().shape() == sbt.shape() {
                        db.variable.set_data(sbt);
                    }
                }
            }
            // Bridges are wiring, not genes: a port projection is copied
            // child kept the same port and the same dims, otherwise it keeps its init.
            let donor_ports = &donor.port_projections[parent];
            for (dp, sp) in self.port_projections[child]
                .iter_mut()
                .zip(donor_ports.iter())
            {
                let (Some(dp), Some(sp)) = (dp, sp) else {
                    continue;
                };
                let (dpt, spt) = (dp.weight.variable.data(), sp.weight.variable.data());
                if dpt.shape() != spt.shape() {
                    continue;
                }
                dp.weight.variable.set_data(spt);
                if let (Some(db), Some(sb)) = (&mut dp.bias, &sp.bias) {
                    let sbt = sb.variable.data();
                    if db.variable.data().shape() == sbt.shape() {
                        db.variable.set_data(sbt);
                    }
                }
            }
            copied += 1;
        }
        Ok(copied)
    }

    /// Copy `donor`'s input columns into a `c_in`-wide matrix, row by row.
    pub(crate) fn merge_input_columns(
        mut child: Vec<f32>,
        c_in: usize,
        donor: &[f32],
        d_in: usize,
    ) -> Vec<f32> {
        let out = child.len() / c_in.max(1);
        for row in 0..out {
            for col in 0..c_in.min(d_in) {
                child[row * c_in + col] = donor[row * d_in + col];
            }
        }
        child
    }

    /// All learnable parameters as one flat f32 vector in a deterministic order —
    /// the `Send`-safe weight format (`Network` itself is `!Send`).
    pub fn export_weights(&self) -> flodl::tensor::Result<Vec<f32>> {
        let mut out = Vec::new();
        let mut count = 0usize;
        let push_tensor = |t: &flodl::tensor::Tensor,
                           out: &mut Vec<f32>,
                           count: &mut usize|
         -> flodl::tensor::Result<()> {
            let v = t.to_f32_vec()?;
            *count += 1;
            out.extend_from_slice(&v);
            Ok(())
        };
        for body in &self.layers {
            body.export_into(&mut out, &mut count)?;
        }
        for ports in &self.port_projections {
            for p in ports.iter().flatten() {
                push_tensor(&p.weight.variable.data(), &mut out, &mut count)?;
                if let Some(b) = &p.bias {
                    push_tensor(&b.variable.data(), &mut out, &mut count)?;
                }
            }
        }
        out.splice(0..0, [count as f32, out.len() as f32]);
        Ok(out)
    }

    /// Load weights produced by [`Self::export_weights`] (same architecture —
    /// asserted); overwrites leaf weights in place, gradients never flow across.
    pub fn import_weights(&mut self, blob: &[f32]) -> flodl::tensor::Result<()> {
        let Some(&[count, total]) = blob.first_chunk::<2>() else {
            return Err(flodl::tensor::TensorError::new(
                "import_weights: blob too small for header",
            ));
        };
        let count = count as usize;
        let total = total as usize;
        if blob.len() - 2 != total {
            return Err(flodl::tensor::TensorError::new(&format!(
                "import_weights: header says {} values, blob holds {}",
                total,
                blob.len() - 2
            )));
        }
        let mut cursor = 2usize;
        let mut seen = 0usize;
        // Load one tensor's worth of f32s into `var`; `set_data` swaps storage
        // place so optimizer handles stay valid (requires_grad re-enabled).
        let load = |var: &flodl::Variable,
                    blob: &[f32],
                    cursor: &mut usize,
                    seen: &mut usize|
         -> flodl::tensor::Result<()> {
            let data = var.data();
            let shape = data.shape();
            let n: usize = shape.iter().product::<i64>() as usize;
            let chunk = blob
                .get(*cursor..*cursor + n)
                .ok_or_else(|| flodl::tensor::TensorError::new("import_weights: blob truncated"))?;
            // Imported weights adopt the DESTINATION parameter's width: an f32 blob
            // (an older run's champion) can seed a bf16 net, and a bf16 blob is not
            // silently widened.
            let fresh = Self::tensor_at(chunk, &shape, data.device(), var.data().dtype())?;
            var.set_data(fresh);
            *cursor += n;
            *seen += 1;
            Ok(())
        };
        for body in &mut self.layers {
            body.import_from(blob, &mut cursor, &mut seen)?;
        }
        for ports in &self.port_projections {
            for p in ports.iter().flatten() {
                load(&p.weight.variable, blob, &mut cursor, &mut seen)?;
                if let Some(b) = &p.bias {
                    load(&b.variable, blob, &mut cursor, &mut seen)?;
                }
            }
        }
        if seen != count {
            return Err(flodl::tensor::TensorError::new(&format!(
                "import_weights: architecture mismatch — blob holds {count} tensors, net has {seen}"
            )));
        }
        Ok(())
    }
}
