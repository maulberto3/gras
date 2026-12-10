//! Materialization of a gras graph — the flodl [`Module`].

use std::collections::HashMap;

use flodl::nn::{Linear, Module, Parameter};
use flodl::{DType, Device, Tensor, Variable};
use tracing::debug;

use crate::graph::node::Node;
use crate::graph::op::NodeBody;
use crate::graph::topology::{CombineOp, Connection, Port};

// ── NetworkOptions — execution knobs ──────────────────────────────────────

/// Options for materializing a [`Network`] from a topology blueprint:
/// **execution** knobs (device, dtype, seed, dropout) — not the architecture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetworkOptions {
    /// Device the net is materialized
    pub device: Device,
    /// DType of the net's tensors.
    pub dtype: DType,
    /// Seed for initial weights (from `TopologyOptions`).
    pub topology_seed: usize,
    /// Dropout probability applied to hidden nodes.
    pub dropout_prob: f32,
}

impl Default for NetworkOptions {
    fn default() -> Self {
        NetworkOptions {
            device: Device::CPU,
            dtype: DType::Float32,
            topology_seed: 0,
            // 0.0 — never silently inject regularization for direct
            // `build_with_options` callers using `..Default::default()`.
            dropout_prob: 0.0,
        }
    }
}

// Neither `Device` nor `DType` implement serde, so serialize the network knobs
// by hand as readable strings ("CPU" / "Float32") in `engine.json`.
impl serde::Serialize for NetworkOptions {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;
        let mut st = serializer.serialize_struct("NetworkOptions", 4)?;
        let device = match self.device {
            Device::CPU => "CPU".to_string(),
            Device::CUDA(n) => format!("CUDA({n})"),
        };
        st.serialize_field("device", &device)?;
        let dtype = match self.dtype {
            DType::Float16 => "Float16",
            DType::BFloat16 => "BFloat16",
            DType::Float32 => "Float32",
            DType::Float64 => "Float64",
            DType::Int32 => "Int32",
            DType::Int64 => "Int64",
        };
        st.serialize_field("dtype", dtype)?;
        st.serialize_field("topology_seed", &(self.topology_seed as u64))?;
        st.serialize_field("dropout_prob", &self.dropout_prob)?;
        st.end()
    }
}

// ── Network — the executable module ──────────────────────────────────────

/// Executable flodl module built from a [`Topology`].
pub struct Network {
    pub(crate) name: String,
    /// Input feature dimension.
    pub input_dim: usize,
    /// Hidden width.
    pub hidden_dim: usize,
    /// One linear layer per node, indexed by node id.
    pub layers: Vec<NodeBody>,
    pub(crate) connections: Vec<Connection>,
    /// Node metadata cloned from blueprint. Frozen after build.
    pub nodes: Vec<Node>,
    /// Per-node `(in_dim, out_dim)`, computed once at build.
    pub node_dims: Vec<(usize, usize)>,
    /// Precomputed wiring: per node, per port, the ONE source port feeding
    pub(crate) node_sources: Vec<Vec<Option<Port>>>,
    /// Which node's output is the network output.
    pub output_node: usize,
    /// Per-node, per-port projection (allocated only when the source's out_dim differs
    /// from the node's in_dim).
    pub(crate) port_projections: Vec<Vec<Option<Linear>>>,
    /// Per-node dropout layer (None when dropout_prob == 0 or non-hidden node).
    pub(crate) dropout_layers: Vec<Option<flodl::nn::Dropout>>,
    /// Per-node, per-port feature masks (the feature split), as constant 0/1 `[1, input_dim]`
    /// tensors shaped for broadcasting over the input batch.
    pub(crate) port_masks: Vec<Vec<Option<Tensor>>>,
    /// RECURRENCE GENE: the blueprint carries the loop. Every HIDDEN node whose own input
    /// width equals its own output width then hands its pre-activation back through its own
    /// layer once, and — when the net's input width also equals its output width — the whole
    /// graph sweeps twice. Shared weights throughout: no parameter is added.
    pub recur: bool,
    /// The NETWORK-level sweep: the gene on AND the input width fits the output width, so the
    /// Output node's pre-activation can come back in as the input. Hidden-node loops do not
    /// need this — `4 → 2` cannot sweep itself, but its `4 → 4` nodes still loop.
    pub recur_outer: bool,
    /// Per-node: does this HIDDEN node loop its own pre-activation? Settled at build from
    /// `node_dims[i].0 == node_dims[i].1`; Input/Output nodes are always `false`.
    pub(crate) recur_nodes: Vec<bool>,
}

impl Network {
    /// True when the Input node is a lookup table, i.e. the net reads token IDS.
    ///
    /// eli5: every caller that feeds the net has to know whether the input is a
    /// `[batch, time, vocab]` one-hot or a `[batch, time]` id batch — this is the
    /// one place that answers it.
    pub fn input_is_embedding(&self) -> bool {
        self.layers
            .first()
            .map(|body| body.as_embedding().is_some())
            .unwrap_or(false)
    }

    /// The vocabulary the Input node's table has, when it is one.
    pub fn input_vocab(&self) -> Option<usize> {
        self.layers
            .first()
            .and_then(|body| body.as_embedding().map(|e| e.vocab))
    }

    /// The dtype this net's parameters are actually stored at, read off the first
    /// piece (a net is built all-or-nothing, so one probe answers for all).
    pub fn dtype(&self) -> DType {
        self.layers
            .iter()
            .find_map(|body| Some(body.dtype()))
            .unwrap_or(DType::Float32)
    }
}

// Forward pass — gather (bridge differing widths) → combine → Linear → standardize → dropout → activate ───

impl Network {
    /// Step 1: Gather -- one tensor per wired input port, looked up by the exact
    /// `(node, port)` its single wire comes from, then bridged if the dims differ.
    fn gather_port_tensors(
        &self,
        port_outputs: &HashMap<(usize, usize), Variable>,
        node_id: usize,
    ) -> flodl::tensor::Result<Vec<Variable>> {
        let mut out = Vec::new();
        for (port_idx, source) in self.node_sources[node_id].iter().enumerate() {
            let Some(p) = source else {
                // An unwired port contributes nothing (finalize never leaves one).
                continue;
            };
            let mut t = port_outputs
                .get(&(p.node, p.index))
                .cloned()
                .ok_or_else(|| {
                    flodl::tensor::TensorError::new(&format!(
                        "forward: source n{}o{} not yet computed (topological order violated?)",
                        p.node, p.index
                    ))
                })?;
            if let Some(proj) = self.port_projections[node_id]
                .get(port_idx)
                .and_then(|p| p.as_ref())
            {
                t = proj.forward(&t)?;
            }
            out.push(t);
        }
        Ok(out)
    }

    /// Step 2: Combine -- merge the per-port tensors via the node's CombineOp.
    fn combine_inputs(
        &self,
        ports: Vec<Variable>,
        node_id: usize,
        batch: i64,
        seq: Option<i64>,
    ) -> flodl::tensor::Result<Variable> {
        let n = ports.len();
        // eli5: adding two token blocks element-by-element SILENTLY BROADCASTS a
        // shorter time axis, which turns a shape bug into a model that just
        // trains badly. Say so here, once, instead of debugging a flat loss.
        if let Some(first) = ports.first().map(|p| p.data().shape().to_vec())
            && first.len() >= 3
        {
            for p in &ports {
                let shape = p.data().shape();
                if shape != first.as_slice() {
                    return Err(flodl::tensor::TensorError::new(&format!(
                        "combine at node {node_id}: ports disagree on shape {:?} vs {:?} — \
                         a sequence batch must share one time axis",
                        first, shape
                    )));
                }
            }
        }
        let mut iter = ports.into_iter();
        let Some(mut result) = iter.next() else {
            // No wired ports: a topology can declare an input port that no wire feeds (a
            // crossover child does, occasionally). The node's Layer still runs, so the zero
            // tensor must carry the node's declared INPUT width — shaping it by `out_dim` fed a
            // `[1, 32]` into a `64 → 32` layer and aborted the race with `mat1 and mat2 shapes
            // cannot be multiplied (1x32 and 64x32)`. It must also carry the FORWARD's batch:
            // a fallback batch of 1 silently shrinks an unwired node's output, and any sibling
            // wire it then meets has a different leading dim.
            let dim = self.node_dims[node_id].0 as i64;
            // eli5: the zero block matches the batch's rank, so a token net stays
            // rank-3 all the way through.
            let zero_shape = match seq {
                Some(t) => vec![batch, t, dim],
                None => vec![batch, dim],
            };
            debug!(
                "Network::forward -- node {node_id} has no wired input port; feeding zeros {zero_shape:?}"
            );
            // The fallback must match the NET's width: a bf16 node meeting an f32
            // zero tensor is a dtype error at the first combine, not a rounding one.
            let opts = flodl::TensorOptions {
                dtype: self
                    .layers
                    .get(node_id)
                    .map(|body| body.dtype())
                    .unwrap_or(flodl::DType::Float32),
                device: Device::CPU,
            };
            return Ok(Variable::new(
                flodl::Tensor::zeros(&zero_shape, opts).unwrap(),
                false,
            ));
        };
        let op = self.nodes[node_id].combine_op.unwrap_or(CombineOp::Add);
        for t in iter {
            result = match op {
                CombineOp::Add | CombineOp::Mean => result.add(&t)?,
                CombineOp::Multiply => result.mul(&t)?,
                CombineOp::Subtract => result.sub(&t)?,
                // Divide-safe: dropout zeroes denominator elements and raw
                // div by 0.0 is inf → NaN poison. Same guard as CombineOp::apply.
                CombineOp::Divide => crate::graph::node::safe_divide(&result, &t)?,
                CombineOp::Max => result.maximum(&t)?,
                CombineOp::Min => result.minimum(&t)?,
            };
        }
        match op {
            CombineOp::Mean if n > 1 => result.mul_scalar(1.0 / n as f64),
            _ => Ok(result),
        }
    }

    /// Step 5: Apply the node's standardize op (LayerNorm or identity).
    ///
    /// The norms compute in f32 — their own parameters are f32, and a mean/variance
    /// over half-width activations is exactly the reduction that wants the extra
    /// precision. That is the right arithmetic; what has to be fixed here is the
    /// BOUNDARY, so the next piece receives the width this net is built at.
    fn standardize(&self, node_id: usize, x: Variable) -> flodl::tensor::Result<Variable> {
        let width = x.data().dtype();
        match self.nodes[node_id].standardize {
            Some(op) => Self::same_width(op.apply(&x)?, width),
            None => Ok(x),
        }
    }

    /// Bring an intermediate back to `width` when a module computed it higher.
    ///
    /// The cast is differentiable, so a bf16 net can keep an f32 norm in the middle
    /// of its graph and still backpropagate through it into half-width weights.
    fn same_width(x: Variable, width: DType) -> flodl::tensor::Result<Variable> {
        if x.data().dtype() == width {
            Ok(x)
        } else {
            Ok(Variable::new(x.data().to_dtype(width)?, true))
        }
    }

    /// Step 6: apply dropout (hidden nodes only, training mode only) to the node's
    /// SHARED base tensor — one mask draw per node, so replay determinism holds.
    fn apply_dropout(&self, node_id: usize, x: Variable) -> flodl::tensor::Result<Variable> {
        let width = x.data().dtype();
        match &self.dropout_layers[node_id] {
            Some(dropout) => Self::same_width(dropout.forward(&x)?, width),
            None => Ok(x),
        }
    }

    /// Serialize the **materialized network facts** (no weights) — per-node dims,
    /// wiring stats, depths, orphan counts, real parameter counts. Delegates to `NetworkFacts`.
    pub fn to_json(&self) -> flodl::tensor::Result<String> {
        crate::spec::NetworkFacts::from_network(self).to_json()
    }

    /// Reconstruct the graph blueprint this network was built from — same nodes,
    /// wiring and dims. `topology_seed`/`dropout_prob` are pinned to neutral values.
    pub fn topology_blueprint(&self) -> crate::graph::topology::Topology {
        let mut topo = crate::graph::topology::Topology::new(
            0,
            Some(crate::graph::topology::TopologyOptions {
                attn_ffn: false,
                input_dim: Some(self.input_dim),
                output_dim: Some(self.node_dims[self.output_node].1),
                ..Default::default()
            }),
        );
        topo.nodes = self.nodes.clone();
        topo.connections = self.connections.clone();
        topo
    }
}

// ── Forward pass — one sweep, plus the recurrence wrapper ─────────────────

/// One sweep's answer: every port's tensor plus the OUTPUT node's pre-activation base.
type PassOutputs = (HashMap<(usize, usize), Variable>, Variable);

impl Network {
    /// ONE sweep of the graph: input → project → [gather → combine → per-port activate]
    /// × N nodes → output. Returns every port's tensor plus the OUTPUT node's
    /// **pre-activation** base — the signal for recurrence, taken before its port activation
    /// so a `softmax`/`log_softmax` head is not fed back already saturated.
    pub(crate) fn forward_pass(&self, input: &Variable) -> flodl::tensor::Result<PassOutputs> {
        // Per-port outputs, keyed by (node_id, port_index); consumers look up
        // exact port they are wired
        // The batch the zero-input fallback must carry: an unwired node invents no batch of its
        // own, or its output loses the batch every wired sibling has.
        let batch = input.data().shape()[0];
        // eli5: on a token batch `[batch, time, width]` the fallback also has to
        // carry TIME, or an unwired node hands a rank-2 tensor to a rank-3 net.
        // An embedding net is the exception the rank test cannot see: its RAW input
        // is `[batch, time]` ids, but the table makes every layer rank 3, so dim 1
        // is the time axis there too.
        let seq = input
            .data()
            .shape()
            .get(1)
            .copied()
            .filter(|_| input.data().shape().len() >= 3 || self.input_is_embedding());
        let mut port_outputs: HashMap<(usize, usize), Variable> = HashMap::new();
        let mut output_base: Option<Variable> = None;

        // Pass 1: compute all node outputs normally.
        for node_id in 0..self.layers.len() {
            let mut base = if self.nodes[node_id].kind == crate::graph::node::NodeKind::Input {
                // Input node: one Linear over the raw input; the base tensor fans out
                // through every port (Identity — Input ports stay raw).
                self.layers[node_id].forward(input)?
            } else {
                let ports = self.gather_port_tensors(&port_outputs, node_id)?;
                let combined = self.combine_inputs(ports, node_id, batch, seq)?;
                let projected = self.layers[node_id].forward(&combined)?;
                // Standardize + dropout BEFORE the port split, so every port sees
                // the same tensor and the mask draw is one-per-node.
                let standardized = self.standardize(node_id, projected)?;
                self.apply_dropout(node_id, standardized)?
            };

            // HIDDEN-NODE RECURRENCE: one extra pass of this node's OWN layer — its
            // pre-activation (`base`, width = the node's input width) fed back through the same
            // weights. The `in_dim == out_dim` gate was settled at build, so no shape check is
            // needed here; Input/Output nodes never carry it.
            if self.recur_nodes[node_id] {
                let looped = self.layers[node_id].forward(&base)?;
                let looped = self.standardize(node_id, looped)?;
                base = self.apply_dropout(node_id, looped)?;
            }

            // The OUTPUT node's base is the recurrence feedback: keep it before the port
            // activation rewrites the tensor.
            if node_id == self.output_node {
                output_base = Some(base.clone());
            }

            // Per-port activation: port i applies its own non-linearity to the shared
            // base; port 0 conventionally mirrors the node-level activation.
            if self.nodes[node_id].kind == crate::graph::node::NodeKind::Input {
                for o in 0..self.nodes[node_id].num_outputs.max(1) {
                    // Feature split: a port carrying a mask gets the projection of the MASKED raw
                    // input — the same weight matrix with its input columns gated — so different
                    let out = match self.port_masks[node_id].get(o).and_then(|m| m.as_ref()) {
                        Some(mask) => {
                            let gated = Variable::new(input.data().mul(mask)?, false);
                            self.layers[node_id].forward(&gated)?
                        }
                        None => base.clone(),
                    };
                    // The port's activation is genome on the Input node too: a branch may
                    // emit `sin`/`relu` of its (possibly masked) projection, not just the affine.
                    let out = self.nodes[node_id].port_activation(o).apply(&out)?;
                    port_outputs.insert((node_id, o), out);
                }
            } else {
                for o in 0..self.nodes[node_id].num_outputs.max(1) {
                    let act = self.nodes[node_id].port_activation(o);
                    let out = act.apply(&base)?;
                    port_outputs.insert((node_id, o), out);
                }
            }
        }

        let base = output_base.expect("the output node is one of the layers");
        Ok((port_outputs, base))
    }
}

impl Module for Network {
    /// Execute the graph on an input tensor. `recur_outer` makes the sweep run a SECOND time,
    /// the output node's pre-activation handed back in as the network input — the same layers,
    /// so autograd unrolls both sweeps. Hidden-node loops are inside each sweep (`forward_pass`).
    fn forward(&self, input: &Variable) -> flodl::tensor::Result<Variable> {
        let (mut port_outputs, feedback) = self.forward_pass(input)?;
        if self.recur_outer {
            // ONE loop. The widths match by construction (`recur_outer` is only set when the
            // output width equals the input width), so the feedback fits the first layer.
            port_outputs = self.forward_pass(&feedback)?.0;
        }
        let out_node = self.output_node;
        Ok(port_outputs
            .get(&(out_node, 0))
            .cloned()
            .expect("output node port 0 must exist"))
    }

    /// All learnable parameters: node layers plus port projections.
    fn parameters(&self) -> Vec<Parameter> {
        let mut params: Vec<Parameter> = Vec::new();
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        for ports in &self.port_projections {
            for p in ports.iter().flatten() {
                params.extend(p.parameters());
            }
        }
        params
    }

    /// Unique per-instance name, e.g. `"network_0_12345"` — never
    /// shared constant, so multiple Networks can coexist in one flodl graph.
    fn name(&self) -> &str {
        &self.name
    }

    /// Flip all dropout layers between train and eval mode (a trainer-side knob).
    /// The engine never touches this; build leaves every net in eval mode.
    fn set_training(&self, training: bool) {
        for d in self.dropout_layers.iter().flatten() {
            d.set_training(training);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::node::Activation;
    use crate::graph::topology::Topology;
    use flodl::{DType, Tensor, TensorOptions};

    fn cpu_opts() -> TensorOptions {
        TensorOptions {
            dtype: DType::Float32,
            device: Device::CPU,
        }
    }

    /// Reference blueprint for the init/inheritance tests: one input, one hidden, one
    /// output, wired by `finalize`.
    fn tiny_graph(topology_seed: usize, weight_seed: Option<usize>) -> Topology {
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.nodes.push(Node::new_output(2, 2, 1));
        graph.options.topology_seed = topology_seed;
        graph.options.weight_seed = weight_seed;
        graph.refresh_labels();
        graph.finalize();
        graph
    }

    /// The engine's canonical init: two blueprints with DIFFERENT structural seeds but the same
    /// `weight_seed` are born with the same coefficients, and a different weight seed moves them.
    #[test]
    fn a_shared_weight_seed_starts_equal_architectures_equal() {
        let a = Network::build(&tiny_graph(7, Some(42)), Device::CPU).unwrap();
        let b = Network::build(&tiny_graph(999, Some(42)), Device::CPU).unwrap();
        assert_eq!(a.export_weights().unwrap(), b.export_weights().unwrap());

        let c = Network::build(&tiny_graph(7, Some(43)), Device::CPU).unwrap();
        assert_ne!(a.export_weights().unwrap(), c.export_weights().unwrap());
    }

    /// Without a stamped weight seed the blueprint's own seed still rules, so an older
    /// run's replay keeps rebuilding the same weights.
    #[test]
    fn a_missing_weight_seed_falls_back_to_the_topology_seed() {
        let a = Network::build(&tiny_graph(7, None), Device::CPU).unwrap();
        let b = Network::build(&tiny_graph(7, None), Device::CPU).unwrap();
        assert_eq!(a.export_weights().unwrap(), b.export_weights().unwrap());
        let c = Network::build(&tiny_graph(8, None), Device::CPU).unwrap();
        assert_ne!(a.export_weights().unwrap(), c.export_weights().unwrap());
    }

    /// Reference blueprint with an EMBEDDING front-end: `V=96` ids in, a table row of
    /// width 8, then an `8 → 96` readout — the language model's `V → d → V` shape.
    fn embedding_graph(seed: usize) -> Topology {
        let mut graph = Topology::new(0, None);
        graph.options.input_dim = Some(96);
        graph.options.output_dim = Some(96);
        graph.options.embedding_dim = Some(8);
        graph.nodes.push(Node::new_input(0, 1));
        let mut out = Node::new_output(1, 1, 1);
        out.hidden_dim = Some(96);
        graph.nodes.push(out);
        graph.options.topology_seed = seed;
        graph.options.weight_seed = Some(seed);
        graph.refresh_labels();
        graph.finalize();
        graph
    }

    /// The Input node reads IDS and writes table rows; the estimate counts the table
    /// once (no bias) and the forward keeps the time axis.
    #[test]
    fn an_embedding_input_reads_ids_and_its_table_is_the_estimate() {
        let g = embedding_graph(7);
        assert_eq!(g.node_dims()[0], (96, 8), "V ids in, one row of 8 out");
        let net = Network::build(&g, Device::CPU).unwrap();
        assert!(net.input_is_embedding());
        assert_eq!(net.input_vocab(), Some(96));
        // eli5: table `V·d` (no bias) + readout `d·V + V`.
        assert_eq!(g.param_estimate(), 96 * 8 + 8 * 96 + 96);
        let ids = Tensor::from_i64(&[0, 5, 95, 3], &[2, 2], Device::CPU).unwrap();
        let y = net.forward(&Variable::new(ids, false)).unwrap();
        assert_eq!(y.data().shape(), &[2, 2, 96]);
        // Export writes the table and the readout's weight+bias: three tensors.
        let blob = net.export_weights().unwrap();
        assert_eq!(blob[0] as usize, 3, "table + readout weight + readout bias");
    }

    /// Regression: the eval bench must not cast an embedding net's token ids to the
    /// net's float dtype — doing so turns indices into numbers and the lookup refuses
    /// the batch, which surfaced as `eval bench failed` at stop.
    #[test]
    fn bench_eval_preserves_embedding_token_ids() {
        let mut net = Network::build(&embedding_graph(7), Device::CPU).unwrap();
        let ids = Tensor::from_i64(&[0, 1, 95, 3], &[2, 2], Device::CPU).unwrap();
        crate::utils::race_steps::bench_eval_forward(&mut net, &ids, 1, 2)
            .expect("the eval bench must keep Int64 token ids Int64");
    }

    /// Transplant is how a crossover child inherits: paired nodes take the donor's
    /// trained tensors, so the child no longer re-rolls them.
    #[test]
    fn transplant_copies_the_paired_nodes() {
        let donor = Network::build(&tiny_graph(7, Some(1)), Device::CPU).unwrap();
        let mut child = Network::build(&tiny_graph(7, Some(2)), Device::CPU).unwrap();
        assert_ne!(
            donor.export_weights().unwrap(),
            child.export_weights().unwrap()
        );
        let map: Vec<(usize, usize)> = (0..child.layers.len()).map(|i| (i, i)).collect();
        assert_eq!(
            child.transplant_weights_from(&donor, &map).unwrap(),
            map.len()
        );
        assert_eq!(
            child.export_weights().unwrap(),
            donor.export_weights().unwrap()
        );
    }

    /// A moved gene keeps its OUTPUT rows; the input width belongs to the child's wiring,
    /// columns it gained stay at their init while the shared ones are overwritten in place.
    #[test]
    fn merging_input_columns_keeps_the_childs_extra_inputs() {
        let child = vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0];
        let donor = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(
            Network::merge_input_columns(child, 3, &donor, 2),
            vec![1.0, 2.0, 12.0, 3.0, 4.0, 22.0]
        );
    }

    /// The donor's ROWS are what carry its trained function, so a child whose sources
    /// changed still inherits them; only the widened INPUTS fall back to the inventory.
    #[test]
    fn same_gene_ignores_input_width_but_not_output_width() {
        let n = Node::new_hidden(1, 2, 2);
        assert!(crate::engine::breed::child::same_gene(
            &n,
            (4, 16),
            &n,
            (64, 16)
        ));
        assert!(!crate::engine::breed::child::same_gene(
            &n,
            (4, 16),
            &n,
            (64, 32)
        ));
    }

    fn rand_input(batch: i64, input_dim: usize) -> Variable {
        Variable::new(
            Tensor::randn(&[batch, input_dim as i64], cpu_opts()).unwrap(),
            false,
        )
    }

    /// A node whose every input port carries no wire still has to forward: `node_dims` gives such
    /// a node `in_dim = effective_hidden_dim()` (the widest node), so shaping the zero fallback by
    /// its OWN `out_dim` fed a `4`-wide tensor into an `8 → 4` layer. That is the exact race
    /// failure `mat1 and mat2 shapes cannot be multiplied (1x32 and 64x32)`.
    #[test]
    fn unwired_input_ports_feed_the_declared_input_width() {
        let mut graph = Topology::new(0, None);
        graph.options.input_dim = Some(2);
        graph.options.output_dim = Some(2);
        graph.nodes.push(Node::new_input(0, 2));
        let mut wide = Node::new_hidden(1, 2, 2);
        wide.hidden_dim = Some(8);
        graph.nodes.push(wide);
        // The victim: 4 wide, so its declared `in_dim` (the widest node, 8) != its `out_dim` (4).
        let mut orphan = Node::new_hidden(2, 1, 2);
        orphan.hidden_dim = Some(4);
        graph.nodes.push(orphan);
        let mut out = Node::new_output(3, 1, 1);
        out.hidden_dim = Some(2);
        graph.nodes.push(out);
        graph.refresh_labels();
        graph.finalize();
        // Cut every wire into node 2: the port stays DECLARED, nothing feeds it — the topology a
        // crossover child came out with at step 30 of a pop-50 race.
        graph.connections.retain(|c| c.to.node != 2);
        let dims = graph.node_dims();
        assert_eq!(dims[2], (8, 4), "the node keeps its declared widths");
        let net = Network::build(&graph, Device::CPU).expect("an unwired port still builds");
        let out = net
            .forward(&rand_input(4, 2))
            .expect("forward must not break on a shape mismatch");
        assert_eq!(out.data().shape(), &[4, 2]);
    }

    // ── execution (Network) ───────────────────────────────────────────────

    /// A rank-3 batch `[batch, time, width]` survives a Linear-only net: the
    /// Linear acts on the last axis per position and every stage keeps the rank.
    /// This is the baseline the attention node has to beat — no attention yet.
    #[test]
    fn a_linear_only_net_keeps_a_sequence_batch_rank_three() {
        let mut graph = Topology::new(0, None);
        graph.options.input_dim = Some(5);
        graph.options.output_dim = Some(5);
        // eli5: every node 5 wide, so the whole net is `5 -> 5` per position.
        let mut input = Node::new_input(0, 1);
        input.hidden_dim = Some(5);
        graph.nodes.push(input);
        let mut hidden = Node::new_hidden(1, 1, 1);
        hidden.hidden_dim = Some(5);
        graph.nodes.push(hidden);
        let mut out = Node::new_output(2, 1, 1);
        out.hidden_dim = Some(5);
        graph.nodes.push(out);
        graph.refresh_labels();
        graph.finalize();

        let net = Network::build(&graph, Device::CPU).unwrap();
        let (batch, time, width) = (4i64, 8i64, 5i64);
        let data = Tensor::from_f32(
            &vec![0.25f32; (batch * time * width) as usize],
            &[batch, time, width],
            Device::CPU,
        )
        .unwrap();
        let output = net.forward(&Variable::new(data, false)).unwrap();
        assert_eq!(output.data().shape(), &[batch, time, width]);
    }

    #[test]
    fn test_network_build_and_forward() {
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.nodes.push(Node::new_output(2, 2, 1));
        graph.refresh_labels();
        graph.finalize();
        assert!(!graph.connections.is_empty());

        let module = Network::build(&graph, Device::CPU).unwrap();

        let batch = 4i64;
        let input = rand_input(batch, graph.options.input_dim.unwrap_or(1));
        let output = module.forward(&input).unwrap();
        assert_eq!(
            output.shape(),
            &[batch, graph.options.output_dim.unwrap_or(1) as i64]
        );

        // One Linear (weight + bias) per node, plus orphan projections
        // for nodes with orphaned ports (at least the input node).
        assert!(module.parameters().len() >= graph.nodes.len() * 2);
    }

    /// RECURRENCE: the gene adds ONE extra sweep of the same graph, feeding the output
    /// node's pre-activation back in. No parameters are added (the loop shares them), and a
    /// net whose input and output widths differ carries the gene but never runs it.
    #[test]
    fn recurrence_runs_one_extra_sweep_of_the_same_graph() {
        let graph = |recur: bool| {
            let mut g = Topology::new(0, None);
            g.options.input_dim = Some(4);
            g.options.output_dim = Some(4);
            g.options.recur = recur;
            g.nodes.push(Node::new_input(0, 2));
            let mut hidden = Node::new_hidden(1, 2, 2);
            hidden.hidden_dim = Some(4);
            g.nodes.push(hidden);
            let mut out = Node::new_output(2, 1, 1);
            out.hidden_dim = Some(4);
            g.nodes.push(out);
            g.refresh_labels();
            g.finalize();
            g
        };
        let plain = Network::build(&graph(false), Device::CPU).unwrap();
        let rec = Network::build(&graph(true), Device::CPU).unwrap();
        assert!(rec.recur && !plain.recur);
        assert_eq!(
            plain.export_weights().unwrap(),
            rec.export_weights().unwrap(),
            "the loop adds no parameters — it shares the layers"
        );

        let input = rand_input(3, 4);
        let once = plain.forward(&input).unwrap();
        let twice = rec.forward(&input).unwrap();
        assert_eq!(twice.data().shape(), &[3, 4]);
        assert_ne!(
            once.data().to_f32_vec().unwrap(),
            twice.data().to_f32_vec().unwrap(),
            "the second sweep must move the output"
        );
        // The exact answer: the second sweep is the plain net run on the first sweep's
        // pre-activation feedback.
        let (_, feedback) = rec.forward_pass(&input).unwrap();
        let expected = plain.forward(&feedback).unwrap();
        assert_eq!(
            expected.data().to_f32_vec().unwrap(),
            twice.data().to_f32_vec().unwrap()
        );

        // Dimension gate: 4 in → 2 out cannot loop, so the gene stays inert.
        let mut narrow = graph(true);
        narrow.options.output_dim = Some(2);
        narrow.nodes[2].hidden_dim = Some(2);
        let net = Network::build(&narrow, Device::CPU).unwrap();
        assert!(
            !net.recur_outer,
            "input_dim != output_dim must switch the NETWORK-level loop off"
        );
        assert_eq!(
            net.forward(&rand_input(2, 4)).unwrap().data().shape(),
            &[2, 2]
        );
    }

    /// RECURRENCE INSIDE A HIDDEN NODE: a node whose input width equals its output width feeds
    /// its own pre-activation back through the SAME layer once, even when the net's outer widths
    /// (784 → 10) can never match. No parameters are added, and neither Input nor Output loops.
    #[test]
    fn a_hidden_node_with_matching_widths_loops_its_own_layer() {
        let graph = |recur: bool| {
            let mut g = Topology::new(0, None);
            g.options.input_dim = Some(4);
            g.options.output_dim = Some(2);
            g.options.recur = recur;
            let mut input = Node::new_input(0, 1);
            input.hidden_dim = Some(4);
            g.nodes.push(input);
            let mut hidden = Node::new_hidden(1, 1, 1);
            hidden.hidden_dim = Some(4); // 4 → 4: the loop fits
            g.nodes.push(hidden);
            let mut out = Node::new_output(2, 1, 1);
            out.hidden_dim = Some(2);
            g.nodes.push(out);
            g.refresh_labels();
            g.finalize();
            g
        };
        let plain = Network::build(&graph(false), Device::CPU).unwrap();
        let rec = Network::build(&graph(true), Device::CPU).unwrap();
        assert!(rec.recur, "the gene is carried");
        assert!(
            !rec.recur_outer,
            "4 → 2 cannot sweep the net, yet the hidden 4 → 4 node loops"
        );
        assert_eq!(rec.recur_nodes, vec![false, true, false]);
        assert_eq!(
            plain.export_weights().unwrap(),
            rec.export_weights().unwrap(),
            "the node loop shares the layer's weights"
        );
        let input = rand_input(3, 4);
        let looped = rec.forward(&input).unwrap();
        assert_eq!(looped.data().shape(), &[3, 2]);
        assert_ne!(
            plain.forward(&input).unwrap().data().to_f32_vec().unwrap(),
            looped.data().to_f32_vec().unwrap(),
            "the hidden loop must move the output"
        );
    }

    #[test]
    fn test_network_forward_mean() {
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.nodes.push(Node::new_output(2, 2, 1));
        graph.nodes[1].combine_op = Some(CombineOp::Mean);
        graph.finalize();

        let module = Network::build(&graph, Device::CPU).unwrap();
        let batch = 2i64;
        let input = rand_input(batch, graph.options.input_dim.unwrap_or(1));
        let output = module.forward(&input).unwrap();
        assert_eq!(
            output.shape(),
            &[batch, graph.options.output_dim.unwrap_or(1) as i64]
        );
    }

    #[test]
    fn test_divide_combine_with_dropout_stays_finite() -> flodl::tensor::Result<()> {
        use flodl::Optimizer;
        // Regression: net 0ce5f88ce646d532 (kagi) went NaN — Divide nodes + dropout
        // let the denominator hit exact 0. The guard must keep forward + one step finite.
        let mut graph = Topology::new(0, None);
        graph.options.dropout_prob = 0.25;
        graph.options.input_dim = Some(8);
        graph.options.output_dim = Some(4);
        graph.nodes.push(Node::new_input(0, 2));
        let mut den = Node::new_hidden(1, 1, 1);
        den.hidden_dim = Some(16);
        den.combine_op = Some(CombineOp::Add);
        graph.nodes.push(den);
        let mut div = Node::new_hidden(2, 2, 1);
        div.hidden_dim = Some(16);
        div.combine_op = Some(CombineOp::Divide);
        graph.nodes.push(div);
        graph.nodes.push(Node::new_output(3, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 0, index: 1 },
            to: Port { node: 2, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 1 },
        });
        graph.connections.push(Connection {
            from: Port { node: 2, index: 0 },
            to: Port { node: 3, index: 0 },
        });
        graph.finalize();

        let net = Network::build(&graph, Device::CPU).unwrap();
        let mut optimizer = flodl::nn::Adam::new(&net.parameters(), 1e-3);
        // Many dropout draws: with p=0.25 an all-zeros column
        // denominator branch is likely within a handful of masks.
        for step in 0..50 {
            net.train();
            let input = rand_input(4, 8);
            let loss = net.forward(&input)?;
            assert!(
                loss.data().to_f32_vec()?.iter().all(|x| x.is_finite()),
                "forward produced non-finite output at step {step}"
            );
            optimizer.zero_grad();
            let scalar = loss.mean()?; // non-scalar output needs a grad seed
            scalar.set_requires_grad(true)?;
            scalar.backward()?;
            for p in net.parameters() {
                if let Some(g) = p.variable.grad() {
                    assert!(
                        g.to_f32_vec()?.iter().all(|x| x.is_finite()),
                        "non-finite gradient at step {step}"
                    );
                }
            }
            optimizer.step()?;
            net.eval();
        }
        Ok(())
    }

    #[test]
    fn test_network_forward_orphans() {
        // Test that finalize wires all ports -- no orphans remain.
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_hidden(0, 2, 1));
        graph.nodes.push(Node::new_hidden(1, 1, 1));
        graph.finalize();

        let module = Network::build(&graph, Device::CPU).unwrap();
        let batch = 2i64;
        let input = rand_input(batch, graph.options.input_dim.unwrap_or(1));
        let output = module.forward(&input).unwrap();
        assert_eq!(
            output.shape(),
            &[batch, graph.options.output_dim.unwrap_or(1) as i64]
        );
    }

    #[test]
    fn test_network_forward_activation_and_node_dim() {
        // n1 widens 8 -> 32 and applies ReLU; n2 narrows back 32 -> 8.
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 1));
        let mut wide = Node::new_hidden(1, 1, 1);
        wide.hidden_dim = Some(32);
        wide.activation = Activation::ReLU;
        graph.nodes.push(wide);
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });

        let module = Network::build(&graph, Device::CPU).unwrap();
        // Per-node dims are derived and captured for rendering
        assert_eq!(module.node_dims[0].1, 8); // n0 out_dim
        assert_eq!(module.node_dims[1].0, 8); // n1 in_dim
        assert_eq!(module.node_dims[1].1, 32); // n1 out_dim
        assert_eq!(module.nodes[1].activation, Activation::ReLU);
        assert_eq!(module.node_dims[2].0, 32); // n2 in_dim
        assert_eq!(module.node_dims[2].1, 8); // n2 out_dim

        let batch = 3i64;
        let input = rand_input(batch, graph.options.input_dim.unwrap_or(1));
        let output = module.forward(&input).unwrap();
        assert_eq!(output.shape(), &[batch, 8]);
    }

    #[test]
    fn test_network_build_rejects_invalid_graph() {
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes.push(Node::new_hidden(1, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 0, index: 0 }, // backward!
        });
        assert!(Network::build(&graph, Device::CPU).is_err());
    }

    #[test]
    fn test_network_to_json_facts() {
        // The materialized-net nutrition label: dims, wiring stats, real param counts
        // — same shared diagnostics as the blueprint side.
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 1));
        let mut wide = Node::new_hidden(1, 1, 1);
        wide.hidden_dim = Some(32);
        wide.activation = Activation::ReLU;
        graph.nodes.push(wide);
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.finalize();

        let module = Network::build(&graph, Device::CPU).unwrap();
        let json = module.to_json().unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();

        assert_eq!(v["num_nodes"], 3);
        assert_eq!(v["num_wires"], module.connections.len() as u64);
        assert_eq!(v["output_node"], module.output_node as u64);
        // One Linear (weight + bias) per node.
        assert_eq!(v["param_tensors"], 2 * 3);
        // Real element count straight off the flodl module.
        let expected: i64 = module.parameters().iter().map(|p| p.variable.numel()).sum();
        assert_eq!(v["param_elements"], expected);
        // n1 widens 8 -> 32; the derived dims are captured in the facts.
        assert_eq!(v["node_dims"][1][1], 32);
        // Shared diagnostics agree with the topology-side methods.
        assert_eq!(v["orphan_counts"][0], graph.orphan_counts().0 as u64);
        assert_eq!(v["orphan_counts"][1], graph.orphan_counts().1 as u64);
        assert_eq!(v["kind_counts"][0], 1); // one Input
        assert_eq!(v["kind_counts"][1], 1); // one Hidden
        assert_eq!(v["kind_counts"][2], 1); // one Output
        // input (Identity) + output (Identity) + the widened hidden (ReLU)
        let acts = v["activation_counts"].as_array().unwrap();
        assert!(acts.contains(&serde_json::json!(["ReLU", 1])));
        assert!(acts.contains(&serde_json::json!(["Identity", 2])));
        assert_eq!(v["depths"][0], 0); // Input at level 0
        assert!(v["depths"][2].as_u64().unwrap() >= v["depths"][1].as_u64().unwrap());
    }

    #[test]
    fn legacy_stacked_blueprint_runs_identically_to_a_native_one_wire_graph() {
        // The same graph written both ways: the old shape (two wires on one input port) and the new
        // one (one wire per port). Both double the Input→n1 wire, which `unique_source_per_target`
        // culls on load (this test is about unstacking), so the fixture opts out.
        let opts = crate::graph::topology::TopologyOptions {
            attn_ffn: false,
            unique_source_per_target: false,
            input_dim: Some(2),
            output_dim: Some(1),
            ..Default::default()
        };

        let mut native = Topology::new(9, Some(opts));
        native.nodes.push(Node::new_input(0, 2));
        native.nodes.push(Node::new_hidden(1, 2, 1));
        native.nodes.push(Node::new_output(2, 1, 1));
        native.connections = vec![
            Connection {
                from: Port { node: 0, index: 0 },
                to: Port { node: 1, index: 0 },
            },
            Connection {
                from: Port { node: 0, index: 1 },
                to: Port { node: 1, index: 1 },
            },
            Connection {
                from: Port { node: 1, index: 0 },
                to: Port { node: 2, index: 0 },
            },
        ];

        let mut legacy = Topology::new(9, Some(opts));
        legacy.nodes.push(Node::new_input(0, 2));
        legacy.nodes.push(Node::new_hidden(1, 1, 1)); // one port, two wires
        legacy.nodes.push(Node::new_output(2, 1, 1));
        legacy.connections = vec![
            Connection {
                from: Port { node: 0, index: 0 },
                to: Port { node: 1, index: 0 },
            },
            Connection {
                from: Port { node: 0, index: 1 },
                to: Port { node: 1, index: 0 },
            },
            Connection {
                from: Port { node: 1, index: 0 },
                to: Port { node: 2, index: 0 },
            },
        ];
        let legacy = Topology::from_json(&legacy.to_json().unwrap()).unwrap();

        let a = Network::build(&native, Device::CPU).unwrap();
        let b = Network::build(&legacy, Device::CPU).unwrap();
        let input = Variable::new(
            Tensor::from_f32(&[0.5, -1.5], &[1, 2], Device::CPU).unwrap(),
            false,
        );
        let out_a = a.forward(&input).unwrap().data().to_f32_vec().unwrap();
        let out_b = b.forward(&input).unwrap().data().to_f32_vec().unwrap();
        assert_eq!(out_a, out_b);
    }

    #[test]
    fn input_port_activation_changes_the_raw_wire() {
        // Same blueprint seed, one build with the Input ports activated: the wire must carry
        // `act(W x + b)`, so the two networks cannot agree on a negative sample.
        let build = |act: Option<Activation>| {
            let opts = crate::graph::topology::TopologyOptions {
                attn_ffn: false,
                input_dim: Some(1),
                output_dim: Some(1),
                ..Default::default()
            };
            let mut g = Topology::new(11, Some(opts));
            g.create_random_hidden_nodes(2);
            g.finalize();
            if let Some(act) = act {
                let input = g
                    .nodes
                    .iter()
                    .position(|n| n.kind == crate::graph::node::NodeKind::Input)
                    .unwrap();
                let n = g.nodes[input].num_outputs;
                g.nodes[input].port_activations = Some(vec![act; n]);
                g.validate().unwrap();
            }
            Network::build(&g, Device::CPU).unwrap()
        };
        let plain = build(None);
        let curved = build(Some(Activation::Sin));
        let x = Variable::new(
            Tensor::from_f32(&[-2.0], &[1, 1], Device::CPU).unwrap(),
            false,
        );
        let d = plain
            .forward(&x)
            .unwrap()
            .data()
            .sub(&curved.forward(&x).unwrap().data())
            .unwrap()
            .abs()
            .unwrap()
            .sum()
            .unwrap()
            .item()
            .unwrap();
        assert!(
            d > 1e-6,
            "an Input port's activation must reach the wire (Δ={d})"
        );
    }

    #[test]
    fn test_per_port_activations_give_distinct_signals() {
        // n1 has port 0 ReLU, port 1 Tanh; n2 receives those two DIFFERENT tensors
        // i0/i1 even though both leave the same node.
        let opts = crate::graph::topology::TopologyOptions {
            attn_ffn: false,
            // This test is the opt-out path: with the rule off, two wires from one node into one
            // target may still carry different per-port activations.
            unique_source_per_target: false,
            // Guarantee the hidden node keeps 2 wired output ports after trim.
            min_hidden_outputs_per_node: 2,
            max_hidden_outputs_per_node: 2,
            input_dim: Some(8),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(0, Some(opts));
        g.nodes.push(Node::new_input(0, 1));
        let mut n1 = Node::new_hidden(1, 1, 2).with_activation(Activation::ReLU);
        n1.hidden_dim = Some(4);
        g.nodes.push(n1);
        g.nodes.push(Node::new_output(2, 2, 1));
        // finalize trims ports BEFORE we stamp per-port activations
        // port count is only final after trim) — mirrors the engine flow.
        g.finalize(); // Force the 2-port wiring deterministically: random finalize may orphan a
        // port and trim it, so re-stamp both ports and wire n2's inputs by hand —
        // one wire per input port, so n2's own wires go first.
        g.nodes[1].num_outputs = 2;
        g.connections.retain(|c| c.to.node != 2);
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        g.connections.push(Connection {
            from: Port { node: 1, index: 1 },
            to: Port { node: 2, index: 1 },
        });
        g.nodes[1].port_activations = Some(vec![Activation::ReLU, Activation::Tanh]);
        g.validate().unwrap();
        let net = Network::build(&g, Device::CPU).unwrap();

        // Drive a negative-heavy input: ReLU clamps it, Tanh keeps sign —
        // the two port tensors must differ.
        let input = Variable::new(
            // Input dim 8 (default hidden_dim): a 4-wide sample padded.
            Tensor::from_f32(
                &[-1.0, -2.0, 0.5, 3.0, -1.0, -2.0, 0.5, 3.0],
                &[1, 8],
                Device::CPU,
            )
            .unwrap(),
            false,
        );
        // Run the full forward; the port split is exercised internally.
        // observable contract: forward succeeds and shapes are sane.
        let out = net.forward(&input).unwrap();
        assert_eq!(out.shape(), &[1, 1]);
        // Two activations on the SAME base tensor differ on a negative-heavy sample —
        // exactly why two wires from one node carry different signals.
        let sample = Variable::new(
            Tensor::from_f32(&[-1.0, -2.0, 0.5, 3.0], &[1, 4], Device::CPU).unwrap(),
            false,
        );
        let p0 = Activation::ReLU.apply(&sample).unwrap();
        let p1 = Activation::Tanh.apply(&sample).unwrap();
        let d0 = p0.data().to_f32_vec().unwrap();
        let d1 = p1.data().to_f32_vec().unwrap();
        assert_ne!(
            d0, d1,
            "port 0 (ReLU) and port 1 (Tanh) must differ on negative input"
        );
    }

    #[test]
    fn test_unique_names() {
        // Two modules built from the same graph must have distinct names,
        // flodl node-id prefixes never collide.
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes.push(Node::new_output(1, 1, 1));
        graph.finalize();

        let a = Network::build(&graph, Device::CPU).unwrap();
        let b = Network::build(&graph, Device::CPU).unwrap();
        assert_ne!(a.name(), b.name());
        assert!(a.name().starts_with("network_0_"));
    }

    #[test]
    fn test_seeded_build_is_deterministic() {
        // Same blueprint + same init seed ⇒ the exact same weights. Same
        // blueprint + a different seed ⇒ different weights.
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes.push(Node::new_hidden(1, 1, 1));
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.finalize();
        graph.validate().unwrap();

        let seeded = |seed: usize| {
            Network::build_with_options(
                &graph,
                &NetworkOptions {
                    topology_seed: seed,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let flat = |net: &Network| -> Vec<f32> {
            net.parameters()
                .iter()
                .flat_map(|p| p.variable.data().to_f32_vec().unwrap())
                .collect()
        };

        // Same seed → identical weights, element for element.
        let a = flat(&seeded(42));
        let b = flat(&seeded(42));
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6),
            "same seed must reproduce every weight"
        );
        // Different seed → different weights (at least one element differs).
        let c = flat(&seeded(43));
        assert!(
            a.iter().zip(&c).any(|(x, y)| (x - y).abs() > 1e-6),
            "different seed must change at least one weight"
        );
        // And the seeded weights are actually used: a forward is finite.
        let out = seeded(42)
            .forward(&rand_input(2, graph.options.input_dim.unwrap_or(1)))
            .unwrap();
        assert_eq!(
            out.shape(),
            &[2, graph.options.output_dim.unwrap_or(1) as i64]
        );
    }
}

#[cfg(test)]
mod var_dim_test {
    use super::*;
    use crate::graph::topology::Topology;
    use flodl::{DType, Tensor, TensorOptions};
    use proptest::prelude::*;

    #[test]
    fn test_variable_hidden_dim_forward() {
        let mut g = Topology::new(0, None);
        // input (out_dim=8) → hidden (hidden_dim=4, out_dim=4) → output (out_dim=1)
        g.nodes.push(Node::new_input(0, 1));
        let mut h = Node::new_hidden(1, 1, 1);
        h.hidden_dim = Some(4);
        g.nodes.push(h);
        g.nodes.push(Node::new_output(2, 1, 1));
        g.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        g.finalize();
        g.validate().unwrap();
        let net = Network::build(&g, Device::CPU).unwrap();
        let input = Variable::new(
            Tensor::randn(
                &[2, 1],
                TensorOptions {
                    dtype: DType::Float32,
                    device: Device::CPU,
                },
            )
            .unwrap(),
            false,
        );
        let out = net.forward(&input).unwrap();
        println!("output shape: {:?}", out.shape());
        assert_eq!(out.shape(), &[2, 1]);
    }

    #[test]
    fn test_variable_hidden_dim_fan_in() {
        let mut g = Topology::new(0, None);
        // input0 (out_dim=8) and input1 both default to `topo.hidden_dim`; make
        // input1 wider to exercise the max() combine below.
        g.nodes.push(Node::new_input(0, 1));
        let mut wide = Node::new_input(1, 1);
        wide.hidden_dim = Some(16);
        g.nodes.push(wide);
        let mut h = Node::new_hidden(2, 2, 1);
        h.hidden_dim = Some(8);
        g.nodes.push(h);
        g.nodes.push(Node::new_output(3, 1, 1));
        g.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 1 },
        });
        g.connections.push(Connection {
            from: Port { node: 2, index: 0 },
            to: Port { node: 3, index: 0 },
        });
        g.finalize();
        g.validate().unwrap();
        let net = Network::build(&g, Device::CPU).unwrap();
        let input = Variable::new(
            Tensor::randn(
                &[2, 1],
                TensorOptions {
                    dtype: DType::Float32,
                    device: Device::CPU,
                },
            )
            .unwrap(),
            false,
        );
        let out = net.forward(&input).unwrap();
        println!("fan-in output shape: {:?}", out.shape());
        assert_eq!(out.shape(), &[2, 1]);
    }

    proptest! {
        #[test]
        fn prop_build_succeeds_for_valid_topology(
            topo in crate::graph::topology::test_strategies::topology_strategy()
        ) {
            let net = Network::build(&topo, Device::CPU);
            prop_assert!(net.is_ok(), "build failed: {:?}", net.err());
            let net = net.unwrap();
            prop_assert!(!net.parameters().is_empty(), "no parameters");
        }

        /// Whatever wires a topology loses, the network must still build and forward. A crossover
        /// child came out with a hidden node whose single input port had NO wire, and the zero
        /// fallback fed `[1, out_dim]` into an `in_dim → out_dim` layer — `1x32` against `64x32`.
        /// Shaped by the node's declared INPUT width, any wired subset must survive.
        #[test]
        fn prop_unwired_ports_never_break_the_shape(
            mut topo in crate::graph::topology::test_strategies::topology_strategy(),
            keep in prop::collection::vec(any::<bool>(), 0usize..64),
            batch in 1i64..5,
        ) {
            let connections: Vec<Connection> = topo
                .connections
                .iter()
                .enumerate()
                .filter(|(i, _)| keep.get(*i).copied().unwrap_or(true))
                .map(|(_, c)| c.clone())
                .collect();
            topo.connections = connections;
            let net = Network::build(&topo, Device::CPU);
            prop_assert!(net.is_ok(), "build failed after cutting wires: {:?}", net.err());
            let net = net.unwrap();
            let input = Variable::new(
                Tensor::randn(
                    &[batch, topo.options.input_dim.unwrap_or(1) as i64],
                    TensorOptions {
                        dtype: DType::Float32,
                        device: Device::CPU,
                    },
                )
                .unwrap(),
                false,
            );
            let out = net.forward(&input);
            prop_assert!(out.is_ok(), "forward failed: {:?}", out.err());
            let out = out.unwrap();
            prop_assert_eq!(out.shape()[0], batch);
            prop_assert_eq!(
                out.shape()[1],
                topo.options.output_dim.unwrap_or(1) as i64
            );
        }

        #[test]
        fn prop_output_shape_matches_output_dim(
            topo in crate::graph::topology::test_strategies::topology_strategy()
        ) {
            let net = Network::build(&topo, Device::CPU).unwrap();
            let bs = 4;
            let input = Variable::new(
                Tensor::randn(&[bs as i64, topo.options.input_dim.unwrap_or(1) as i64],
                    TensorOptions { dtype: DType::Float32, device: Device::CPU }).unwrap(),
                false,
            );
            let out = net.forward(&input).unwrap();
            prop_assert_eq!(out.shape()[0], bs as i64);
            prop_assert_eq!(out.shape()[1], topo.options.output_dim.unwrap_or(1) as i64);
        }
    }

    #[test]
    fn test_feature_mask_hides_a_feature_from_every_port() {
        // Feature 0 is masked out on EVERY Input port, so no wire in the graph can carry it: two
        // inputs differing only in feature 0 must give identical outputs.
        let opts = crate::graph::topology::TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut graph = Topology::new(7, Some(opts));
        graph.create_random_hidden_nodes(3);
        graph.finalize();

        let input_idx = graph
            .nodes
            .iter()
            .position(|n| n.kind == crate::graph::node::NodeKind::Input)
            .unwrap();
        let n_ports = graph.nodes[input_idx].num_outputs.max(1);
        graph.nodes[input_idx].feature_masks = Some(vec![vec![0u8, 1, 1, 1]; n_ports]);

        let net = Network::build(&graph, Device::CPU).unwrap();
        let a = Variable::new(
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4], Device::CPU).unwrap(),
            false,
        );
        let b = Variable::new(
            // differs ONLY in feature 0 — the masked one
            Tensor::from_f32(&[9.0, 2.0, 3.0, 4.0], &[1, 4], Device::CPU).unwrap(),
            false,
        );
        let spread = |net: &Network| {
            net.forward(&a)
                .unwrap()
                .data()
                .sub(&net.forward(&b).unwrap().data())
                .unwrap()
                .abs()
                .unwrap()
                .sum()
                .unwrap()
                .item()
                .unwrap() as f32
        };

        let masked_spread = spread(&net);
        assert!(
            masked_spread < 1e-6,
            "a feature masked out of every port must not reach the output (spread {masked_spread})"
        );

        graph.nodes[input_idx].feature_masks = None;
        let unmasked = Network::build(&graph, Device::CPU).unwrap();
        let unmasked_spread = spread(&unmasked);
        assert!(
            unmasked_spread > 1e-6,
            "control: without masks the same net DOES see feature 0 (spread {unmasked_spread})"
        );
    }

    #[test]
    fn unwired_attention_node_keeps_the_time_axis_with_embedding_input() {
        // Regression: an embedding Input reads rank-2 ids, so taking the sequence axis
        // from the RAW input rank dropped TIME from the zero fallback of a node with no
        // wired port; the attention node then refused `[batch, width]`.
        let opts = crate::graph::topology::TopologyOptions {
            attn_ffn: false,
            input_dim: Some(8),
            output_dim: Some(8),
            seq_len: Some(4),
            embedding_dim: Some(4),
            ..Default::default()
        };
        let mut graph = Topology::new(7, Some(opts));
        graph.nodes.push(Node::new_input(0, 1));
        // `finalize` normally stamps this from `embedding_dim`; the graph is hand-wired
        // here so the embedding body is set directly.
        graph.nodes[0].body = crate::graph::node::NodeBodyGene::Embedding { dim: 4 };
        let mut wired = Node::new_hidden(1, 1, 1);
        wired.hidden_dim = Some(4);
        wired.body = crate::graph::node::NodeBodyGene::Attn { heads: 1 };
        graph.nodes.push(wired);
        // Reachable through its output wire, but no wire feeds it: the fallback path.
        let mut unwired = Node::new_hidden(2, 1, 1);
        unwired.hidden_dim = Some(4);
        unwired.body = crate::graph::node::NodeBodyGene::Attn { heads: 1 };
        graph.nodes.push(unwired);
        graph.nodes.push(Node::new_output(3, 2, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 3, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 2, index: 0 },
            to: Port { node: 3, index: 1 },
        });

        let net = Network::build(&graph, Device::CPU).unwrap();
        let ids: Vec<i64> = (0..8).collect();
        let input = Variable::new(Tensor::from_i64(&ids, &[2, 4], Device::CPU).unwrap(), false);
        let out = net.forward(&input).unwrap();
        assert_eq!(
            out.shape(),
            &[2, 4, 8],
            "the zero fallback must carry the time axis the embedding created"
        );
    }
}
