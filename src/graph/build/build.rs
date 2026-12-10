//! Building — turn a blueprint into layers: one body per node, the dim bridges,
//! dropout, feature masks, and the assemble step that ties them together.

//! Materialization of a gras graph — the flodl [`Module`].

use flodl::nn::{Linear, Module};
use flodl::{DType, Device, Tensor};
use tracing::debug;

use crate::utils::error::NetworkError;

use crate::graph::inventory::{LayerInventory, PieceKind};
use crate::graph::op::NodeBody;
use crate::graph::op::attn::AttnBody;
use crate::graph::op::embedding::EmbeddingBody;
use crate::graph::topology::{Port, Topology};

// ── NetworkOptions — execution knobs ──────────────────────────────────────

use super::network::{Network, NetworkOptions};

impl Network {
    /// Compile at `f32` — the default the tests and tools use. The engine itself
    /// goes through [`Self::build_with_dtype`] with the run's precision, so no
    /// build site has to remember the default.
    pub fn build(graph: &Topology, device: Device) -> flodl::tensor::Result<Self> {
        Self::build_with_dtype(graph, device, DType::Float32)
    }

    /// Compile blueprint on the given device at the run's weight precision,
    /// deriving the architecture-affecting knobs from the topology (seed +
    /// dropout) so replay reproduces the exact net.
    ///
    /// The dtype is the engine's single authority (`RaceConfig::dtype`) — every
    /// build site passes it, so a run cannot end up with a mixed-precision
    /// population.
    pub fn build_with_dtype(
        graph: &Topology,
        device: Device,
        dtype: DType,
    ) -> flodl::tensor::Result<Self> {
        Self::build_with_options(
            graph,
            &NetworkOptions {
                device,
                dtype,
                // Canonical init: the run's shared weight seed when the engine stamped one, else
                // the blueprint's own — a replay of an older run (whose blueprints predate
                topology_seed: graph
                    .options
                    .weight_seed
                    .unwrap_or(graph.options.topology_seed),
                dropout_prob: graph.options.dropout_prob,
            },
        )
        .inspect(|net| {
            net.eval();
        })
    }

    /// Compile a validated blueprint into an executable flodl module.
    pub fn build_with_options(
        graph: &Topology,
        opts: &NetworkOptions,
    ) -> flodl::tensor::Result<Self> {
        Self::build_inner(graph, opts, None)
    }

    /// Compile with the run's LAYER INVENTORY: every piece's initial values come from its own
    /// identity (`(kind, in_dim, out_dim, occurrence)` + run seed) instead of from a position
    pub fn build_with_inventory(
        graph: &Topology,
        device: Device,
        dtype: DType,
        inventory: &mut LayerInventory,
    ) -> flodl::tensor::Result<Self> {
        // Twin indices count within ONE net, so a net's first `16→16` node is `#0`
        // whatever the population drew before
        inventory.begin_net();
        Self::build_inner(
            graph,
            &NetworkOptions {
                device,
                dtype,
                // The canonical init seed still salts the FIRST draw; with an inventory
                // the per-piece key is what decides, so this stays only for parity.
                topology_seed: graph
                    .options
                    .weight_seed
                    .unwrap_or(graph.options.topology_seed),
                dropout_prob: graph.options.dropout_prob,
            },
            Some(inventory),
        )
        .inspect(|net| {
            net.eval();
        })
    }

    pub(crate) fn build_inner(
        graph: &Topology,
        opts: &NetworkOptions,
        mut inventory: Option<&mut LayerInventory>,
    ) -> flodl::tensor::Result<Self> {
        // Step 0: Validate (`validate` also refuses a port with several wires,
        // one-source-per-port wiring table below can never be handed a stack to lose).
        graph.validate().map_err(NetworkError::InvalidTopology)?;

        // Step 1: Seed RNG, compute wiring table + per-node dims
        let plan = Self::prepare_build(graph, opts);
        let (mut rng, node_sources, node_dims) = (plan.rng, plan.node_sources, plan.node_dims);

        // Step 2: One Linear per node
        let layers = Self::build_linear_layers(
            graph,
            &node_dims,
            opts.device,
            opts.dtype,
            rng.as_mut(),
            inventory.as_deref_mut(),
        )?;

        // Step 3: Cross-dim bridges for wired sources
        let port_projections = Self::bridge_diff_dims(
            &node_sources,
            &node_dims,
            opts.device,
            opts.dtype,
            rng.as_mut(),
            inventory.as_deref_mut(),
        )?;

        // Step 4: Per-hidden-node regularization
        let dropout_layers = Self::build_dropout_layers(graph, opts);

        // Step 4b: Per-port feature masks (the feature split; empty unless
        // topology carries them). Constants — no parameters, nothing exported.
        let port_masks = Self::build_port_masks(graph, opts)?;

        // Step 5: Construct the Network struct
        Self::assemble(
            graph,
            &node_dims,
            &node_sources,
            layers,
            port_projections,
            dropout_layers,
            port_masks,
        )
    }
    /// Build the per-node `Linear` layers from the topology (seeded).
    pub(crate) fn build_linear_layers(
        graph: &Topology,
        node_dims: &[(usize, usize)],
        device: Device,
        dtype: DType,
        mut rng: Option<&mut fastrand::Rng>,
        mut inventory: Option<&mut LayerInventory>,
    ) -> flodl::tensor::Result<Vec<NodeBody>> {
        graph
            .nodes
            .iter()
            .zip(node_dims)
            .map(|(node, &(in_dim, out_dim))| {
                // eli5: the node's inside is decided HERE and nowhere else — the
                // builder is the one place that knows a body exists before the
                // network does. The gene picks it; every rejection is an `Err`,
                // never a panic, because a bad blueprint must not kill a race.
                if let Some(dim) = node.body.embedding_dim() {
                    if node.kind != crate::graph::node::NodeKind::Input {
                        return Err(flodl::tensor::TensorError::new(&format!(
                            "embedding on node n{}: only the INPUT node reads token ids",
                            node.id
                        )));
                    }
                    // The vocabulary is the raw input width; `dim` is one row's width.
                    let body = if let Some(inv) = inventory.as_deref_mut() {
                        let vals = inv.piece(PieceKind::Layer, in_dim, dim);
                        EmbeddingBody::from_values(vals, in_dim, dim, device, dtype)?
                    } else {
                        let mut body = EmbeddingBody::new(in_dim, dim, device, dtype)?;
                        if let Some(rng) = rng.as_deref_mut() {
                            body.seed_from(rng)?;
                        }
                        body
                    };
                    return Ok(NodeBody::from_embedding(body));
                }
                if let Some(heads) = node.body.heads() {
                    if node.kind != crate::graph::node::NodeKind::Hidden {
                        return Err(flodl::tensor::TensorError::new(&format!(
                            "hidden_attn on node n{}: only a HIDDEN node may carry attention",
                            node.id
                        )));
                    }
                    let seq_len = graph.options.seq_len.ok_or_else(|| {
                        flodl::tensor::TensorError::new(&format!(
                            "hidden_attn on node n{}: set TopologyOptions::seq_len, the rope/mask tables are sized from it",
                            node.id
                        ))
                    })?;
                    // The body owns its `in -> d` adapter, so a node wired at ANY
                    // input width can still attend (see `AttnBody::proj`).
                    let mut body = AttnBody::new(
                        in_dim as i64,
                        out_dim as i64,
                        heads,
                        seq_len as i64,
                        device,
                        dtype,
                        graph.options.attn_ffn,
                    )?;
                    // eli5: flodl's init is unseeded — overwrite it with the run's
                    // draw, or the same blueprint rebuilds different weights.
                    body.seed_parameters_from(rng.as_deref_mut())?;
                    return Ok(NodeBody::from_attn(body));
                }
                let linear = if let Some(inv) = inventory.as_deref_mut() {
                    let vals = inv.piece(PieceKind::Layer, in_dim, out_dim);
                    Self::linear_from_piece(vals, in_dim as i64, out_dim as i64, device, dtype)
                } else {
                    Self::create_linear_with_seed(
                        in_dim as i64,
                        out_dim as i64,
                        device,
                        dtype,
                        rng.as_deref_mut(),
                    )
                }?;
                Ok(NodeBody::from_linear(linear))
            })
            .collect()
    }

    /// Step 4: Cross-dim bridges — one optional projection per input port, allocated
    /// only when that port's single source disagrees with the node's `in_dim`.
    pub(crate) fn bridge_diff_dims(
        node_sources: &[Vec<Option<Port>>],
        node_dims: &[(usize, usize)],
        device: Device,
        dtype: DType,
        mut rng: Option<&mut fastrand::Rng>,
        mut inventory: Option<&mut LayerInventory>,
    ) -> flodl::tensor::Result<Vec<Vec<Option<Linear>>>> {
        node_sources
            .iter()
            .enumerate()
            .map(|(node_id, ports)| {
                let in_dim = node_dims[node_id].0;
                ports
                    .iter()
                    .map(|source| {
                        let Some(source) = source else {
                            return Ok(None);
                        };
                        let src_dim = node_dims[source.node].1;
                        if src_dim == in_dim {
                            Ok(None)
                        } else if let Some(inv) = inventory.as_deref_mut() {
                            let vals = inv.piece(PieceKind::Bridge, src_dim, in_dim);
                            Ok(Some(Self::linear_from_piece(
                                vals,
                                src_dim as i64,
                                in_dim as i64,
                                device,
                                dtype,
                            )?))
                        } else {
                            Ok(Some(Self::create_linear_with_seed(
                                src_dim as i64,
                                in_dim as i64,
                                device,
                                dtype,
                                rng.as_deref_mut(),
                            )?))
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Step 5: Per-node dropout layers -- only hidden nodes when dropout_prob > 0.
    pub(crate) fn build_dropout_layers(
        graph: &Topology,
        opts: &NetworkOptions,
    ) -> Vec<Option<flodl::nn::Dropout>> {
        graph
            .nodes
            .iter()
            .map(|node| {
                if node.kind == crate::graph::node::NodeKind::Hidden && opts.dropout_prob > 0.0 {
                    Some(flodl::nn::Dropout::new(opts.dropout_prob as f64))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Step 4b: Per-port feature masks as constant 0/1 tensors.
    pub(crate) fn build_port_masks(
        graph: &Topology,
        opts: &NetworkOptions,
    ) -> flodl::tensor::Result<Vec<Vec<Option<Tensor>>>> {
        let d = graph.options.input_dim.unwrap_or(1) as i64;
        graph
            .nodes
            .iter()
            .map(|node| {
                (0..node.num_outputs.max(1))
                    .map(|p| {
                        let Some(mask) = node.port_feature_mask(p) else {
                            return Ok(None);
                        };
                        let t = match opts.dtype {
                            DType::Float64 => Tensor::from_f64(
                                &mask
                                    .iter()
                                    .map(|b| if *b == 0 { 0.0 } else { 1.0 })
                                    .collect::<Vec<f64>>(),
                                &[1, d],
                                opts.device,
                            )?,
                            _ => Self::tensor_at(
                                &mask
                                    .iter()
                                    .map(|b| if *b == 0 { 0.0 } else { 1.0 })
                                    .collect::<Vec<f32>>(),
                                &[1, d],
                                opts.device,
                                opts.dtype,
                            )?,
                        };
                        Ok(Some(t))
                    })
                    .collect::<flodl::tensor::Result<Vec<_>>>()
            })
            .collect()
    }

    /// Step 6: Construct the Network struct from all built pieces.
    pub(crate) fn assemble(
        graph: &Topology,
        node_dims: &[(usize, usize)],
        node_sources: &[Vec<Option<crate::graph::topology::Port>>],
        layers: Vec<NodeBody>,
        port_projections: Vec<Vec<Option<Linear>>>,
        dropout_layers: Vec<Option<flodl::nn::Dropout>>,
        port_masks: Vec<Vec<Option<Tensor>>>,
    ) -> flodl::tensor::Result<Network> {
        let topo = &graph.options;
        let output_node = graph.nodes.len() - 1;
        // The gene turns loops on. A HIDDEN node loops when its OWN output width fits its own
        // input width, so its pre-activation can go back through the SAME layer — the loop that
        // fires on 784 → 10 nets, where most hidden nodes are 64 → 64.
        let recur_nodes: Vec<bool> = graph
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                topo.recur
                    && node.kind == crate::graph::node::NodeKind::Hidden
                    && node_dims[i].0 == node_dims[i].1
            })
            .collect();
        // The NETWORK-level sweep is the wider loop and still needs the input width to fit the
        // output width, or the feedback would not fit the first layer. An embedding input is
        // exempt: its first layer reads IDS, so the float output cannot come back in — the
        // hidden-node loops stay, the whole-graph sweep stays off.
        let input_embeds = graph
            .nodes
            .first()
            .map(|n| n.body.is_embedding())
            .unwrap_or(false);
        let recur_outer = topo.recur && !input_embeds && node_dims[0].0 == node_dims[output_node].1;
        let name = format!("network_{}_{}", graph.id, fastrand::u64(..));
        debug!(
            "Network::build -- {} port_proj_levels, dims={:?}",
            port_projections.len(),
            node_dims
                .iter()
                .map(|&(i, o)| format!("{i}->{o}"))
                .collect::<Vec<_>>()
        );
        Ok(Network {
            name,
            input_dim: topo.input_dim.unwrap_or(1),
            hidden_dim: node_dims.iter().map(|&(_, out)| out).max().unwrap_or(8),
            layers,
            connections: graph.connections.clone(),
            nodes: graph.nodes.clone(),
            node_dims: node_dims.to_vec(),
            node_sources: node_sources.to_vec(),
            output_node,
            port_projections,
            dropout_layers,
            port_masks,
            recur: topo.recur,
            recur_outer,
            recur_nodes,
        })
    }

    /// Build a tensor from f32 values at the RUN's width.
    ///
    /// The init distributions are drawn and computed in f32 on purpose: the draw is
    /// seeded per piece, so changing the STORAGE width must not change *which*
    /// numbers a piece is born with — only how precisely they are kept. That is what
    /// makes an `f32` run and a `bf16` run the same gene draw at two widths.
    pub(crate) fn tensor_at(
        vals: &[f32],
        shape: &[i64],
        device: Device,
        dtype: DType,
    ) -> flodl::tensor::Result<Tensor> {
        let t = Tensor::from_f32(vals, shape, device)?;
        if dtype == DType::Float32 {
            Ok(t)
        } else {
            t.to_dtype(dtype)
        }
    }
}
