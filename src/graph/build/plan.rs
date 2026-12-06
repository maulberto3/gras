//! Planning — work out a build BEFORE allocating anything: the seeded RNG and the
//! per-node wiring/dims every later step reads.

//! Materialization of a gras graph — the flodl [`Module`].


use tracing::debug;


use crate::graph::topology::{Port, Topology};
use crate::utils::graph_utils::build_node_sources;

// ── NetworkOptions — execution knobs ──────────────────────────────────────

use super::network::{Network, NetworkOptions};

impl Network {

    /// Step 1: Seed RNG, compute wiring table + per-node dims.
    pub(crate) fn prepare_build(graph: &Topology, opts: &NetworkOptions) -> BuildPlan {
        let node_inputs: Vec<usize> = graph.nodes.iter().map(|n| n.num_inputs).collect();
        let node_sources = build_node_sources(&graph.connections, &node_inputs);
        let node_dims = graph.node_dims();
        let rng = Some(fastrand::Rng::with_seed(opts.topology_seed as u64));
        debug!(
            "Network::build -- graph id={} nodes={} wires={} input_dim={}",
            graph.id,
            graph.nodes.len(),
            graph.connections.len(),
            graph.options.input_dim.unwrap_or(1)
        );
        BuildPlan {
            rng,
            node_sources,
            node_dims,
        }
    }
}

/// Intermediate build state from `prepare_build`: the seeded RNG plus
/// wiring table (per-node, per-port source) and per-node dims.
pub(crate) struct BuildPlan {
    pub(crate) rng: Option<fastrand::Rng>,
    pub(crate) node_sources: Vec<Vec<Option<Port>>>,
    pub(crate) node_dims: Vec<(usize, usize)>,
}
