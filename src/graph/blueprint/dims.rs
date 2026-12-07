//! Dims — the widths a blueprint implies: per-node in/out dims, depth, degrees,
//! wire thickness and the parameter estimate.

use super::node::*;
use super::topology::*;
use crate::utils::graph_utils::{
    build_node_sources, node_activation_counts, node_degrees, node_depths, node_kind_counts,
};

impl Topology {

    /// Human-readable connection labels, e.g. `("n0_o0", "n1_i0")` — a string view
    /// `self.connections`, handy for debugging/DSL rendering.
    pub fn connection_labels(&self) -> Vec<(String, String)> {
        self.connections
            .iter()
            .map(|c| (c.from_label(), c.to_label()))
            .collect()
    }

    // ── shared helpers ──────────────────────────────────────────────────

    /// Output dim of a node: an embedding table's own `dim`, else its `hidden_dim`
    /// override, else the graph default.
    ///
    /// eli5: a lookup table writes one row per id, so its width is the row width the
    /// gene asked for — not the graph's hidden width and not the vocabulary size.
    pub(crate) fn out_dim_of(&self, node: &Node) -> usize {
        if let Some(dim) = node.body.embedding_dim() {
            return dim;
        }
        node.hidden_dim.unwrap_or(8)
    }

    /// The effective hidden dim for orphan projections: the max output dim across
    /// nodes, so orphans project straight to the widest dim (no double projection).
    pub(crate) fn effective_hidden_dim(&self) -> usize {
        self.nodes
            .iter()
            .map(|n| self.out_dim_of(n))
            .max()
            .unwrap_or(8)
    }

    /// Derived per-node feature dims `(in_dim, out_dim)` indexed by node id — the same
    /// derivation `Network::build` uses. Orphan/no-source nodes read `hidden_dim`.
    pub fn node_dims(&self) -> Vec<(usize, usize)> {
        let num_inputs: Vec<usize> = self.nodes.iter().map(|n| n.num_inputs).collect();
        let sources = build_node_sources(&self.connections, &num_inputs);
        self.nodes
            .iter()
            .map(|node| {
                let in_dim = if node.kind == NodeKind::Input {
                    // Input node reads raw data: in_dim = input_dim
                    self.options.input_dim.unwrap_or(1)
                } else {
                    sources[node.id]
                        .iter()
                        .flatten()
                        .map(|p| self.out_dim_of(&self.nodes[p.node]))
                        .max()
                        .unwrap_or_else(|| self.effective_hidden_dim())
                };
                (in_dim, self.out_dim_of(node))
            })
            .collect()
    }

    /// Wired degrees `(in_degree, out_degree)` per node, indexed by node id
    /// — one count per *wire*.
    pub fn degrees(&self) -> Vec<(usize, usize)> {
        node_degrees(&self.nodes, &self.connections)
    }

    /// Longest path from an `Input` node per node id — a topological level. Input nodes
    /// sit at 0; others are `1 + max` over wired sources. Ascending ids are a valid order.
    pub fn depths(&self) -> Vec<usize> {
        node_depths(&self.nodes, &self.connections)
    }

    /// Mean wire hop distance in topological levels — the drawn wire thickness, as a number.
    /// `1.0` = every wire joins adjacent levels; larger = skips. `0.0` only with no wires.
    pub fn wire_thickness(&self) -> f32 {
        crate::utils::graph_utils::wire_thickness(&self.nodes, &self.connections)
    }

    /// Estimated total learnable elements (weights + biases) without building —
    /// input projection plus every node's `in·out + out`. Matches a built `Network`.
    pub fn param_estimate(&self) -> usize {
        let dims = self.node_dims();
        let mut total = 0;
        // Node layers: in*out + out each, except an attention body, which is four
        // `d -> d` projections with their biases: `4·(d·d + d)` = `4d² + 4d`.
        // eli5: rope adds zero weights — it is a table of cos/sin, not a parameter.
        for (node, &(in_dim, out_dim)) in self.nodes.iter().zip(&dims) {
            total += match node.body {
                NodeBodyGene::Linear => in_dim * out_dim + out_dim,
                // A table is `vocab × dim` values with no bias — one row per token.
                NodeBodyGene::Embedding { dim } => in_dim * dim,
                // The four `d -> d` projections, plus the `in -> d` adapter the body
                // carries when the node's wires arrive at another width.
                NodeBodyGene::Attn { .. } => {
                    4 * (in_dim * out_dim)
                        + 4 * out_dim
                        + if in_dim == out_dim {
                            0
                        } else {
                            in_dim * out_dim + out_dim
                        }
                }
            };
        }
        total
    }

    /// Node counts by kind — [`KindCounts`] (no more guessing the tuple
    /// order).
    pub fn kind_counts(&self) -> KindCounts {
        node_kind_counts(&self.nodes)
    }

    /// Activation histogram across nodes: `(activation, count)` pairs.
    pub fn activation_counts(&self) -> Vec<(Activation, usize)> {
        node_activation_counts(&self.nodes)
    }
}
