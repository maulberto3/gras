//! Graph diagnostic utilities — shared helpers over raw node/connection data.

use crate::graph::node::{Activation, Node, NodeBodyGene, NodeKind};
use crate::graph::topology::{Connection, KindCounts, Port, Topology};

/// Hidden nodes that take a recurrence pass: the gene must be ON and the node's own input
/// width must equal its output width, so the feedback fits its own layer. Input/Output never
/// loop, and a mismatched hidden node (`64 → 48`) has nothing to feed back into itself.
///
/// This is the single definition the diagrams and the tables read, so the `Recur` column, the
/// `x2` / `↻` markers and the prose can never disagree.
pub(crate) fn looping_nodes(graph: &Topology) -> Vec<(usize, usize)> {
    if !graph.options.recur {
        return Vec::new();
    }
    graph
        .node_dims()
        .iter()
        .enumerate()
        .filter(|(i, d)| d.0 == d.1 && graph.nodes[*i].kind == NodeKind::Hidden)
        .map(|(i, d)| (i, d.1))
        .collect()
}

/// The head count of an attention body, or `None` for the historical linear one.
///
/// eli5: the body gene is `Linear` or `Attn { heads }`. Every surface that DRAWS a
/// node asks this, so a box, a hexagon and a table cell can never disagree about
/// which nodes run attention.
pub(crate) fn attn_heads(node: &Node) -> Option<usize> {
    match node.body {
        NodeBodyGene::Linear | NodeBodyGene::Embedding { .. } => None,
        NodeBodyGene::Attn { heads } => Some(heads),
    }
}

/// The table width of an embedding body, or `None` for every other body.
///
/// eli5: the third body channel. A diagram asks this to draw a table box and
/// print `emb→d` instead of `lin`, so the three kinds can never be confused.
pub(crate) fn embedding_dim(node: &Node) -> Option<usize> {
    node.body.embedding_dim()
}

/// The body gene as the one word a diagram label prints: `lin`, or `attn×4`.
///
/// eli5: `lin` is the plain `x·Wᵀ + b` layer every net used before the gene
/// existed, so a linear-only diagram reads exactly as it always did.
pub(crate) fn body_label(node: &Node) -> String {
    if let Some(dim) = embedding_dim(node) {
        return format!("emb→{dim}");
    }
    match attn_heads(node) {
        None => "lin".to_string(),
        Some(heads) => format!("attn×{heads}"),
    }
}

/// Per node, per input port, the ONE source port feeding it — the wiring model is one wire per
/// port, so a port without a wire reads `None`.
pub(crate) fn build_node_sources(
    connections: &[Connection],
    num_inputs: &[usize],
) -> Vec<Vec<Option<Port>>> {
    // (node, port) → its source; BTreeMap so iteration is deterministic.
    let mut input_map: std::collections::BTreeMap<Port, Port> = std::collections::BTreeMap::new();
    for c in connections {
        input_map.entry(c.to).or_insert(c.from);
    }
    num_inputs
        .iter()
        .enumerate()
        .map(|(node_id, &n)| {
            (0..n)
                .map(|i| {
                    input_map
                        .get(&Port {
                            node: node_id,
                            index: i,
                        })
                        .copied()
                })
                .collect()
        })
        .collect()
}

/// Orphaned-port counts `(inputs, outputs)` over raw graph data.
pub(crate) fn node_orphan_counts(
    nodes: &[Node],
    connections: &[Connection],
    output_node: usize,
) -> (usize, usize) {
    let mut orphaned_inputs = 0usize;
    let mut orphaned_outputs = 0usize;
    for (id, node) in nodes.iter().enumerate() {
        for i in 0..node.num_inputs {
            let port = Port { node: id, index: i };
            if !connections.iter().any(|c| c.to == port) {
                orphaned_inputs += 1;
            }
        }
        if id == output_node {
            continue;
        }
        for o in 0..node.num_outputs {
            let port = Port { node: id, index: o };
            if !connections.iter().any(|c| c.from == port) {
                orphaned_outputs += 1;
            }
        }
    }
    (orphaned_inputs, orphaned_outputs)
}

/// Wired degrees `(in_degree, out_degree)` per node.
pub(crate) fn node_degrees(nodes: &[Node], connections: &[Connection]) -> Vec<(usize, usize)> {
    let mut deg = vec![(0usize, 0usize); nodes.len()];
    for c in connections {
        deg[c.to.node].0 += 1;
        deg[c.from.node].1 += 1;
    }
    deg
}

/// Longest path from an Input node per node id.
pub(crate) fn node_depths(nodes: &[Node], connections: &[Connection]) -> Vec<usize> {
    let mut depth = vec![0usize; nodes.len()];
    for node in nodes {
        if node.kind == NodeKind::Input {
            continue;
        }
        let mut d = 0usize;
        for i in 0..node.num_inputs {
            let target = Port {
                node: node.id,
                index: i,
            };
            for c in connections.iter().filter(|c| c.to == target) {
                d = d.max(depth[c.from.node] + 1);
            }
        }
        depth[node.id] = d;
    }
    depth
}

/// Mean wire hop distance in topological levels: `1.0` = every wire joins adjacent levels, a
/// larger value = wires that skip levels. `0.0` only when the graph has no wire.
pub(crate) fn wire_thickness(nodes: &[Node], connections: &[Connection]) -> f32 {
    if connections.is_empty() {
        return 0.0;
    }
    let depth = node_depths(nodes, connections);
    let hops: usize = connections
        .iter()
        .map(|c| depth[c.to.node].saturating_sub(depth[c.from.node]).max(1))
        .sum();
    hops as f32 / connections.len() as f32
}

/// Node counts by kind.
pub(crate) fn node_kind_counts(nodes: &[Node]) -> KindCounts {
    let mut counts = KindCounts::default();
    for n in nodes {
        match n.kind {
            NodeKind::Input => counts.input += 1,
            NodeKind::Hidden => counts.hidden += 1,
            NodeKind::Output => counts.output += 1,
        }
    }
    counts
}

/// Activation histogram across nodes.
pub(crate) fn node_activation_counts(nodes: &[Node]) -> Vec<(Activation, usize)> {
    let mut counts: Vec<(Activation, usize)> = Vec::new();
    for n in nodes {
        if let Some(entry) = counts.iter_mut().find(|(a, _)| *a == n.activation) {
            entry.1 += 1;
        } else {
            counts.push((n.activation, 1));
        }
    }
    counts
}

/// Per-port activation histogram: one entry per OUTPUT PORT (what actually
/// flows on the wires), using each port's effective activation.
pub(crate) fn port_activation_counts(nodes: &[Node]) -> Vec<(Activation, usize)> {
    let mut counts: Vec<(Activation, usize)> = Vec::new();
    for n in nodes {
        for o in 0..n.num_outputs.max(1) {
            let a = n.port_activation(o);
            if let Some(entry) = counts.iter_mut().find(|(x, _)| *x == a) {
                entry.1 += 1;
            } else {
                counts.push((a, 1));
            }
        }
    }
    counts
}

/// Standardize-op histogram across nodes.
pub(crate) fn node_standardize_counts(
    nodes: &[Node],
) -> Vec<(crate::graph::node::StandardizeOp, usize)> {
    let mut counts: Vec<(crate::graph::node::StandardizeOp, usize)> = Vec::new();
    for n in nodes {
        let op = n.standardize.unwrap_or_default();
        if let Some(entry) = counts.iter_mut().find(|(s, _)| *s == op) {
            entry.1 += 1;
        } else {
            counts.push((op, 1));
        }
    }
    counts
}
