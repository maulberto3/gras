//! Mermaid flowchart rendering for topologies.

use crate::graph::node::NodeKind;
use crate::graph::topology::{FeatureSplitPolicy, Topology};

/// How a blueprint's feature split names itself in a doc: the policy, when one is recorded, else
/// `rows` (masks present without a policy is a legacy record the load path reconciles; naming them
pub(crate) fn split_policy_name(policy: Option<FeatureSplitPolicy>) -> &'static str {
    match policy {
        Some(FeatureSplitPolicy::Exclusive) => "exclusive",
        Some(FeatureSplitPolicy::Random) => "random",
        Some(FeatureSplitPolicy::Chunks) => "chunks",
        // PROVENANCE: mixed rows came from crossover, which is not a drawable pool entry.
        Some(FeatureSplitPolicy::Crossover) => "crossover",
        // No policy + no rows is `full`; old rows with no recorded label are still just rows.
        None => "full",
    }
}

/// The Input node's feature split as one line — `split random · 8p · 392/784 seen` — or `None`
/// the net has none.
pub(crate) fn feature_split_cell(graph: &Topology) -> Option<String> {
    let masks = graph.input_feature_masks()?;
    let input_dim = graph.options.input_dim.unwrap_or(1).max(1);
    let seen = (0..input_dim)
        .filter(|f| masks.iter().any(|m| m.get(*f).copied().unwrap_or(0) != 0))
        .count();
    Some(format!(
        "split {} · {}p · {}/{} seen",
        split_policy_name(graph.options.feature_split),
        masks.len(),
        seen,
        input_dim
    ))
}

/// Stroke width for a wire that skips `hop` levels (1 = adjacent boxes).
///
/// eli5: thickness answers "how far did this wire travel", so it is a fixed ramp
/// per hop — 1 hop is a hairline, each extra level adds `WIDTH_PER_HOP`, and the
/// ramp caps at `MAX_WIDTH`. It deliberately does NOT rescale to the net's
/// longest edge: a 2-hop wire must look the same whether it is the longest wire
/// in a small net or the shortest in a big one.
pub(crate) fn wire_stroke(hop: usize) -> f32 {
    const MIN_WIDTH: f32 = 0.5;
    const WIDTH_PER_HOP: f32 = 0.75;
    const MAX_WIDTH: f32 = 5.0;
    (MIN_WIDTH + WIDTH_PER_HOP * hop.saturating_sub(1) as f32).min(MAX_WIDTH)
}

/// Mermaid flowchart of a [`Topology`] — renders natively in GitHub/GitLab/Notion
/// and can be exported via `mmdc`.
pub fn topology_mermaid(graph: &Topology) -> String {
    let mut out = String::new();
    out.push_str("```mermaid\n");
    // The SAME curve the lineage graph asks for (`lineage.rs`): without an explicit config every viewer picks its own, so one card showed the smooth `Δfit` wires of the birth…
    out.push_str("---\nconfig:\n  layout: dagre\n  flowchart:\n    curve: basis\n---\n");
    out.push_str("flowchart LR\n");
    // Per-node `(in, out)` so the Input box can name its PROJECTION width, the number the
    // ASCII diagram prints as `4o ->64` and every other box already carries.
    let node_dims = graph.node_dims();
    // Per-net OUTPUT-width range for the box borders (min/max interpolate, same spirit as the
    // ASCII box sizing). The output width, not `hidden_dim`: an Input box's `hidden_dim` is the
    // raw dataset width while the box carries its projection (`in ids V=92 · emb → 64`), so the
    // old range painted a 64-wide cylinder as the widest box in the net.
    let dims: Vec<usize> = graph
        .nodes
        .iter()
        .map(|n| node_dims.get(n.id).map_or(1, |&(_, out)| out))
        .collect();
    let (min_dim, max_dim) = (
        dims.iter().min().copied().unwrap_or(1),
        dims.iter().max().copied().unwrap_or(1),
    );
    let dim_range = (max_dim.saturating_sub(min_dim)).max(1);
    let looping: Vec<usize> = crate::utils::graph_utils::looping_nodes(graph)
        .into_iter()
        .map(|(i, _)| i)
        .collect();

    // Node definitions — COMPACT one-line labels; Mermaid auto-sizes boxes,
    // multi-line labels balloon every box.
    for node in &graph.nodes {
        let label = match node.kind {
            NodeKind::Input => {
                // The Input box carries three facts, one per line: the DATASET width (`in 784`),
                // the fan-out and projection width (`4p → 64`) — without it a box with four
                // outgoing wires read as a single 784-wide vector, and its width was the only
                // one missing from the diagram — and, when the net has one, the feature split
                // (the split is genome on the INPUT's ports, so this is its home).
                let raw = graph.options.input_dim.unwrap_or(1);
                let ports = node.num_outputs.max(1);
                let projected = node_dims.get(node.id).map(|&(_, out)| out).unwrap_or(raw);
                // EMBEDDING front-end: a cylinder (a table is storage, not a box of
                // arithmetic) and a label that says the input is IDS, so a reader
                // can tell at a glance it is not the one-hot rectangle.
                if let Some(dim) = crate::utils::graph_utils::embedding_dim(node) {
                    format!(
                        "n{0}[(\"in ids V={1}<br/>emb → {2}<br/>{3}p\")]",
                        node.id, raw, dim, ports
                    )
                } else {
                    match feature_split_cell(graph) {
                        Some(split) => format!(
                            "n{}[\"in {}<br/>{}p → {}<br/>{}\"]",
                            node.id, raw, ports, projected, split
                        ),
                        None => format!(
                            "n{}[\"in {}<br/>{}p → {}\"]",
                            node.id, raw, ports, projected
                        ),
                    }
                }
            }
            NodeKind::Hidden => {
                let dim = node.hidden_dim.unwrap_or(8);
                // Activation moves OFF the label (per-port ops belong on the wire); the label
                // keeps the INTERNAL ops in execution order — combine → body → std — then width.
                // The body is `lin` (the dense map) or `attn×H`: a linear box keeps the plain
                // rectangle it always had, so an attention-free diagram is unchanged.
                let combine = node
                    .combine_op
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "add".into());
                let std = node
                    .standardize
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "identity".into());
                let body = crate::utils::graph_utils::body_label(node);
                // `↻` on the box, the same fact the Nodes table's `Recur` column states.
                let loop_mark = if looping.contains(&node.id) {
                    " ↻"
                } else {
                    ""
                };
                let text = format!(
                    "H{} {}→{}→{} {}{loop_mark}",
                    node.id, combine, body, std, dim
                );
                if body == "lin" {
                    format!("n{}[\"{}\"]", node.id, text)
                } else {
                    // A HEXAGON for an attention body: shape is the channel a reader sees
                    // before reading any label, so the two bodies never look alike.
                    format!("n{}{{{{\"{}\"}}}}", node.id, text)
                }
            }
            NodeKind::Output => {
                // Same ordered shape, prefixed `out`; the readout's activation is
                // the port-0 allele, so it belongs on the wire like every other port.
                let combine = node
                    .combine_op
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "add".into());
                let std = node
                    .standardize
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "identity".into());
                format!(
                    "n{}[\"out {}→{}→{} {}\"]",
                    node.id,
                    combine,
                    crate::utils::graph_utils::body_label(node),
                    std,
                    graph.options.output_dim.unwrap_or(1)
                )
            }
        };
        out.push_str(&format!("    {}\n", label));
    }

    // Node borders — stroke-width from the node's hidden_dim (per-net
    // normalized); one inline `style` line per node.
    const MIN_BORDER: f32 = 0.5;
    /// Thickest border stroke (widest hidden dim in the net).
    const MAX_BORDER: f32 = 5.0;
    for node in &graph.nodes {
        let dim = node_dims.get(node.id).map_or(min_dim, |&(_, out)| out);
        let t = dim.saturating_sub(min_dim) as f32 / dim_range as f32;
        let width = MIN_BORDER + (MAX_BORDER - MIN_BORDER) * t.clamp(0.0, 1.0);
        // One border shape for every box: the loop is drawn by the self-link alone.
        out.push_str(&format!(
            "    style n{} stroke-width:{:.1}px\n",
            node.id, width
        ));
    }

    // Edges — stroke-width scaled by HOP DISTANCE (levels skipped), so long-range
    // skips render as thick trunks. ABSOLUTE per hop, never normalized per net:
    // normalizing made the longest edge in EVERY net hit `MAX_WIDTH`, so a 2-hop
    // jump looked identical to a 9-hop one — a short trip drawn as a trunk. The
    // ramp is the same in every champion, so two nets' wires compare directly.
    let levels = graph.depths();
    for (idx, conn) in graph.connections.iter().enumerate() {
        // Edge label = the SOURCE PORT's activation: the wire carries
        // non-linearity, so the signal name belongs on the arrow.
        let edge_act = graph.nodes[conn.from.node].port_activation(conn.from.index);
        let act = format!("{:#?}", edge_act).to_lowercase();
        // No port annotation: dedup guarantees at most one wire per
        // (source → target, activation), so parallel wires differ by label.
        out.push_str(&format!(
            "    n{} -- {} --> n{}\n",
            conn.from.node, act, conn.to.node
        ));
        let hop = levels[conn.to.node]
            .saturating_sub(levels[conn.from.node])
            .max(1);
        out.push_str(&format!(
            "    linkStyle {} stroke-width:{:.2}px\n",
            idx,
            wire_stroke(hop)
        ));
    }

    // Recurrence — a dashed self-link per looping node, emitted AFTER every real wire so
    // the `linkStyle` indices above keep pointing at their edges. It is not a wire: edge
    // counts, hop widths and orphan detection all ignore it. No arrowhead: a loop has no
    // direction to point at, and the box already carries the `↻`.
    let mut extra_idx = graph.connections.len();
    for id in &looping {
        out.push_str(&format!("    n{} -.- n{}\n", id, id));
        out.push_str(&format!(
            "    linkStyle {} stroke-dasharray:4 2,stroke:#888\n",
            extra_idx
        ));
        extra_idx += 1;
    }

    // Orphaned ports — the mermaid counterpart of the ASCII `*` marks;
    // markers styled invisible (bare dashed whiskers).
    let mut orphan_idx = extra_idx;
    let output_id = graph
        .nodes
        .iter()
        .find(|n| n.kind == NodeKind::Output)
        .map(|n| n.id);
    for node in &graph.nodes {
        // The Output node's port always "dangles" by design (it's the exit,
        // an unused port) — skip it so mermaid doesn't invent an orphan.
        let is_output = Some(node.id) == output_id;
        for port in 0..node.num_inputs {
            let wired = graph
                .connections
                .iter()
                .any(|c| c.to.node == node.id && c.to.index == port);
            if !wired {
                let marker = format!("o{}i{}", node.id, port);
                // Show WHAT the orphaned port would have applied — the port's
                // own activation — so the stub reads like `selu (input)`.
                let act = format!("{:#?}", node.port_activation(port)).to_lowercase();
                // marker → node: the stub ENTERS the box (input side).
                out.push_str(&format!(
                    "    {}(( )) -- {} (input) --> n{}\n",
                    marker, act, node.id
                ));
                out.push_str(&format!("    style {} fill:none,stroke:none\n", marker));
                out.push_str(&format!(
                    "    linkStyle {} stroke-dasharray:3 3\n",
                    orphan_idx
                ));
                orphan_idx += 1;
            }
        }
        for port in 0..node.num_outputs {
            if is_output {
                continue; // the net's exit port — never an orphan
            }
            let wired = graph
                .connections
                .iter()
                .any(|c| c.from.node == node.id && c.from.index == port);
            if !wired {
                let marker = format!("o{}o{}", node.id, port);
                let act = format!("{:#?}", node.port_activation(port)).to_lowercase();
                // node → marker: the stub LEAVES the box (output side).
                out.push_str(&format!(
                    "    n{} -- {} (orphan) --> {}(( ))\n",
                    node.id, act, marker
                ));
                out.push_str(&format!("    style {} fill:none,stroke:none\n", marker));
                out.push_str(&format!(
                    "    linkStyle {} stroke-dasharray:3 3\n",
                    orphan_idx
                ));
                orphan_idx += 1;
            }
        }
    }

    out.push_str("```\n");
    out
}

#[cfg(test)]
mod tests {
    use super::wire_stroke;
    use crate::graph::node::Node;
    use crate::graph::topology::{Connection, Port, Topology};

    /// End to end on the shape that started this: a wire that skips a level in a
    /// 3-deep net. It gets the ramp's 2px step, the 1-hop wires stay at 0.5px,
    /// and nothing in the diagram reaches the old per-net cap.
    #[test]
    fn a_skipping_wire_ramps_instead_of_hitting_the_cap() {
        let mut g = Topology::new(0, None);
        g.options.input_dim = Some(4);
        g.options.output_dim = Some(2);
        g.nodes.push(Node::new_input(0, 1));
        g.nodes.push(Node::new_hidden(1, 1, 1));
        g.nodes.push(Node::new_hidden(2, 1, 1));
        g.nodes.push(Node::new_output(3, 2, 1));
        for (from, to) in [(0, 1), (1, 2), (2, 3)] {
            g.connections.push(Connection {
                from: Port {
                    node: from,
                    index: 0,
                },
                to: Port { node: to, index: 0 },
            });
        }
        // The skip: n1 → Output, two levels past n1.
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 3, index: 1 },
        });
        g.finalize();
        let m = super::topology_mermaid(&g);
        // The skip is the wire that reaches the Output without passing n2.
        let skip = m
            .lines()
            .position(|l| l.trim() == "n0 -- identity --> n3")
            .expect("the skip is drawn");
        let stroke = m.lines().nth(skip + 1).expect("its linkStyle follows it");
        assert!(stroke.contains("stroke-width:2.00px"), "{stroke}");
        assert!(
            !m.contains("stroke-width:5.00px"),
            "no wire is maximal: {m}"
        );
    }

    /// The complaint this pins: a 2-hop wire used to saturate to the maximum
    /// stroke whenever it happened to be the longest edge in the net. It must
    /// now be a modest ramp step, the same width in every net.
    #[test]
    fn wire_thickness_is_absolute_per_hop_not_normalized_per_net() {
        assert!(
            (wire_stroke(1) - 0.5).abs() < 1e-6,
            "adjacent boxes are hairlines"
        );
        assert!(
            (wire_stroke(2) - 1.25).abs() < 1e-6,
            "2 hops: {}",
            wire_stroke(2)
        );
        assert!(wire_stroke(2) < 2.0, "a short skip may not read as a trunk");
        // Strictly monotone until the cap, then flat.
        for hop in 1..9 {
            assert!(wire_stroke(hop + 1) >= wire_stroke(hop), "hop {hop}");
        }
        assert!((wire_stroke(12) - 5.0).abs() < 1e-6, "the ramp caps");
        assert!((wire_stroke(7) - 5.0).abs() < 1e-6, "cap reached at 7");
    }
}
