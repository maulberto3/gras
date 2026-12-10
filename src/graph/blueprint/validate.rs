//! Validation — what makes a blueprint illegal, checked before it can become a
//! network: ids, ports, wire counts and orphans.

use super::node::*;
use super::topology::*;
use crate::utils::error::TopologyError;
use crate::utils::graph_utils::node_orphan_counts;

impl Topology {
    /// Check the graph is executable before building: contiguous ids, forward-only
    /// wires, in-range ports, output 1:1, no orphaned inputs. `Network::build` calls
    pub fn validate(&self) -> Result<(), TopologyError> {
        // 1. Options sanity
        if self.options.input_dim == Some(0) || self.options.output_dim == Some(0) {
            return Err(TopologyError::InvalidOptions(
                "input_dim and output_dim must be > 0 or unset (None)".to_string(),
            ));
        }
        if self.options.min_hidden_inputs_per_node > self.options.max_hidden_inputs_per_node
            || self.options.min_hidden_outputs_per_node > self.options.max_hidden_outputs_per_node
        {
            return Err(TopologyError::InvalidOptions(
                "min/max inputs or outputs per node ranges are inverted".to_string(),
            ));
        }

        // 2. At least one node, with contiguous ids and sane per-node dims
        if self.nodes.is_empty() {
            return Err(TopologyError::EmptyTopology);
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if node.id != i {
                return Err(TopologyError::NonContiguousNodeIds);
            }
            if node.hidden_dim == Some(0) {
                return Err(TopologyError::InvalidOptions(format!(
                    "node n{i} has hidden_dim 0"
                )));
            }
            // The embedding front-end reads token IDS, so only the node that owns
            // the raw input may carry it — a hidden node has no ids to look up.
            if let Some(dim) = node.body.embedding_dim() {
                if node.kind != NodeKind::Input {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} carries an embedding body but is not an Input node"
                    )));
                }
                if dim == 0 {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} has embedding dim 0"
                    )));
                }
                // eli5: a feature mask picks columns of the one-hot row; with ids
                // there is no row to mask, so the two genes cannot both be on.
                if node.feature_masks.is_some() {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} is an embedding but carries feature masks (masks need one-hot input)"
                    )));
                }
                if self.options.input_dim.is_none() {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} is an embedding: set input_dim to the vocabulary size"
                    )));
                }
            }
            // Per-port activations: length must match the port count. Input ports may be
            // non-Identity too — an Input port is `Linear(masked x)` followed by its own
            // activation, exactly like a hidden port, and that allele is genome.
            if let Some(ports) = &node.port_activations {
                if ports.len() != node.num_outputs {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} has {} port activations but {} output ports",
                        ports.len(),
                        node.num_outputs
                    )));
                }
            }
            // Feature masks (the feature split): Input nodes only, one mask per
            // output port, each `input_dim` wide and 0/1-valued.
            if let Some(masks) = &node.feature_masks {
                if node.kind != NodeKind::Input {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} carries feature masks but is not an Input node"
                    )));
                }
                let d = self.options.input_dim.unwrap_or(1);
                if masks.len() != node.num_outputs {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} has {} feature masks but {} output ports",
                        masks.len(),
                        node.num_outputs
                    )));
                }
                if let Some(bad) = masks.iter().position(|m| m.len() != d) {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} port {bad} carries a {}-entry feature mask but input_dim is {d}",
                        masks[bad].len()
                    )));
                }
                if masks.iter().flatten().any(|b| *b > 1) {
                    return Err(TopologyError::InvalidOptions(format!(
                        "node n{i} feature masks must be 0/1"
                    )));
                }
            }
        }

        // 2b. Exactly one Output node (output_dim handles the projection;
        //     multiple Output nodes are not supported).
        let n_outputs = self
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Output)
            .count();
        if n_outputs > 1 {
            return Err(TopologyError::InvalidOptions(
                "multiple Output nodes are not supported (use exactly one)".to_string(),
            ));
        }

        // 3.
        let mut used_sources: Vec<Port> = Vec::new();
        let mut used_targets: Vec<Port> = Vec::new();
        for conn in &self.connections {
            if conn.from.node >= conn.to.node {
                return Err(TopologyError::BackwardConnection(conn.clone()));
            }
            if conn.from.node >= self.nodes.len() || conn.to.node >= self.nodes.len() {
                return Err(TopologyError::UnknownNode(conn.from.node));
            }
            let src = &self.nodes[conn.from.node];
            let dst = &self.nodes[conn.to.node];
            if conn.from.index >= src.num_outputs {
                return Err(TopologyError::PortOutOfBounds {
                    port: conn.from,
                    num_ports: src.num_outputs,
                });
            }
            if conn.to.index >= dst.num_inputs {
                return Err(TopologyError::PortOutOfBounds {
                    port: conn.to,
                    num_ports: dst.num_inputs,
                });
            }
            // ONE WIRE PER SOCKET, both ends: an output port feeds at most one input port.
            // (Fan-in is extra input ports; fan-out is extra output ports.) The Input node was
            // exempt while it cycled its ports — that exemption is what let `2 (3w)` exist.
            if used_sources.contains(&conn.from) {
                return Err(TopologyError::DoubleUsedOutput(conn.from));
            }
            used_sources.push(conn.from);
            if used_targets.contains(&conn.to) {
                return Err(TopologyError::MultiWiredInputPort(conn.to));
            }
            used_targets.push(conn.to);
        }

        // ONE WIRE PER (source, target) PAIR — every kind, not just hidden→hidden: an Input wire is
        // Identity, so a second one into the same target is the same signal, and the same holds for
        // a hidden node or the Output node's fan-in.
        if self.options.unique_source_per_target {
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            for conn in &self.connections {
                let key = (conn.from.node, conn.to.node);
                if pairs.contains(&key) {
                    return Err(TopologyError::DuplicateSourceWire {
                        source: key.0,
                        target: key.1,
                    });
                }
                pairs.push(key);
            }
        }

        // 4. Feature-dim consistency per node: with per-node hidden_dim + port
        // projections, all source dim combinations are valid. No check needed.

        Ok(())
    }

    /// Count orphaned ports: `(orphaned_inputs, orphaned_outputs)`. An orphaned input runs on a
    /// ZEROS block at execution; `trim_orphaned_ports` wires a node with no source at all to a
    /// fresh Input port, so a finalized blueprint should carry none. The graph-output node's
    /// ports are excluded.
    pub fn orphan_counts(&self) -> (usize, usize) {
        node_orphan_counts(&self.nodes, &self.connections, self.nodes.len() - 1)
    }

    /// Orphaned ports of one node: `(orphaned input indices, orphaned output indices)`.
    /// The graph-output node's own ports are the answer, not orphans.
    pub fn orphan_ports(&self, node: usize) -> (Vec<usize>, Vec<usize>) {
        let mut ins = Vec::new();
        let mut outs = Vec::new();
        for i in 0..self.nodes[node].num_inputs {
            let port = Port { node, index: i };
            if !self.connections.iter().any(|c| c.to == port) {
                ins.push(i);
            }
        }
        for o in 0..self.nodes[node].num_outputs {
            let port = Port { node, index: o };
            if !self.connections.iter().any(|c| c.from == port) {
                outs.push(o);
            }
        }
        (ins, outs)
    }

    /// Every input port that carries more than one wire, with its wire count — `[]` is the healthy
    /// answer.
    pub fn input_ports_with_multiple_wires(&self) -> Vec<(Port, usize)> {
        let mut counts: Vec<(Port, usize)> = Vec::new();
        for c in &self.connections {
            match counts.iter_mut().find(|(p, _)| *p == c.to) {
                Some((_, n)) => *n += 1,
                None => counts.push((c.to, 1)),
            }
        }
        counts.retain(|(_, n)| *n > 1);
        counts
    }

    /// Panic unless the wiring invariant holds: every input port has exactly one
    /// wire (test helper — `validate` enforces the same rule).
    pub fn assert_one_wire_per_port(&self) {
        let multi = self.input_ports_with_multiple_wires();
        assert!(multi.is_empty(), "input ports with >1 wire: {multi:?}");
        for node in &self.nodes {
            for i in 0..node.num_inputs {
                let port = Port {
                    node: node.id,
                    index: i,
                };
                assert!(
                    self.connections.iter().any(|c| c.to == port),
                    "input port n{}_i{} has no wire",
                    node.id,
                    i
                );
            }
        }
    }
}
