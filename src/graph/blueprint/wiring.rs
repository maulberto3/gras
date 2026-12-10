//! Wiring — how a blueprint becomes a legal graph: finalize, port relief,
//! de-orphaning and the trim pass. Every function here edits wires; none touches tensors.

use tracing::info;

use super::node::*;
use super::topology::*;

impl Topology {
    /// Finalize the graph: scaffold the skeleton, wire every port, and auto-de-orphan
    /// dangling outputs — one call turns a pile of nodes into a complete graph.
    pub fn finalize(&mut self) {
        self.connections.clear();

        // Step 1: build_skeleton — ensure Input + Output nodes exist
        self.ensure_scaffold();

        // Step 2: the embedding gene comes from the OPTIONS, not from the wiring:
        // every Input node reads the same raw batch, so they all get the table.
        // eli5: stamping it here means a founder, a crossover child and a blueprint
        // loaded from JSON all agree without each remembering to set it.
        if let Some(dim) = self.options.embedding_dim {
            for node in self.nodes.iter_mut() {
                if node.kind == NodeKind::Input {
                    node.body = NodeBodyGene::Embedding { dim };
                }
            }
        }

        // Step 2b: fill_dims — resolve per-node hidden_dim (None -> graph default)
        self.resolve_dims();

        // Step 3: mark_ports — refresh port labels for display
        self.refresh_labels();

        // Step 4: connect — wire input ports to unused output ports from earlier nodes
        self.wire_ports();

        // Step 5: filter_input — size the Input node from `input_reach` (1.0 = one port per
        // hidden node, the historical wiring)
        self.set_input_fanout();

        // Step 6: connect_orphans — a spare Input port while the reach budget lasts, else an
        // EARLIER hidden node's output (never a blind Input wire)
        self.rewire_orphaned_inputs();

        // Step 6b: clean_wiring — one Input wire per target (each target reads one port)
        self.dedup_input_connections();

        // Step 7: rescue_outputs — wire orphaned outputs into a free input port, or grow
        // one. Inline de-dup: a rescue never repeats a source→target pair.
        self.rewire_orphaned_outputs();

        // Step 8: trim_ports — drop ports nothing uses and renumber the rest
        self.trim_orphaned_ports();

        // Step 8b: keep only the bodies the FINAL wiring can run
        self.repair_bodies();

        // Step 9: verify — validate the final wiring
        if let Err(e) = self.validate() {
            panic!("finalize validation failed: {e}\n{self:?}");
        }
    }

    /// Step 8b: keep only the bodies the final wiring can actually run.
    ///
    /// eli5: the time axis is fixed when the blueprint is drawn, but the width a node
    /// ends up with is only final once the wiring is — so the gene's width-dependent
    /// checks (heads must divide it, the slice must be even) are settled HERE, the
    /// moment both numbers are known, and never again.
    pub(crate) fn repair_bodies(&mut self) {
        // An unknown input width (a bare blueprint) makes every width a guess: leave
        // the genes alone and let the build say what is wrong.
        if self.options.input_dim.is_none() {
            return;
        }
        let dims = self.node_dims();
        for (node, &(_, out_dim)) in self.nodes.iter_mut().zip(dims.iter()) {
            if node.kind != NodeKind::Hidden || node.body.is_linear() {
                continue;
            }
            node.body = node.body.repaired_for_width(out_dim);
        }
    }

    /// Step 2: Resolve per-node hidden_dim -- None becomes graph default.
    pub(crate) fn resolve_dims(&mut self) {
        let eff = self.effective_hidden_dim();
        for node in &mut self.nodes {
            if node.hidden_dim.is_none() {
                node.hidden_dim = Some(match node.kind {
                    NodeKind::Output => self.options.output_dim.unwrap_or(1),
                    _ => eff,
                });
            }
        }
    }

    /// Step 4: Wire input ports to unused output ports from earlier nodes.
    pub(crate) fn wire_ports(&mut self) {
        let mut input_ports: Vec<Port> = Vec::new();
        let mut output_ports: Vec<Port> = Vec::new();
        for node in &self.nodes {
            for i in 0..node.num_inputs {
                input_ports.push(Port {
                    node: node.id,
                    index: i,
                });
            }
            for i in 0..node.num_outputs {
                output_ports.push(Port {
                    node: node.id,
                    index: i,
                });
            }
        }
        self.rng.shuffle(&mut input_ports);
        self.rng.shuffle(&mut output_ports);

        let mut used = vec![false; output_ports.len()];
        for target in input_ports {
            // Track which source nodes already feed this target (avoid redundancy).
            let already_used: Vec<usize> = self
                .connections
                .iter()
                .filter(|c| c.to.node == target.node)
                .map(|c| c.from.node)
                .collect();
            let source = output_ports
                .iter()
                .enumerate()
                .find(|(i, p)| !used[*i] && p.node < target.node && !already_used.contains(&p.node))
                .map(|(i, p)| (i, *p));
            if let Some((i, source)) = source {
                used[i] = true;
                self.connections.push(Connection {
                    from: source,
                    to: target,
                });
            }
        }
    }

    /// Step 5: Size the Input node's port count from `input_reach`.
    ///
    /// The ports ARE the reach budget: `1.0` gives one per hidden node (the historical wiring, every
    /// node may read the raw input), `0.5` roughly one per two nodes. Whatever the budget cannot
    /// cover, `rewire_orphaned_inputs` sources from the hidden layer instead.
    pub(crate) fn set_input_fanout(&mut self) {
        let n_hidden = self
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Hidden)
            .count();
        let reach = self.options.input_reach.clamp(0.0, 1.0);
        // At least one port: the first hidden node has no upstream node to read from.
        let wanted = ((n_hidden as f32 * reach).round() as usize).max(1);
        let input_node = self
            .nodes
            .iter_mut()
            .find(|n| n.kind == NodeKind::Input)
            .unwrap();
        input_node.num_outputs = input_node.num_outputs.max(wanted).max(1);
    }

    /// Re-derive the Input fanout from the CURRENT `input_reach` gene — the mutation-drift hook for
    /// the wiring gene. A crossover child inherits its blueprint's wires, so a re-drawn reach must
    /// move real wires or it is a number nothing reads: the raw-input edges are dropped, the Input
    /// node is resized to the new budget, and every consumer is re-de-orphaned by the SAME rule
    /// `finalize` uses (spare Input port first, then an EARLIER hidden node's output). Hidden↔hidden
    /// wires are untouched. Returns `true` when the port count actually changed.
    pub fn redrift_input_reach(&mut self) -> bool {
        let Some(input_id) = self
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Input)
            .map(|n| n.id)
        else {
            return false;
        };
        let n_hidden = self
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Hidden)
            .count();
        let reach = self.options.input_reach.clamp(0.0, 1.0);
        // At least one port: the first hidden node has no upstream node to read from.
        let wanted = ((n_hidden as f32 * reach).round() as usize).max(1);
        if wanted == self.nodes[input_id].num_outputs {
            return false;
        }
        // The wiring gene OWNS the raw-input edges: drop them, resize, and let the de-orphan rule
        // rebuild them inside the new budget (it may spend a hidden source when the budget is
        // short, and leaves an unfeedable socket for `trim_orphaned_ports` to delete).
        self.connections.retain(|c| c.from.node != input_id);
        self.nodes[input_id].num_outputs = wanted;
        self.rewire_orphaned_inputs();
        self.dedup_input_connections();
        self.trim_orphaned_ports();
        // Port activations are genome and one-per-port: a fan-out that GREW gains the node's
        // own activation on its new sockets (`trim_orphaned_ports` compacts the ones it drops).
        for node in &mut self.nodes {
            let n = node.num_outputs;
            let act = node.activation;
            if let Some(slots) = node.port_activations.as_mut() {
                slots.truncate(n);
                slots.resize(n, act);
            }
        }
        self.refresh_labels();
        if let Err(e) = self.validate() {
            panic!("drift validation failed: {e}\n{self:?}");
        }
        true
    }

    /// Step 6: wire every orphaned input port to a NEW Input output port — ONE SOCKET PER WIRE.
    ///
    /// This used to cycle `output_idx % n_ports`, so one Input port carried several wires. That
    /// made `ports` and `wires` two numbers the reader had to reconcile, and made ONE mask row
    /// stand for several consumers — a shared feature view that crossover could not split. A
    /// fresh port per wire makes the two counts equal by construction, and gives every consumer
    /// its own row of the split genome.
    pub(crate) fn rewire_orphaned_inputs(&mut self) {
        let Some(input_id) = self
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Input)
            .map(|n| n.id)
        else {
            return;
        };
        let mut orphans: Vec<Port> = Vec::new();
        for node in &self.nodes {
            for i in 0..node.num_inputs {
                let port = Port {
                    node: node.id,
                    index: i,
                };
                if !self.connections.iter().any(|c| c.to == port) {
                    orphans.push(port);
                }
            }
        }
        // The first hidden node has no upstream AT ALL, so it can only ever read the Input node.
        // Reserve one port for it: a net whose first hidden node is fed by nothing is dead.
        let first_hidden = self.nodes.iter().position(|n| n.kind == NodeKind::Hidden);
        if let Some(first) = first_hidden {
            let fed = self
                .connections
                .iter()
                .any(|c| c.from.node == input_id && c.to.node == first);
            if !fed && self.spare_input_port(input_id).is_none() && self.nodes[first].num_inputs > 0
            {
                self.nodes[input_id].num_outputs += 1;
            }
        }
        for port in orphans {
            // 1. A SPARE Input port is the `input_reach` budget: spend it first (identical wiring
            //    at `1.0`, where there is one port per hidden node).
            if let Some(index) = self.spare_input_port(input_id) {
                self.connections.push(Connection {
                    from: Port {
                        node: input_id,
                        index,
                    },
                    to: port,
                });
                continue;
            }
            // 2. Budget spent ⇒ source from the HIDDEN layer, never from the raw input. Only a
            //    node EARLIER than the target is eligible, so the graph stays a DAG.
            if let Some(from) = self.spare_hidden_output(port.node) {
                self.connections.push(Connection { from, to: port });
                continue;
            }
            // 3. Nothing spare upstream ⇒ widen an earlier hidden node's fan-out (bounded by
            //    `max_hidden_outputs_per_node` rather than growing without limit).
            if let Some(from) = self.grow_hidden_output(port.node) {
                self.connections.push(Connection { from, to: port });
                continue;
            }
            // 4. Nothing upstream can feed it (only the first hidden node is in that position):
            //    leave the socket UNWIRED — `rewire_orphaned_outputs` still gets its turn, and
            //    `trim_orphaned_ports` wires a node that ends up with no source at all.
        }
    }

    /// Keep ONE wire per (source node, target node) pair, dropping the rest in RANDOM order —
    /// `self.rng` is seeded from `topology_seed`, so a reload is random yet reproducible — then
    /// close the port gaps. Returns how many wires were removed. No-op when the option is off.
    pub fn dedup_source_targets(&mut self) -> usize {
        if !self.options.unique_source_per_target {
            return 0;
        }
        let mut order: Vec<usize> = (0..self.connections.len()).collect();
        self.rng.shuffle(&mut order);
        let mut seen: Vec<(usize, usize)> = Vec::new();
        let mut keep = vec![false; self.connections.len()];
        for i in order {
            let key = (self.connections[i].from.node, self.connections[i].to.node);
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            keep[i] = true;
        }
        let before = self.connections.len();
        let mut k = 0;
        self.connections.retain(|_| {
            let keep_this = keep[k];
            k += 1;
            keep_this
        });
        let removed = before - self.connections.len();
        if removed > 0 {
            self.trim_orphaned_ports();
        }
        removed
    }

    /// An Input port nothing has claimed yet — the room left in the `input_reach` budget.
    pub(crate) fn spare_input_port(&self, input_id: usize) -> Option<usize> {
        (0..self.nodes[input_id].num_outputs).find(|&index| {
            let port = Port {
                node: input_id,
                index,
            };
            !self.connections.iter().any(|c| c.from == port)
        })
    }

    /// An unused output port on a HIDDEN node EARLIER than `before`, picked at random.
    pub(crate) fn spare_hidden_output(&mut self, target: usize) -> Option<Port> {
        // A source that already feeds `target` is skipped: the second wire would carry the same
        // signal with a different per-port activation.
        let unique = self.options.unique_source_per_target;
        let mut spare: Vec<Port> = Vec::new();
        for node in &self.nodes {
            if node.id >= target || node.kind != NodeKind::Hidden {
                continue;
            }
            if unique
                && self
                    .connections
                    .iter()
                    .any(|c| c.from.node == node.id && c.to.node == target)
            {
                continue;
            }
            for index in 0..node.num_outputs {
                let port = Port {
                    node: node.id,
                    index,
                };
                if !self.connections.iter().any(|c| c.from == port) {
                    spare.push(port);
                }
            }
        }
        if spare.is_empty() {
            return None;
        }
        Some(spare[self.rng.usize(0..spare.len())])
    }

    /// Widen an earlier hidden node's fan-out by one port, staying inside
    /// `max_hidden_outputs_per_node`; `None` when every upstream node is already at its cap.
    pub(crate) fn grow_hidden_output(&mut self, target: usize) -> Option<Port> {
        let cap = self.options.max_hidden_outputs_per_node;
        let unique = self.options.unique_source_per_target;
        let growable: Vec<usize> = self
            .nodes
            .iter()
            .filter(|n| n.id < target && n.kind == NodeKind::Hidden && n.num_outputs < cap)
            .filter(|n| {
                !unique
                    || !self
                        .connections
                        .iter()
                        .any(|c| c.from.node == n.id && c.to.node == target)
            })
            .map(|n| n.id)
            .collect();
        if growable.is_empty() {
            return None;
        }
        let id = growable[self.rng.usize(0..growable.len())];
        let node = &mut self.nodes[id];
        let index = node.num_outputs;
        node.num_outputs += 1;
        Some(Port { node: id, index })
    }

    /// The Input node is the one deliberate fan-out node (its ports are the features, and each may
    /// feed several targets), so ONE target must not be fed by two Input ports: every Input port
    pub(crate) fn dedup_input_connections(&mut self) {
        let input_id = self
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Input)
            .map(|n| n.id);
        if let Some(id) = input_id {
            let mut seen: Vec<usize> = Vec::new();
            self.connections.retain(|c| {
                if c.from.node != id {
                    return true;
                }
                if seen.contains(&c.to.node) {
                    false
                } else {
                    seen.push(c.to.node);
                    true
                }
            });
        }
    }

    /// Give a blueprint the one-wire-per-port shape: every input port that carries several wires
    /// split into that many ports.
    pub(crate) fn unstack_input_ports(&mut self) {
        let stacked = self.input_ports_with_multiple_wires();
        if stacked.is_empty() {
            return;
        }
        let wires: usize = stacked.iter().map(|(_, n)| n).sum();
        let mut reshaped: Vec<Connection> = Vec::with_capacity(self.connections.len());
        for conn in &self.connections {
            let taken = reshaped.iter().any(|c| c.to == conn.to);
            let to = if taken {
                let node = &mut self.nodes[conn.to.node];
                let index = node.num_inputs;
                node.num_inputs += 1;
                Port {
                    node: conn.to.node,
                    index,
                }
            } else {
                conn.to
            };
            reshaped.push(Connection {
                from: conn.from,
                to,
            });
        }
        self.connections = reshaped;
        info!(
            "legacy blueprint: {} input port(s) carried {wires} wires — split into one port per wire",
            stacked.len()
        );
    }

    /// Ensure the canonical skeleton: at least one `Input` node and exactly one `Output`
    /// node. Idempotent; called as phase 1 of `finalize`. More than one Output is rejected.
    pub fn ensure_scaffold(&mut self) {
        // 1. At least one Input node (single output port; net_input feeds
        //    the rest of the graph).
        if !self.nodes.iter().any(|n| n.kind == NodeKind::Input) {
            self.nodes.insert(0, Node::new_input(0, 1));
            for node in self.nodes.iter_mut().skip(1) {
                node.id += 1;
            }
            for conn in &mut self.connections {
                conn.from.node += 1;
                conn.to.node += 1;
            }
        }

        // 2.
        let has_output = self.nodes.iter().any(|n| n.kind == NodeKind::Output);
        if !has_output {
            let mut out = Node::new_output(self.nodes.len(), 1, 1);
            out.hidden_dim = Some(self.options.output_dim.unwrap_or(1));
            self.nodes.push(out);
        }
    }

    /// Re-wire orphaned output ports into random *later* nodes — the de-orphaning rule, called
    /// the end of `finalize`.
    pub fn rewire_orphaned_outputs(&mut self) -> usize {
        // Collect the orphaned output ports (graph-output node excluded).
        // The Output node is always the last node (created by ensure_scaffold).
        let output_node = self.nodes.len() - 1;
        let mut orphans: Vec<Port> = Vec::new();
        for node in &self.nodes {
            if node.id == output_node {
                continue;
            }
            for o in 0..node.num_outputs {
                let port = Port {
                    node: node.id,
                    index: o,
                };
                if !self.connections.iter().any(|c| c.from == port) {
                    orphans.push(port);
                }
            }
        }

        let mut added = 0usize;
        for src in orphans {
            // Only wire to later nodes NOT already fed by this source.
            // Prevents duplicates at creation time — no cleanup needed.
            let targets: Vec<usize> = self
                .nodes
                .iter()
                .filter(|n| {
                    n.id > src.node
                        && n.num_inputs > 0
                        && !self
                            .connections
                            .iter()
                            .any(|c| c.from.node == src.node && c.to.node == n.id)
                })
                .map(|n| n.id)
                .collect();
            if targets.is_empty() {
                continue;
            }
            // Target choice, in order of preference: 1.
            let free: Vec<usize> = targets
                .iter()
                .copied()
                .filter(|&t| self.free_input_port(t).is_some())
                .collect();
            let target = if !free.is_empty() {
                free[self.rng.usize(0..free.len())]
            } else {
                let growable: Vec<usize> = targets
                    .iter()
                    .copied()
                    .filter(|&t| self.may_grow_inputs(t))
                    .collect();
                if growable.is_empty() {
                    continue;
                }
                growable[self.rng.usize(0..growable.len())]
            };
            let port = match self.free_input_port(target) {
                Some(i) => i,
                None => {
                    // Every socket is taken: add one.
                    let node = &mut self.nodes[target];
                    let i = node.num_inputs;
                    node.num_inputs += 1;
                    i
                }
            };
            self.connections.push(Connection {
                from: src,
                to: Port {
                    node: target,
                    index: port,
                },
            });
            added += 1;
        }
        added
    }

    /// Whether `node` may take another input port.
    pub(crate) fn may_grow_inputs(&self, node: usize) -> bool {
        match self.nodes[node].kind {
            NodeKind::Hidden => {
                self.nodes[node].num_inputs < self.options.max_hidden_inputs_per_node
            }
            _ => true,
        }
    }

    /// The lowest input port of `node` that nothing feeds yet.
    pub(crate) fn free_input_port(&self, node: usize) -> Option<usize> {
        (0..self.nodes[node].num_inputs).find(|&i| {
            !self
                .connections
                .iter()
                .any(|c| c.to == Port { node, index: i })
        })
    }

    /// Remove orphaned ports and renumber connections to close gaps.
    pub(crate) fn trim_orphaned_ports(&mut self) {
        let output_id = self
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Output)
            .map(|n| n.id);

        // Remap tables: for each node, old port index -> compact new index.
        let out_remap: Vec<Vec<usize>> = self
            .nodes
            .iter()
            .map(|n| {
                let mut used: Vec<bool> = vec![false; n.num_outputs];
                for c in &self.connections {
                    if c.from.node == n.id && c.from.index < used.len() {
                        used[c.from.index] = true;
                    }
                }
                let mut map = vec![0usize; n.num_outputs];
                let mut next = 0;
                for i in 0..n.num_outputs {
                    if used[i] {
                        map[i] = next;
                        next += 1;
                    } else {
                        map[i] = usize::MAX; // orphan — will be dropped
                    }
                }
                map
            })
            .collect();

        let in_remap: Vec<Vec<usize>> = self
            .nodes
            .iter()
            .map(|n| {
                let mut used: Vec<bool> = vec![false; n.num_inputs];
                for c in &self.connections {
                    if c.to.node == n.id && c.to.index < used.len() {
                        used[c.to.index] = true;
                    }
                }
                let mut map = vec![0usize; n.num_inputs];
                let mut next = 0;
                for i in 0..n.num_inputs {
                    if used[i] {
                        map[i] = next;
                        next += 1;
                    } else {
                        map[i] = usize::MAX; // empty after dedup — dropped
                    }
                }
                map
            })
            .collect();

        // Renumber connections, dropping the ones whose source or target port died.
        self.connections.retain(|c| {
            let from_map = &out_remap[c.from.node];
            let to_map = &in_remap[c.to.node];
            c.from.index < from_map.len()
                && c.to.index < to_map.len()
                && from_map[c.from.index] != usize::MAX
                && to_map[c.to.index] != usize::MAX
        });
        for c in &mut self.connections {
            c.from.index = out_remap[c.from.node][c.from.index];
            c.to.index = in_remap[c.to.node][c.to.index];
        }

        // Update port counts.
        let mask_width = self.options.input_dim.unwrap_or(1);
        for (i, node) in self.nodes.iter_mut().enumerate() {
            if Some(node.id) != output_id {
                node.num_outputs = out_remap[i]
                    .iter()
                    .filter(|&&v| v != usize::MAX)
                    .count()
                    .max(1);
                // Compact port_activations alongside the port remap — the vec must always
                // match num_outputs (`validate()` enforces it).
                if let Some(ports) = &mut node.port_activations {
                    let mut compacted: Vec<crate::graph::node::Activation> = out_remap[i]
                        .iter()
                        .filter(|&&v| v != usize::MAX)
                        .filter_map(|&old| ports.get(old).copied())
                        .collect();
                    compacted.resize(
                        node.num_outputs,
                        compacted
                            .last()
                            .copied()
                            .unwrap_or(crate::graph::node::Activation::Identity),
                    );
                    *ports = compacted;
                }
                // Feature masks are port-bound too: carry each row with the port it belongs
                // drop the rows of ports the rebuild removed, and leave a port the rebuild ADDED
                if let Some(masks) = &mut node.feature_masks {
                    let mut kept: Vec<Vec<u8>> = Vec::with_capacity(node.num_outputs);
                    for &old in &out_remap[i] {
                        if old == usize::MAX {
                            continue;
                        }
                        kept.push(
                            masks
                                .get(old)
                                .cloned()
                                .unwrap_or_else(|| vec![1u8; mask_width]),
                        );
                    }
                    kept.resize(node.num_outputs, vec![1u8; mask_width]);
                    *masks = kept;
                }
            }
            let connected_in = in_remap[i].iter().filter(|&&v| v != usize::MAX).count();
            if connected_in > 0 {
                node.num_inputs = connected_in;
            }
        }
        // LAST CHANCE for a node the output rescue could not feed: an input socket with no wire
        // runs its node on a ZEROS block (`Network::combine_inputs`), so a node whose every
        // socket is unwired trains as a constant bias — alive, paid, and carrying no signal.
        // Spend one raw-input port rather than leave that branch in the net.
        let output_id = self
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Output)
            .map(|n| n.id);
        if let Some(input_id) = self
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Input)
            .map(|n| n.id)
        {
            let stranded: Vec<usize> = self
                .nodes
                .iter()
                .filter(|n| Some(n.id) != output_id && n.kind != NodeKind::Input)
                .filter(|n| n.num_inputs > 0)
                .filter(|n| !self.connections.iter().any(|c| c.to.node == n.id))
                .map(|n| n.id)
                .collect();
            for id in stranded {
                let index = self.nodes[input_id].num_outputs;
                self.nodes[input_id].num_outputs += 1;
                if let Some(ports) = &mut self.nodes[input_id].port_activations {
                    let fill = ports
                        .last()
                        .copied()
                        .unwrap_or(crate::graph::node::Activation::Identity);
                    ports.push(fill);
                }
                if let Some(masks) = &mut self.nodes[input_id].feature_masks {
                    let width = masks.first().map_or(0, Vec::len);
                    masks.push(vec![1u8; width]);
                }
                self.connections.push(Connection {
                    from: Port {
                        node: input_id,
                        index,
                    },
                    to: Port { node: id, index: 0 },
                });
            }
        }
        // The rebuild can ADD an Input port, and a port the rebuild added keeps every feature —
        // a partition plus a cover-all port is no longer "each feature in exactly one port".
        if matches!(
            self.options.feature_split,
            Some(FeatureSplitPolicy::Exclusive | FeatureSplitPolicy::Chunks)
        ) {
            let input_dim = self.options.input_dim.unwrap_or(1);
            if let Some(masks) = self.input_feature_masks() {
                let valid = match self.options.feature_split {
                    Some(FeatureSplitPolicy::Exclusive) => {
                        split_rows_are_partition(&masks, input_dim)
                    }
                    Some(FeatureSplitPolicy::Chunks) => split_rows_are_chunks(&masks, input_dim),
                    _ => true,
                };
                if !valid {
                    self.options.feature_split = Some(FeatureSplitPolicy::Crossover);
                }
            }
        }
    }
}
