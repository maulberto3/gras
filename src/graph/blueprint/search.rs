//! The genetic half of the blueprint: drawing hidden nodes, activations, feature
//! masks and the crossover entry points.

use fastrand::Rng;
use tracing::debug;

use super::node::*;
use super::topology::*;

impl Topology {
    /// Append one random hidden node whose port counts come from the options ranges;
    /// its id is the current node count, so ids stay contiguous.
    pub fn create_random_hidden_node(&mut self) {
        // Random input/output counts within the options ranges:
        // inputs ∈ [min,max]_hidden_inputs_per_node; outputs likewise.
        let num_inputs = self.rng.usize(
            self.options.min_hidden_inputs_per_node..=self.options.max_hidden_inputs_per_node,
        );
        let num_outputs = self.rng.usize(
            self.options.min_hidden_outputs_per_node..=self.options.max_hidden_outputs_per_node,
        );
        // Node id = current node count, so ids stay contiguous: 0, 1, 2, ...
        let node = Node::new_hidden(self.nodes.len(), num_inputs, num_outputs);
        self.nodes.push(node);
    }

    /// Append `num_nodes` random hidden nodes (see
    /// [`Topology::create_random_hidden_node`]).
    pub fn create_random_hidden_nodes(&mut self, num_nodes: usize) {
        // Create multiple random hidden nodes
        for _ in 0..num_nodes {
            self.create_random_hidden_node();
        }
    }

    /// Assign per-output-port activations to every fan-out node from `pool`: port 0
    /// mirrors the node-level activation, ports 1..n draw from the seeded RNG.
    ///
    /// The Input node is INCLUDED: its ports carry the raw-data projection, and which
    /// non-linearity each branch sees is as evolvable as a hidden node's. Port 0 stays the
    /// node gene (`Identity`), so a multi-port Input reads e.g. `[identity, sin, relu]`.
    pub fn assign_port_activations(&mut self, pool: &[Activation]) {
        if pool.is_empty() {
            return;
        }
        for node in &mut self.nodes {
            if node.num_outputs <= 1 {
                continue;
            }
            // FILL-ONLY: a port's activation is genome, and `finalize` carries it through the port
            // remap — so only ports that still have none (a fresh net, or a port the rebuild ADDED)
            let mut ports: Vec<Option<Activation>> = node
                .port_activations
                .take()
                .unwrap_or_default()
                .into_iter()
                .map(Some)
                .collect();
            ports.truncate(node.num_outputs);
            ports.resize(node.num_outputs, None);
            for slot in ports.iter_mut().skip(1) {
                if slot.is_none() {
                    *slot = Some(pool[self.rng.usize(0..pool.len())]);
                }
            }
            // Port 0 mirrors the node-level activation by construction:
            // node gene, not a per-port one.
            ports[0] = Some(node.activation);
            node.port_activations = Some(
                ports
                    .into_iter()
                    .map(|p| p.unwrap_or(node.activation))
                    .collect(),
            );
        }
    }

    /// Assign per-output-port feature masks to the Input node from `policy` — the feature split.
    pub fn assign_feature_masks(&mut self, policy: FeatureSplitPolicy) {
        // eli5: a mask picks COLUMNS of the one-hot row, but an embedding table reads
        // a token id — there is no row to mask. The two genes cannot coexist, so an
        // embedding run draws no split at all (validate would refuse the pair).
        if self.options.embedding_dim.is_some() {
            return;
        }
        let input_dim = self.options.input_dim.unwrap_or(1);
        let Some(input) = self.nodes.iter().position(|n| n.kind == NodeKind::Input) else {
            return;
        };
        let n_ports = self.nodes[input].num_outputs.max(1);
        if input_dim == 0 {
            return;
        }
        let mut masks = vec![vec![0u8; input_dim]; n_ports];
        match policy {
            // Provenance, not a draw rule: the only way to get these rows is to inherit
            // them, so drawing is a no-op rather than a guess at what they ''should'' be.
            FeatureSplitPolicy::Crossover => return,
            FeatureSplitPolicy::Exclusive => {
                // Each feature picks one random port: by construction every feature is placed
                // exactly once and none is shared.
                let owners: Vec<usize> =
                    (0..input_dim).map(|_| self.rng.usize(0..n_ports)).collect();
                for (feat, &port) in owners.iter().enumerate() {
                    masks[port][feat] = 1;
                }
            }
            FeatureSplitPolicy::Chunks => {
                // Balanced contiguous blocks, in feature order: earlier ports take the remainder.
                let base = input_dim / n_ports;
                let extra = input_dim % n_ports;
                let mut start = 0usize;
                for (port, mask) in masks.iter_mut().enumerate() {
                    let len = base + usize::from(port < extra);
                    for bit in mask.iter_mut().skip(start).take(len) {
                        *bit = 1;
                    }
                    start += len;
                }
            }
            FeatureSplitPolicy::Random => {
                // Independent coin flip per (port, feature): overlaps allowed. A fresh draw then
                // repairs every feature nobody picked, so the policy still uses ALL inputs.
                for mask in masks.iter_mut() {
                    for slot in mask.iter_mut() {
                        *slot = u8::from(self.rng.f32() < 0.5);
                    }
                }
                let mut load: Vec<usize> = masks
                    .iter()
                    .map(|mask| mask.iter().filter(|bit| **bit != 0).count())
                    .collect();
                for feat in 0..input_dim {
                    if masks.iter().any(|mask| mask[feat] != 0) {
                        continue;
                    }
                    let port = (0..n_ports)
                        .min_by_key(|p| load[*p])
                        .expect("n_ports is at least one");
                    masks[port][feat] = 1;
                    load[port] += 1;
                }
            }
        }
        self.nodes[input].feature_masks = Some(masks);
        self.options.feature_split = Some(policy);
    }

    /// The Input node's per-port feature masks, cloned (`None` when this topology carries no
    /// split).
    pub fn input_feature_masks(&self) -> Option<Vec<Vec<u8>>> {
        self.nodes
            .iter()
            .find(|n| n.kind == NodeKind::Input)
            .and_then(|n| n.feature_masks.clone())
    }

    /// Install INHERITED masks on the Input node — the crossover path's counterpart
    /// [`Self::assign_feature_masks`].
    pub fn install_input_feature_masks(
        &mut self,
        rows: &[Vec<u8>],
        policy: Option<FeatureSplitPolicy>,
    ) {
        let input_dim = self.options.input_dim.unwrap_or(1);
        let Some(input) = self.nodes.iter().position(|n| n.kind == NodeKind::Input) else {
            return;
        };
        if input_dim == 0 {
            return;
        }
        // Nothing inherited at all: keep the net UNSHARED (no rows, no masks) rather
        // materializing cover-all rows, which cost a real elementwise multiply at every forward
        if rows.is_empty() {
            self.nodes[input].feature_masks = None;
            self.options.feature_split = policy;
            return;
        }
        let n_ports = self.nodes[input].num_outputs.max(1);
        let masks: Vec<Vec<u8>> = (0..n_ports)
            .map(|i| {
                // A port the donors did not have starts on a donor's view (cycled), NOT on a
                // free full vector: with one wire per socket the port count follows the number
                // of consumers, so padding here would silently widen the net instead of
                // inheriting what its parents actually read.
                rows.get(i)
                    .cloned()
                    .unwrap_or_else(|| rows[i % rows.len()].clone())
            })
            .collect();
        // PADDING (AND DRIFT) CAN BREAK A STRUCTURAL CLAIM. The rows still stay as genome; only
        // the label follows their content.
        let partition = split_rows_are_partition(&masks, input_dim);
        let chunks = split_rows_are_chunks(&masks, input_dim);
        self.nodes[input].feature_masks = Some(masks);
        self.options.feature_split = Some(match policy.unwrap_or(FeatureSplitPolicy::Crossover) {
            FeatureSplitPolicy::Exclusive if !partition => FeatureSplitPolicy::Crossover,
            FeatureSplitPolicy::Chunks if !chunks => FeatureSplitPolicy::Crossover,
            kept => kept,
        });
    }

    /// Reconcile a LOADED blueprint with the rule "rows present ⇒ policy present": a record written
    /// before `Crossover` existed (or by the crossover bug it fixes) can carry masks under
    pub fn reconcile_split_policy(&mut self) {
        if self.options.feature_split.is_none()
            && self
                .nodes
                .iter()
                .any(|n| n.kind == NodeKind::Input && n.feature_masks.is_some())
        {
            self.options.feature_split = Some(FeatureSplitPolicy::Crossover);
            return;
        }
        // And the other direction: a record can STATE `Exclusive` or `Chunks` while carrying rows
        // that no longer keep that promise (a port the rebuild added, drift, or an older padding).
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

    // ── Crossover ──────────────────────────────────────────────────────────

    /// Find a hidden node with the same interface in both topologies
    /// (`num_inputs`/`num_outputs`); returns indices into each hidden-only list.
    pub(crate) fn find_matching_node(
        a: &Topology,
        b: &Topology,
        rng: &mut Rng,
    ) -> Option<(usize, usize)> {
        let ha: Vec<usize> = a
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();
        let hb: Vec<usize> = b
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();

        // Collect all matching pairs — only the structural interface matters;
        // finalize() handles wiring, so activations/combine ops may differ freely.
        let mut matches: Vec<(usize, usize)> = Vec::new();
        for (ai, &a_idx) in ha.iter().enumerate() {
            let an = &a.nodes[a_idx];
            for (bi, &b_idx) in hb.iter().enumerate() {
                let bn = &b.nodes[b_idx];
                if an.num_inputs == bn.num_inputs && an.num_outputs == bn.num_outputs {
                    matches.push((ai, bi));
                }
            }
        }

        if matches.is_empty() {
            None
        } else {
            Some(matches[rng.usize(0..matches.len())])
        }
    }

    /// Crossover: find a matching-node pivot (same port counts), swap everything
    /// that pivot onward, then finalize both. Returns true if a swap happened.
    pub fn cx_one_point(a: &mut Topology, b: &mut Topology, rng: &mut Rng) -> bool {
        Self::cx_one_point_with_report(a, b, rng).is_some()
    }

    /// [`Self::cx_one_point`] carrying the provenance the weights need: one entry per hidden node
    /// of the returned `a` — `None` when it kept its own gene, `Some(index)` naming the donor NODE
    pub fn cx_one_point_with_report(
        a: &mut Topology,
        b: &mut Topology,
        rng: &mut Rng,
    ) -> Option<CxReport> {
        let ha: Vec<usize> = a
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();
        let hb: Vec<usize> = b
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();

        if ha.is_empty() || hb.is_empty() {
            return None;
        }

        // Only crossover if a matching-node pivot exists — no random cuts
        if let Some((pivot_a, pivot_b)) = Self::find_matching_node(a, b, rng) {
            let swap_a = &ha[pivot_a..];
            let swap_b = &hb[pivot_b..];
            let len = swap_a.len().min(swap_b.len());
            for k in 0..len {
                let tmp = a.nodes[swap_a[k]].clone();
                a.nodes[swap_a[k]] = b.nodes[swap_b[k]].clone();
                b.nodes[swap_b[k]] = tmp;
            }
            a.renumber_ids();
            a.finalize();
            b.renumber_ids();
            b.finalize();
            let mut moved = vec![None; ha.len()];
            let mut moved_b = vec![None; hb.len()];
            for offset in 0..len {
                moved[pivot_a + offset] = Some(hb[pivot_b + offset]);
                moved_b[pivot_b + offset] = Some(ha[pivot_a + offset]);
            }
            debug!(
                "cx_one_point: pivot hidden[{}] <-> hidden[{}], swapped {} nodes",
                pivot_a, pivot_b, len
            );
            return Some(CxReport {
                swaps: len,
                pairs: ha.len(),
                moved,
                moved_b,
            });
        }
        debug!("cx_one_point: no matching node found, skipping");
        None
    }

    /// Crossover: the same matching-pivot gate as [`Self::cx_one_point_with_report`], but each
    /// child takes the donor's WHOLE hidden tail instead of a same-length slice, so its node
    /// count may differ from both parents'. The pair CONSERVES the parents' total
    /// (`child + sibling == a + b`), and the run's own `min/max_hidden_num_nodes` are enforced
    /// before either topology is touched: a cut that cannot land inside those bounds is declined,
    /// never clamped after the fact.
    pub fn cx_one_point_tail(a: &mut Topology, b: &mut Topology, rng: &mut Rng) -> bool {
        Self::cx_one_point_tail_with_report(a, b, rng).is_some()
    }

    /// [`Self::cx_one_point_tail`] carrying the provenance the weights need: one entry per hidden
    /// node of each child. `moved` names nodes of `b`, `moved_b` names nodes of `a` — the same
    /// convention as the equal-length cut, so `provenance_transplant_map` needs no special case.
    pub fn cx_one_point_tail_with_report(
        a: &mut Topology,
        b: &mut Topology,
        rng: &mut Rng,
    ) -> Option<CxReport> {
        let ha: Vec<usize> = a
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();
        let hb: Vec<usize> = b
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();

        if ha.is_empty() || hb.is_empty() {
            return None;
        }

        let (pivot_a, pivot_b) = Self::find_matching_node(a, b, rng)?;

        // Both directions are sized BEFORE either topology is written. The cap trims the donor
        // tail so the kept prefix + spliced tail still fits; a floor breach declines the cut.
        let opts = a.options.clone();
        let min_h = opts.min_hidden_num_nodes;
        let max_h = opts.max_hidden_num_nodes.max(min_h);
        let len_b = (hb.len() - pivot_b).min(max_h.saturating_sub(pivot_a));
        let len_a = (ha.len() - pivot_a).min(max_h.saturating_sub(pivot_b));
        if len_b == 0 || len_a == 0 || pivot_a + len_b < min_h || pivot_b + len_a < min_h {
            debug!(
                "cx_one_point_tail: pivot hidden[{}] <-> hidden[{}] falls outside {}..={}, declining",
                pivot_a, pivot_b, min_h, max_h
            );
            return None;
        }

        // Snapshot both tails — genes AND their pre-splice indices — before either side is
        // rewritten: `moved` must name the OTHER parent's NETWORK node, as the equal cut does.
        let donor_tail: Vec<Node> = hb[pivot_b..pivot_b + len_b]
            .iter()
            .map(|&i| b.nodes[i].clone())
            .collect();
        let donor_slots: Vec<usize> = hb[pivot_b..pivot_b + len_b].to_vec();
        let back_tail: Vec<Node> = ha[pivot_a..pivot_a + len_a]
            .iter()
            .map(|&i| a.nodes[i].clone())
            .collect();
        let back_slots: Vec<usize> = ha[pivot_a..pivot_a + len_a].to_vec();

        Self::replace_hidden_tail(a, &ha, pivot_a, &donor_tail);
        a.renumber_ids();
        a.finalize();
        Self::replace_hidden_tail(b, &hb, pivot_b, &back_tail);
        b.renumber_ids();
        b.finalize();

        let mut moved = vec![None; pivot_a + len_b];
        let mut moved_b = vec![None; pivot_b + len_a];
        for (k, &slot) in donor_slots.iter().enumerate() {
            moved[pivot_a + k] = Some(slot);
        }
        for (k, &slot) in back_slots.iter().enumerate() {
            moved_b[pivot_b + k] = Some(slot);
        }

        debug!(
            "cx_one_point_tail: pivot hidden[{}] <-> hidden[{}], swapped tails {} / {}",
            pivot_a, pivot_b, len_b, len_a
        );
        Some(CxReport {
            swaps: len_b,
            pairs: moved.len(),
            moved,
            moved_b,
        })
    }

    /// Replace every hidden node of `topo` from `pivot` onward with `tail`, leaving Input/Output
    /// where they are. `hidden` is the PRE-splice index list, so `hidden[pivot]` is still the
    /// insert point after the dropped nodes are removed (everything before it is kept, in order).
    pub(crate) fn replace_hidden_tail(
        topo: &mut Topology,
        hidden: &[usize],
        pivot: usize,
        tail: &[Node],
    ) {
        let start = hidden[pivot];
        let mut ordinal = 0usize;
        topo.nodes.retain(|node| {
            if node.kind == NodeKind::Hidden {
                ordinal += 1;
                ordinal <= pivot
            } else {
                true
            }
        });
        topo.nodes.splice(start..start, tail.iter().cloned());
    }

    /// Uniform crossover: per-node independent swap, requiring equal hidden counts.
    pub fn cx_uniform(
        a: &mut Topology,
        b: &mut Topology,
        swap_prob: f32,
        rng: &mut Rng,
    ) -> Option<CxReport> {
        let ha: Vec<usize> = a
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();
        let hb: Vec<usize> = b
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.kind == NodeKind::Hidden)
            .map(|(i, _)| i)
            .collect();

        // Same-length requirement for per-node alignment
        if ha.len() != hb.len() || ha.is_empty() {
            debug!(
                "cx_uniform: hidden node count mismatch ({} vs {}), skipping",
                ha.len(),
                hb.len()
            );
            return None;
        }

        let mut swaps = 0usize;
        let mut moved = vec![None; ha.len()];
        let mut moved_b = vec![None; hb.len()];
        for (slot, (&ai, &bi)) in ha.iter().zip(hb.iter()).enumerate() {
            if rng.f32() < swap_prob {
                std::mem::swap(&mut a.nodes[ai], &mut b.nodes[bi]);
                moved[slot] = Some(bi);
                swaps += 1;
            } else {
                // No coin: the reciprocal child took THIS parent's node,
                // provenance names the donor
                moved_b[slot] = Some(ai);
            }
        }

        if swaps == 0 {
            return None;
        }
        a.renumber_ids();
        a.finalize();
        b.renumber_ids();
        b.finalize();
        debug!("cx_uniform: swapped {swaps}/{} hidden nodes", ha.len());
        Some(CxReport {
            swaps,
            pairs: ha.len(),
            moved,
            moved_b,
        })
    }
}
