//! Builder setters for the search space: op pools, dims, drift and the feature split.

use super::RaceConfigBuilder;
use crate::engine::config::DEFAULT_TOPOLOGY_DRIFT;
use crate::graph::topology::FeatureSplitPolicy;

impl RaceConfigBuilder {
    /// Dropout probability applied when building this run's networks (part
    /// `TopologyOptions`). TRAIN forwards
    pub fn set_topology_dropout_prob(mut self, p: f32) -> Self {
        self.cfg.topology.options.dropout_prob = p;
        self
    }

    // ── individual topology fields (direct, no need to build a full TopologyOptions)
    /// Set the min hidden nodes per individual.
    pub fn set_topology_min_hidden_num_nodes(mut self, n: usize) -> Self {
        self.cfg.topology.options.min_hidden_num_nodes = n;
        self
    }

    /// Set the max hidden nodes per individual.
    pub fn set_topology_max_hidden_num_nodes(mut self, n: usize) -> Self {
        self.cfg.topology.options.max_hidden_num_nodes = n;
        self
    }

    /// Set the min inputs per node.
    pub fn set_topology_min_inputs_per_node(mut self, n: usize) -> Self {
        self.cfg.topology.options.min_hidden_inputs_per_node = n;
        self
    }

    /// Set the max inputs per node.
    pub fn set_topology_max_inputs_per_node(mut self, n: usize) -> Self {
        self.cfg.topology.options.max_hidden_inputs_per_node = n;
        self
    }

    /// Set the min outputs per node.
    pub fn set_topology_min_outputs_per_node(mut self, n: usize) -> Self {
        self.cfg.topology.options.min_hidden_outputs_per_node = n;
        self
    }

    /// Set the max outputs per node.
    pub fn set_topology_max_outputs_per_node(mut self, n: usize) -> Self {
        self.cfg.topology.options.max_hidden_outputs_per_node = n;
        self
    }

    /// Sample each newborn's `input_reach` from `min..=max` (`0.0..=1.0`).
    ///
    /// `input_reach` is how much of the raw input the hidden layer may read directly: `1.0` sizes
    /// the Input node at one port per hidden node (every node may read the input, the historical
    /// wiring), lower values hand out fewer ports, so the sockets they cannot cover are fed by
    /// other hidden nodes — the net gets DEEPER instead of wider at its first layer. `1.0, 1.0`
    /// (the default) pins the historical wiring.
    pub fn set_topology_input_reach_range(mut self, min: f32, max: f32) -> Self {
        self.cfg.topology.options.min_input_reach = min.clamp(0.0, 1.0);
        self.cfg.topology.options.max_input_reach = max.clamp(0.0, 1.0);
        // The header's template must not keep a stale sampled value.
        self.cfg.topology.options.input_reach = min.clamp(0.0, 1.0);
        self
    }

    /// Keep at most ONE wire per (source node, target node) pair — `true` by default.
    ///
    /// The rule spans every kind: Input→hidden, hidden→hidden, and hidden→Output. With it on,
    /// `finalize` will not pick
    /// a source that already feeds the target, `validate` rejects a blueprint that does, and a
    /// loaded graph is repaired by one seeded random cull. `false` restores the older wiring.
    pub fn set_topology_unique_source_per_target(mut self, on: bool) -> Self {
        self.cfg.topology.options.unique_source_per_target = on;
        self
    }

    /// Set the input dimension.
    pub fn set_topology_input_dim(mut self, n: usize) -> Self {
        self.cfg.topology.options.input_dim = Some(n);
        self
    }

    /// Set the output dimension.
    pub fn set_topology_output_dim(mut self, n: usize) -> Self {
        self.cfg.topology.options.output_dim = Some(n);
        self
    }

    /// Set the hidden-dim sampling range.
    pub fn set_topology_hidden_dim_range(mut self, min: usize, max: usize) -> Self {
        self.cfg.topology.hidden_dim_pool = Some(min..=max);
        self
    }

    /// Set the hidden-dim stride.
    pub fn set_topology_hidden_dim_stride(mut self, n: usize) -> Self {
        self.cfg.topology.hidden_dim_stride = n;
        self
    }

    /// How a node merges its incoming wires (see [`crate::graph::node::CombineOp`]).
    pub fn set_topology_combine_op_pool<I, S>(mut self, pool: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.cfg.topology.combine_op_pool =
            pool.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }

    /// Per-node non-linearities (see [`crate::graph::node::Activation`]).
    /// Empty ⇒ the full default pool. Accepts owned or borrowed strings.
    pub fn set_topology_activation_pool<I, S>(mut self, pool: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.cfg.topology.activation_pool =
            pool.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }

    /// Per-node normalization ops (see [`crate::graph::node::StandardizeOp`]).
    /// Empty ⇒ the full default pool. Accepts owned or borrowed strings.
    pub fn set_topology_standardize_op_pool<I, S>(mut self, pool: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.cfg.topology.standardize_op_pool =
            pool.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }

    /// Enable the feature split and choose how the Input node's per-port masks are drawn.
    pub fn set_topology_feature_split(mut self, policy: FeatureSplitPolicy) -> Self {
        self.cfg.topology.feature_split_pool = vec![policy.to_string()];
        self
    }

    /// The pool a NEWBORN's split is drawn from, in draw order — `["full", "random", "exclusive", "chunks"]`
    /// gives every policy a chance, `["exclusive"]` pins one, `["full"]` turns the split off.
    pub fn set_topology_feature_split_pool<I, S>(mut self, pool: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.cfg.topology.feature_split_pool =
            pool.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }

    /// DRIFT on a crossover child's inherited genes (default `DEFAULT_TOPOLOGY_DRIFT`;
    /// `0.0` = exact inheritance).
    pub fn set_topology_drift(mut self, p: f32) -> Self {
        self.cfg.topology.drift_prob = if p.is_finite() {
            p.clamp(0.0, 1.0)
        } else {
            DEFAULT_TOPOLOGY_DRIFT
        };
        self
    }

    /// RNG seed the graph's structure is drawn from (`same seed ⇒ same blueprint`).
    pub fn set_topology_seed(mut self, seed: usize) -> Self {
        self.cfg.topology.options.topology_seed = seed;
        self
    }

    /// Seed the INITIAL WEIGHTS are drawn from when they must differ from the
    /// structure seed (`None`, the default, reuses [`Self::set_topology_seed`]).
    pub fn set_topology_weight_seed(mut self, seed: Option<usize>) -> Self {
        self.cfg.topology.options.weight_seed = seed;
        self
    }

    /// The BODY pool a hidden node's transform is drawn from: `linear` (the historical
    /// dense layer) and `attn` (multi-head self-attention over the time axis).
    ///
    /// Empty means `[linear]`, NOT "all" — attention is opt-in because it needs a
    /// `seq_len` to size its rope table and causal mask. Names are kept as written and
    /// checked by [`crate::engine::config::RaceConfig::validate_search_pools`], so a
    /// typo is a refusal with a label rather than a silent fallback.
    pub fn set_topology_body_pool<I, S>(mut self, pool: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.cfg.topology.body_pool = pool.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }

    /// Head counts an `attn` draw picks from (empty ⇒ the default pool). Only counts
    /// that divide the node's width with an even slice per head are searched; if none
    /// fit, the repair rule falls back, and an odd width stays dense.
    pub fn set_topology_heads_pool<I>(mut self, pool: I) -> Self
    where
        I: IntoIterator<Item = usize>,
    {
        self.cfg.topology.heads_pool = pool.into_iter().collect();
        self
    }

    /// Token length a sequence model's FIXED TABLES are built for: the rope row count
    /// and the causal mask (`None` on tabular/RL runs).
    ///
    /// This is a hard limit, not a hint: a net built for `T` rejects any other token
    /// length, so set it whenever `body_pool` may draw `attn`.
    pub fn set_topology_seq_len(mut self, seq_len: usize) -> Self {
        self.cfg.topology.options.seq_len = Some(seq_len);
        self
    }

    /// RESIDUAL FFN: make every attention body a whole transformer block —
    /// `x + attn(x)` then `x + swiglu(x)` (~8/3·d inner width).
    ///
    /// eli5: this is the MLP half and the identity paths a real block has. Off by
    /// default; only meaningful when `body_pool` may draw `attn`.
    pub fn set_topology_attn_ffn(mut self, enabled: bool) -> Self {
        self.cfg.topology.options.attn_ffn = enabled;
        self
    }

    /// RECURRENCE: feed each hidden node's pre-activation back through its own layer once
    /// (`true`, the default), and sweep the whole graph twice when input and output widths
    /// are equal. `false` is the ordinary single pass.
    pub fn set_topology_recur(mut self, on: bool) -> Self {
        self.cfg.topology.options.recur = on;
        self
    }

    /// EMBEDDING front-end: the Input node becomes a `[input_dim, dim]` lookup table
    /// that reads token IDS, so `input_dim` is the vocabulary size.
    ///
    /// Leave it unset for the historical one-hot `Linear(V → hidden)` input; a
    /// dataset must then hold ids (`[n, time]` Int64), not one-hot rows.
    pub fn set_topology_embedding_dim(mut self, dim: usize) -> Self {
        self.cfg.topology.options.embedding_dim = Some(dim);
        self
    }
}

#[cfg(test)]
mod tests {
    use crate::engine::config::RaceConfig;

    /// The sequence knobs are settable through the builder, so an example never has to
    /// reach into the finished `RaceConfig`.
    #[test]
    fn the_sequence_knobs_have_a_fluent_path() {
        let cfg = RaceConfig::builder()
            .set_topology_seq_len(64)
            .set_topology_recur(false)
            .set_topology_body_pool(["linear", "attn"])
            .set_topology_heads_pool([2, 4])
            .build();

        assert_eq!(cfg.topology.options.seq_len, Some(64));
        assert!(!cfg.topology.options.recur);
        assert_eq!(cfg.topology.body_pool, vec!["linear", "attn"]);
        assert_eq!(cfg.topology.heads_pool, vec![2, 4]);
    }

    /// The embedding knob travels on the topology options, so a founder and a
    /// replay read it from the same place.
    #[test]
    fn the_embedding_knob_has_a_fluent_path() {
        let cfg = RaceConfig::builder().set_topology_embedding_dim(32).build();
        assert_eq!(cfg.topology.options.embedding_dim, Some(32));
    }
}
