    use super::*;
    use crate::graph::node::NodeBodyGene;
    use proptest::prelude::*;

    /// Valid random `TopologyOptions`: non-zero dims and non-inverted ranges —
    /// exactly what `validate()` rejects is what we never generate.
    pub(crate) fn topology_options_strategy() -> impl Strategy<Value = TopologyOptions> {
        (
            0usize..10_000, //  seed
            1usize..4,      //  min inputs per node
            1usize..4,      //  min outputs per node
            1usize..8,      // input_dim
            1usize..8,      // output_dim
        )
            .prop_map(
                |(seed, min_in, min_out, input_dim, output_dim)| TopologyOptions {
                    unique_source_per_target: true,
                    input_reach: 1.0,
                    min_input_reach: 1.0,
                    max_input_reach: 1.0,
                    topology_seed: seed,
                    min_hidden_num_nodes: 2,
                    max_hidden_num_nodes: 6,
                    min_hidden_inputs_per_node: min_in,
                    max_hidden_inputs_per_node: min_in + 3,
                    min_hidden_outputs_per_node: min_out,
                    max_hidden_outputs_per_node: min_out + 3,
                    input_dim: Some(input_dim),
                    output_dim: Some(output_dim),
                    dropout_prob: 0.0,
                    recur: false,
                    feature_split: None,
                    weight_seed: None,
                    seq_len: None,
                    embedding_dim: None,
                },
            )
    }

    /// A random graph: input + 0..5 hidden + output, fully wired through the standard
    /// pipeline (`refresh_labels` + `finalize`, which auto-de-orphans).
    pub(crate) fn topology_strategy() -> impl Strategy<Value = Topology> {
        (topology_options_strategy(), 0usize..6).prop_map(|(opts, n_hidden)| {
            let mut graph = Topology::new(0, Some(opts));
            graph.nodes.push(Node::new_input(0, 2));
            for i in 0..n_hidden {
                let span_in = opts.max_hidden_inputs_per_node - opts.min_hidden_inputs_per_node + 1;
                let span_out =
                    opts.max_hidden_outputs_per_node - opts.min_hidden_outputs_per_node + 1;
                let ins = opts.min_hidden_inputs_per_node + (i * 7) % span_in;
                let outs = opts.min_hidden_outputs_per_node + (i * 3) % span_out;
                graph.nodes.push(Node::new_hidden(i + 1, ins, outs));
            }
            graph.nodes.push(Node::new_output(n_hidden + 1, 1, 1));
            graph.refresh_labels();
            graph.finalize();
            graph
        })
    }

    // ── body-specific regimes ─────────────────────────────────────────────────

    /// Body genes are NOT mixed into [`topology_options_strategy`]: attention needs a
    /// time axis and an even head slice, embedding needs ids, and an arbitrary mix would
    /// mostly generate invalid pairs. Each regime gets its own generator instead, so a
    /// failure names the body it belongs to.

    /// Legal attention options: a time axis is always present, no embedding.
    pub(crate) fn attn_options_strategy() -> impl Strategy<Value = TopologyOptions> {
        (topology_options_strategy(), 2usize..=16).prop_map(|(mut opts, seq_len)| {
            opts.seq_len = Some(seq_len);
            opts.embedding_dim = None;
            opts
        })
    }

    /// Legal embedding options: a table width and `V -> V`, no time axis (attention is
    /// a separate regime; [`combined_nlp_options_strategy`] is the NLP default).
    pub(crate) fn embedding_options_strategy() -> impl Strategy<Value = TopologyOptions> {
        (topology_options_strategy(), 1usize..=16).prop_map(|(mut opts, dim)| {
            opts.embedding_dim = Some(dim);
            opts.seq_len = None;
            opts.output_dim = opts.input_dim;
            opts
        })
    }

    /// The default NLP shape: embedding Input + attention hidden nodes + `V -> V`.
    pub(crate) fn combined_nlp_options_strategy() -> impl Strategy<Value = TopologyOptions> {
        (attn_options_strategy(), 1usize..=16).prop_map(|(mut opts, dim)| {
            opts.embedding_dim = Some(dim);
            opts.output_dim = opts.input_dim;
            opts
        })
    }

    /// A graph whose hidden nodes are ALL attention, with widths that genuinely split
    /// their head count (an even slice per head), so `repair_bodies` cannot silently
    /// turn them dense.
    fn attn_graph(opts: TopologyOptions, genes: &[(usize, usize)]) -> Topology {
        let mut graph = Topology::new(0, Some(opts));
        graph.nodes.push(Node::new_input(0, 2));
        for (i, (heads, slice)) in genes.iter().enumerate() {
            let mut node = Node::new_hidden(i + 1, 1, 1);
            node.hidden_dim = Some(heads * 2 * slice);
            node.body = NodeBodyGene::Attn { heads: *heads };
            graph.nodes.push(node);
        }
        graph.nodes.push(Node::new_output(genes.len() + 1, 1, 1));
        graph.refresh_labels();
        graph.finalize();
        graph
    }

    /// Attention topology: 1..=3 hidden nodes, each with a head count and slice that
    /// produce a legal width. `seq_len` is always set.
    pub(crate) fn attn_topology_strategy() -> impl Strategy<Value = Topology> {
        (
            attn_options_strategy(),
            prop::collection::vec((1usize..=4, 1usize..=4), 1..=3),
        )
            .prop_map(|(opts, genes)| attn_graph(opts, &genes))
    }

    /// Embedding topology: 0..=3 dense hidden nodes behind an embedding Input.
    pub(crate) fn embedding_topology_strategy() -> impl Strategy<Value = Topology> {
        (embedding_options_strategy(), 0usize..=3).prop_map(|(opts, n_hidden)| {
            let mut graph = Topology::new(0, Some(opts));
            graph.nodes.push(Node::new_input(0, 2));
            for i in 0..n_hidden {
                graph.nodes.push(Node::new_hidden(i + 1, 1, 1));
            }
            graph.nodes.push(Node::new_output(n_hidden + 1, 1, 1));
            graph.refresh_labels();
            graph.finalize();
            graph
        })
    }

    /// The combined NLP topology: embedding Input + attention hidden nodes.
    pub(crate) fn combined_nlp_topology_strategy() -> impl Strategy<Value = Topology> {
        (
            combined_nlp_options_strategy(),
            prop::collection::vec((1usize..=4, 1usize..=4), 1..=3),
        )
            .prop_map(|(opts, genes)| attn_graph(opts, &genes))
    }
