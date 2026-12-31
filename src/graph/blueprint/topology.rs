//! The graph blueprint — pure topology data, no tensors.

use fastrand::Rng;
use serde::{Deserialize, Serialize};

use crate::graph::node::Node;

pub use crate::graph::node::CombineOp;

// ── KindCounts — node-role histogram ──────────────────────────────────────

/// Node counts by kind — the return type of [`Topology::kind_counts`]:
/// no more guessing the order of a bare `(usize, usize, usize)` tuple.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KindCounts {
    /// Input-node count.
    pub input: usize,
    /// Hidden-node count.
    pub hidden: usize,
    /// Output-node count.
    pub output: usize,
}

/// Knobs for building a graph: dims, RNG seed, combine op, ranges. Serialized
/// every topology, so a saved graph is self-describing for `Network::build`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
// ── TopologyOptions — the blueprint template ──────────────────────────────

/// Knobs for building a graph (see the module docs).
pub struct TopologyOptions {
    /// RNG seed — same seed => same random graph.
    pub topology_seed: usize,
    /// Seed the network's INITIAL WEIGHTS are drawn from, when it must differ from `topology_seed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_seed: Option<usize>,
    /// Min hidden nodes per individual (sampled by engine).
    pub min_hidden_num_nodes: usize,
    /// Max hidden nodes per individual (sampled by engine).
    pub max_hidden_num_nodes: usize,
    /// Each random hidden node gets at least this many inputs.
    pub min_hidden_inputs_per_node: usize,
    /// Each random hidden node gets at most this many inputs.
    pub max_hidden_inputs_per_node: usize,
    /// Each random hidden node gets at least this many outputs.
    pub min_hidden_outputs_per_node: usize,
    /// Each random hidden node gets at most this many outputs.
    pub max_hidden_outputs_per_node: usize,
    /// Feature dimension of the network input tensor. `None` = infer
    /// dataset at run start (the engine fills it in and validates
    pub input_dim: Option<usize>,
    /// Output dimension of the network (set on the Output node's layer).
    /// `None` = infer from the dataset at run start.
    pub output_dim: Option<usize>,
    /// RECURRENCE: every HIDDEN node whose own layer input width equals its output width feeds
    /// its PRE-activation back through its OWN layer once (shared weights, no new parameters).
    /// A hidden node's input width is the max output width of its wired sources (or the graph's
    /// effective hidden width when it has none), so mixed-width sources loop only when that max
    /// equals the node's own output width. A net whose input width also equals its output width
    /// sweeps the whole graph twice, unless the input is an embedding table (its first layer
    /// reads token ids, so float feedback cannot enter it). The build gates each loop on the
    /// node's dims, so a `784 → 10` net still loops its `64 → 64` hidden nodes; the gene is
    /// carried in the blueprint so a newborn inherits it, a crossover child can drift it, and a
    /// replay rebuilds the same net. `true` (the default) is the loop; `false` is the ordinary
    /// single pass.
    #[serde(default)]
    pub recur: bool,
    /// Dropout probability the engine used when building this topology's network —
    /// part of the blueprint so replays don't diverge; defaults to 0.0.
    #[serde(default)]
    pub dropout_prob: f32,
    /// How much of the RAW input the hidden layer may read directly. `1.0` gives the Input node one
    /// port per hidden node, so every node may touch the pixels (the historical wiring); a lower
    /// value hands out proportionally fewer ports, and the sockets it cannot cover must be fed by
    /// other hidden nodes — depth instead of width-at-the-input. Drawn per net from
    /// [`Self::min_input_reach`]..=[`Self::max_input_reach`].
    #[serde(default = "default_input_reach")]
    pub input_reach: f32,
    /// Lower bound of the per-net `input_reach` draw.
    #[serde(default = "default_input_reach")]
    pub min_input_reach: f32,
    /// Upper bound of the per-net `input_reach` draw.
    #[serde(default = "default_input_reach")]
    pub max_input_reach: f32,
    /// At most ONE wire per (source node, target node) pair, for EVERY kind: Input→hidden as much
    /// as hidden→hidden and hidden→Output. A second wire from the same node carries the same
    /// signal — only its per-port activation differs — so it inflates fan-in, params and the edge
    /// list without adding information. On by default; `false` restores the wiring where an
    /// orphan socket could pick a source that already fed it.
    #[serde(default = "default_true")]
    pub unique_source_per_target: bool,
    /// Feature-split policy this blueprint's Input ports were drawn under — part of the topology,
    /// not the run, so a newborn's policy travels with its blueprint and a population can hold
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_split: Option<FeatureSplitPolicy>,
    /// Token length a sequence model's FIXED TABLES are built for: the rope row
    /// count and the causal mask. `None` on every tabular/RL run.
    ///
    /// eli5: a node does not know how long the batch's time axis is, so this is the
    /// only way the builder can size those tables — and it is a hard limit, not a
    /// hint: a net built for 64 must reject a 128-token batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq_len: Option<usize>,
    /// EMBEDDING FRONT-END: when set, every Input node becomes a lookup table of
    /// `[input_dim, embedding_dim]` that reads token IDS instead of a one-hot.
    ///
    /// eli5: `input_dim` is then the VOCABULARY (`V`), and this number is how wide
    /// one token's vector is. `None` is the historical one-hot `Linear(V → hidden)`,
    /// so a run that does not ask for it serialises exactly as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_dim: Option<usize>,
    /// RESIDUAL FFN: an attention body becomes a whole transformer block —
    /// `x + attn(x)`, then `x + swiglu(x)` with an inner width of ~8/3·d.
    ///
    /// eli5: an attention node alone has no MLP, so an attn-only net never spends
    /// parameters on per-token features and has no identity path through a node.
    /// This adds both (the MiniMind/PyTorch block's shape), and it is off by
    /// default so an existing blueprint rebuilds byte-identically.
    #[serde(default, skip_serializing_if = "is_false")]
    pub attn_ffn: bool,
}

/// Serde helper: keep `false` out of the JSON, so old blueprints hash the same.
fn is_false(value: &bool) -> bool {
    !*value
}

// `dropout_prob: f32` isn't `Eq`/`Hash`, so these are manual: every other field compares normally,
// dropout by bit pattern.
impl PartialEq for TopologyOptions {
    fn eq(&self, other: &Self) -> bool {
        self.topology_seed == other.topology_seed
            && self.min_hidden_num_nodes == other.min_hidden_num_nodes
            && self.max_hidden_num_nodes == other.max_hidden_num_nodes
            && self.min_hidden_inputs_per_node == other.min_hidden_inputs_per_node
            && self.max_hidden_inputs_per_node == other.max_hidden_inputs_per_node
            && self.min_hidden_outputs_per_node == other.min_hidden_outputs_per_node
            && self.max_hidden_outputs_per_node == other.max_hidden_outputs_per_node
            && self.input_dim == other.input_dim
            && self.output_dim == other.output_dim
            && self.dropout_prob.to_bits() == other.dropout_prob.to_bits()
            && self.recur == other.recur
            && self.input_reach.to_bits() == other.input_reach.to_bits()
            && self.min_input_reach.to_bits() == other.min_input_reach.to_bits()
            && self.max_input_reach.to_bits() == other.max_input_reach.to_bits()
            && self.unique_source_per_target == other.unique_source_per_target
            && self.feature_split == other.feature_split
            && self.seq_len == other.seq_len
            && self.embedding_dim == other.embedding_dim
            && self.attn_ffn == other.attn_ffn
    }
}

impl Eq for TopologyOptions {}

impl std::hash::Hash for TopologyOptions {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.topology_seed.hash(state);
        self.min_hidden_num_nodes.hash(state);
        self.max_hidden_num_nodes.hash(state);
        self.min_hidden_inputs_per_node.hash(state);
        self.max_hidden_inputs_per_node.hash(state);
        self.min_hidden_outputs_per_node.hash(state);
        self.max_hidden_outputs_per_node.hash(state);
        self.input_dim.hash(state);
        self.output_dim.hash(state);
        self.dropout_prob.to_bits().hash(state);
        self.recur.hash(state);
        self.input_reach.to_bits().hash(state);
        self.min_input_reach.to_bits().hash(state);
        self.max_input_reach.to_bits().hash(state);
        self.unique_source_per_target.hash(state);
        self.feature_split.hash(state);
        self.seq_len.hash(state);
        self.embedding_dim.hash(state);
        self.attn_ffn.hash(state);
    }
}

/// How a topology draws the Input node's per-port feature masks — the feature split.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureSplitPolicy {
    /// **Exclusive** — every feature lands in exactly one port (a true partition): drawn as "each
    /// feature picks one random port".
    Exclusive,
    /// **Random** — every port flips an independent `p = 0.5` coin per feature. Fresh draws repair
    /// any feature that no port picked, so every input is seen at least once; overlap is allowed.
    Random,
    /// **Chunks** — the features are split into balanced, contiguous, ordered blocks: port 0 owns
    /// the first block, port 1 the next, and so on. Earlier ports take any remainder.
    Chunks,
    /// **Crossover** — the rows were RECOMBINED from two parents, so they are neither a fresh
    /// partition (`Exclusive`) nor a fresh coin flip (`Random`): a per-port mix of two partitions.
    #[serde(rename = "crossover", alias = "inherited")]
    Crossover,
}

impl FeatureSplitPolicy {
    /// Whether a run's pool may DRAW this policy for a newborn. `Crossover` describes provenance,
    /// so it can only arrive through crossover.
    pub fn is_drawable(self) -> bool {
        !matches!(self, FeatureSplitPolicy::Crossover)
    }
}

/// Whether `rows` PARTITION the input: every feature belongs to exactly one port.
pub(crate) fn split_rows_are_partition(rows: &[Vec<u8>], input_dim: usize) -> bool {
    (0..input_dim).all(|feat| {
        rows.iter()
            .filter(|row| row.get(feat).copied().unwrap_or(0) != 0)
            .count()
            == 1
    })
}

/// Whether `rows` are ordered, contiguous CHUNKS: a partition whose non-empty rows each own a
/// contiguous run of feature indices, in strictly increasing port order.
pub(crate) fn split_rows_are_chunks(rows: &[Vec<u8>], input_dim: usize) -> bool {
    if !split_rows_are_partition(rows, input_dim) {
        return false;
    }
    let mut next = 0usize;
    for row in rows {
        let owned: Vec<usize> = row
            .iter()
            .enumerate()
            .filter_map(|(feat, bit)| (*bit != 0).then_some(feat))
            .collect();
        if owned.is_empty() {
            continue;
        }
        if owned[0] < next || owned.windows(2).any(|pair| pair[1] != pair[0] + 1) {
            return false;
        }
        next = owned[owned.len() - 1] + 1;
    }
    true
}

/// `1.0` — the historical wiring: one Input port per hidden node, every node may read the input.
/// Also the serde default, so a record written before the knob replays unchanged.
fn default_input_reach() -> f32 {
    1.0
}

/// `true` — one wire per (source node, target node) pair.
fn default_true() -> bool {
    true
}

impl TopologyOptions {
    /// Draw this net's `input_reach` from its own range — the wiring gene, sampled per individual
    /// the way a hidden width is, so one population can hold shallow readers of the input and
    /// genuinely deep nets at the same time.
    pub fn draw_input_reach(&self, rng: &mut Rng) -> f32 {
        let lo = self.min_input_reach.clamp(0.0, 1.0);
        let hi = self.max_input_reach.clamp(0.0, 1.0);
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        if hi <= lo {
            lo
        } else {
            lo + rng.f32() * (hi - lo)
        }
    }
}

impl Default for TopologyOptions {
    fn default() -> Self {
        TopologyOptions {
            topology_seed: 55,
            min_hidden_num_nodes: 2,
            // The cartpole reference's caps, promoted to the engine defaults: the mins stay at 2
            // bare chain still exists) and the maxes allow a genuinely wide net, which is what
            max_hidden_num_nodes: 15,
            min_hidden_inputs_per_node: 2,
            max_hidden_inputs_per_node: 15,
            min_hidden_outputs_per_node: 2,
            max_hidden_outputs_per_node: 15,
            input_dim: None,
            output_dim: None,
            // `0.25` — the cartpole reference's dropout, promoted to the engine default.
            dropout_prob: 0.25,
            // On by default: the loop shares one set of weights, so a `64 → 64` hidden node
            // buys a second step for free — and drift can hand the gene to either allele.
            recur: true,
            input_reach: 1.0,
            min_input_reach: 1.0,
            max_input_reach: 1.0,
            unique_source_per_target: true,
            feature_split: None,
            weight_seed: None,
            seq_len: None,
            embedding_dim: None,
            // Off: every existing blueprint must rebuild exactly as it did.
            attn_ffn: false,
        }
    }
}

// ── Port & Connection — wiring primitives ─────────────────────────────────

/// A port is a "socket" on a node: a destination (input port) or a source (output
/// port). **All of a node's output ports emit the same tensor** — index is bookkeeping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Port {
    pub node: usize,  //  which node
    pub index: usize, //  which socket on that node
}

/// A directed wire from one node's output port to another node's input port, e.g.
/// `n1_o0 -> n2_i0`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Connection {
    /// Wire source (output port).
    pub from: Port,
    /// Wire destination (input port).
    pub to: Port,
}

impl Connection {
    /// Source port label, e.g. `"n0_o0"`.
    pub fn from_label(&self) -> String {
        format!("n{}_o{}", self.from.node, self.from.index)
    }

    /// Destination port label, e.g. `"n1_i0"`.
    pub fn to_label(&self) -> String {
        format!("n{}_i{}", self.to.node, self.to.index)
    }
}

// ── graph diagnostics ─────────────────────────────────────────────────
// Free functions live in `crate::utils::graph_utils`; methods delegate to them.

/// What one crossover operator actually exchanged — the operator's own answer, carried so the birth
/// can say how much of the child came from the other parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CxReport {
    /// Genes taken from the other parent.
    pub swaps: usize,
    /// Genes the operator compared (the denominator of `3/6`).
    pub pairs: usize,
    /// PROVENANCE, one slot per HIDDEN node in child order: `Some(i)` = this gene came from node
    /// `i` of the other parent, `None` = it stayed with the kept parent.
    pub moved: Vec<Option<usize>>,
    /// The MIRROR of [`Self::moved`] for the reciprocal child (`b` after the cut): `Some(i)` =
    /// slot came from node `i` of `a`, `None` = it stayed with `b`.
    pub moved_b: Vec<Option<usize>>,
}

impl CxReport {
    /// `3/6` — the spelling the log line, the origin cell and the lineage string use.
    pub fn label(&self) -> String {
        format!("{}/{}", self.swaps, self.pairs)
    }

    /// Re-derive `swaps`/`pairs` from [`Self::moved`] after the report is handed to the OTHER
    /// reciprocal. With unequal tails the two children have different genomes, so the two scalars
    /// cannot be carried across the flip; from provenance they can (`swaps` = slots that name a
    /// donor, `pairs` = the child's hidden-node count).
    pub fn recount(&mut self) {
        self.swaps = self.moved.iter().filter(|slot| slot.is_some()).count();
        self.pairs = self.moved.len();
    }
}

/// The blueprint of a gras network: pure data, no tensors — **who exists**
/// (`nodes`) and **who feeds whom** (`connections`). Inert until validated/built.
#[derive(Clone, Debug, PartialEq)]
// ── Topology — the graph blueprint ───────────────────────────────────────

/// The blueprint of a gras network: pure data, no tensors.
pub struct Topology {
    /// Instance id (used to name `Network`s uniquely).
    pub id: usize,
    /// Nodes, ids contiguous `0..n`.
    pub nodes: Vec<Node>,
    /// Dims, RNG seed, combine op.
    pub options: TopologyOptions,
    pub(crate) graph_inputs: Vec<String>,
    pub(crate) graph_outputs: Vec<String>,
    /// Wires from output ports to input ports.
    pub connections: Vec<Connection>,
    pub(crate) rng: Rng,
}

impl Topology {
    // ── Creation ─────────────────────────────────────────────────────────────

    /// Create an empty graph; `None` uses the default options. Add nodes
    /// [`Node`] constructors + `graph.nodes.push(...)`.
    pub fn new(id: usize, options: Option<TopologyOptions>) -> Topology {
        // Create a new graph with the given id and options, or default options if None
        let opts = options.unwrap_or_default();
        Topology {
            id,
            nodes: Vec::new(),
            options: opts,
            graph_inputs: Vec::new(),
            graph_outputs: Vec::new(),
            connections: Vec::new(),
            rng: Rng::with_seed(opts.topology_seed as u64),
        }
    }

    /// Assign every hidden node a random activation from `pool` (Input/Output stay
    /// `Identity`). Refresh the port labels (`n1_i0`, `n2_o3`, …) for printing.
    pub fn renumber_ids(&mut self) {
        for (i, node) in self.nodes.iter_mut().enumerate() {
            node.id = i;
        }
    }

    ///   num_inputs  labels to graph_inputs  -> "n{i}_i0", "n{i}_i1", ...
    ///   num_outputs labels to graph_outputs -> "n{i}_o0", "n{i}_o1", ...
    pub fn refresh_labels(&mut self) {
        self.graph_inputs.clear();
        self.graph_outputs.clear();

        for node in &self.nodes {
            for i in 0..node.num_inputs {
                self.graph_inputs.push(format!("n{}_i{}", node.id, i));
            }
            for i in 0..node.num_outputs {
                self.graph_outputs.push(format!("n{}_o{}", node.id, i));
            }
        }
    }

    /// Serialize the whole blueprint (options, nodes, labels, connections) to JSON
    /// (see [`crate::spec::Spec`]); the RNG is not stored.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserialize a blueprint from JSON (see `to_json`). The RNG is re-seeded
    /// `options.topology_seed`, so loaded graphs wire identically; weights are fresh.
    pub fn from_json(s: &str) -> Result<Topology, serde_json::Error> {
        let mut topo: Topology = serde_json::from_str(s)?;
        // Every loaded net (live, tombstone, resumed or imported) passes through here:
        // the one place that can promise a reader "policy present ⇔ rows present".
        topo.reconcile_split_policy();
        // A recorded graph may hold two wires from one node into the same later node.
        topo.dedup_source_targets();
        Ok(topo)
    }
}

/// Test-only proptest strategies, shared across the crate's test modules
/// (topology's own tests and the serialization tests in [`crate::spec`]).
/// Default step between sampled hidden widths.
pub const DEFAULT_HIDDEN_DIM_STRIDE: usize = 16;

/// Default hidden-width sampling range: the cartpole reference's `16..=64`,
/// stride [`RaceConfig::defaults`] pins.
pub const DEFAULT_HIDDEN_POOL: std::ops::RangeInclusive<usize> = 16..=64;

/// Default chance that ONE inherited drift slot moves on a crossover child (`set_topology_drift`):
/// a mask bit flips; a hidden node's activation / combine / standardize / width is re-drawn; a port
/// activation moves; the wiring gene (`input_reach`) is re-drawn and its wires re-derived; or the
/// dropout rate is re-drawn under the run's cap.
pub const DEFAULT_TOPOLOGY_DRIFT: f32 = 0.1;

/// Parse a recorded (or user-given) feature-split spelling: `"random"`, `"exclusive"`,
/// `"chunks"`, `"crossover"` (with `"inherited"` kept for old records), or the `"split_*"` wire
/// form `engine.json` records.
pub(crate) fn parse_feature_split_wire(raw: &str) -> Option<FeatureSplitPolicy> {
    let raw = raw.to_ascii_lowercase();
    if raw.contains("crossover") || raw.contains("inherited") {
        Some(FeatureSplitPolicy::Crossover)
    } else if raw.contains("chunks") {
        Some(FeatureSplitPolicy::Chunks)
    } else if raw.contains("exclusive") {
        Some(FeatureSplitPolicy::Exclusive)
    } else if raw.contains("random") {
        Some(FeatureSplitPolicy::Random)
    } else {
        None
    }
}

/// One POOL entry: `Some(None)` is the full-vector policy (no split), `Some(Some(_))` a drawable
/// policy, `None` an unknown spelling. `none`/`off` stay accepted for old run records; new records
/// spell the no-split choice `full`.
pub(crate) fn parse_feature_split_pool_entry(raw: &str) -> Option<Option<FeatureSplitPolicy>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "full" | "none" | "off" | "split_full" | "split_none" => Some(None),
        "exclusive" | "split_exclusive" => Some(Some(FeatureSplitPolicy::Exclusive)),
        "random" | "split_random" => Some(Some(FeatureSplitPolicy::Random)),
        "chunks" | "split_chunks" => Some(Some(FeatureSplitPolicy::Chunks)),
        _ => None,
    }
}

#[cfg(test)]
#[path = "test_strategies.rs"]
pub(crate) mod test_strategies;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[cfg(test)]
#[path = "finalize_order_tests.rs"]
mod finalize_order_tests;

#[cfg(test)]
#[path = "fanout_bounds_tests.rs"]
mod fanout_bounds_tests;
