//! The NAME POOLS — the five `Vec<String>` config fields that resolve to typed search choices, read
//! through ONE interface.

use crate::graph::node::{Activation, CombineOp, NodeBodyGene, StandardizeOp};
use crate::graph::topology::FeatureSplitPolicy;

use crate::evolution::crossover::CrossoverOp;

use crate::engine::config::RaceConfig;

/// One name-addressed search pool: a list of typed strings plus the four facts needed to read them.
pub(crate) trait SearchPool {
    /// What one entry resolves
    type Choice;
    /// The config field and error label, spelled exactly (`"activation_pool"`).
    const LABEL: &'static str;
    /// Every spelling an entry may use, aliases included — the refusal message
    /// is built from this, so it cannot disagree with what users can retype.
    const ACCEPTED: &'static [&'static str];

    /// The raw strings as the user typed them.
    fn entries(cfg: &RaceConfig) -> &[String];
    /// What an EMPTY pool means (`empty ⇒
    fn default_choices() -> Vec<Self::Choice>;
    /// One entry → its choice; `None` = unknown spelling.
    fn parse(entry: &str) -> Option<Self::Choice>;
    /// The stable spelling written to `engine.json` / the log / the resume diff.
    fn wire(choice: &Self::Choice) -> String;
}

/// Resolve a pool: the configured entries parsed in order, or the default set when empty.
pub(crate) fn resolve<P: SearchPool>(cfg: &RaceConfig) -> Result<Vec<P::Choice>, String> {
    let entries = P::entries(cfg);
    if entries.is_empty() {
        return Ok(P::default_choices());
    }
    entries
        .iter()
        .map(|raw| {
            P::parse(raw).ok_or_else(|| {
                format!(
                    "{} {raw:?}: expected one of {}",
                    P::LABEL,
                    P::ACCEPTED.join(", ")
                )
            })
        })
        .collect()
}

/// The pool as wire names, in draw order — one spelling for the log, the `engine.json` record
/// the resume diff.
pub(crate) fn names<P: SearchPool>(cfg: &RaceConfig) -> Vec<String> {
    match resolve::<P>(cfg) {
        Ok(choices) => choices.iter().map(P::wire).collect(),
        Err(_) => P::entries(cfg).to_vec(),
    }
}

/// This pool's refusal, if it has one — the unit [`super::config::RaceConfig::validate_search_pools`]
/// joins over the five.
pub(crate) fn error<P: SearchPool>(cfg: &RaceConfig) -> Option<String> {
    resolve::<P>(cfg).err()
}

// ── The five pools ────────────────────────────────────────────────────────

/// `crossover_ops_pool` — the two-parent mixing methods a crossover attempt draws.
pub(crate) struct CrossoverOpsPool;

impl SearchPool for CrossoverOpsPool {
    type Choice = CrossoverOp;
    const LABEL: &'static str = "crossover_ops_pool";
    const ACCEPTED: &'static [&'static str] = &[
        "one-point",
        "onepoint",
        "uniform",
        "one-point-tail",
        "onepointtail",
        // Pre-2.5 spellings still parse; they are not listed, because the recorded form is
        // hyphenated and a new run should read one spelling.
    ];

    fn entries(cfg: &RaceConfig) -> &[String] {
        &cfg.evolution.crossover_ops_pool
    }
    fn default_choices() -> Vec<CrossoverOp> {
        // An empty pool draws from all three, `one_point_tail` included.
        // NOTE: this changes the stream of every run whose `engine.json` records an empty pool,
        // so runs recorded before the tail operator existed no longer replay birth-for-birth.
        vec![
            CrossoverOp::OnePoint,
            CrossoverOp::Uniform,
            CrossoverOp::OnePointTail,
        ]
    }
    fn parse(entry: &str) -> Option<CrossoverOp> {
        CrossoverOp::try_from(entry).ok()
    }
    fn wire(choice: &CrossoverOp) -> String {
        choice.to_string()
    }
}

/// `activation_pool` — the per-node non-linearities.
pub(crate) struct ActivationPool;

impl SearchPool for ActivationPool {
    type Choice = Activation;
    const LABEL: &'static str = "activation_pool";
    const ACCEPTED: &'static [&'static str] = &[
        "identity",
        "relu",
        "gelu",
        "silu",
        "selu",
        "tanh",
        "sigmoid",
        "mish",
        "leaky_relu",
        "elu",
        "gelu_tanh",
        "softplus",
        "hardswish",
        "hardsigmoid",
        "sin",
        "cos",
        "softmax",
        "log_softmax",
        "logsoftmax",
    ];

    fn entries(cfg: &RaceConfig) -> &[String] {
        &cfg.topology.activation_pool
    }
    fn default_choices() -> Vec<Activation> {
        crate::evolution::pools::all_activations()
    }
    fn parse(entry: &str) -> Option<Activation> {
        Activation::parse(entry)
    }
    fn wire(choice: &Activation) -> String {
        choice.to_string()
    }
}

/// `combine_op_pool` — how a hidden node mixes its inbound wires.
pub(crate) struct CombineOpPool;

impl SearchPool for CombineOpPool {
    type Choice = CombineOp;
    const LABEL: &'static str = "combine_op_pool";
    // Every operation the enum has: an EMPTY pool draws from all of them, and the message lists
    // what parses, so an explicit pool can name any subset back (`add`, `mean`, ...).
    const ACCEPTED: &'static [&'static str] = &[
        "add", "mean", "max", "min", "mul", "multiply", "sub", "subtract", "div", "divide",
    ];

    fn entries(cfg: &RaceConfig) -> &[String] {
        &cfg.topology.combine_op_pool
    }
    fn default_choices() -> Vec<CombineOp> {
        // ALL of them, not the conservative four: an empty pool means "no restriction".
        crate::evolution::pools::all_combine_ops()
    }
    fn parse(entry: &str) -> Option<CombineOp> {
        CombineOp::parse(entry)
    }
    fn wire(choice: &CombineOp) -> String {
        choice.to_string()
    }
}

/// `standardize_op_pool` — the per-node normalization ops.
pub(crate) struct StandardizePool;

impl SearchPool for StandardizePool {
    type Choice = StandardizeOp;
    const LABEL: &'static str = "standardize_op_pool";
    const ACCEPTED: &'static [&'static str] = &[
        "identity",
        "layernorm",
        "rmsnorm",
        "rms_norm",
        "instancenorm",
        "instance_norm",
        "groupnorm",
        "group_norm",
    ];

    fn entries(cfg: &RaceConfig) -> &[String] {
        &cfg.topology.standardize_op_pool
    }
    fn default_choices() -> Vec<StandardizeOp> {
        crate::evolution::pools::all_standardize_ops()
    }
    fn parse(entry: &str) -> Option<StandardizeOp> {
        StandardizeOp::try_from(entry).ok()
    }
    fn wire(choice: &StandardizeOp) -> String {
        choice.to_string()
    }
}

/// `body_pool` — a hidden node's transform. `Choice = true` means attention; the
/// head COUNT is a second gene (`heads_pool`), drawn only when this picks attention.
pub(crate) struct BodyPool;

impl SearchPool for BodyPool {
    type Choice = bool;
    const LABEL: &'static str = "body_pool";
    const ACCEPTED: &'static [&'static str] = &["linear", "dense", "attn", "attention", "mha"];

    fn entries(cfg: &RaceConfig) -> &[String] {
        &cfg.topology.body_pool
    }
    fn default_choices() -> Vec<bool> {
        // Linear only: attention must be ASKED for, so a run recorded before this pool
        // existed reproduces its population exactly.
        vec![false]
    }
    fn parse(entry: &str) -> Option<bool> {
        match entry {
            "linear" | "dense" | "none" => Some(false),
            "attn" | "attention" | "mha" => Some(true),
            _ => None,
        }
    }
    fn wire(choice: &bool) -> String {
        if *choice { "attn" } else { "linear" }.to_string()
    }
}

/// The refusal only the body pool can have: attention sizes its rope table and causal
/// mask from `seq_len`, so a pool that can draw it on a run without one is a config error
/// caught BEFORE a single net is built.
pub(crate) fn body_error(cfg: &RaceConfig) -> Option<String> {
    if let Some(err) = error::<BodyPool>(cfg) {
        return Some(err);
    }
    let pool = resolve::<BodyPool>(cfg).unwrap_or_default();
    let has_attn = pool.contains(&true);
    if has_attn && cfg.topology.options.seq_len.is_none() {
        return Some(
            "body_pool \"attn\": attention needs a time axis — set topology seq_len \
             (`--seq-len`) before putting it in the pool"
                .to_string(),
        );
    }
    None
}

/// The width promise an attention-ONLY pool makes: every hidden node attends.
///
/// eli5: the width repair turns an ODD width into `Linear` (rope cannot make an even
/// head slice), which silently breaks that promise. A FRESH run must therefore draw
/// only even widths. This is checked separately from [`body_error`] because a run
/// RECORDED before the promise existed may still carry odd widths in its search pool;
/// refusing those would make every old attn run unresumable. Resume keeps its old
/// behavior (odd draws fall back to linear); new runs get the refusal.
pub(crate) fn attn_width_error(cfg: &RaceConfig) -> Option<String> {
    let pool = resolve::<BodyPool>(cfg).unwrap_or_default();
    if !(pool.contains(&true) && !pool.contains(&false)) {
        return None;
    }
    let widths = cfg.topology.hidden_dim_pool.clone().unwrap_or(4..=8);
    let stride = cfg.topology.hidden_dim_stride.max(1);
    let mut width = *widths.start();
    while width <= *widths.end() {
        if width % 2 != 0 {
            return Some(format!(
                "body_pool \"attn\" is the only body, but hidden width {width} cannot split \
                 into an even head slice — every drawn width must be even, or keep \"linear\" \
                 in the pool"
            ));
        }
        width += stride;
    }
    None
}

/// Head counts from `heads_pool` that a node of `width` can build: the count must
/// divide the width and the per-head slice must be even for rope.
///
/// eli5: this is the TRANSFORMER's heads search filter — sample only from legal
/// counts instead of drawing an illegal one and repairing it afterwards.
pub(crate) fn legal_heads(width: usize, heads_pool: &[usize]) -> Vec<usize> {
    if width == 0 {
        return Vec::new();
    }
    heads_pool
        .iter()
        .map(|&h| h.max(1))
        .filter(|&h| width % h == 0 && (width / h) % 2 == 0)
        .collect()
}

/// Draw one attention body for a node of `width` from the head pool.
///
/// eli5: search over the legal head counts only. If the pool has no legal count
/// for this width, keep the old repair fallback so an odd width still becomes Linear.
pub(crate) fn draw_attn_gene(
    width: usize,
    heads_pool: &[usize],
    rng: &mut fastrand::Rng,
) -> NodeBodyGene {
    let default_heads = [2usize, 4];
    let pool = if heads_pool.is_empty() {
        &default_heads[..]
    } else {
        heads_pool
    };
    let legal = legal_heads(width, pool);
    if !legal.is_empty() {
        let heads = legal[rng.usize(..legal.len())];
        return NodeBodyGene::Attn { heads };
    }
    let heads = pool[rng.usize(..pool.len())].max(1);
    NodeBodyGene::Attn { heads }.repaired_for_width(width)
}

/// Draw one body gene for a node of `width` from the run's pools.
///
/// eli5: a linear-only pool returns `Linear` WITHOUT touching the rng, so adding this
/// gene does not shift the draw stream of a run that never asked for attention.
pub(crate) fn draw_body_gene(
    cfg: &RaceConfig,
    width: usize,
    rng: &mut fastrand::Rng,
) -> NodeBodyGene {
    let pool = resolve::<BodyPool>(cfg).unwrap_or_else(|_| vec![false]);
    if pool.iter().all(|attn| !*attn) {
        return NodeBodyGene::Linear;
    }
    if !pool[rng.usize(..pool.len())] {
        return NodeBodyGene::Linear;
    }
    draw_attn_gene(width, &cfg.topology.heads_pool, rng)
}

/// `feature_split_pool` — how a NEWBORN's input→hidden mask rows are drawn.
pub(crate) struct FeatureSplitPool;

impl SearchPool for FeatureSplitPool {
    type Choice = Option<FeatureSplitPolicy>;
    const LABEL: &'static str = "feature_split_pool";
    const ACCEPTED: &'static [&'static str] = &[
        "full",
        "none",
        "off",
        "split_full",
        "split_none",
        "random",
        "split_random",
        "exclusive",
        "split_exclusive",
        "chunks",
        "split_chunks",
    ];

    fn entries(cfg: &RaceConfig) -> &[String] {
        &cfg.topology.feature_split_pool
    }
    fn default_choices() -> Vec<Option<FeatureSplitPolicy>> {
        vec![
            None,
            Some(FeatureSplitPolicy::Random),
            Some(FeatureSplitPolicy::Exclusive),
            Some(FeatureSplitPolicy::Chunks),
        ]
    }
    fn parse(entry: &str) -> Option<Option<FeatureSplitPolicy>> {
        crate::graph::topology::parse_feature_split_pool_entry(entry)
    }
    fn wire(choice: &Option<FeatureSplitPolicy>) -> String {
        choice
            .map(|p| p.to_string())
            .unwrap_or_else(|| "full".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ActivationPool, BodyPool, CombineOpPool, CrossoverOpsPool, FeatureSplitPool, SearchPool,
        StandardizePool, draw_attn_gene, legal_heads, names, resolve,
    };
    use crate::engine::config::RaceConfig;
    use crate::evolution::crossover::CrossoverOp;

    /// The pool's raw entries as a mutable field, by label — the test's
    /// per-pool knowledge, and a loud panic if a sixth pool is added without
    fn entries_mut<'a>(cfg: &'a mut RaceConfig, label: &str) -> &'a mut Vec<String> {
        match label {
            "crossover_ops_pool" => &mut cfg.evolution.crossover_ops_pool,
            "activation_pool" => &mut cfg.topology.activation_pool,
            "combine_op_pool" => &mut cfg.topology.combine_op_pool,
            "standardize_op_pool" => &mut cfg.topology.standardize_op_pool,
            "feature_split_pool" => &mut cfg.topology.feature_split_pool,
            "body_pool" => &mut cfg.topology.body_pool,
            other => panic!("{other} is a new pool: add it to this match"),
        }
    }

    /// The contract every pool must keep, checked generically so a sixth pool
    /// inherits the test instead of needing its own copy.
    fn contract<P: SearchPool>() {
        // 1. Every advertised spelling really parses: the refusal message
        //    parser cannot drift apart.
        for token in P::ACCEPTED {
            assert!(
                P::parse(token).is_some(),
                "{} advertises {token:?}, but the parser refuses it",
                P::LABEL
            );
        }
        // 2. The wire spelling is a spelling the parser accepts, so a recorded pool
        //    always reads back (`engine.json` → resume).
        for choice in P::default_choices() {
            let wire = P::wire(&choice);
            let round = P::parse(&wire)
                .unwrap_or_else(|| panic!("{} writes {wire:?}, which it cannot read", P::LABEL));
            assert_eq!(P::wire(&round), wire, "{} wire is not a fixpoint", P::LABEL);
        }
        // 3. Empty ⇒ the documented default set, and the names view agrees.
        let cfg = RaceConfig::defaults();
        assert!(P::entries(&cfg).is_empty(), "{} ships empty", P::LABEL);
        let resolved = resolve::<P>(&cfg).expect("an empty pool always resolves");
        let want: Vec<String> = P::default_choices().iter().map(P::wire).collect();
        let got: Vec<String> = resolved.iter().map(P::wire).collect();
        assert_eq!(got, want, "{}: empty ⇒ all", P::LABEL);
        assert_eq!(names::<P>(&cfg), want, "{}: names ⇒ wire names", P::LABEL);
        // 4. A typo is refused BY NAME, and the record echoes what was typed.
        let mut typo = RaceConfig::defaults();
        entries_mut(&mut typo, P::LABEL).push("no_such_thing".to_string());
        // `P::Choice` carries no `Debug` bound, so match instead of `expect_err`.
        let err = match resolve::<P>(&typo) {
            Ok(_) => panic!("{}: a typo must not resolve", P::LABEL),
            Err(err) => err,
        };
        assert!(
            err.contains(P::LABEL) && err.contains("no_such_thing"),
            "{}: refusal must name pool and entry, got {err}",
            P::LABEL
        );
        assert_eq!(names::<P>(&typo), vec!["no_such_thing".to_string()]);
    }

    /// All five pools keep the contract — this is the "they are all pools" claim,
    /// executable.
    #[test]
    fn every_name_pool_keeps_the_same_contract() {
        contract::<CrossoverOpsPool>();
        contract::<ActivationPool>();
        contract::<CombineOpPool>();
        contract::<StandardizePool>();
        contract::<FeatureSplitPool>();
        contract::<BodyPool>();
    }

    /// An empty pool is the default, and it draws every operator — the tail splice
    /// included. Pinned here because it is the default that decides what a plain run does.
    #[test]
    fn empty_crossover_pool_draws_all_three_operators() {
        let cfg = RaceConfig::defaults();
        let ops = resolve::<CrossoverOpsPool>(&cfg).expect("an empty pool always resolves");
        assert_eq!(
            ops,
            vec![
                CrossoverOp::OnePoint,
                CrossoverOp::Uniform,
                CrossoverOp::OnePointTail
            ]
        );
    }

    /// The heads search keeps only counts the node width can actually split, so a
    /// sampled transformer head count never needs repair.
    #[test]
    fn legal_heads_filters_by_width_and_even_slice() {
        let pool = [1usize, 2, 4, 8];
        assert_eq!(legal_heads(12, &pool), vec![1, 2]);
        assert_eq!(legal_heads(8, &pool), vec![1, 2, 4]);
        assert_eq!(legal_heads(10, &pool), vec![1]);
        assert!(
            legal_heads(7, &pool).is_empty(),
            "odd width has no rope split"
        );
        assert_eq!(legal_heads(8, &[0]), vec![1]);
        assert!(legal_heads(0, &pool).is_empty(), "unknown width defers");
    }

    #[test]
    fn attn_draw_searches_only_legal_heads() {
        let pool = [1usize, 2, 4, 8];
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..64u64 {
            let mut rng = fastrand::Rng::with_seed(seed);
            let body = draw_attn_gene(12, &pool, &mut rng);
            let heads = body.heads().expect("width 12 must keep attention");
            assert!(pool.contains(&heads), "{heads} came from outside the pool");
            assert_eq!(12 % heads, 0, "{heads} heads cannot split 12");
            assert_eq!(12 / heads % 2, 0, "rope needs an even slice per head");
            seen.insert(heads);
        }
        assert_eq!(seen, [1usize, 2].into_iter().collect());
    }

    #[test]
    fn attn_draw_falls_back_when_no_pool_head_is_legal() {
        // Pool [4] has no legal split for width 12; the repair ladder keeps the old
        // result (4 -> 2) instead of refusing to draw a body.
        let mut rng = fastrand::Rng::with_seed(0);
        assert_eq!(
            draw_attn_gene(12, &[4], &mut rng),
            crate::graph::node::NodeBodyGene::Attn { heads: 2 }
        );
        assert_eq!(
            draw_attn_gene(7, &[3], &mut rng),
            crate::graph::node::NodeBodyGene::Linear,
            "an odd width still falls back to linear"
        );
    }

    /// The split pool's `Choice` is an `Option`, so "no split" must survive
    /// pipeline as a choice while an unknown name stays a refusal.
    #[test]
    fn no_split_is_a_choice_not_a_parse_failure() {
        let cfg = RaceConfig {
            topology: crate::engine::config::TopologyConfig {
                feature_split_pool: vec!["full".to_string(), "split_random".to_string()],
                ..Default::default()
            },
            ..RaceConfig::defaults()
        };
        let pool = resolve::<FeatureSplitPool>(&cfg).expect("both entries parse");
        assert_eq!(pool.len(), 2);
        assert_eq!(pool[0], None);
        assert_eq!(
            pool[1],
            Some(crate::graph::topology::FeatureSplitPolicy::Random)
        );
        assert_eq!(
            names::<FeatureSplitPool>(&cfg),
            vec!["full", "split_random"]
        );
        // `Crossover` is provenance, not a drawable policy.
        assert!(FeatureSplitPool::parse("split_crossover").is_none());
        assert!(FeatureSplitPool::parse("split_inherited").is_none());
    }
}
