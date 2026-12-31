//! The engine-side CLI the race examples run with: one `clap::Args` struct, flattened
//! into each example's `Cli` so a shared flag has ONE declaration and ONE home for
//! its default, plus the wiring the runs do identically (log sinks, the seed draw,
//! parent selection, the engine-knob chain). Flags whose default or meaning differ
//! per example stay inline there.
//!
//! Flags are grouped with `help_heading`, and the examples reuse the same heading
//! strings so their own flags land in the shared sections. Clap orders sections by
//! first appearance, so each example declares its own sections (`Run`, `Stop`, `Data`,
//! `Challenge`, `Model (...)`, `Policy (RL)`, and its Train-only flags) BEFORE the
//! flattened shared block; the shared sections then keep this order:
//!
//! `Train` → `Tickets (lottery)` → `Culling & pace` → `Ranking` → `Crossover` →
//! `Mutation` → `Search space` → `Elites & artifacts` → `Inference`.
//!
//! A channel's knobs sit with the channel: `Crossover` holds its turnover, victim
//! policy, shield, parent draw and operator pool; `Mutation` holds the same for the
//! immigrant channel. `Culling & pace` is run-level only — when evolution opens,
//! how a fall is recovered, and the pace rolls are dealt at.

use std::path::PathBuf;

use clap::Args;
use gras::SelectionMethod;
use gras::engine::config::{
    CrossCullPolicy, DEFAULT_TOURNAMENT_SIZE, LogLevel, MeanType, MutationCullPolicy, Precision,
    RaceConfigBuilder, TrainTicket,
};
use gras::prelude::{Direction, RaceSnapshot};

/// Live nets in the race (default; `--pop` overrides).
pub const POP: usize = 50;

/// Default step budget (`--max-steps`): 50 clocks. Short on purpose — every example ships a STOP
/// that ends the race when its bar is crossed, and one that ends it when the bar is NOT crossed by
/// a deadline, so the budget is the backstop, not the plan.
pub const RACE_STEPS: usize = 50;

/// Crossover turnover: the share of the live field replaced per deal, dealt as `round(share × pop)` rolls — the crate default, so an example run turns over at the pace a library run does.
pub const CROSSOVER_TURNOVER: f32 = 0.1;

/// MUTATION turnover default, the mutation channel's own share of the field per deal — the crate
/// default's 2:1 split (a tenth by crossover, a twentieth by mutation).
pub const MUTATION_TURNOVER: f32 = 0.05;

/// Steps between population checkpoints — the era rotation and the CSV flush ride this.
pub const CHECKPOINT_EVERY: usize = 50;

/// The trainer-side half of the CLI: knobs a `TabularStep`/`RlStep` reads, never the
/// engine's `RaceConfig`. Kept out of [`EngineArgs`] on purpose — that struct's test
/// asserts every field reaches the built config, and the optimizer is the TRAINER's
/// choice, recorded in `engine.json`'s `"trainer"` blob rather than in the engine
/// config, so a resume that changes it is caught by the trainer diff instead.
#[derive(Args, Debug)]
pub struct TrainerArgs {
    /// Optimizer every net's trainer is built with. Adam/AdamW/NAdam/RAdam keep two
    /// moments per weight (8 B), SGD/RMSprop/Adagrad keep one buffer (4 B) — at `--pop`
    /// scale that difference is `pop × params × 4 B`, and `--save-optim` writes it to disk.
    #[arg(
        long,
        value_name = "NAME",
        value_parser = clap::builder::PossibleValuesParser::new(gras::trainer::OptimizerKind::NAMES),
        default_value = "adam",
        help_heading = "Train"
    )]
    pub optimizer: String,
}

impl TrainerArgs {
    /// The `--optimizer` name as a typed kind. `clap` already restricts the value, so
    /// the fallback covers only the impossible case.
    pub fn kind(&self) -> gras::trainer::OptimizerKind {
        gras::trainer::OptimizerKind::parse(&self.optimizer).unwrap_or_default()
    }
}

/// Every engine knob the two examples agree on — same flag, same `#[arg]`, same default.
///
/// `Cli` derefs to this, so an example body keeps reading `cli.ticket_p_min` and never
/// has to know whether a knob came from here or from its own inline fields.
#[derive(Args, Debug)]
pub struct EngineArgs {
    // ── Run ──────────────────────────────────────────────────────────────────
    /// Live networks in the race.
    #[arg(long, value_name = "N", default_value_t = POP, help_heading = "Run")]
    pub pop: usize,

    /// Stop after this many steps; on `--resume` it EXTENDS the recorded budget.
    #[arg(long, value_name = "N", default_value_t = RACE_STEPS, help_heading = "Run")]
    pub max_steps: usize,

    /// Deadline stop: end the race at this clock if the example's own bar has NOT been crossed by
    /// then, so a run that cannot clear its threshold says so instead of burning `--max-steps`.
    /// `0` = off (the race then ends on the bar, the no-change stop, or the budget).
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Stop")]
    pub stop_not_reached_by: usize,

    /// Where a NEW run writes [default: `results/<timestamp>`]. Output only —
    /// continuing an existing run is `--resume`.
    #[arg(long, value_name = "DIR", help_heading = "Run")]
    pub run_dir: Option<PathBuf>,

    /// Continue the recorded run here: its seed wins over `--seed`, and `--max-steps` EXTENDS the recorded budget.
    #[arg(long, value_name = "DIR", help_heading = "Run")]
    pub resume: Option<PathBuf>,

    /// Log level. `none`/`summ`/`minimal` pick
    /// the shape; `debug`/`trace` add the engine's per-roll detail.
    #[arg(
        long,
        value_name = "LEVEL",
        value_parser = ["none", "summ", "minimal", "debug", "trace"],
        default_value = "summ",
        help_heading = "Run"
    )]
    pub log_level: String,

    /// Steps between checkpoints — weights, frontier states and the CSV flush.
    #[arg(long, value_name = "N", default_value_t = CHECKPOINT_EVERY, help_heading = "Run")]
    pub checkpoint_every: usize,

    /// FRESH SAMPLE per clock (default ON): each clock draws its train batch at random from the
    /// train pool with replacement, so every clock mixes rows from random places; pass
    /// `--batch-resample false` to walk the era's shuffled pool round-robin instead.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Run"
    )]
    pub batch_resample: bool,

    /// Weight precision every net is built at: `f32` (the default and the only
    /// precision the parity tests cover) or `bf16` (half the bytes per parameter).
    /// Weights, checkpoints and `engine.json` all carry it; a resume rebuilds at the
    /// recorded width. On a CPU without a BF16 hardware path libtorch EMULATES bf16,
    /// so it buys memory and costs time — measure before you trust a speedup.
    #[arg(
        long,
        value_name = "PRECISION",
        value_parser = ["f32", "bf16"],
        default_value = "f32",
        help_heading = "Run"
    )]
    pub precision: String,

    // ── Tickets (the train-eval lottery) ─────────────────────────────────────
    /// Lottery FLOOR `p_min`: the chance the WORST-graded net is paid each clock (`p_min == p_max` pays all alike).
    #[arg(
        long,
        value_name = "P",
        default_value_t = 0.15,
        help_heading = "Tickets (lottery)"
    )]
    pub ticket_p_min: f32,

    /// Lottery CEILING `p_max`: the chance the BEST-graded net is paid; everyone between is interpolated.
    #[arg(
        long,
        value_name = "P",
        default_value_t = 0.85,
        help_heading = "Tickets (lottery)"
    )]
    pub ticket_p_max: f32,

    /// TICKET CAP `ticket_max`: the largest share of the graded field that may win a ticket in one clock (examples default 0.25; 1.0 = no cap).
    #[arg(
        long,
        value_name = "SHARE",
        default_value_t = 0.25,
        help_heading = "Tickets (lottery)"
    )]
    pub ticket_max: f32,

    /// Lottery legs: which fit place pays the most and which updates side it multiplies in; a typo is a CLI error.
    #[arg(
        long,
        value_name = "LEGS",
        default_value_t = gras::engine::config::DEFAULT_TRAIN_TICKET,
        help_heading = "Tickets (lottery)"
    )]
    pub train_ticket: TrainTicket,

    /// LEARN-ONLY: a lost ticket costs the weight UPDATE, not the clock — the net still acts and is measured.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        // Bare `--learn-only` means ON; `--learn-only false` turns it off. A missing value
        // that spells the DEFAULT would make the bare flag a no-op.
        default_missing_value = "true",
        default_value_t = false,
        help_heading = "Tickets (lottery)"
    )]
    pub learn_only: bool,

    // ── Culling shields, recovery and the pace the rolls are dealt at ────────
    // The two cull POLICIES and their shields live with their channel ("Crossover" /
    // "Mutation") so one channel's knobs are in one place; what is left here is run-level:
    // when evolution opens, how a fall is recovered, and how often rolls are dealt.
    /// Opening clocks with NO culls, no births and no recovery streak: evolution starts at clock N.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help_heading = "Culling & pace"
    )]
    pub init_probation: usize,

    /// Rank-one shield: `true` makes the net holding rank 1 of the live ranking cull-immune
    /// for the whole run (the shield follows the place, not the identity). Default `false`:
    /// rank 1 is cullable like every other net.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = false,
        help_heading = "Culling & pace"
    )]
    pub shield_rank_one: bool,

    /// Recovery updates: extra real updates inside one clock after a worse reading (`0` = off).
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help_heading = "Culling & pace"
    )]
    pub recovery_retries: usize,

    /// Recovery tolerance: the fraction of its standing a reading may lose before the streak fires.
    #[arg(
        long,
        value_name = "F",
        default_value_t = 0.0,
        help_heading = "Culling & pace"
    )]
    pub recovery_tol: f32,

    /// Recovery draw: `true` retries the clock's own draw, `false` walks one draw further.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Culling & pace"
    )]
    pub recovery_same_seed: bool,

    /// LEARNING PACE: deal the two turnovers per this many UPDATES a net gains, not per clock. The
    /// median net must gain `N` updates before the field's share of rolls is dealt, and the
    /// fraction carries, so evolution cannot outrun a slow trainer (one long NLP step per clock).
    /// `0` = clock-paced: `round(share x pop)` rolls every clock.
    #[arg(
        long,
        value_name = "UPDATES",
        default_value_t = 20,
        help_heading = "Culling & pace"
    )]
    pub evolve_every_updates: usize,

    /// FITNESS PACE (`0` = off): scale the two turnovers with the field's learning speed in
    /// fitness per clock. A gain of this much per clock (direction-aware, smoothed) deals the
    /// full clock batch; a slower gain deals fewer, and no gain deals none. When
    /// `--evolve-every-updates` is also non-zero, it gates the pace: no rolls deal until the
    /// median net gained that many updates since the last deal.
    #[arg(
        long,
        value_name = "FITNESS",
        default_value_t = 0.0,
        help_heading = "Culling & pace"
    )]
    pub evolve_every_fitness: f32,

    // ── Ranking ──────────────────────────────────────────────────────────────
    /// Window stats scoped to the CURRENT weights: n counts only readings since the last real update.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = gras::engine::config::DEFAULT_POLICY_SCOPED_FITNESS,
        help_heading = "Ranking"
    )]
    pub policy_scoped_fitness: bool,

    /// Ranking window K: how many readings are averaged (under `--policy-scoped-fitness`, of ONE policy).
    #[arg(
        long,
        value_name = "K",
        default_value_t = gras::engine::config::SMOOTHING_WINDOW,
        help_heading = "Ranking"
    )]
    pub smoothing_window: usize,

    /// Averaging family: `arithmetic`, `signed-log` (spike-damped) or `median` — where no single reading moves it.
    #[arg(
        long,
        value_name = "FAMILY",
        default_value_t = MeanType::Median,
        help_heading = "Ranking"
    )]
    pub mean_type: MeanType,

    // ── Crossover ────────────────────────────────────────────────────────────
    /// Crossover turnover: the share of the live field replaced per deal (`0` switches the channel off). A deal is paced by `--evolve-every-updates` / `--evolve-every-fitness`.
    #[arg(
        long,
        value_name = "RATE",
        default_value_t = CROSSOVER_TURNOVER,
        help_heading = "Crossover"
    )]
    pub crossover_turnover: f32,

    /// Parent selection for the crossover draw: `roulette-updates` (DEFAULT: fitness × updates —
    /// fitter and more-trained nets are drawn more often, but nothing is locked out), `roulette`
    /// (fitness only), `tournament`, or `elite` (deterministic best fitness, ties to the
    /// most-updated net).
    #[arg(
        long,
        value_name = "METHOD",
        value_parser = ["roulette-updates", "roulette", "tournament", "elite"],
        default_value = "roulette-updates",
        help_heading = "Crossover"
    )]
    pub crossover_selection: String,

    /// Tournament width when `--crossover-selection tournament`.
    #[arg(
        long,
        value_name = "K",
        default_value_t = DEFAULT_TOURNAMENT_SIZE,
        help_heading = "Crossover"
    )]
    pub tournament_size: usize,

    /// The FITTER drawn parent becomes the crossover BASE (off: the first drawn parent is).
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Crossover"
    )]
    pub crossover_fitter_base: bool,

    /// Crossover operator pool, drawn per attempt: `one-point`, `uniform` (both keep the node
    /// count) and `one-point-tail` (whole-tail splice, redistributes sizes); empty = all three.
    #[arg(
        long,
        value_name = "LIST",
        value_delimiter = ',',
        help_heading = "Crossover"
    )]
    pub crossover_ops_pool: Vec<String>,

    /// Crossover victim: `least-fit-most-updates` (default — the weakest net that has ALREADY
    /// spent its updates), `least-fit`, `most-fit`, `most-fit-least-updates`,
    /// `most-tickets-prob` (the coin's highest ticket chance), `fitness` (fitter nets culled more
    /// often), `inverse-fitness` (weaker nets culled more often) or `random`.
    #[arg(
        long,
        value_name = "POLICY",
        default_value_t = CrossCullPolicy::default(),
        help_heading = "Crossover"
    )]
    pub crossover_cull_policy: CrossCullPolicy,

    /// Crossover probation: cull immunity for a crossover child's first N updates (`U`, not
    /// clocks).
    #[arg(
        long,
        value_name = "N",
        default_value_t = 0,
        help_heading = "Crossover"
    )]
    pub crossover_probation: usize,

    // ── Mutation ─────────────────────────────────────────────────────────────
    /// Mutation turnover: the mutation channel's own share, same contract as `--crossover-turnover`.
    #[arg(
        long,
        value_name = "RATE",
        default_value_t = MUTATION_TURNOVER,
        help_heading = "Mutation"
    )]
    pub mutation_turnover: f32,

    /// Mutation/immigrant victim: the same arms as the crossover channel. The default matches
    /// the crossover default: `least-fit-most-updates`, the weakest net that has already spent
    /// its updates, so a proven-bad architecture gives up its slot before an unproven weak net.
    #[arg(
        long,
        value_name = "POLICY",
        default_value_t = MutationCullPolicy::default(),
        help_heading = "Mutation"
    )]
    pub mutation_cull_policy: MutationCullPolicy,

    /// Mutation probation: cull immunity for an immigrant's (or founder's) first N updates
    /// (`U`, not clocks).
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Mutation")]
    pub mutation_probation: usize,

    /// Mutation novelty floor Δ: a new immigrant must sit this far (Jaccard) from the nearest blueprint; `0` = off.
    #[arg(
        long,
        value_name = "DELTA",
        default_value_t = 0.3,
        help_heading = "Mutation"
    )]
    pub mutation_novelty_min: f32,

    // ── Search space (what a newborn may be) ─────────────────────────────────
    // The MIN/MAX pairs of the node counts are declared in each example beside each other:
    // their upper bound differs per example (15 on MNIST, 20 on CartPole), so the pair has to
    // live where that default lives — a `--hidden-min` here and a `--hidden-max` there print
    // a dozen rows apart. What stays shared is what both examples agree on.
    /// Hidden width for a newborn: the lower bound of the sampled range.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 16,
        help_heading = "Search space"
    )]
    pub hidden_dim_min: usize,

    /// Hidden width for a newborn: the upper bound of the sampled range.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 64,
        help_heading = "Search space"
    )]
    pub hidden_dim_max: usize,

    /// Raw-input reach for a newborn, lower bound: the share of hidden nodes allowed their own
    /// wire straight from the Input node (`1.0` = one port each). Lower values force the rest of
    /// the net to be fed by other hidden nodes, which is what makes it DEEPER.
    #[arg(
        long,
        value_name = "P",
        default_value_t = 0.05,
        help_heading = "Search space"
    )]
    pub input_reach_min: f32,

    /// Raw-input reach for a newborn, upper bound (`1.0` = every node may read the input).
    #[arg(
        long,
        value_name = "P",
        default_value_t = 0.95,
        help_heading = "Search space"
    )]
    pub input_reach_max: f32,

    /// One wire per (source node → target node) pair, for every kind. A second wire from the same
    /// node is the same signal with a different per-port activation, so it inflates fan-in and
    /// params without adding information. `false` restores the older wiring.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Search space"
    )]
    pub unique_source_per_target: bool,

    /// Feature-split draw order for a newborn: `full`, `split_random`, `split_exclusive` or
    /// `split_chunks`; empty = all four. `full` gives a node every input feature, the other
    /// three hand it a partition (random disjoint masks, exclusive disjoint masks, or
    /// contiguous chunks) — so the split is drawn per net, not per run.
    #[arg(
        long,
        value_name = "LIST",
        value_delimiter = ',',
        help_heading = "Search space"
    )]
    pub feature_split_pool: Vec<String>,

    /// Combine-op pool: `add`, `mean`, `max`, `min`, `mul`, `sub`, `div`; empty = every combine op.
    #[arg(
        long,
        value_name = "LIST",
        value_delimiter = ',',
        help_heading = "Search space"
    )]
    pub combine_op_pool: Vec<String>,

    /// Activation pool, from: `identity`, `relu`, `gelu`, `silu`, `selu`, `tanh`, `sigmoid`,
    /// `mish`, `leaky_relu`, `elu`, `gelu_tanh`, `softplus`, `hardswish`, `hardsigmoid`, `sin`,
    /// `cos`, `softmax`, `log_softmax`; empty = every one of them.
    #[arg(
        long,
        value_name = "LIST",
        value_delimiter = ',',
        help_heading = "Search space"
    )]
    pub activation_pool: Vec<String>,

    /// Standardize-op pool: `identity`, `layernorm`, `rmsnorm`, `instancenorm`, `groupnorm`;
    /// empty = the full built-in pool. (`instance_norm` / `group_norm` / `rms_norm` are
    /// accepted spellings of the same ops.)
    #[arg(
        long,
        value_name = "LIST",
        value_delimiter = ',',
        help_heading = "Search space"
    )]
    pub standardize_pool: Vec<String>,

    // ── Elites & artifacts ───────────────────────────────────────────────────
    /// Elite count saved at stop (a saved rank, not a cull shield — use `--shield-rank-one`
    /// to protect rank 1). Unset ⇒ one per 10 live nets (`--pop / 10`, at least 1), resolved at runtime.
    // `default_value_t = POP / 10` froze the ratio at the compile-time `POP`, so `--pop 50` still
    // saved 2 elites. The default now comes from the `--pop` actually parsed.
    #[arg(long, value_name = "N", help_heading = "Elites & artifacts")]
    pub champion_count: Option<usize>,

    /// Seed the founders from the newest compatible run's elites.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        // OFF by default: a bare `--champion-previous-load` opts IN to seeding from a
        // previous run (`--champion-previous-load false` is the same as omitting it).
        default_missing_value = "true",
        default_value_t = false,
        help_heading = "Elites & artifacts"
    )]
    pub champion_previous_load: bool,

    /// Where that inheritance looks: a run dir or a dir of run dirs (unset: `results/`).
    #[arg(long, value_name = "DIR", help_heading = "Elites & artifacts")]
    pub champion_previous_dir: Option<PathBuf>,

    /// At stop, save each champion's topology markdown (`champion-<rank>-<hash>-<fitness>.md`).
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Elites & artifacts"
    )]
    pub champion_save_topology: bool,

    /// At stop, write `worst-<rank>-<hash>-<fitness>.md` for the `spent`-ranked nets, plus a `worst.md` index.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Elites & artifacts"
    )]
    pub worst_save_topology: bool,

    /// Write `history.csv` + `attempts.csv` (the lossless event logs).
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Elites & artifacts"
    )]
    pub csv_export: bool,

    /// Also write `<run_dir>/telemetry.jsonl`, one JSON record per event.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = false,
        help_heading = "Elites & artifacts"
    )]
    pub trace_file: bool,

    /// Write each net's optimizer state (moments, or the single accumulator `--optimizer` picks) beside its weights, so `--resume` restores them exactly.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Elites & artifacts"
    )]
    pub save_optim: bool,

    /// Also write every live net's weights at the terminal stop. The stop is the
    /// RECORD, the checkpoint is the resume artifact — and a stop written without weights says so
    /// in `ckpt.json` (`weights: false`), so `--resume` refuses it instead of loading stale state.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = gras::engine::config::DEFAULT_SAVE_WEIGHTS_AT_STOP,
        help_heading = "Elites & artifacts"
    )]
    pub save_weights_at_stop: bool,
}

/// Reporting shape both examples use when `--log-level` is not passed.
pub const LOG_LEVEL: LogLevel = LogLevel::Summ;

/// The examples' own test target: every `EngineArgs` field must reach the `RaceConfig`
/// `engine_config` builds. A flag that parses and is then dropped compiles cleanly, so
/// this is the only layer that can see it.
#[cfg(test)]
#[path = "tests.rs"]
mod tests;

/// Print `msg` as a usage error and leave with code 2 — the examples' one failure path.
pub fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    std::process::exit(2)
}

/// Parse `--log-level` over [`LOG_LEVEL`] and install the run's log sinks — without
/// the sinks the console stays silent and a live run LOOKS hung.
pub fn init_logging(level_arg: &str) -> LogLevel {
    let (level, verbosity) = LogLevel::parse_verbose(level_arg).unwrap_or((LOG_LEVEL, None));
    gras::engine::reporting::logging::init(level, verbosity);
    level
}

/// The run seed: `--seed` when pinned, else a fresh one DRAWN and printed. Resolved
/// here rather than as a clap `default_value_t`: a random default would rewrite
/// `--help` on every launch and erase the difference between "the user chose this"
/// and "we drew it".
pub fn run_seed(pinned: Option<u64>) -> u64 {
    pinned.unwrap_or_else(|| {
        let drawn = fastrand::u64(..);
        println!("seed: {drawn} (drawn — pass `--seed {drawn}` to replay)");
        drawn
    })
}

/// `--crossover-selection` → the parent draw. The parser already rejected anything
/// outside the three arms, so this only narrows a known set.
fn selection(method: &str, tournament_size: usize) -> SelectionMethod {
    match method {
        "tournament" => SelectionMethod::Tournament { tournament_size },
        "elite" => SelectionMethod::Elite,
        "roulette-updates" => SelectionMethod::RouletteUpdates,
        _ => SelectionMethod::Roulette,
    }
}

/// A resume EXTENDS a budget, never shrinks it: `--max-steps` is a floor on a
/// recorded run.
pub fn extended_budget(recorded: Option<usize>, asked: usize) -> usize {
    recorded.unwrap_or(asked).max(asked)
}

/// The BAR stop: has the field's best window-centre reached `bar`?
///
/// Deliberately direction-AGNOSTIC: the comparison goes through the snapshot's own
/// [`Direction`], so the number reads "at least this good" on a maximize metric
/// (accuracy, survival) and "at most this bad" on a minimize one (a loss). A hard-coded
/// `>=` is wrong twice over on a minimizing fitness — it never fires, and a bar that sits
/// below every reading fires on clock 0.
pub fn bar_reached(bar: f32, snap: &RaceSnapshot) -> bool {
    !snap.direction.is_better(bar, snap.best_smoothed_fitness)
}

/// The stop every example wires: END the race the clock the bar is CROSSED, or — when a deadline is
/// set — the clock it passes WITHOUT being crossed.
///
/// One closure because the engine has a single custom-stop slot: "we made it" and "we are not going
/// to" are two arms of the same predicate, and a run that can never clear its bar should say so at
/// the deadline instead of burning the whole `--max-steps` budget.
pub fn stop_bar(bar: f32, not_reached_by: usize) -> impl Fn(&RaceSnapshot) -> bool {
    move |snap| bar_reached(bar, snap) || (not_reached_by > 0 && snap.step >= not_reached_by)
}

/// The plateau target that is ALWAYS reached in `direction` — the no-change stop's "no bar".
///
/// `Plateau` only arms once the best score is at least as good as its target, so parking the
/// target on the metric's hopeless end (`-inf` when higher is better, `+inf` when lower is)
/// opens that gate for every clock and leaves the patience window as the only criterion.
/// A fixed `0.0` would do the same for accuracy but silently never arm on a loss.
pub fn no_bar(direction: Direction) -> f32 {
    match direction {
        Direction::Maximize => f32::NEG_INFINITY,
        Direction::Minimize => f32::INFINITY,
    }
}

/// Every engine knob the two examples agree on, wired in ONE chain. The caller passes
/// its own front door (`rl_race_config_builder` / `TabularRaceConfig::builder()`) and
/// chains its own half on top: the flags whose DEFAULT is the example's identity
/// (`--run-name`, the upper search bounds, `--drift`, `--dropout`,
/// `--mutation-novelty-draws`), the stop bar, and the input/output widths.
pub fn engine_config(
    builder: RaceConfigBuilder,
    engine: &EngineArgs,
    log_level: LogLevel,
) -> RaceConfigBuilder {
    let mut builder = builder
        // SETUP — the width every net is built at, recorded in `engine.json`.
        .set_precision(Precision::parse(&engine.precision).unwrap_or_default())
        .set_run_log_level(log_level)
        .set_run_checkpoint_every(engine.checkpoint_every)
        .set_run_save_optim(engine.save_optim)
        .set_run_save_weights_at_stop(engine.save_weights_at_stop)
        .set_run_csv_export(engine.csv_export)
        .set_run_trace_file(engine.trace_file)
        .set_batch_resample(engine.batch_resample)
        // POP
        .set_pop_size(engine.pop)
        .set_pop_init_probation_steps(engine.init_probation)
        .set_pop_shield_rank_one(engine.shield_rank_one)
        .set_pop_recovery_retries(engine.recovery_retries)
        .set_pop_recovery_tol(engine.recovery_tol)
        .set_pop_recovery_same_seed(engine.recovery_same_seed)
        // FITNESS
        .set_fitness_smoothing_window(engine.smoothing_window)
        .set_fitness_policy_scoped(engine.policy_scoped_fitness)
        .set_fitness_mean_type(engine.mean_type)
        // TRAIN
        .set_ticket_learn_only(engine.learn_only)
        .set_ticket_p_min(engine.ticket_p_min)
        .set_ticket_p_max(engine.ticket_p_max)
        .set_train_ticket_max(engine.ticket_max)
        .set_train_ticket(engine.train_ticket)
        // STOP — the budget; the solved bar is the example's own `set_stop_custom`.
        .set_stop_max_steps(engine.max_steps)
        // CROSSOVER
        .set_crossover_share(engine.crossover_turnover)
        .set_crossover_cull_policy(engine.crossover_cull_policy)
        .set_crossover_selection(selection(
            &engine.crossover_selection,
            engine.tournament_size,
        ))
        .set_crossover_fitter_base(engine.crossover_fitter_base)
        .set_crossover_ops_pool(engine.crossover_ops_pool.clone())
        .set_crossover_probation_steps(engine.crossover_probation)
        // MUTATION — its own turnover knob.
        .set_mutation_share(engine.mutation_turnover)
        .set_mutation_cull_policy(engine.mutation_cull_policy)
        .set_mutation_novelty_min(engine.mutation_novelty_min)
        .set_mutation_probation_steps(engine.mutation_probation)
        // PACE — by default the shares are read per UPDATES the field gained, not per clock;
        // a non-zero `--evolve-every-fitness` scales rolls by fitness gain per clock, and a
        // non-zero `--evolve-every-updates` then acts as the training gate before each deal.
        .set_evolution_every_updates(engine.evolve_every_updates)
        .set_evolution_every_fitness(engine.evolve_every_fitness)
        // TOPOLOGY — the search space; the node-count bounds are the example's own (they sit
        // beside their upper bound in its `Cli`), the widths and pools are shared.
        .set_topology_hidden_dim_range(engine.hidden_dim_min, engine.hidden_dim_max)
        .set_topology_input_reach_range(engine.input_reach_min, engine.input_reach_max)
        .set_topology_unique_source_per_target(engine.unique_source_per_target)
        // The four POOLS are declared here, so they are wired here — one place, both
        // examples, and `tests.rs` can prove every declared flag reaches the config.
        .set_topology_feature_split_pool(engine.feature_split_pool.clone())
        .set_topology_combine_op_pool(engine.combine_op_pool.clone())
        .set_topology_activation_pool(engine.activation_pool.clone())
        .set_topology_standardize_op_pool(engine.standardize_pool.clone())
        // ELITES — inheritance is the example's own flag: `0` keeps the all-random founders.
        .set_champion_previous_load(engine.champion_previous_load)
        .set_champion_count(engine.champion_count.unwrap_or((engine.pop / 10).max(1)))
        .set_champion_save_topology(engine.champion_save_topology)
        .set_worst_save_topology(engine.worst_save_topology);

    if let Some(dir) = &engine.champion_previous_dir {
        builder = builder.set_champion_previous_dir(dir.clone());
    }
    builder
}
