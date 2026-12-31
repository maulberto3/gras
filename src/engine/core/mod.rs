//! Step-race scheduler for the continuous step-race engine.

pub(crate) use flodl::nn::Optimizer;
pub(crate) use flodl::tensor::Result;
pub(crate) use std::collections::HashMap;
pub(crate) use tracing::{debug, info};

pub(crate) use crate::engine::breed::evolve::RollKind;
pub(crate) use crate::evolution::selection::SelectionMethod;
pub(crate) use crate::graph::network::Network;
pub(crate) use crate::state::{
    ConfigSnapshot, NetState, RaceState, RunConfig, RunHeader, write_engine_json, write_net_state,
};
pub(crate) use crate::trainer::stream::{BatchStream, PoolSplit};
pub(crate) use crate::utils::fitness::{Fitness, FitnessLabel, Metric};

pub(crate) use super::config::{RaceConfig, StopReason};
pub(crate) use super::reporting::format::{build_stamp, csv_field, fmt_cfg, fmt_line};
pub(crate) use crate::engine::clock::smoothing::{RollingBuffer, WindowStats, rolling_stats_tail};

// ── CoreEngine ───────────────────────────────────────────────────────────────

/// The continuous step-race loop: owns the step clock (the nets' recorded steps
/// ARE the clock), the batch stream, the live population and the rolling buffers.
// One concern per file (AGENTS.md rule 19): these hold `impl CoreEngine` blocks, not new types.
mod durability;
mod evolution;
pub mod exam;
mod ranking;
mod resume;
pub(crate) mod roles;
// Re-exported so `crate::engine::core::RlVolume` and friends keep their paths.
pub(crate) use evolution::*;

/// Attempts a crossover roll may make (fresh parents each) before it is discarded.
const CROSSOVER_ATTEMPTS: usize = 5;

pub struct CoreEngine {
    pub(crate) run_dir: std::path::PathBuf,
    pub(crate) header: RunHeader,
    pub(crate) config: RaceConfig,
    /// Run-level context stamped into each net's meta block.
    pub(crate) meta_ctx: crate::engine::config::RunMetaCtx,
    /// Shared batch stream (Tabular mode). `None` in RL mode — the trainer
    /// drives its own environment; `ctx.data` is `None` there.
    pub(crate) stream: Option<BatchStream>,
    /// The run's dataset (Tabular mode). `None` in RL mode.
    pub(crate) dataset: Option<crate::utils::tabular_data::Dataset>,
    /// Explicit two-dataset layout marker: `Some(test_len)` for a `{train, test}`
    /// build (test rows concatenated after train). Rebuilds identical pools on resume.
    pub(crate) explicit_test_rows: Option<usize>,
    /// The EXAM store — a dataset the race never reads.
    pub(crate) exam: Option<crate::utils::tabular_data::Dataset>,
    pub(crate) fitness: Fitness,
    pub(crate) metrics: Vec<Metric>,
    /// The caller-supplied training scheme, boxed per mode: the engine never trains,
    /// it hands one net/one step to this contract. The mode tag lives in the enum arm.
    pub(crate) trainer: crate::trainer::AnyTrainer,
    /// Per-step log verbosity for the engine.
    pub(crate) log_level: crate::engine::config::LogLevel,
    /// Graceful Ctrl+C flag (set by `run`'s signal handler, consumed
    /// `check_stop`). `None` outside `run` — tests construct without
    pub(crate) interrupt_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// True when the frontier and clock came from DISK (`resume` / `resume_with`).
    pub(crate) resumed: bool,
    /// RUNTIME observer fired after every durable checkpoint tick (see
    /// [`Self::set_checkpoint_hook`]). Never recorded or resumed: a closure cannot
    /// outlive the process that installed it.
    pub(crate) checkpoint_hook: Option<Box<dyn Fn(&CoreEngine, usize) + Send + Sync>>,

    /// Per-step step-log counters captured during the evolve phase and consumed
    /// the SAME step's rollup line / `Minimal` table (both render after the evolve).
    pub(crate) step_evolve: StepEvolve,
    /// Per-step RL volume (matches + turns), summed over every net that stepped
    /// clock: reset each step, consumed by the same step's rollup. Zero in Tabular mode.
    pub(crate) step_rl: RlVolume,
    /// Run-total of the TRAIN turns (live path only — a resume's replay mirrors
    /// history and does not re-count): the denominator for `turns/match` / `ms/turn`.
    pub(crate) total_train_turns: usize,
    /// Full hashes of the champion set exported at stop (top-`champion_count` by smoothed
    /// fitness) — the single source of truth for "which nets are the champions".
    pub(crate) champions: Vec<String>,
    /// In-memory state of the live population (topology JSON, seed, step,
    /// last_metrics, lineage). The source of truth for resume + tooling.
    pub(crate) state: RaceState,
    /// Per-net `Network` — built once on insert, mutated in place each step.
    /// **Coefficients live here**, not on disk.
    pub(crate) networks: HashMap<String, Network>,
    /// Per-net `Optimizer` — created on insert, mutated in place each step;
    /// Adam momentum/variance carries forward across steps.
    pub(crate) optimizers: HashMap<String, Box<dyn Optimizer>>,
    /// Rolling fitness history per net (in-memory): every ranking decision reads
    /// smoothed mean of this buffer, not the raw per-step value.
    pub(crate) rolling_fitness: HashMap<String, RollingBuffer>,
    pub(crate) rolling_train: HashMap<String, RollingBuffer>,
    pub(crate) rolling_eval: HashMap<String, RollingBuffer>,
    /// Per-net windows for the run's informative metrics, one buffer per `config.ranking.metrics` entry (the order `StepReport::informative` arrives in).
    pub(crate) rolling_metrics: HashMap<String, Vec<RollingBuffer>>,
    /// [`crate::engine::config::RaceConfig::selection_metrics`] resolved to `(index, weight)`
    /// pairs over `metrics`. Empty = the fitness score IS the ranking value.
    pub(crate) selection_terms: Vec<(usize, f32)>,
    /// Per-net WHOLE-RUN fitness trend — the least-squares line over every reading the net took
    /// (`smoothing::ReadingTrend`). Report-only: nothing ranks, draws a ticket or culls on it.
    pub(crate) rolling_trend: HashMap<String, crate::engine::clock::smoothing::ReadingTrend>,
    /// Readings pushed since the net's last REAL weight update — the epoch a policy-scoped fitness window averages over.
    pub(crate) rolling_epoch: HashMap<String, usize>,
    /// The ticket probability the coin last COMPARED for each net, captured AT THE DRAW
    /// (`step_one_net_in_frame`).
    pub(crate) last_ticket_p: HashMap<String, f32>,
    /// The ticket WINNERS of the last dealt clock (`ticket_winners`), so the debug card and the
    /// cap read one decision.
    pub(crate) last_ticket_winners: std::collections::HashSet<String>,
    /// Wall-clock start for the wall-clock stop criterion.
    pub(crate) started_at_wall: std::time::Instant,
    /// Wall-clock seconds accumulated by EARLIER sessions (stop → resume cycles):
    /// `elapsed_seconds` reports `elapsed_base_secs + started_at_wall.elapsed()`.
    pub(crate) elapsed_base_secs: u64,
    /// Wall-clock start of the CURRENT step (set at the top of the run loop),
    /// per-step logs surface per-step cost — e.g. RL bridges playing full matches.
    pub(crate) step_started_at_wall: std::time::Instant,
    /// Cumulative culls so far (for max_culls stop).
    pub(crate) culls: usize,
    /// The run's tally of evolution events (see [`crate::state::RunAccounting`]):
    /// printed at stop and persisted under `accounting` in `engine.json`.
    pub(crate) accounting: crate::state::RunAccounting,
    /// Set once, at the first evolve clock, when the initial population
    /// counted into `accounting` (see the evolve phase).
    pub(crate) initial_population_counted: bool,
    /// LEARNING PACE (`config.evolution.evolve_every_updates`): the median `U` the field had
    /// when the last rolls were dealt, the debit side of `rolls ∝ Δmedian_U / d`.
    pub(crate) pace_last_deal_u: f32,
    /// FITNESS PACE (`config.evolution.evolve_every_fitness`): the direction-adjusted best
    /// smoothed fitness the field showed on the previous clock, so the gain per clock can be read.
    pub(crate) pace_best_quality: Option<f32>,
    /// FITNESS PACE: smoothed direction-adjusted fitness gain per clock (EMA over the last
    /// [`crate::engine::breed::evolve::FITNESS_SPEED_WINDOW`] clocks), which scales the roll count.
    pub(crate) pace_speed: f32,
    /// The fraction of a roll the pace has accrued but not dealt, per channel — so a slow
    /// trainer is not rounded to "nothing ever" at low shares.
    pub(crate) pace_carry_cross: f32,
    pub(crate) pace_carry_mut: f32,
    /// THIS clock's dealt roll budget, recorded when the clock deals so the reporting layer
    /// (rollup lines, stop card, the `←` cull marks) reads the SAME numbers the loop ran.
    /// `None` = pace off, and `rolls_at` stays the pure share arithmetic.
    pub(crate) clock_rolls: Option<(usize, usize)>,
    /// Children born per step clock — disambiguates same-clock siblings across
    /// evolution rounds, so same-clock children derive distinct seeds.
    pub(crate) children_born_at_clock: HashMap<usize, usize>,
    /// `Minimal` mode: last step's population means (train, eval, fitness)
    /// framed table can show what changed. `None` until the first render.
    pub(crate) minimal_prev_means: Option<(f32, f32, f32)>,
    /// Buffer history rows in memory to minimize slow disk I/O writes.
    /// `history.csv`: one row per live net per step (`append_metrics_csv`).
    pub(crate) history_csv_buffer: String,
    /// Buffer for evolution-event rows — its own `attempts.csv` with its own header:
    /// the two row kinds share no columns, and padding shifted every later column.
    pub(crate) attempts_csv_buffer: String,
    /// Append-only novelty archive: every blueprint this run made, judged by mutation draws.
    pub(crate) novelty: crate::engine::diversity::novelty::Novelty,
    /// What that gate bought at each birth — Δ to the nearest archive, candidates spent
    /// (see [`BirthLedger`]). In memory; the stop card renders it, `attempts.csv` keeps rows.
    pub(crate) births: BirthLedger,
}

/// The inputs a constructor actually CHOOSES.
pub(crate) struct CoreEngineParts {
    pub(crate) run_dir: std::path::PathBuf,
    pub(crate) header: RunHeader,
    pub(crate) config: RaceConfig,
    pub(crate) meta_ctx: crate::engine::config::RunMetaCtx,
    pub(crate) stream: Option<BatchStream>,
    pub(crate) dataset: Option<crate::utils::tabular_data::Dataset>,
    pub(crate) explicit_test_rows: Option<usize>,
    pub(crate) exam: Option<crate::utils::tabular_data::Dataset>,
    pub(crate) fitness: Fitness,
    pub(crate) metrics: Vec<Metric>,
    pub(crate) trainer: crate::trainer::AnyTrainer,
    pub(crate) log_level: crate::engine::config::LogLevel,
    pub(crate) resumed: bool,
}

impl CoreEngine {
    /// Assemble the engine from the chosen parts; every scratch field is initialised HERE, so a new
    /// field cannot be added to one engine and forgotten in the other.
    pub(crate) fn assemble(p: CoreEngineParts) -> Self {
        let novelty = crate::engine::diversity::novelty::Novelty::new(
            p.config.population.pop_size,
            p.config.evolution.mutation_novelty_min,
            p.config.evolution.mutation_novelty_draws,
        );
        let mut engine = Self {
            run_dir: p.run_dir,
            header: p.header,
            config: p.config,
            meta_ctx: p.meta_ctx,
            stream: p.stream,
            dataset: p.dataset,
            explicit_test_rows: p.explicit_test_rows,
            exam: p.exam,
            fitness: p.fitness,
            metrics: p.metrics,
            trainer: p.trainer,
            log_level: p.log_level,
            interrupt_flag: None,
            resumed: p.resumed,
            checkpoint_hook: None,
            step_evolve: StepEvolve::default(),
            step_rl: RlVolume::default(),
            total_train_turns: 0,
            champions: Vec::new(),
            state: RaceState::new(),
            networks: HashMap::new(),
            optimizers: HashMap::new(),
            rolling_fitness: HashMap::new(),
            rolling_train: HashMap::new(),
            rolling_eval: HashMap::new(),
            rolling_metrics: HashMap::new(),
            selection_terms: Vec::new(),
            rolling_epoch: HashMap::new(),
            rolling_trend: HashMap::new(),
            last_ticket_p: HashMap::new(),
            last_ticket_winners: std::collections::HashSet::new(),
            started_at_wall: std::time::Instant::now(),
            elapsed_base_secs: 0,
            step_started_at_wall: std::time::Instant::now(),
            culls: 0,
            accounting: crate::state::RunAccounting::default(),
            initial_population_counted: false,
            pace_last_deal_u: 0.0,
            pace_best_quality: None,
            pace_speed: 0.0,
            pace_carry_cross: 0.0,
            pace_carry_mut: 0.0,
            clock_rolls: None,
            children_born_at_clock: HashMap::new(),
            minimal_prev_means: None,
            history_csv_buffer: String::new(),
            attempts_csv_buffer: String::new(),
            novelty,
            births: BirthLedger::default(),
        };
        // The terms are resolved ONCE here, from the config + the metric list the run registered,
        // so the ranking never reads a stale index.
        engine.apply_selection_metrics();
        engine
    }

    /// Recompute the resolved selection terms from `config.ranking.selection_metrics` + `metrics`.
    pub(crate) fn apply_selection_metrics(&mut self) {
        self.selection_terms = self.config.selection_metric_terms(&self.metrics);
    }

    /// One empty window per configured informative metric, in `metrics` order.
    pub(crate) fn metric_buffers(&self) -> Vec<RollingBuffer> {
        self.metrics
            .iter()
            .map(|_| RollingBuffer::new(self.config.ranking.smoothing_window))
            .collect()
    }
}

// ── Construction ─────────────────────────────────────────────────────────────

impl CoreEngine {
    /// True when per-step detail lines (evolve rollup, per-child lines, checkpoint,
    /// race-start) are emitted — every level except `Minimal` and `None`.
    pub(crate) fn verbose_detail(&self) -> bool {
        !matches!(
            self.log_level,
            crate::engine::config::LogLevel::Minimal | crate::engine::config::LogLevel::None
        )
    }

    /// The run directory this engine writes to (`RunSpec.run_dir`
    /// `results/<timestamp>`) — read back here after construction, e.g. to resume later.
    pub fn run_dir(&self) -> &std::path::Path {
        &self.run_dir
    }

    /// Start a race from a [`RunSpec`](crate::engine::start::run_spec::RunSpec) — the entire argument surface. The engine loads
    /// data, derives the run dir, resolves a seed and writes the self-contained header.
    pub fn from_spec(spec: crate::engine::start::run_spec::RunSpec) -> Result<Self> {
        use crate::engine::start::run_spec::RunSpec as RS;
        let (config, fitness, trainer, seed, run_dir, tabular_data_dir, derived_mode) = match spec {
            RS::Tabular(s) => (
                s.config,
                s.fitness,
                crate::trainer::AnyTrainer::Tabular(s.trainer),
                s.seed,
                s.run_dir,
                Some(s.data_dir),
                crate::engine::config::RunMode::Tabular,
            ),
            // NLP is the SAME dataset path as tabular — the difference is what a sample
            // looks like, which the dataset itself declares (rank-3, ids targets).
            RS::Nlp(s) => (
                s.config,
                s.fitness,
                crate::trainer::AnyTrainer::Tabular(s.trainer),
                s.seed,
                s.run_dir,
                Some(s.data_dir),
                crate::engine::config::RunMode::Nlp,
            ),
            RS::RL(s) => (
                s.config,
                s.fitness,
                crate::trainer::AnyTrainer::Rl(s.trainer),
                s.seed,
                s.run_dir,
                None,
                crate::engine::config::RunMode::Rl,
            ),
        };
        // The spec variant DECIDES the mode; the config's `mode` field is DERIVED
        // `set_run_mode` setter was deleted — disagreement is now unrepresentable).
        let mode_label = match derived_mode {
            crate::engine::config::RunMode::Nlp => "nlp",
            crate::engine::config::RunMode::Rl => "rl",
            _ => "tabular",
        };
        let mut config = config;
        config.mode = derived_mode;
        // A pool NAME is refused here, before data loads and before the first draw: the resolvers'
        // `empty ⇒ all` fallback cannot tell a typo from an empty pool, and a typo that widens
        config
            .validate_search_pools()
            .map_err(|e| crate::utils::error::EngineError::InvalidOptions(e))?;
        // A FRESH run is the only place the attn-only width promise is enforced:
        // resume keeps the widths its record already drew (see `validate_attn_widths`).
        config
            .validate_attn_widths()
            .map_err(|e| crate::utils::error::EngineError::InvalidOptions(e))?;
        // RL mode REQUIRES a reported fitness: there is no dataset, so a (pred, target)
        // scorer has nothing to score. Fail before the run starts, not three steps
        if tabular_data_dir.is_none() && fitness.is_computed() {
            return Err(crate::utils::error::EngineError::InvalidOptions(
                "RL spec requires Fitness::reported(direction, label) — a Computed (pred, target) scorer has no dataset to score against. The trainer must supply the fitness value in StepReport.".to_string(),
            )
            .into());
        }
        // Catch-up toggles are RL-effective only — Tabular always catches up (one shared stream).
        let mut roles = match &tabular_data_dir {
            Some(data_dir) => Some(roles::resolve(data_dir, config.device())?),
            None => None,
        };
        let explicit_test_rows = roles.as_ref().and_then(|r| r.explicit_test_rows);
        let eval_split = roles.as_ref().and_then(|r| r.eval_split.clone());
        let dataset = roles.as_mut().and_then(|r| r.dataset.take());
        // Random seed when omitted: time ^ fastrand (recorded in engine.json).
        let run_seed = seed.unwrap_or_else(|| {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            t ^ fastrand::u64(..)
        });
        let run_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .to_string();
        let run_dir = run_dir.unwrap_or_else(|| std::path::Path::new("results").join(&run_id));
        // Infer dims from data_dir when TopologyOptions leaves them unset (Tabular
        // `None` means "fill from the dataset at run start". RL specs must set them.
        let mut topology_options = config.topology.options;
        let mut topology_errors: Vec<String> = Vec::new();
        if let Some(dataset) = &dataset {
            // eli5: the width of a sample is its LAST axis, so `[n, features]` and
            // `[n, time, features]` both answer the same question.
            let inferred_input_dim = dataset.dims().0;
            let targets_are_ids = dataset.targets_are_ids();
            let inputs_are_ids = dataset.inputs_are_ids();
            let inferred_output_dim = dataset.dims().1;
            if inputs_are_ids {
                // eli5: an id input's last axis is TIME, not the vocabulary — the
                // tensor cannot say how many tokens exist, so the width must come
                // from config (the same rule id targets already follow).
                if topology_options.input_dim.is_none() {
                    topology_errors.push(format!(
                        "data_dir inputs are token ids ({:?}) — set set_topology_input_dim(vocab_size), because ids cannot say how many tokens there are",
                        dataset.inputs.shape()
                    ));
                }
            } else if let Some(user_in) = topology_options.input_dim {
                if user_in != inferred_input_dim {
                    topology_errors.push(format!(
                        "config.topology.options.input_dim = {user_in} but data_dir has {inferred_input_dim} features — set to None to infer, or fix either side"
                    ));
                }
            } else {
                topology_options.input_dim = Some(inferred_input_dim);
            }
            if targets_are_ids {
                // eli5: an Int64 target row is a class ID, so the tensor says
                // WHICH class and never HOW MANY classes exist. Guessing `V`
                // from it would build a 64-wide head for a 65-character vocab.
                if topology_options.output_dim.is_none() {
                    topology_errors.push(format!(
                        "data_dir targets are class ids ({:?}) — set set_topology_output_dim(vocab_size), because ids cannot say how many classes there are",
                        dataset.targets.shape()
                    ));
                }
            } else if let Some(user_out) = topology_options.output_dim {
                if user_out != inferred_output_dim {
                    topology_errors.push(format!(
                        "config.topology.options.output_dim = {user_out} but data_dir has {inferred_output_dim} target columns — set to None to infer, or fix either side"
                    ));
                }
            } else {
                topology_options.output_dim = Some(inferred_output_dim);
            }
        } else {
            if topology_options.input_dim.is_none() {
                topology_errors.push(
                    "RL spec has no dataset — set set_topology_input_dim(..) explicitly"
                        .to_string(),
                );
            }
            if topology_options.output_dim.is_none() {
                topology_errors.push(
                    "RL spec has no dataset — set set_topology_output_dim(..) explicitly"
                        .to_string(),
                );
            }
        }
        if !topology_errors.is_empty() {
            return Err(crate::utils::error::EngineError::InvalidOptions(
                topology_errors.join("; "),
            )
            .into());
        }
        let metrics = config.ranking.metrics.clone();
        // The EVAL share (`eval_share`), clamped by the same bounds the setter uses: this value
        // builds the pools (and, for a single-pool dir, decides how much of the data the race
        let train_eval_split_ratio = config.run.eval_share.clamp(
            crate::engine::config::EVAL_SHARE_MIN,
            crate::engine::config::EVAL_SHARE_MAX,
        );
        let default_batch_size = 16usize;
        // The trainer owns batch geometry (Tabular only), resolved BEFORE the header
        // engine.json records the stream shape the run used. `None` = no stream (RL).
        let (batch_size, eval_batch_size) = match trainer.stream_shape() {
            Some(shape) => (Some(shape.batch_size), Some(shape.eval_batch_size)),
            None => (None, None),
        };

        // The EXAM: resolved by `roles` (a sibling `exam/`, or `test/` beside a ranking `val/`)
        // NEVER concatenated into `dataset` (see `CoreEngine::exam`).
        let exam = roles.as_mut().and_then(|r| r.exam.take());

        let (header_input_dim, header_output_dim) = match &dataset {
            // eli5: same last-axis rule, and ids targets fall back to the width
            // config just validated, so `engine.json` records the real vocab size.
            Some(d) => (
                if d.inputs_are_ids() {
                    topology_options.input_dim.unwrap_or(0)
                } else {
                    d.dims().0
                },
                if d.targets_are_ids() {
                    topology_options.output_dim.unwrap_or(0)
                } else {
                    d.dims().1
                },
            ),
            None => (
                topology_options.input_dim.unwrap_or(0),
                topology_options.output_dim.unwrap_or(0),
            ),
        };
        let mut header = RunHeader::from_race_options_at(
            RunConfig {
                run_id: run_id.clone(),
                // One-argument resume reads this back (`TabularEngine::resume_from`).
                data_dir: tabular_data_dir.as_ref().map(|p| p.display().to_string()),
                engine_mode: Some(mode_label.to_string()),
                run_seed,
                fitness_label: FitnessLabel(fitness.label().to_string()),
                fitness_direction: fitness.direction(),
                input_dim: header_input_dim,
                output_dim: header_output_dim,
                topology_options,
                hidden_dim_pool: config.topology.hidden_dim_pool.clone().unwrap_or(4..=8),
                hidden_dim_stride: config.topology.hidden_dim_stride,
                combine_op_pool: config.topology.combine_op_pool.clone(),
                activation_pool: config.topology.activation_pool.clone(),
                standardize_op_pool: config.topology.standardize_op_pool.clone(),
                body_pool: config.topology.body_pool.clone(),
                heads_pool: config.topology.heads_pool.clone(),
                informative_metrics: metrics.clone(),
                max_steps: config.stop.max_steps,
                // Legacy key, EVAL share (see `DEFAULT_EVAL_SHARE`):
                // value a resume reads back to rebuild the same two pools.
                train_eval_split_ratio: Some(train_eval_split_ratio),
                explicit_test_rows,
                eval_split,
                exam_rows: exam.as_ref().map(|d| d.len()),
                culls: 0,
                run_elapsed_secs: 0,
                children_born_at_clock: HashMap::new(),
                config: ConfigSnapshot::from_config(&config, batch_size, eval_batch_size),
                trainer: trainer.describe(),
            },
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs()
                .to_string(),
        );
        // The eval-permutation era is `checkpoint_every` at birth, and from then on it is whatever
        // THIS file says.
        header.eval_era_every = Some(config.run.checkpoint_every);
        write_engine_json(&run_dir, &header)?;
        // Settle the log sinks now that the run dir exists: `trace_file` opens the sidecar
        // and flushes the buffered start-up block into it; the default closes that buffer.
        super::reporting::logging::settle_run_dir(&run_dir, config.run.trace_file);

        // Seed the initial population internally — [imported elites?] + random draws —
        // deduped and re-rolled so the population always lands at `pop_size`.
        let mut founders: Vec<crate::graph::topology::Topology> = Vec::with_capacity(1);
        let mut seed_source: Option<crate::state::SeedSourceRecord> = None;
        if config.run.champion_previous_load {
            // The compatibility gate reads the candidate's engine.json header,
            // so this run's own header (mode, dims, trainer name) is the input.
            let trainer_name = header
                .trainer
                .as_ref()
                .and_then(|t| t.get("trainer"))
                .and_then(|v| v.as_str());
            // `max_seeds = pop_size`: the WHOLE elite list comes over in rank order,
            // founders are the source's own ranking, never a reshuffle
            match super::founding::seed::resolve_plan(
                config.run.champion_previous_dir.as_deref(),
                // This run's own dir already exists on disk (the header
                // written above), so it would otherwise be "the newest run".
                Some(run_dir.as_path()),
                header.engine_mode.as_deref().unwrap_or(""),
                header.input_dim,
                header.output_dim,
                config.topology.options.seq_len,
                trainer_name,
                config.population.pop_size,
            ) {
                super::founding::seed::SeedOutcome::Seeded(plan) => {
                    let champ = plan.champion();
                    let short = &champ.champion_hash[..8.min(champ.champion_hash.len())];
                    let n = plan.picks.len();
                    // Deliberately a plain emit (not level-filtered), like the skip
                    // branch: the inheritance receipt must be visible at any log level.
                    crate::utils::cfy::emit_always(&crate::utils::cfy::card(
                        "Inheritance",
                        &crate::utils::cfy::kv(&[
                            ("source run".to_string(), plan.source_run_id.clone()),
                            (
                                "source dir".to_string(),
                                plan.source_dir.display().to_string(),
                            ),
                            ("champion".to_string(), short.to_string()),
                            (
                                "ranks inherited".to_string(),
                                if n == 1 {
                                    "rank 1".to_string()
                                } else {
                                    format!("ranks 1..{n}")
                                },
                            ),
                            (
                                "founder slots".to_string(),
                                if n == 1 {
                                    "0".to_string()
                                } else {
                                    format!("0-{}", n - 1)
                                },
                            ),
                        ]),
                        Some(
                            "rank 1 of the source run's final table; the rest follow that table's order",
                        ),
                    ));
                    let elite_hashes: Vec<String> =
                        plan.picks.iter().map(|p| p.champion_hash.clone()).collect();
                    for pick in &plan.picks {
                        founders.push(pick.topology.clone());
                    }
                    seed_source = Some(crate::state::SeedSourceRecord {
                        source_run_id: plan.source_run_id.clone(),
                        source_dir: plan.source_dir.display().to_string(),
                        champion_hash: champ.champion_hash.clone(),
                        champion_params: champ.champion_params,
                        elite_hashes,
                    });
                }
                super::founding::seed::SeedOutcome::Skipped(why) => {
                    // Deliberately a plain emit: a fact about what the run INHERITED must be
                    // visible at any log level. The run continues all-random either way.
                    crate::utils::cfy::emit_always(&crate::utils::cfy::card(
                        "Inheritance",
                        &crate::utils::cfy::kv(&[(
                            "champion_previous_load".to_string(),
                            "skipped".to_string(),
                        )]),
                        Some(&format!("{why} — starting from an all-random population")),
                    ));
                }
            }
        }
        let initial_topologies = super::founding::population::fill_unique(
            &config,
            run_seed,
            founders,
            config.population.pop_size,
        );
        // Every seeded slot is labeled by origin, so `nets/*.json` and `attempts.csv` say
        // which source elite it came from instead of a bare `founder-N`.
        let initial_topologies: Vec<(crate::graph::topology::Topology, Option<String>)> =
            initial_topologies
                .into_iter()
                .enumerate()
                .map(|(ordinal, topo)| {
                    let label = seed_source.as_ref().and_then(|rec| {
                        rec.elite_hashes.get(ordinal).map(|hash| {
                            format!("seed:{}:{}", rec.source_run_id, &hash[..8.min(hash.len())])
                        })
                    });
                    (topo, label)
                })
                .collect();
        // Provenance goes in the header — including on disk, hence the second
        // write (the first happened before the population was resolved).
        if seed_source.is_some() {
            header.run_topology_source = seed_source.clone();
            write_engine_json(&run_dir, &header)?;
        }

        // Shared batch stream — engine infrastructure (Tabular only). The trainer may
        // shape batch sizes, but the split ratio is not overridable: held-out comparability.
        let batch_stream = match &dataset {
            Some(dataset) => {
                // Two stream layouts: explicit `{train, test}` dirs → pools by construction (no
                // leak possible), or a single pool → the classic seeded shuffle split.
                let split = match explicit_test_rows {
                    Some(test_len) => {
                        PoolSplit::explicit(dataset.len() - test_len, test_len, run_seed)
                    }
                    None => PoolSplit::stratified(dataset, train_eval_split_ratio, run_seed),
                };
                Some(
                    BatchStream::new(run_seed, batch_size.unwrap_or(default_batch_size), split)
                        .with_eval_batch_size(eval_batch_size.unwrap_or(default_batch_size))
                        .with_checkpoint_every(config.run.checkpoint_every)
                        .with_batch_resample(config.run.batch_resample)
                        .stratified(dataset),
                )
            }
            None => None,
        };

        let log_level = config.run.log_level;
        let meta_ctx = crate::engine::config::RunMetaCtx {
            input_dim: header.input_dim,
            output_dim: header.output_dim,
            batch_size: batch_stream.as_ref().map(|s| s.batch_size()),
            dropout_prob: header.topology_options.dropout_prob,
            fitness_label: header.fitness_label.0.clone(),
            direction: format!("{:?}", header.fitness_direction).to_lowercase(),
            pop_size: config.population.pop_size,
            run_seed,
        };

        let novelty = crate::engine::diversity::novelty::Novelty::new(
            config.population.pop_size,
            config.evolution.mutation_novelty_min,
            config.evolution.mutation_novelty_draws,
        );
        let mut engine = CoreEngine {
            run_dir,
            header,
            dataset,
            explicit_test_rows,
            exam,
            config: RaceConfig { ..config },
            meta_ctx,
            stream: batch_stream,
            fitness,
            metrics,
            state: RaceState::new(),
            history_csv_buffer: String::new(),
            attempts_csv_buffer: String::new(),
            novelty,
            births: BirthLedger::default(),
            networks: HashMap::new(),
            optimizers: HashMap::new(),
            rolling_fitness: HashMap::new(),
            rolling_train: HashMap::new(),
            rolling_eval: HashMap::new(),
            rolling_metrics: HashMap::new(),
            selection_terms: Vec::new(),
            rolling_epoch: HashMap::new(),
            rolling_trend: HashMap::new(),
            last_ticket_p: HashMap::new(),
            last_ticket_winners: std::collections::HashSet::new(),
            started_at_wall: std::time::Instant::now(),
            elapsed_base_secs: 0,
            step_started_at_wall: std::time::Instant::now(),
            culls: 0,
            accounting: crate::state::RunAccounting::default(),
            initial_population_counted: false,
            pace_last_deal_u: 0.0,
            pace_best_quality: None,
            pace_speed: 0.0,
            pace_carry_cross: 0.0,
            pace_carry_mut: 0.0,
            clock_rolls: None,
            children_born_at_clock: HashMap::new(),
            step_evolve: StepEvolve::default(),
            step_rl: RlVolume::default(),
            total_train_turns: 0,
            champions: Vec::new(),
            minimal_prev_means: None,
            log_level,
            interrupt_flag: None,
            resumed: false,
            checkpoint_hook: None,
            trainer,
        };

        // Seed the initial population internally — transparent to the user,
        // like the old generational engine where `run` was the only call.
        engine.seed_population_labeled(initial_topologies, None)?;

        Ok(engine)
    }

    /// Install a RUNTIME observer, called after each durable checkpoint tick with
    /// the tick's clock.
    ///
    /// eli5: a checkpoint already saves the frontier, weights and CSVs; this is how
    /// a caller adds its own reading of the SAME moment (the transformer example
    /// prints the champion's text there). It is not a config value: closures have no
    /// on-disk form, so a resume starts without it.
    pub fn set_checkpoint_hook(
        &mut self,
        hook: impl Fn(&CoreEngine, usize) + Send + Sync + 'static,
    ) {
        self.checkpoint_hook = Some(Box::new(hook));
    }

    /// The run id back to the caller (for logs / tool use).
    pub fn run_id(&self) -> &str {
        &self.header.run_id
    }

    /// The run seed back to the caller.
    pub fn run_seed(&self) -> u64 {
        self.header.run_seed
    }

    /// The eval-permutation era length this engine's stream was built
    pub fn eval_era_every(&self) -> usize {
        self.stream
            .as_ref()
            .map(|s| s.checkpoint_every())
            .unwrap_or(0)
    }

    /// The current step clock — read from any live net's recorded step (after
    /// group steps every live net is at the same step). 0 when the population is empty.
    pub fn step_clock(&self) -> usize {
        // The next clock is one past the last clock any live net trained — read
        // RECORDED clock, not `state.step`: a mid-run insert skips its birth clock.
        self.state
            .live_hashes()
            .iter()
            .filter_map(|h| self.state.net(h))
            .filter_map(|s| s.last_metrics.as_ref().map(|m| m.step))
            .max()
            .map(|last| last + 1)
            .unwrap_or(0)
    }

    /// The live population count.
    pub fn live_count(&self) -> usize {
        self.state.live_count()
    }

    /// Expose the underlying population state.
    pub fn state(&self) -> &RaceState {
        &self.state
    }

    /// Populate the population from finalized topologies (internal — `new` calls
    /// this; resume replays from disk): each built on the device, fresh Adam.
    #[cfg(test)]
    fn seed_population_internal(
        &mut self,
        topologies: Vec<crate::graph::topology::Topology>,
        initial_fitness: Option<f32>,
    ) -> Result<()> {
        let labeled = topologies.into_iter().map(|t| (t, None)).collect();
        self.seed_population_labeled(labeled, initial_fitness)
    }

    /// [`Self::seed_population_internal`] with per-slot lineage labels: slot 0
    /// seeded run carries `seed:<run id>:<hash>` instead of `founder-0`.
    fn seed_population_labeled(
        &mut self,
        topologies: Vec<(crate::graph::topology::Topology, Option<String>)>,
        initial_fitness: Option<f32>,
    ) -> Result<()> {
        for (ordinal, (topo, label)) in topologies.iter().enumerate() {
            let net = Network::build_with_dtype(topo, self.config.device(), self.config.dtype())?;
            // Lineage: founders are labeled `founder-<ordinal>`, distinct from `random` /
            // `crossover-*` origins; a label supplied by the caller (the champion) wins.
            let origin = label
                .clone()
                .unwrap_or_else(|| format!("founder-{ordinal}"));
            let mut state = NetState::new(topo, 0, Some(origin))?;
            state.stamp_meta(&net, &self.meta_ctx);
            // Founders are the first guests on the novelty list: a mutation must not clone one.
            self.novelty.push(topo);
            let hash = state.hash.clone();
            let opt = self.trainer.make_optimizer(&net);
            self.networks.insert(hash.clone(), net);
            self.optimizers.insert(hash.clone(), opt);
            self.rolling_fitness.insert(
                hash.clone(),
                RollingBuffer::new(self.config.ranking.smoothing_window),
            );
            self.rolling_train.insert(
                hash.clone(),
                RollingBuffer::new(self.config.ranking.smoothing_window),
            );
            self.rolling_eval.insert(
                hash.clone(),
                RollingBuffer::new(self.config.ranking.smoothing_window),
            );
            let metric_bufs = self.metric_buffers();
            self.rolling_metrics.insert(hash.clone(), metric_bufs);
            self.rolling_epoch.insert(hash.clone(), 0);
            self.rolling_trend.insert(hash.clone(), Default::default());
            self.state.insert(state, initial_fitness);
        }
        let count = self.state.live_count();
        // The init line names the inheritance — "populated 100 live nets" says nothing
        // about whether one came from a previous experiment. Silent when all locks.
        let seeded_slots = topologies
            .iter()
            .filter(|(_, label)| label.is_some())
            .count();
        // CFY: the init line is a table; inheritance provenance becomes its own rows.
        let rows: Vec<(String, String)> = vec![
            ("live nets".to_string(), count.to_string()),
            ("run dir".to_string(), self.run_dir.display().to_string()),
            ("seeded slots".to_string(), seeded_slots.to_string()),
        ];
        // The inheritance receipt (source run, source dir, champion, ranks, founder slots) is the `Inheritance` card emitted when the plan resolves — repeating three of those rows…
        crate::utils::cfy::emit(&crate::utils::cfy::card(
            "Race init",
            &crate::utils::cfy::kv(&rows),
            Some(if seeded_slots == 0 {
                "all-random founder batch"
            } else {
                "seeded slots inherit a previous experiment's champion topology"
            }),
        ));
        Ok(())
    }

    // ── The run loop ────────────────────────────────────────────────────────

    /// Run the step-race loop until a stop criterion fires: one step_clock per
    /// iteration — same batch, same eval, then the evolve rolls cull and replace.
    pub fn run(&mut self) -> Result<StopReason> {
        // Keep the stream's eval-rotation cadence in lockstep with the checkpoint cadence —
        // post-construction config edit must not desync era numbering — but ONLY on a fresh run.
        if !self.resumed {
            if let Some(stream) = self.stream.as_mut() {
                stream.set_run_checkpoint_every(self.config.run.checkpoint_every);
            }
            // The record follows the run that is actually starting: a config edit between
            // construction and `run` would otherwise leave `engine.json` naming an era this run
            if self.header.eval_era_every != Some(self.config.run.checkpoint_every) {
                self.header.eval_era_every = Some(self.config.run.checkpoint_every);
                if let Err(e) = crate::state::write_engine_json(&self.run_dir, &self.header) {
                    tracing::warn!("engine.json eval-era record failed: {e}");
                }
            }
        }
        // CFY: the whole start-up block is comfy tables — a run manifest (B), a search-space
        // section (A), a trainer section, and the log legend as a card footnote (E).
        if self.verbose_detail() {
            let ops = self
                .config
                .resolved_crossover_ops()
                .map(|ops| {
                    ops.iter()
                        .map(|o| match o {
                            crate::evolution::crossover::CrossoverOp::OnePoint => "one-point",
                            crate::evolution::crossover::CrossoverOp::Uniform => "uniform",
                            crate::evolution::crossover::CrossoverOp::OnePointTail => {
                                "one-point-tail"
                            }
                        })
                        .collect::<Vec<&str>>()
                        .join(",")
                })
                .unwrap_or_else(|e| format!("INVALID({e})"));
            let acts = if self.config.topology.activation_pool.is_empty() {
                "all".to_string()
            } else {
                self.config.topology.activation_pool.join(",")
            };
            let combines = if self.config.topology.combine_op_pool.is_empty() {
                "default-safe(add,mean,max,min)".to_string()
            } else {
                self.config.topology.combine_op_pool.join(",")
            };
            let std_ops = if self.config.topology.standardize_op_pool.is_empty() {
                "all".to_string()
            } else {
                self.config.topology.standardize_op_pool.join(",")
            };
            let mut manifest: Vec<(String, String)> = vec![
                ("run_id".to_string(), self.header.run_id.clone()),
                ("seed".to_string(), self.header.run_seed.to_string()),
                ("pid".to_string(), std::process::id().to_string()),
                (
                    "mode".to_string(),
                    self.header
                        .engine_mode
                        .clone()
                        .unwrap_or_else(|| crate::utils::cfy::NO_VALUE.to_string()),
                ),
                (
                    "pop_size".to_string(),
                    self.config.population.pop_size.to_string(),
                ),
                (
                    "max_steps".to_string(),
                    self.config
                        .stop
                        .max_steps
                        .map(|m| m.to_string())
                        .unwrap_or_else(|| "unbounded".to_string()),
                ),
                (
                    "smoothing_window (K)".to_string(),
                    self.config.ranking.smoothing_window.to_string(),
                ),
                (
                    "mean_type".to_string(),
                    self.config.ranking.mean_type.to_string(),
                ),
                (
                    "checkpoint_every".to_string(),
                    self.config.run.checkpoint_every.to_string(),
                ),
                (
                    "crossover_turnover".to_string(),
                    if self.config.evolution.crossover_share > 0.0 {
                        format!(
                            "{}{} ({} roll(s))",
                            fmt_cfg(self.config.evolution.crossover_share * 100.0),
                            self.pace_unit_cell(),
                            self.rolls_at(RollKind::Crossover)
                        )
                    } else {
                        "off".to_string()
                    },
                ),
                (
                    "mutate_turnover".to_string(),
                    if self.config.evolution.mutation_share > 0.0 {
                        format!(
                            "{}{} ({} roll(s))",
                            fmt_cfg(self.config.evolution.mutation_share * 100.0),
                            self.pace_unit_cell(),
                            self.rolls_at(RollKind::Mutation)
                        )
                    } else {
                        "off".to_string()
                    },
                ),
                (
                    "crossover_selection".to_string(),
                    self.config.evolution.crossover_selection.to_string(),
                ),
                (
                    "champion_count".to_string(),
                    self.config.population.champion_count.to_string(),
                ),
                (
                    "train_merit_learn_only".to_string(),
                    self.config.lottery.train_merit_learn_only.to_string(),
                ),
                (
                    "train_merit_p_min (p_min)".to_string(),
                    fmt_cfg(self.config.lottery.train_merit_p_min),
                ),
                (
                    "train_merit_p_max (p_max)".to_string(),
                    fmt_cfg(self.config.lottery.train_merit_p_max),
                ),
                (
                    "train_ticket_max (ticket_max)".to_string(),
                    fmt_cfg(self.train_ticket_max()),
                ),
                // Which NET the ticket favours, on both legs, spelled out so a reader does not
                // have to interpret a pair of booleans.
                (
                    "train_ticket".to_string(),
                    self.config.lottery.train_ticket.to_string(),
                ),
                ("lottery tilt".to_string(), self.lottery_tilt().to_string()),
                (
                    "feature_split_pool".to_string(),
                    self.config.feature_split_pool_names().join(", "),
                ),
                // The one knob that edits an INHERITED gene after crossover: masks, node ops, port
                // activations and dropout.
                (
                    "topology drift".to_string(),
                    if self.config.topology.drift_prob > 0.0 {
                        fmt_cfg(self.config.topology.drift_prob)
                    } else {
                        "0 (exact inheritance)".to_string()
                    },
                ),
                (
                    "fitness".to_string(),
                    format!(
                        "{} ({})",
                        self.meta_ctx.fitness_label, self.meta_ctx.direction
                    ),
                ),
                ("input_dim".to_string(), self.meta_ctx.input_dim.to_string()),
                (
                    "output_dim".to_string(),
                    self.meta_ctx.output_dim.to_string(),
                ),
                (
                    "batch_size".to_string(),
                    self.meta_ctx
                        .batch_size
                        .map(|b| b.to_string())
                        .unwrap_or_else(|| crate::utils::cfy::NO_VALUE.to_string()),
                ),
                (
                    "dropout".to_string(),
                    format!("{}", self.meta_ctx.dropout_prob),
                ),
                ("build".to_string(), build_stamp()),
            ];
            // Knobs that silently change what a run MEANS — kept beside the identity
            // resumed command stays reconstructible from the log alone.
            for (k, v) in [
                (
                    "crossover_cull_policy",
                    self.config.evolution.crossover_cull_policy.to_string(),
                ),
                (
                    "mutation_cull_policy",
                    self.config.evolution.mutation_cull_policy.to_string(),
                ),
                (
                    "champion_save",
                    self.config.run.champion_save_topology.to_string(),
                ),
                (
                    "probation_steps",
                    self.config.population.mutation_probation_steps.to_string(),
                ),
                (
                    "crossover_probation_steps",
                    self.config.population.crossover_probation_steps.to_string(),
                ),
                (
                    "shield_rank_one",
                    self.config.population.shield_rank_one.to_string(),
                ),
            ] {
                manifest.push((k.to_string(), v));
            }
            // The rest of what a reader needs to describe the run without opening
            // `engine.json`: the split, recovery, breeding gates, ranking terms, stop
            // conditions, artifacts and inheritance.
            manifest.extend(semantic_rows(&self.config));
            // Emit in READING order, not construction order: these rows arrive from three
            // producers (the identity vec, the gates loop, `semantic_rows`), and a topic's
            // knobs must not end up split between the top and the bottom of the card.
            let manifest = in_reading_order(manifest);
            crate::utils::cfy::emit(&crate::utils::cfy::card(
                "Run manifest",
                &crate::utils::cfy::kv(&manifest),
                None,
            ));
            // The legend: every word and symbol the step lines use, defined ONCE next arithmetic it names.
            let legend_rows: Vec<(String, String)> = vec![
                (
                    "numbers".to_string(),
                    "|v| ≥ 10 → 1 decimal · 1 ≤ |v| < 10 → 2 · |v| < 1 → 4".to_string(),
                ),
                (
                    "reading".to_string(),
                    format!(
                        "avg = mean of the last K={} readings{} · spread = how variable those readings are · SE = spread/√n = how well the mean is known · n = readings behind it",
                        self.config.ranking.smoothing_window,
                        if self.config.ranking.policy_scoped_fitness {
                            " taken on the CURRENT weights (policy-scoped fitness: n resets at every real update, so `n = 1` is one datapoint of one policy, no spread)"
                        } else {
                            ""
                        }
                    ),
                ),
                (
                    "score".to_string(),
                    format!(
                        "score{} = the window CENTRE in `{}`, plus any `selection_metrics` terms (each a metric's smoothed centre × its weight — `COMPOSITE` on the line when terms exist). What the ranking sorts on; the rollup's `±` is the `σ` ACROSS the live scores, not one net's window spread. A row's `spread` is printed for diagnosis, not charged",
                        self.fitness.direction().arrow(),
                        self.config.ranking.mean_type
                    ),
                ),
                (
                    "counts".to_string(),
                    "ran = ticketed + crown · ticketed = won + exempt · graded = won + idled · live = ran + held back · expected = graded × avg ticket chance, drawn = won · ★ = champion rank + seat term"
                        .to_string(),
                ),
                (
                    "glyphs".to_string(),
                    "← the net this channel's cull takes next (crossover before mutation, so the two never name the same row) · ★ on the RANK cell = inside the champion slice, on fit = saved as a champion · ↑/↓ the window centre's direction, read in the run's own metric direction (↑ = getting better) · → the net the next ticket draw pays most · e = ran without a ticket (shield) · b = still inside its cull shield · r<n> = recovery retries spent · n = no update yet · ⏱ = the learning pace dealt no roll this clock, so ← names the NEXT deal's net · ⚠ = a champion-rank cull already happened"
                        .to_string(),
                ),
                (
                    "seats".to_string(),
                    "seat = a champion reserve · wait = clocks to serve before sitting · term = clocks a seat may be held; a completed term is a scheduled rotation, not a loss"
                        .to_string(),
                ),
                (
                    "words".to_string(),
                    "idled = the lottery withheld this clock's train+eval · exempt = crown or born shield, always runs · ticket = one clock of train+eval · trained n of m = optimizer updates over clocks lived"
                        .to_string(),
                ),
            ];
            let legend = crate::utils::cfy::table_wrapped(&["abbrev", "description"], &legend_rows);
            crate::utils::cfy::emit(&crate::utils::cfy::card("Legend", &legend, None));

            // The genotype's structural bounds: without these the card names
            // pools but hides how big a net may get, which is half the search space.
            let topo = self.config.topology.options;
            let mut search_rows = vec![
                ("crossover_ops".to_string(), ops),
                ("activations".to_string(), acts),
                ("combine".to_string(), combines),
                ("standardize".to_string(), std_ops),
                (
                    "hidden_dim_pool".to_string(),
                    match &self.config.topology.hidden_dim_pool {
                        Some(r) => format!(
                            "{}..={} (stride {})",
                            r.start(),
                            r.end(),
                            self.config.topology.hidden_dim_stride
                        ),
                        None => "default 4..=8".to_string(),
                    },
                ),
                (
                    "hidden_nodes".to_string(),
                    format!(
                        "{}..={}",
                        topo.min_hidden_num_nodes, topo.max_hidden_num_nodes
                    ),
                ),
                (
                    "hidden_inputs".to_string(),
                    format!(
                        "{}..={}",
                        topo.min_hidden_inputs_per_node, topo.max_hidden_inputs_per_node
                    ),
                ),
                (
                    "hidden_outputs".to_string(),
                    format!(
                        "{}..={}",
                        topo.min_hidden_outputs_per_node, topo.max_hidden_outputs_per_node
                    ),
                ),
            ];
            // The gene a newborn starts with, beside the bounds it is drawn inside.
            search_rows.extend(genotype_rows(&self.config));
            let search = crate::utils::cfy::kv(&search_rows);
            crate::utils::cfy::emit(&crate::utils::cfy::card("Search space", &search, None));

            // ── Resolved: what those knobs actually BECOME ─────────────────
            // eli5: the card above lists what a founder MAY draw; this one says what
            // the run WILL do once aliases are read and defaults filled in. The two
            // differ exactly where a run is easy to misread — `attn` in the pool but
            // no time axis (attention impossible), an empty heads pool (the default),
            // or a pool spelled `mha`/`dense`. Printed beside the pools, not only in
            // the config file, so the numbers a reader audits are the resolved ones.
            let resolved = crate::engine::reporting::resolved::resolved_rows(&self.config);
            crate::utils::cfy::emit(&crate::utils::cfy::card(
                "Resolved",
                &crate::utils::cfy::kv(&resolved),
                Some("what the pools above actually mean"),
            ));

            // The trainer's own self-description: the only visible record of trainer-side
            // knobs (challenge trigger, schedules, clipping), which left with the trainer.
            if let Some(trainer) = self.header.trainer.as_ref() {
                let rows = crate::engine::reporting::summarize_rows(trainer);
                if !rows.is_empty() {
                    crate::utils::cfy::emit(&crate::utils::cfy::card(
                        "Trainer",
                        &crate::utils::cfy::kv(&rows),
                        None,
                    ));
                }
            }
        }

        // ── Graceful Ctrl+C (always on) ─────────────────────────────────

        // One SIGINT sets the flag: the loop abandons the in-flight step at the next
        // boundary and takes the same artifact path as a natural stop. A second force-kills.
        let interrupted = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        {
            let flag = interrupted.clone();
            let first = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let _ = ctrlc::set_handler(move || {
                if first.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    // Second press: the user is done waiting.
                    std::process::exit(130);
                }
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
                // CFY: the interrupt notice is a table, kept on stderr so it does
                // disturb the `Minimal` frame's stdout redraw.
                eprintln!(
                    "{}",
                    crate::utils::cfy::card(
                        "Ctrl+C",
                        &crate::utils::cfy::kv(&[(
                            "action".to_string(),
                            "graceful shutdown at the next step boundary".to_string(),
                        )]),
                        Some("press again to force-kill"),
                    )
                );
            });
        }
        self.interrupt_flag = Some(interrupted);

        loop {
            let clock = self.step_clock();
            // Pre-flight stop for a RESUMED race: the clock came from disk, so the budget may
            // ALREADY be spent (`--max-steps` at or under the recorded clock).
            if self.resumed {
                // `check_stop_before_clock`, not `check_stop`: at the TOP of a clock the budget
                // predicate is `clock >= max`, one clock apart from the bottom-of-loop form.
                if let Some(reason) = self.check_stop_before_clock(clock) {
                    return self.finish_race(reason, clock.saturating_sub(1));
                }
            }
            self.step_started_at_wall = std::time::Instant::now();
            // Per-step accumulators start empty; the rollup at the END
            // step reads them (it is the last line printed for the step).
            self.step_rl = RlVolume::default();

            // ── 0. evolve — now BEFORE the crown deal and the group step ────

            // The pipeline order is evolve → deal → step, so a clock's logs read in order.
            // Clock 0 is skipped, and a child born here is excluded from this clock's group.
            if clock > 0 {
                // ── 3. evolve — always, two independent roll groups ─────────────

                // ONE log line per roll, emitted here from the loop — outcome details travel up
                // from the evolve helpers as plain strings. 15 rolls ⇒ 15 lines.
                let mut cross_fired = 0usize;
                let mut cross_survived = 0usize;
                let mut cross_discarded = 0usize;
                let mut cross_attempts = 0usize;
                let mut mutate_fired = 0usize;
                let culls_before = self.culls;
                // A share supersedes the fixed rolls; `0.0` keeps the pre-knob path bit for bit.
                // A LEARNING PACE (`evolve_every_updates`) deals that share per UPDATES the field
                // gained, not per clock — `deal_rolls` records the budget so every later read of
                // `rolls_at` in this clock (rollup, card, `←` marks) sees the same numbers.
                let (cross_total, mutate_total) = self.deal_rolls(clock);
                // The cull shield is a POPULATION-level fact: when nobody is cull-eligible,
                // roll would be spent for nothing — say it once. Derived draws shift no later roll.
                let evolve_allowed = self.evolution_allowed(clock);
                if !evolve_allowed {
                    self.accounting.deferred_clocks += 1;
                    // THE INIT PROBATION (`set_pop_init_probation_steps`) is DECLARED, not emergent: while the clock is inside it the rolls are withheld by the run's own arithmetic, so the…
                    if clock < self.config.population.init_probation_steps {
                        info!(
                            "step {} │ evolution deferred: init probation — the run opens with {} clock(s) of no culls or births, so evolution starts at clock {} ({} crossover + {} mutation roll(s) forgone)",
                            clock,
                            self.config.population.init_probation_steps,
                            self.config.population.init_probation_steps,
                            cross_total,
                            mutate_total,
                        );
                    } else {
                        // The windows are NAMED, with their lengths: "no cull-eligible net" alone reads as a stuck engine, while `k=5` beside it makes it arithmetic.
                        info!(
                            "step {} │ evolution deferred: no cull-eligible net — every non-champion net is inside its cull shield window (crossover k={}, mutation k={} updates) or champion ({} crossover + {} mutation roll(s) forgone; nothing culled/born) · the shield is served by UPDATES, not clocks, so it outlasts the run only if its net never trains",
                            clock,
                            self.config.population.crossover_probation_steps,
                            self.config.population.mutation_probation_steps,
                            cross_total,
                            mutate_total,
                        );
                    }
                }
                // The initial batch is whatever is alive at the FIRST evolve clock — nothing
                // inserted yet and this clock's culls come later, so it is the founder batch.
                if !self.initial_population_counted {
                    self.initial_population_counted = true;
                    let initial: Vec<String> = self.state.live_hashes();
                    let inherited = initial
                        .iter()
                        .filter(|h| {
                            self.state
                                .net(h)
                                .and_then(|s| s.created_from.as_deref())
                                .is_some_and(|c| c.starts_with("seed:"))
                        })
                        .count();
                    self.accounting.founders = initial.len() - inherited;
                    self.accounting.inherited_founders = inherited;
                    self.accounting.born = initial.len();
                }
                self.accounting.crossover_rolls += cross_total;
                self.accounting.mutation_rolls += mutate_total;
                // 3a.
                for roll in 0..cross_total {
                    if !evolve_allowed {
                        break; // nobody to cull: the whole batch is forgone
                    }
                    if self.state.live_count() < 2 {
                        info!(
                            "step {} │ crossover roll {} of {} skipped (pop < 2)",
                            clock,
                            roll + 1,
                            cross_total,
                        );
                        break; // not enough population to evolve
                    }
                    // Every dealt roll attempts: the turnover already decided the count.
                    cross_fired += 1;
                    // A crossover roll retries the FULL attempt (fresh parents) up
                    // fixed budget; a roll that still produces nothing is discarded.
                    let max_attempts = CROSSOVER_ATTEMPTS;
                    let mut attempt = 0usize;
                    let outcome = loop {
                        attempt += 1;
                        let out = self.evolve_crossover_child(clock, roll, attempt)?;
                        if out.survived {
                            cross_survived += 1;
                            break out;
                        }
                        if out.no_slot {
                            // Hard shield: no cull-eligible victim. Retrying cannot change that within
                            // clock, and it is not a discard (no child was ever built).
                            break out;
                        }
                        if attempt >= max_attempts {
                            cross_discarded += 1;
                            break out;
                        }
                        // retry — the prior attempt's detail is superseded
                        let _ = &out;
                    };
                    // Attempts are the roll cost, so they count whichever way
                    // the roll ended (a spent roll paid for its tries too).
                    cross_attempts += attempt;
                    // A roll that BUILT a child is a real event (info); one that paid its attempts
                    // and produced nothing is per-roll detail, already carrying its counters.
                    if outcome.survived {
                        let draws = if attempt == 1 {
                            "1 parent draw".to_string()
                        } else {
                            format!("{attempt} parent draws")
                        };
                        info!(
                            "step {} │ crossover roll {} of {} → {} ({draws})",
                            clock,
                            roll + 1,
                            cross_total,
                            outcome.detail,
                        );
                    } else {
                        debug!(
                            "step {} │ crossover roll {} of {}: {}",
                            clock,
                            roll + 1,
                            cross_total,
                            outcome.detail,
                        );
                    }
                }
                // 3b. mutation rolls: random immigrants.
                for roll in 0..mutate_total {
                    if !evolve_allowed {
                        break; // nobody to cull: the whole batch is forgone
                    }
                    if self.state.live_count() == 0 {
                        info!(
                            "step {} │ mutation roll {} of {} skipped (pop empty)",
                            clock,
                            roll + 1,
                            mutate_total,
                        );
                        break;
                    }
                    match self.evolve_random_immigrant(clock, roll)? {
                        Some(detail) => {
                            mutate_fired += 1;
                            info!(
                                "step {} │ mutation roll {} of {} → {}",
                                clock,
                                roll + 1,
                                mutate_total,
                                detail,
                            );
                        }
                        // Hard shield: the roll is spent with nothing culled and no immigrant built —
                        // fresh net is never evicted. Per-roll detail; the rollup carries the verdict.
                        None => {
                            self.accounting.mutation_blocked += 1;
                            // Same shape as the crossover shield's line — one
                            // fact, one spelling (`{group} n/N: detail`).
                            debug!(
                                "step {} │ mutation roll {} of {}: {}",
                                clock,
                                roll + 1,
                                mutate_total,
                                self.no_cull_roll_detail("mutation"),
                            )
                        }
                    }
                }
                // The run's accounting rides the same counters the step
                // summary uses — one place to update, no second bookkeeping.
                self.accounting.crossover_fired += cross_fired;
                self.accounting.crossover_attempts += cross_attempts;
                self.accounting.crossover_discarded += cross_discarded;
                self.accounting.crossover_children += cross_survived;
                self.accounting.mutation_fired += mutate_fired;
                self.accounting.immigrants += mutate_fired;
                self.accounting.born += cross_survived + mutate_fired;
                // Evolve-phase summary for the `Minimal` table (rendered in the NEXT step's
                // frame), reusing the roll counts already computed — no extra instrumentation.
                self.step_evolve = StepEvolve {
                    culls: self.culls - culls_before,
                    inserts: cross_survived + mutate_fired,
                    cross_fired,
                    cross_survived,
                    cross_discarded,
                    mutate_fired,
                };
            }

            // ── 1. group step: every live net on the same shared batch ──────

            // A child born above is deliberately NOT in this clock's group (it skipped
            // birth clock), keeping the `entered_at_step + 1` metric-row contract.
            let mut hashes: Vec<String> = self
                .state
                .live_hashes()
                .into_iter()
                .filter(|h| {
                    clock == 0
                        || self
                            .state
                            .net(h)
                            .map(|s| s.entered_at_step != clock)
                            .unwrap_or(true)
                })
                .collect();
            // A birth clock is skipped only when somebody ELSE can carry the clock.
            if hashes.is_empty() {
                hashes = self.state.live_hashes();
            }
            if hashes.is_empty() {
                crate::utils::cfy::emit(&crate::utils::cfy::card(
                    "Race",
                    &crate::utils::cfy::kv(&[("live nets".to_string(), "0".to_string())]),
                    Some("population empty — stopping"),
                ));
                return Ok(StopReason::MaxSteps);
            }
            // 1a.
            if self.trainer.wants_pop_phase() {
                // One pass over the map — multiple get_mut borrows stored
                // once don't compile (NLL), but iter_mut does.
                let live: std::collections::HashSet<&String> = hashes.iter().collect();
                let mut nets: Vec<(String, &mut Network)> = self
                    .networks
                    .iter_mut()
                    .filter(|(h, _)| live.contains(h))
                    .map(|(h, net)| (h.clone(), net))
                    .collect();
                self.trainer.pop_phase(&mut nets, clock);
            }
            // One lottery field per clock, built BEFORE anyone steps: every net is graded against
            // the same pre-clock readings (order-independent) and the walk over live nets happens
            let lottery = self.lottery_frame();
            // THE CLOCK'S TICKETS, decided ONCE before anyone steps: `ticket_winners` applies the
            // `train_ticket_max` cap to the coin's winners and never starves the whole group.
            let ticket_winners = lottery.map(|frame| self.ticket_winners(&hashes, frame, clock));
            self.last_ticket_winners = ticket_winners.clone().unwrap_or_default();
            // The rollup is the only consumer of the skipped-update tally, so its two O(n) sums
            // only run when a line will actually be printed.
            let rollup_on = self.log_level == crate::engine::config::LogLevel::Summ;
            // The lottery's own tally for this clock: a per-net snapshot of the IDLE counters
            // (clocks it has left the net untrained and unmeasured), so after the loop the rollup
            let lottery_line_on = self.lottery_line_on(lottery.is_some());
            // The lottery's per-net card, printed BEFORE anyone steps: every number
            // input to this clock's coin — the same `frame` handed to `step_one_net_in_frame` below
            if lottery_line_on {
                if let Some(frame) = lottery {
                    // The per-net card is the DEBUG view: at Summ a population of 88 would redraw
                    // 88 rows every clock.
                    if tracing::enabled!(tracing::Level::DEBUG) {
                        self.log_lottery_card(clock, frame);
                    }
                }
            }
            // BOTH ledgers, snapshotted before the loop: the idle one answers "who got no
            // ticket" under the default contract, the act-only one under learn-only.
            let ledger_before: Vec<(usize, usize)> = if lottery_line_on {
                hashes
                    .iter()
                    .map(|h| {
                        self.state
                            .net(h)
                            .map(|s| (s.idle_clocks(), s.frozen_clocks()))
                            .unwrap_or((0, 0))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            for hash in &hashes {
                // Mid-step Ctrl+C: abandon the step immediately. Nothing of it is recorded —
                // history, checkpoints and buffers stay consistent at step-1.
                if let Some(flag) = &self.interrupt_flag {
                    if flag.load(std::sync::atomic::Ordering::SeqCst) {
                        info!(
                            "step {} │ interrupted mid-step — abandoning (no partial records), shutting down gracefully",
                            clock
                        );
                        // Skip to the post-race sequence with Interrupted: the champion/frontier
                        // path treats this like any stop reason at clock-1's state.
                        return self.finish_race(StopReason::Interrupted, clock.saturating_sub(1));
                    }
                }
                // A trainer error DURING an interrupt IS the interrupt (SIGINT hits the whole
                // process group, so a bridge child dies first): route it into the graceful path.
                if let Err(e) =
                    self.step_one_net_in_frame(hash, clock, lottery, ticket_winners.as_ref())
                {
                    let flagged = self
                        .interrupt_flag
                        .as_ref()
                        .is_some_and(|f| f.load(std::sync::atomic::Ordering::SeqCst));
                    if flagged {
                        info!(
                            "step {} │ interrupted mid-step (child died with the signal: {e}) — abandoning, shutting down gracefully",
                            clock
                        );
                        return self.finish_race(StopReason::Interrupted, clock.saturating_sub(1));
                    }
                    return Err(e);
                }
            }
            self.append_metrics_csv(clock)?;

            // ── 1b. per-step rollup: trained / frozen / newborn + elite gate ──

            // One line per GROUP step, printed LAST so it lands at the bottom of the terminal; what
            // each field means is documented once on `step_rollup_line`.
            let (trained, withheld) = self.lottery_clock_report(&hashes, &ledger_before);
            let lottery_skips = withheld.len();
            // Of those denied clocks, the ones that did not run AT ALL (a never-learned net).
            let idled_skips = self.idled_since(&hashes, &ledger_before);

            if rollup_on {
                let vitals = self.step_vitals(&hashes, lottery_skips, idled_skips);
                info!("step {} │ {}", clock, step_rollup_line(&vitals));
            }
            // The who-line rides the LOTTERY's gate, not the rollup's: every run that arms the
            // coin reports which nets got no ticket.
            if lottery_line_on {
                if let Some(frame) = lottery {
                    // The Summ view is the aggregate: `p̄` vs the realized `won`,
                    // field, and the budget means. One line, whatever the population size.
                    self.log_lottery_summary(clock, frame, trained.len(), withheld.len());
                    // WHO got the tickets is DEBUG: a Summ terminal cannot carry
                    // wrapped hash list per clock.
                    if lottery_skips > 0 {
                        let (mut trained, mut withheld) = (trained, withheld);
                        trained.sort();
                        withheld.sort();
                        tracing::debug!(
                            "step {} │ lottery │ {}",
                            clock,
                            lottery_who_line(
                                &trained,
                                &withheld,
                                self.config.lottery.train_merit_learn_only,
                            )
                        );
                    }
                }
            }

            // ── 2.
            if self.config.run.checkpoint_every > 0
                && clock > 0
                && clock % self.config.run.checkpoint_every == 0
            {
                // Snapshot the live frontier.
                if let Err(e) = self.write_live_frontier_states() {
                    tracing::warn!("checkpoint live states write failed: {e}");
                }
                // EVERY live net's WEIGHTS — the frontier states above carry topology and counters,
                // this completes them.
                if let Err(e) = self.write_live_net_weights() {
                    tracing::warn!("checkpoint net weights write failed: {e}");
                }
                self.sweep_stale_net_weights();
                // The frontier as a SET, after the files it names: until this lands, a kill leaves
                // `nets/` as the only record, and a net culled after the tick has already
                if let Err(e) = self.write_frontier_manifest(clock + 1, true) {
                    tracing::warn!("checkpoint frontier manifest write failed: {e}");
                }
                // Flush metrics at the tick too, so an interrupted run keeps per-step
                // history up to its last tick instead of the whole in-memory buffer.
                if let Err(e) = self.flush_csv_exports() {
                    tracing::warn!("checkpoint CSV flush failed: {e}");
                }
                if self.verbose_detail() {
                    // Name the files, not the internals: "frontier" and "flushed"
                    // are engine vocabulary a reader cannot map to a path.
                    info!(
                        "step {} │ checkpoint │ saved: live net states + weights (nets/*.json, nets/*.safetensors) + CSV buffers written",
                        clock
                    );
                }
                // The field table is the reading a LONG race needs while it runs: same card, same
                // cells as the stop-time one, but a checkpoint prints it without claiming the race
                // stopped and without overwriting `final-field.csv`/`exam.json` (see the flag).
                if self.verbose_detail() {
                    self.log_final_field(clock, true, false);
                }
                // The caller's own reading of this tick, AFTER the field card so
                // it reads as part of the checkpoint block. Taken out and put back
                // because the hook needs `&self` while it lives on `self`.
                if let Some(hook) = self.checkpoint_hook.take() {
                    hook(self, clock);
                    self.checkpoint_hook = Some(hook);
                }
            }

            // ── 3c. per-step rollup — LAST line of the step ─────────────────

            // Ordered evolve → crown → train → checkpoint → rollup so the summary always sits
            // the bottom; `took` covers the whole step.
            self.log_diversity(clock);
            // Same cadence, same reason: the mixing rate is a slow reading, and it sits
            // above the rollup so the clock still ends on its summary line.
            self.log_crossover_mix(clock);
            // Same cadence: how different the DRAW's children turned out to be, and what the
            // novelty floor cost them — the number the mutation channel is judged by.
            self.log_birth_draws(clock);
            if self.log_level != crate::engine::config::LogLevel::None {
                self.log_step_rollup(clock);
            }

            // ── 4. stop criteria ────────────────────────────────────────────
            if let Some(reason) = self.check_stop(clock) {
                return self.finish_race(reason, clock);
            }
        }
    }

    /// The shared post-race sequence — champion artifacts, stop summary, frontier
    /// write, metrics flush. Every stop reason flows through here.
    fn finish_race(&mut self, reason: StopReason, clock: usize) -> Result<StopReason> {
        // The champion markdown dump is an ARTIFACT, not a log line —
        // it must land on disk at every log level, even `None`.
        // Price every live net's eval forward ONCE, before ANY artifact reads it: the champion
        // markdown, the `eval time (µs)` table cell and each net's `meta.eval` all come from this run.
        self.stamp_eval_bench();
        self.write_champion_index()?;
        self.write_champion_markdown(clock)?;
        // The mirror artifact: the nets the coin is FEEDING, not the ones it crowned.
        self.write_worst_markdown(clock)?;
        // `None` mode stays silent until the caller's final stop print.
        if self.verbose_detail() {
            // CFY: the stop banner is a table too.
            crate::utils::cfy::emit(&crate::utils::cfy::card(
                "Stop",
                &crate::utils::cfy::kv(&[
                    ("reason".to_string(), format!("{reason:?}")),
                    ("step".to_string(), clock.to_string()),
                ]),
                None,
            ));
            self.log_stop_summary()?;
        }
        // After the stop cards, and OUTSIDE the gate: the final-field TABLE is an artifact, written
        // at every log level — `None` included, since that is the scripted caller who wants
        let final_stats = self.log_final_field(clock, self.verbose_detail(), true);
        // Stamp the live nets' final readings first: the frontier write below
        // then carries `final_*` on every net file, culled
        self.stamp_live_final_scores();
        self.write_live_frontier_states()?;
        // …and their weights only when the run asks: the stop is a READING of the race, so the
        // default leaves a whole population's coefficients off disk. A checkpoint is the resume
        // artifact (`save_weights_at_stop`).
        if self.config.run.save_weights_at_stop {
            self.write_live_net_weights()?;
        }
        self.sweep_stale_net_weights();
        // The same point-in-time set at the stop clock — its manifest and its CSV agree. The
        // `weights` flag tells a later resume whether the files under it can be loaded.
        self.write_frontier_manifest(clock + 1, self.config.run.save_weights_at_stop)?;
        self.flush_csv_exports()?;
        self.persist_run_counters(&final_stats);
        Ok(reason)
    }

    /// Stamp the run-level counters (`culls`, accumulated wall time,
    /// `children_born_at_clock`) into `engine.json` so resume restores them.
    pub(crate) fn persist_run_counters(&self, final_stats: &crate::engine::reporting::CardStats) {
        let mut header = self.header.clone();
        // The two numbers the final-field card printed, and every live topology's lifetime
        // accumulator: computed every clock (the lifetimes) or once at stop (the Δ means) and
        // before this stamp never written anywhere.
        header.topologies = self.state.topology_lifetimes();
        header.delta_crown = final_stats.delta_crown;
        header.delta_pop = final_stats.delta_pop;
        header.culls = self.culls;
        header.run_elapsed_secs = self.elapsed_base_secs + self.started_at_wall.elapsed().as_secs();
        header.children_born_at_clock = self.children_born_at_clock.clone();
        // The run's tally of evolution events: part of "what happened", not re-derivable
        // from the config — stamped here, the last write of the run. Resume ignores
        header.accounting = Some(self.accounting.clone());
        if let Err(e) = crate::state::write_engine_json(&self.run_dir, &header) {
            tracing::warn!("engine.json counter persistence failed: {e}");
        }
    }

    /// Stamp the SEARCH SPACE from a loaded header onto a config.
    pub(crate) fn apply_header_search_space(
        config: &mut RaceConfig,
        header: &crate::state::RunHeader,
    ) {
        config.topology.options = header.topology_options;
        // A header written BEFORE the split moved onto `TopologyOptions` recorded
        // `config.feature_split`; restore it here so an old run keeps drawing the same masks
        if config.topology.options.feature_split.is_none() {
            if let Some(raw) = header.config.feature_split.as_deref() {
                config.topology.options.feature_split =
                    crate::graph::topology::parse_feature_split_wire(raw);
            }
        }
        if let Some(pool) = header
            .hidden_dim_pool
            .split_once("..=")
            .and_then(|(start, end)| {
                Some(start.trim().parse::<usize>().ok()?..=end.trim().parse::<usize>().ok()?)
            })
        {
            config.topology.hidden_dim_pool = Some(pool);
        }
        config.topology.hidden_dim_stride = header.hidden_dim_stride.max(1);
        config.topology.combine_op_pool = header.combine_op_pool.clone();
        config.topology.activation_pool = header.activation_pool.clone();
        config.topology.standardize_op_pool = header.standardize_op_pool.clone();
        config.topology.body_pool = header.body_pool.clone();
        config.topology.heads_pool = header.heads_pool.clone();
        // The metric set comes from the RECORD: a resume that drops a metric appends
        // `history.csv` rows one column short of its own header.
        config.ranking.metrics = header
            .informative_metrics
            .iter()
            .filter_map(|name| crate::trainer::menu::metric_for(name))
            .collect();
    }

    /// The step budget the engine is running under (`None` = unbounded).
    pub fn max_steps(&self) -> Option<usize> {
        self.config.stop.max_steps
    }

    /// Change the step budget of a LIVE engine — the resume-and-extend door.
    pub fn set_stop_max_steps(&mut self, steps: usize) {
        if self.resumed && self.header.max_steps != Some(steps) {
            warn_budget_changed_under_a_budget_schedule(&self.header, Some(steps));
        }
        self.config.stop.max_steps = Some(steps);
    }
}

/// The per-step participation rollup line (the `1b.` block of `run()`) as a pure
/// function of this clock's counts — named fields, so the wording is testable.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StepVitals {
    /// Nets that RAN the trainer this clock: an update or an act-only pass. Nets the lottery
    /// denied a ticket whose clock IDLED are not in here.
    pub stepped: usize,
    /// Nets that got a REAL weight update (`would_train - lottery_skips`).
    pub trained: usize,
    /// Live nets at the start of this clock.
    pub live: usize,
    /// Nets that WOULD have updated without the lottery (the clock's whole group).
    pub would_train: usize,
    /// Updates the training lottery withheld this clock (0 when it is off).
    pub lottery_skips: usize,
    /// Denied clocks that did NOT run at all: a net that has never learned (`U = 0`) is skipped outright even under learn-only, so `lottery_skips` is not all act-only.
    pub idled_skips: usize,
    /// Whether a lost ticket cost only the update (`train_merit_learn_only`), which is what the
    /// line's `act-only` wording and its arithmetic key off.
    pub learn_only: bool,
    /// Nets that entered the pool this clock; they train from the NEXT clock.
    pub newborn: usize,
}

/// WHO the ticket lottery graded this clock, in one compact line: both counts are always stated,
/// and the SMALLER side is listed in full (capped at [`LOTTERY_LIST_MAX`]) so the other side
fn lottery_who_line(trained: &[String], withheld: &[String], act_only: bool) -> String {
    // The same count under two contracts: idled (nothing ran) or act-only (ran, never learned).
    let lost = if act_only { "acted-only" } else { "idled" };
    /// Hashes listed before the `+N` tail.
    const LOTTERY_LIST_MAX: usize = 12;
    let list = |v: &[String]| {
        let mut s = v
            .iter()
            .take(LOTTERY_LIST_MAX)
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        if v.len() > LOTTERY_LIST_MAX {
            s.push_str(&format!(" +{}", v.len() - LOTTERY_LIST_MAX));
        }
        s
    };
    if withheld.len() <= trained.len() {
        format!(
            "{} trained · {} {}: {}",
            trained.len(),
            withheld.len(),
            lost,
            list(withheld)
        )
    } else {
        format!(
            "{} trained: {} · {} {}",
            trained.len(),
            list(trained),
            withheld.len(),
            lost
        )
    }
}

/// The per-step participation line, every composite printed with the arithmetic that produced
/// `ran A of L = T ticketed + D act-only + C crown`, `held back H = …`, `L = A + H`, the seat gate
fn step_rollup_line(v: &StepVitals) -> String {
    let mut parts = Vec::new();
    // `ticketed` and `updating` are the same number: the nets that got a real
    // weight update. The word changes with the lottery, the count does
    let update_word = if v.lottery_skips > 0 {
        "ticketed"
    } else {
        "updating"
    };
    // Under learn-only the denied nets RAN (act + measure, no update), so the head must name them or `ran` would not add up against `live`.
    let acted_only = if v.learn_only {
        v.lottery_skips.saturating_sub(v.idled_skips)
    } else {
        0
    };
    let act_term = if acted_only > 0 {
        format!(" + {acted_only} act-only")
    } else {
        String::new()
    };
    let head = format!(
        "ran {} of {} = {} {}{}",
        v.stepped, v.live, v.trained, update_word, act_term
    );
    parts.push(head);
    // Nets that did not RUN at all: the idled (default contract) and the newborns sitting their birth clock out.
    let idled = if v.learn_only {
        v.idled_skips
    } else {
        v.lottery_skips
    };
    let mut not_run = Vec::new();
    if idled > 0 {
        not_run.push(format!("{idled} idled (no train, no eval)"));
    }
    if v.newborn > 0 {
        not_run.push(format!("{} newborn (first step next clock)", v.newborn));
    }
    let held = idled + v.newborn;
    if !not_run.is_empty() {
        parts.push(format!("held back {} = {}", held, not_run.join(" + ")));
    }
    parts.push(format!("{} = {} + {}", v.live, v.stepped, held));
    if v.lottery_skips > 0 {
        // The lottery's budget, in its own units: the ticketed plus the idled
        // exactly the nets that would have trained without
        if v.learn_only {
            parts.push(format!(
                "would-train {} = {} ticketed + {} act-only (no weight update)",
                v.would_train, v.trained, v.lottery_skips
            ));
        } else {
            parts.push(format!(
                "would-train {} = {} ticketed + {} idled",
                v.would_train, v.trained, v.lottery_skips
            ));
        }
    }
    parts.join(" │ ")
}

/// Trainer-blob validation, the resume gate: compares `Trainer::describe` against
/// the blob in `engine.json` and names the drifted const. `None` on either side skips.
pub(crate) fn assert_trainer_blob_matches(
    recorded: &Option<serde_json::Value>,
    incoming_trainer: &crate::trainer::AnyTrainer,
    caller: &str,
) -> Result<()> {
    let Some(recorded) = recorded else {
        return Ok(()); // legacy run or hook-less trainer: nothing to compare
    };
    let Some(incoming) = incoming_trainer.describe() else {
        return Ok(()); // run recorded a blob; the incoming trainer no longer describes itself
    };
    let mut diffs = Vec::new();
    diff_json("", recorded, &incoming, &mut diffs);
    if diffs.is_empty() {
        return Ok(());
    }
    Err(crate::utils::error::EngineError::InvalidOptions(format!(
        "{caller}: trainer blob mismatch (consts changed since the run started?) — {}",
        diffs.join("; ")
    ))
    .into())
}

/// Warn when a resume changes the BUDGET under a budget-relative LR schedule.
pub(crate) fn warn_budget_changed_under_a_budget_schedule(
    header: &RunHeader,
    new_budget: Option<usize>,
) {
    let Some(blob) = header.trainer.as_ref() else {
        return;
    };
    // The key is arm-specific: tabular records `lr_schedule_name` beside the legacy
    // boolean, RL records `lr_schedule` as the label. Accept either spelling.
    let label = blob
        .get("lr_schedule_name")
        .or_else(|| blob.get("lr_schedule"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let budget_relative = label.starts_with("cosine(") || label.starts_with("onecycle(");
    if !budget_relative {
        return;
    }
    let recorded = header.max_steps;
    if recorded != new_budget {
        tracing::warn!(
            "race resume: the step budget changes ({}) while the run trains with the budget-relative \
             schedule {label} — every clock on disk was drawn against the RECORDED budget, so this \
             file is not the twin of a run made at the new one; pass max_steps={} to keep the curve, \
             or launch the whole run at the budget you want",
            match (recorded, new_budget) {
                (Some(a), Some(b)) => format!("{a} → {b}"),
                (Some(a), None) => format!("{a} → unbounded"),
                (None, Some(b)) => format!("unbounded → {b}"),
                (None, None) => "unbounded".to_string(),
            },
            recorded.map(|n| n.to_string()).unwrap_or_default(),
        );
    }
}

/// Collect human-readable differences between two JSON blobs, recursing into
/// objects (path-prefixed keys) and comparing everything else by debug repr.
fn diff_json(path: &str, a: &serde_json::Value, b: &serde_json::Value, out: &mut Vec<String>) {
    match (a, b) {
        (serde_json::Value::Object(am), serde_json::Value::Object(bm)) => {
            for (k, av) in am {
                let key = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                match bm.get(k) {
                    Some(bv) => diff_json(&key, av, bv, out),
                    None => out.push(format!(
                        "\"{key}\": run had {av}, incoming doesn't declare it"
                    )),
                }
            }
            for (k, bv) in bm {
                if !am.contains_key(k) {
                    let key = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    out.push(format!(
                        "\"{key}\": incoming declares {bv}, run didn't record it"
                    ));
                }
            }
        }
        _ => {
            if a != b {
                out.push(format!("\"{path}\": run had {a}, incoming has {b}"));
            }
        }
    }
}

// ── Optimizer construction ───────────────────────────────────────────────────

// ── Manifest rows ────────────────────────────────────────────────────────────

/// `on` / `off`, the manifest's spelling for a boolean knob.
fn on_off(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

/// The manifest's reading order, topic by topic: identity → run shape → ranking →
/// lottery → crossover → mutation → population → topology → stops → artifacts.
///
/// Rows are BUILT in three separate places (the identity vec, the gates loop, and
/// [`semantic_rows`]); this list is what keeps one subject together on the card —
/// `crossover_turnover` and `crossover_cull_policy` are one topic and must sit
/// beside each other, not ten rows apart. A name this list does not carry keeps
/// its construction position AFTER the named rows, so a new row can be added
/// without touching the order and is never silently dropped.
const MANIFEST_ORDER: &[&str] = &[
    // identity — what run this is
    "run_id",
    "run_name",
    "seed",
    "pid",
    "mode",
    "build",
    // run shape — how long it runs and how rows are split
    "pop_size",
    "max_steps",
    "checkpoint_every",
    "eval_share",
    "batch_resample",
    // ranking — what the score IS
    "fitness",
    "mean_type",
    "smoothing_window (K)",
    "policy_scoped_fitness",
    "selection metrics",
    "informative metrics",
    // the training lottery — what gets to train
    "train_merit_learn_only",
    "train_merit_p_min (p_min)",
    "train_merit_p_max (p_max)",
    "train_ticket_max (ticket_max)",
    "train_ticket",
    "lottery tilt",
    "recovery",
    // crossover — one topic, five rows, adjacent
    "crossover_turnover",
    "crossover_selection",
    "crossover_cull_policy",
    "crossover_probation_steps",
    "crossover_fitter_base",
    // mutation — the same, for the immigrant roll
    "mutate_turnover",
    "mutation_cull_policy",
    "probation_steps",
    "mutation_novelty",
    // population — seats, saves, the opening shield
    "champion_count",
    "champion_save",
    "init_probation_steps",
    "shield_rank_one",
    // topology and tensor shape
    "feature_split_pool",
    "topology drift",
    "input_dim",
    "output_dim",
    "batch_size",
    "dropout",
    // stops
    "plateau stop",
    "custom stop",
    // what lands on disk
    "artifacts",
    "inheritance",
];

/// Stable-sort manifest rows into [`MANIFEST_ORDER`]: named rows first in the declared
/// order, unnamed rows after them in the order they were built.
fn in_reading_order(rows: Vec<(String, String)>) -> Vec<(String, String)> {
    let rank = |key: &str| {
        MANIFEST_ORDER
            .iter()
            .position(|name| *name == key)
            .unwrap_or(usize::MAX)
    };
    let mut rows = rows;
    rows.sort_by_key(|(key, _)| rank(key));
    rows
}

/// Run-level rows the identity block does not carry but which change what a run
/// MEANS: how the rows are split, how a bad reading is rescued, which breeding
/// gates fired, what the score is made of, when the race stops, and which
/// artifacts a reader can expect on disk.
fn semantic_rows(config: &crate::engine::config::RaceConfig) -> Vec<(String, String)> {
    let population = &config.population;
    let evolution = &config.evolution;
    let ranking = &config.ranking;
    let run = &config.run;

    let selection = if ranking.selection_metrics.is_empty() {
        "(none — fitness alone)".to_string()
    } else {
        ranking
            .selection_metrics
            .iter()
            .map(|m| format!("{}×{}", m.label, fmt_cfg(m.weight)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let metrics = if ranking.metrics.is_empty() {
        "(none)".to_string()
    } else {
        ranking
            .metrics
            .iter()
            .map(|m| m.label())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let plateau = match &config.stop.plateau {
        // A ±infinity target is the "no bar" spelling (`Plateau` still needs a number, and the
        // examples park it on the hopeless end of the metric's direction): print the intent,
        // not `target -inf`.
        Some(p) if p.target().is_infinite() => format!("no bar · patience {}", p.patience()),
        Some(p) => format!("target {} · patience {}", fmt_cfg(p.target()), p.patience()),
        None => "off".to_string(),
    };
    let recovery = format!(
        "retries {} · tolerance {} · retry draw {}",
        population.recovery_retries,
        fmt_cfg(population.recovery_tolerance),
        if population.recovery_same_seed {
            "same clock"
        } else {
            "fresh"
        }
    );
    let novelty = if evolution.mutation_novelty_min > 0.0 {
        format!(
            "d_min {} · draws {}",
            fmt_cfg(evolution.mutation_novelty_min),
            evolution.mutation_novelty_draws
        )
    } else {
        "off".to_string()
    };
    let artifacts = format!(
        "csv {} · telemetry {} · weights at stop {} · optimizer state {} · log {}",
        on_off(run.csv_export),
        on_off(run.trace_file),
        on_off(run.save_weights_at_stop),
        on_off(run.save_optim),
        format!("{:?}", run.log_level).to_lowercase()
    );
    let inheritance = format!(
        "previous champions {} · from {} · champion topology {} · anti-champion dump {}",
        on_off(run.champion_previous_load),
        run.champion_previous_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "results/".to_string()),
        on_off(run.champion_save_topology),
        on_off(run.worst_save_topology)
    );

    vec![
        (
            "eval_share".to_string(),
            format!(
                "{} ({}% of rows held out)",
                fmt_cfg(run.eval_share),
                fmt_cfg(run.eval_share * 100.0)
            ),
        ),
        (
            "batch_resample".to_string(),
            if run.batch_resample {
                "fresh random sample each clock"
            } else {
                "era-shuffled window walk"
            }
            .to_string(),
        ),
        (
            "init_probation_steps".to_string(),
            population.init_probation_steps.to_string(),
        ),
        ("recovery".to_string(), recovery),
        (
            "crossover_fitter_base".to_string(),
            if evolution.crossover_fitter_base {
                "fitter parent is the base"
            } else {
                "either parent is the base"
            }
            .to_string(),
        ),
        ("mutation_novelty".to_string(), novelty),
        (
            "policy_scoped_fitness".to_string(),
            ranking.policy_scoped_fitness.to_string(),
        ),
        ("selection metrics".to_string(), selection),
        ("informative metrics".to_string(), metrics),
        ("plateau stop".to_string(), plateau),
        (
            "custom stop".to_string(),
            if config.stop.custom_stop.is_some() {
                "set (closure, not introspectable)".to_string()
            } else {
                "none".to_string()
            },
        ),
        ("artifacts".to_string(), artifacts),
        ("inheritance".to_string(), inheritance),
        (
            "run_name".to_string(),
            run.run_name
                .clone()
                .unwrap_or_else(|| crate::utils::cfy::NO_VALUE.to_string()),
        ),
    ]
}

/// Genotype rows for the search-space card: the recurrence gene a newborn starts
/// with, the per-net input-reach draw, and the wiring invariant. A net's own gene
/// still prints per row in the tables; this is the seed the population was drawn from.
fn genotype_rows(config: &crate::engine::config::RaceConfig) -> Vec<(String, String)> {
    let topo = &config.topology.options;
    vec![
        (
            "recur".to_string(),
            if topo.recur {
                "on (initial gene)"
            } else {
                "off (initial gene)"
            }
            .to_string(),
        ),
        (
            "input_reach".to_string(),
            format!(
                "{}..={} (per-net draw)",
                fmt_cfg(topo.min_input_reach),
                fmt_cfg(topo.max_input_reach)
            ),
        ),
        (
            "unique_source_per_target".to_string(),
            topo.unique_source_per_target.to_string(),
        ),
    ]
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
