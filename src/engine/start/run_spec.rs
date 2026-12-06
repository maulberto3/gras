//! The one bundle a caller hands the engine to start a race — one variant per run mode (see
//! [`RunSpec`]).

use crate::engine::config::RaceConfig;
use crate::trainer::{RlStep, TabularStep};
use crate::utils::fitness::Fitness;

/// Start-a-race spec: the entire `new` argument surface. `fitness`
/// ranking signal; the loss lives on your `trainer`.
pub struct TabularSpec {
    /// Dataset directory the engine loads.
    pub data_dir: std::path::PathBuf,
    /// The one `RaceConfig` (no training knobs — those live on the trainer).
    pub config: RaceConfig,
    /// Ranking signal (engine-computed for tabular runs).
    pub fitness: Fitness,
    /// Your training scheme, self-contained and auto-boxed.
    pub trainer: Box<dyn TabularStep>,
    /// `None` = random seed (recorded in `engine.json`).
    pub seed: Option<u64>,
    /// `None` = `results/<run_id>` with a timestamp id.
    pub run_dir: Option<std::path::PathBuf>,
}

/// RL spec: the run learns from an ENVIRONMENT the trainer drives, not a dataset;
/// the only ranking input is the `StepReport.fitness` the trainer reports.
pub struct RLSpec {
    /// The one `RaceConfig`.
    pub config: RaceConfig,
    /// MUST be `Fitness::reported(..)` — validated at engine construction.
    pub fitness: Fitness,
    /// Your environment-driving training scheme, auto-boxed.
    pub trainer: Box<dyn RlStep>,
    /// `None` = random seed (recorded in `engine.json`).
    pub seed: Option<u64>,
    /// `None` = `results/<run_id>` with a timestamp id.
    pub run_dir: Option<std::path::PathBuf>,
}

/// NLP spec: a DATASET-driven run whose samples are rank-3 token batches
/// (`[rows, time, width]`) and whose targets are token ids. Same fields as the tabular
/// spec on purpose — the difference is the data contract, which the engine checks, plus
/// the mode stamped into `engine.json`.
pub struct NlpSpec {
    /// Dataset directory the engine loads (a sequence cache).
    pub data_dir: std::path::PathBuf,
    /// The one `RaceConfig` (no training knobs — those live on the trainer).
    pub config: RaceConfig,
    /// Ranking signal, computed by the engine on the eval batch.
    pub fitness: Fitness,
    /// Your next-token training scheme, auto-boxed.
    pub trainer: Box<dyn TabularStep>,
    /// `None` = random seed (recorded in `engine.json`).
    pub seed: Option<u64>,
    /// `None` = `results/<run_id>` with a timestamp id.
    pub run_dir: Option<std::path::PathBuf>,
}

/// Accept a trainer as itself OR already boxed: the typed-spec path hands over a
/// `Box<dyn TabularStep>`, an example hands over its own type. (std has no blanket
/// `From<T> for Box<dyn Trait>`, so this is the two-arm bridge.)
pub trait IntoBoxedTabular {
    /// Box it.
    fn into_boxed_tabular(self) -> Box<dyn TabularStep>;
}

impl<T: TabularStep + 'static> IntoBoxedTabular for T {
    fn into_boxed_tabular(self) -> Box<dyn TabularStep> {
        Box::new(self)
    }
}

impl IntoBoxedTabular for Box<dyn TabularStep> {
    fn into_boxed_tabular(self) -> Box<dyn TabularStep> {
        self
    }
}

/// RL sibling of [`IntoBoxedTabular`].
pub trait IntoBoxedRl {
    /// Box it.
    fn into_boxed_rl(self) -> Box<dyn RlStep>;
}

impl<T: RlStep + 'static> IntoBoxedRl for T {
    fn into_boxed_rl(self) -> Box<dyn RlStep> {
        Box::new(self)
    }
}

impl IntoBoxedRl for Box<dyn RlStep> {
    fn into_boxed_rl(self) -> Box<dyn RlStep> {
        self
    }
}

/// Start-a-race spec — one variant per run mode, each self-contained. NO type
/// parameters: every arm boxes its own trainer, so a fourth mode is one variant here and
/// one arm in the engine, never a turbofish at every call site.
pub enum RunSpec {
    /// Supervised tabular run: `data_dir` + engine-computed fitness.
    Tabular(TabularSpec),
    /// Sequence/NLP run: rank-3 token batches + ids targets.
    Nlp(NlpSpec),
    /// Environment/RL run: no dataset, `Fitness::reported`, env-driving trainer.
    RL(RLSpec),
}

impl RunSpec {
    /// Convenience constructor for the Tabular variant — path fields coerce via
    /// `Into<PathBuf>`; `run_dir: None` uses `results/<timestamp>`.
    pub fn tabular<P: Into<std::path::PathBuf>>(
        data_dir: impl Into<std::path::PathBuf>,
        mut config: RaceConfig,
        fitness: Fitness,
        // `impl Into<Box<..>>`: a concrete trainer boxes itself, and an already-boxed
        // one (the typed-spec path) passes through untouched.
        trainer: impl IntoBoxedTabular,
        seed: Option<u64>,
        run_dir: Option<P>,
    ) -> Self {
        // The spec variant DECIDES the mode arm: stamp the Tabular arm, replacing
        // whatever placeholder the builder carried.
        config.mode_specific = crate::engine::config::ModeConfig::Tabular;
        Self::Tabular(TabularSpec {
            data_dir: data_dir.into(),
            config,
            fitness,
            trainer: trainer.into_boxed_tabular(),
            seed,
            run_dir: run_dir.map(|p| p.into()),
        })
    }

    /// Convenience constructor for the NLP variant — same argument order as
    /// [`Self::tabular`], so switching a run's data contract is one word.
    pub fn nlp<P: Into<std::path::PathBuf>>(
        data_dir: impl Into<std::path::PathBuf>,
        mut config: RaceConfig,
        fitness: Fitness,
        trainer: impl IntoBoxedTabular,
        seed: Option<u64>,
        run_dir: Option<P>,
    ) -> Self {
        // The variant owns the mode; a config cannot disagree with it.
        config.mode_specific = crate::engine::config::ModeConfig::Nlp;
        Self::Nlp(NlpSpec {
            data_dir: data_dir.into(),
            config,
            fitness,
            trainer: trainer.into_boxed_tabular(),
            seed,
            run_dir: run_dir.map(|p| p.into()),
        })
    }

    /// Convenience constructor for the RL variant: no `data_dir`, and `fitness`
    /// MUST be [`Fitness::reported`] (a `Computed` scorer has nothing to score).
    pub fn rl(
        mut config: RaceConfig,
        fitness: Fitness,
        trainer: impl IntoBoxedRl,
        seed: Option<u64>,
        run_dir: Option<std::path::PathBuf>,
    ) -> Self {
        // The spec variant DECIDES the mode arm (see `tabular`).
        config.mode_specific = crate::engine::config::ModeConfig::Rl;
        Self::RL(RLSpec {
            config,
            fitness,
            trainer: trainer.into_boxed_rl(),
            seed,
            run_dir,
        })
    }
}

// Deliberately no engine-side "default trainer": a run without a trainer is a type error,
// stays true now that one reference scheme ships (`trainer::TabularTrainer`) — a spec still names

/// Stream shape request — what the trainer wants the shared batch stream to look
/// like (returned from `TabularStep::stream_shape`); the engine applies
#[derive(Clone, Copy, Debug)]
pub struct StreamShape {
    /// Rows per shared train batch.
    pub batch_size: usize,
    /// Rows per shared eval batch.
    pub eval_batch_size: usize,
}

impl StreamShape {
    /// No override — use the engine's default stream shape (batch_size
    /// the trainer's default + eval_batch_size == batch_size).
    pub fn none() -> Self {
        Self {
            batch_size: 16,
            eval_batch_size: 16,
        }
    }

    /// Override the train batch size for the shared stream.
    pub fn with_batch_size(mut self, n: usize) -> Self {
        self.batch_size = n;
        self
    }

    /// Override the eval batch size for the shared stream.
    pub fn with_eval_batch_size(mut self, n: usize) -> Self {
        self.eval_batch_size = n;
        self
    }

    /// Convenience for the common case: same size for train + eval.
    pub fn uniform(n: usize) -> Self {
        Self {
            batch_size: n,
            eval_batch_size: n,
        }
    }
}

/// The training paradigm / problem space the run targets. Only `Tabular` and `Rl`
/// constructible; the image/NLP arms are reserved future `RunSpec` variants.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq, Default)]
pub enum RunMode {
    #[default]
    /// Supervised tabular runs.
    Tabular,
    /// Single-channel image runs (reserved).
    OneCImage,
    /// Three-channel image runs (reserved).
    ThreeCImage,
    /// NLP runs (reserved).
    Nlp,
    /// Environment-driven RL runs.
    Rl,
}

/// Which mode the run is in; carried in the type, no payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeConfig {
    Tabular,
    Rl,
    Nlp,
}
