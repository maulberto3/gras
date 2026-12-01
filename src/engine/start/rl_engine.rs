//! RL engine — the environment-driven race resume.
//!
//! One of the 2026-09-24 engine-split slices (TODO.md) out of what
//! single `race_engine.rs` monolith. This file holds the RL-specific
//! constructor (`resume_rl`). Everything else — the struct, the step loop,
//! evolution, artifacts — lives in [`crate::engine::core::CoreEngine`]
//! shared with the tabular engine.
//!
//! ## Typed-spec construction
//! ```ignore
//! let spec = RLSpec { config: builder, seed: Some(42), run_dir: None,
//!                     fitness: Fitness::reported(Direction::Maximize, "turns"), trainer };
//! RlEngine::from_rl_spec(spec)?.run()?;
//! ```
//!
//! ## Resuming an RL run
//! Same contract as [`crate::engine::TabularEngine::resume`]: seed, frontier
//! checkpoint ledger come from disk, and the trainer must be the same scheme.
//! Each live net is rebuilt from blueprint + weight seed and replayed through
//! `0..recorded_step` with metric-parity asserts. Replay requires the trainer's
//! step to be deterministic from `(run_seed, net_seed, step)` — true
//! pure-Rust env (CartPole), not for a scripted subprocess whose world draws
//! own randomness (kagiculture): there the parity assert fails loudly by design,
//! because a run that cannot be replayed cannot be resumed.

use crate::engine::config::RaceConfig;
use crate::engine::core::{CoreEngine, CoreEngineParts, assert_trainer_blob_matches};
use crate::state::RunHeader;
use crate::utils::fitness::Fitness;
use flodl::tensor::Result;

/// The environment-driven (RL) engine — the public handle for `RunSpec::rl`
/// runs. Wraps [`CoreEngine`] and derefs
pub struct RlEngine(pub(crate) CoreEngine);

impl std::ops::Deref for RlEngine {
    type Target = CoreEngine;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl std::ops::DerefMut for RlEngine {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl RlEngine {
    /// Build an RL run from its spec (the `RunSpec::rl` variant IS the mode —
    /// no config declaration needed or possible).
    pub fn from_spec(spec: crate::engine::start::run_spec::RunSpec) -> Result<Self> {
        Ok(Self(CoreEngine::from_spec(spec)?))
    }

    /// Build an RL run from an [`RLSpec`](crate::engine::start::run_spec::RLSpec) directly — the typed-spec path (no
    /// enum round-trip); the trainer is auto-boxed. Example in the module docs.
    pub fn from_rl_spec<T: crate::trainer::RlStep + 'static>(
        spec: crate::engine::start::run_spec::RLSpec<T>,
    ) -> Result<Self> {
        let crate::engine::start::run_spec::RLSpec {
            config,
            fitness,
            trainer,
            seed,
            run_dir,
        } = spec;
        Ok(Self(CoreEngine::from_spec(
            crate::engine::start::run_spec::RunSpec::rl(config, fitness, trainer, seed, run_dir),
        )?))
    }
    /// Resume an **RL** run (no dataset) from its run directory. See
    /// module docs for the replay contract and the tabular sibling.
    pub fn resume(
        run_dir: std::path::PathBuf,
        config: RaceConfig,
        fitness: Fitness,
        trainer: impl crate::trainer::RlStep + 'static,
    ) -> Result<Self> {
        Self::resume_with(
            run_dir,
            config,
            fitness,
            crate::trainer::AnyTrainer::rl(trainer),
        )
    }

    /// One-argument RL resume: the run DIRECTORY (plus your `fitness` and `trainer`,
    /// code).
    pub fn resume_from(
        run_dir: impl Into<std::path::PathBuf>,
        fitness: Fitness,
        trainer: impl crate::trainer::RlStep + 'static,
    ) -> Result<Self> {
        let run_dir = run_dir.into();
        let header = crate::state::load_engine_json(&run_dir)?;
        let mut config = RaceConfig::from_snapshot(&header.config);
        CoreEngine::apply_header_search_space(&mut config, &header);
        Self::resume(run_dir, config, fitness, trainer)
    }

    /// Shared resume internals: validate the run's mode, then replay each net.
    fn resume_with(
        run_dir: std::path::PathBuf,
        config: RaceConfig,
        fitness: Fitness,
        trainer: crate::trainer::AnyTrainer,
    ) -> Result<Self> {
        let header = crate::state::load_engine_json(&run_dir)?;
        // Counter snapshot before `header` moves (see the tabular flavor).
        let persisted_counters = RunHeader {
            culls: header.culls,
            run_elapsed_secs: header.run_elapsed_secs,
            children_born_at_clock: header.children_born_at_clock.clone(),
            ..header.clone()
        };
        assert_trainer_blob_matches(&header.trainer, &trainer, "resume_rl")?;
        // Precision guard: the recorded width is part of the NUMBERS, so a resume
        // cannot silently rebuild an f32 population over bf16 weights (or the reverse).
        let recorded_precision =
            crate::engine::config::Precision::parse(&header.config.precision).unwrap_or_default();
        if config.precision != recorded_precision {
            return Err(crate::utils::error::EngineError::InvalidOptions(format!(
                "resume_rl: {} was recorded at precision `{}` but this resume asks for `{}` — pass the run's precision, or start a fresh race",
                run_dir.display(),
                recorded_precision.label(),
                config.precision.label()
            ))
            .into());
        }
        // Same pool-name guard as the tabular flavor: the recorded search space
        // replayed, so an entry this build cannot read is refused by name.
        config
            .validate_search_pools()
            .map_err(crate::utils::error::EngineError::InvalidOptions)?;
        // The persisted run must itself be RL: replaying an RL frontier
        // tabular (or vice versa) is a bug. `engine_mode` is the discriminator.
        if header.engine_mode.as_deref() != Some("rl") {
            return Err(crate::utils::error::EngineError::InvalidOptions(format!(
                "resume_rl: {} was recorded as mode \"{}\", not \"rl\" — use RaceEngine::resume with its data_dir",
                run_dir.display(),
                header.config.mode
            ))
            .into());
        }
        // Same rewind as the tabular flavor: the CSV may run ahead of the checkpoint.
        CoreEngine::rewind_csvs_to_manifest(&run_dir)?;
        let metrics = config.ranking.metrics.clone();
        let run_seed = header.run_seed;
        let log_level = config.run.log_level;
        let meta_ctx = crate::engine::config::RunMetaCtx {
            input_dim: header.input_dim,
            output_dim: header.output_dim,
            batch_size: None, // RL has no shared stream, so no batch size to record
            dropout_prob: header.topology_options.dropout_prob,
            fitness_label: header.fitness_label.0.clone(),
            direction: format!("{:?}", header.fitness_direction).to_lowercase(),
            pop_size: config.population.pop_size,
            run_seed,
        };
        let mut engine = CoreEngine::assemble(CoreEngineParts {
            run_dir: run_dir.clone(),
            header,
            config,
            meta_ctx,
            stream: None,
            dataset: None,
            explicit_test_rows: None,
            // RL has no dataset at all, so there is nothing to hold out: an exam
            // property of a tabular run (and a trainer that reports its own fitness).
            exam: None,
            fitness,
            metrics,
            trainer,
            log_level,
            resumed: true,
        });
        engine.load_live_frontier()?;
        // Counter restore — same contract as the tabular flavor above.
        engine.culls = persisted_counters.culls;
        engine.children_born_at_clock = persisted_counters.children_born_at_clock;
        engine.elapsed_base_secs = persisted_counters.run_elapsed_secs;
        Ok(Self(engine))
    }
}
