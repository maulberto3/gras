//! NLP engine — the sequence-run front door.
//!
//! eli5: an NLP run is a dataset run, exactly like MNIST: load samples, score them,
//! keep the best, mutate the rest. The only differences are that a sample is a
//! `[rows, time, width]` block of token ids and that the objective is next-token
//! likelihood. So this engine is a thin, TYPED door onto the same core — the mode is
//! stamped into `engine.json` as `"nlp"`, and the trainer is the one that already has
//! the right loss (`NlpTrainer`).

use crate::engine::start::run_spec::NlpSpec;
use crate::engine::start::tabular_engine::TabularEngine;
use crate::trainer::TabularStep;
use crate::utils::fitness::Fitness;
use flodl::tensor::Result;

/// The sequence engine — the public handle for `RunSpec::nlp` runs.
///
/// It owns a [`TabularEngine`] rather than a copy of it: one step implementation, one
/// resume path, one log shape. What it adds is the mode and the spec it accepts.
pub struct NlpEngine(TabularEngine);

impl std::ops::Deref for NlpEngine {
    type Target = TabularEngine;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for NlpEngine {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl NlpEngine {
    /// Build an NLP run: rank-3 token batches, ids targets, next-token loss.
    pub fn from_spec(spec: NlpSpec) -> Result<Self> {
        Ok(Self(TabularEngine::from_spec(
            crate::engine::start::run_spec::RunSpec::nlp(
                spec.data_dir,
                spec.config,
                spec.fitness,
                spec.trainer,
                spec.seed,
                spec.run_dir,
            ),
        )?))
    }

    /// Resume a recorded NLP run — the record supplies the data dir, the search space,
    /// the seed and the mode; `--max-steps` only ever extends the budget.
    pub fn resume_from(
        run_dir: impl Into<std::path::PathBuf>,
        fitness: Fitness,
        trainer: impl TabularStep + 'static,
    ) -> Result<Self> {
        Ok(Self(TabularEngine::resume_from(
            run_dir, fitness, trainer,
        )?))
    }
}
