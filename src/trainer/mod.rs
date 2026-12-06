//! Training schemes for the step-race engine.
//!
//! The top level holds the schemes a run can pick (`tabular`, `nlp`, `reinforce`,
//! `decision_lag`); everything they are built from lives under [`support`].

pub mod decision_lag;
/// The crate's reference NLP (sequence) scheme — `NlpTrainer`, the next-token objective
/// already chosen, over the same step contract as [`TabularTrainer`].
pub mod nlp;
pub mod reinforce;
/// The crate's reference tabular scheme — SHIPPED surface, not test scaffolding: the engine knows
/// only the `TabularStep` contract, and `TabularTrainer` is the ready-made implementation
pub mod tabular;
pub mod support;

// The old top-level module paths stay as aliases so nothing that names them breaks.
pub use support::challenge;
pub use support::contracts as core;
pub use support::env;
pub use support::menu;
pub use support::optimizer;
pub use support::schedule;
pub use support::stream;
pub use tabular as supervised;

pub use nlp::NlpTrainer;
pub use tabular::TabularTrainer;

pub use support::challenge::{
    ChallengeDecay, ChallengePolicy, ForcedAction, challenge_fires, effective_challenge_prob,
    forced_action, least_action,
};
pub use support::contracts::{
    AnyTrainer, RlContext, RlStep, RlStepMeta, RlStepReport, RunData, StepCtx, StepEnv, StepReport,
    StreamShape, TabularContext, TabularStep, TabularStepReport,
};
pub use decision_lag::DecisionLagTrainer;
pub use support::env::Env;
pub use flodl::Variable;
pub use support::menu::{
    FITNESS_NAMES, Loss, METRIC_NAMES, TargetKind, fitness_for, metric_for, metrics_for,
};
/// Named optimizers — what `make_optimizer` / `restore_optimizer` build.
pub use support::optimizer::OptimizerKind;
/// The crate's reference RL scheme — SHIPPED surface, like [`TabularTrainer`]:
/// `Reinforce::new(world, device)` trains any [`Env`], and `Signal` chooses what the returns
pub use reinforce::{ObsMemory, Reinforce, Signal, episode_start_seed};
/// Named LR schedules — the spellable half of `TabularStep::scheduled_lr`.
pub use support::schedule::LrSchedule;

/// The loss-function signature, aliased for readability in the trait
/// context.
pub type LossFn<'a> = &'a (
        dyn Fn(&flodl::Variable, &flodl::Variable) -> flodl::tensor::Result<flodl::Variable>
            + Send
            + Sync
    );

/// Owned (boxed) form of the loss-function signature.
pub type BoxedLossFn = Box<
    dyn Fn(&flodl::Variable, &flodl::Variable) -> flodl::tensor::Result<flodl::Variable>
        + Send
        + Sync
        + 'static,
>;
