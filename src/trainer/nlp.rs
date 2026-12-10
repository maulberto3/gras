//! The crate's reference NLP (sequence) scheme.
//!
//! eli5: a language model's training loop is the supervised loop — predict, compare to
//! the target, take a step. What is different is the DATA (a rank-3 batch of token ids)
//! and the OBJECTIVE (next-token log-likelihood). So this trainer is the supervised one
//! with the loss already chosen: a user of `NlpEngine` cannot accidentally train a
//! classification loss on tokens.
//!
//! Status: char-level ids today. The cache can hold one-hot rows or token ids, and
//! the Input node's `Embedding` body reads the ids form; that changes what the engine
//! feeds the network, not this file. The loss is always `next_token_nll`; a run may
//! RANK on next-token accuracy instead, which is a fitness choice, not a trainer one.

use crate::trainer::tabular::TabularTrainer;
use crate::trainer::{TabularContext, TabularStep, TabularStepReport};
use flodl::Variable;

/// The ready-made NLP trainer: next-token negative log-likelihood, minimized.
///
/// Its two required methods are the engine's: [`Self::make_optimizer`] and
/// [`Self::loss`] (both on the `TabularStep` contract). Everything else — optimizer,
/// LR schedule, per-net state — is inherited from the tabular scheme and can be tuned
/// through the deref, so there is exactly ONE step implementation in the crate.
pub struct NlpTrainer {
    inner: TabularTrainer,
}

impl NlpTrainer {
    /// A next-token trainer with the crate's default optimizer settings (Adam, lr 1e-3).
    pub fn new() -> Self {
        Self {
            inner: TabularTrainer::new(crate::utils::score::next_token_nll_loss)
                .with_loss_label("next_token_nll"),
        }
    }

    /// Train against a DIFFERENT next-token objective (label and closure together).
    ///
    /// eli5: the ranking fitness can stay `next_token_accuracy` while the
    /// gradients come from a re-weighted NLL — the two numbers were never the
    /// same quantity. The label is what `engine.json` records, so a replay can
    /// tell this run from a plain-NLL one.
    pub fn with_loss(self, loss: crate::trainer::BoxedLossFn, label: impl Into<String>) -> Self {
        let Self { mut inner } = self;
        inner.loss_fn = loss;
        inner.loss_label = Some(label.into());
        Self { inner }
    }

    /// The learning rate the optimizer is built with (Adam's historical 1e-3 by default).
    ///
    /// eli5: these three knobs REBUILD the trainer, so each one consumes `self` and
    /// returns it — destructuring is how a field is moved out of a struct by value.
    pub fn with_learning_rate(self, lr: f32) -> Self {
        let Self { inner } = self;
        Self {
            inner: inner.with_learning_rate(lr),
        }
    }

    /// Named LR schedule over each net's run (`constant`, `cosine`, `warmup`, …).
    pub fn with_lr_schedule(self, schedule: crate::trainer::LrSchedule) -> Self {
        let Self { inner } = self;
        Self {
            inner: inner.with_named_lr_schedule(schedule),
        }
    }

    /// Which optimizer every net gets (Adam, AdamW, SGD, …).
    pub fn with_optimizer(self, optimizer: crate::trainer::OptimizerKind) -> Self {
        let Self { inner } = self;
        Self {
            inner: inner.with_optimizer(optimizer),
        }
    }

    /// Gradient-norm clip (`0` disables it).
    pub fn with_grad_clip(self, clip: f32) -> Self {
        let Self { inner } = self;
        Self {
            inner: inner.with_grad_clip(clip),
        }
    }

    /// Rows per TRAIN batch, drawn from the engine's shared stream.
    ///
    /// eli5: one row is one text segment, so this is how many segments one
    /// update reads — the training-cost knob, not the scoring one.
    pub fn with_batch_size(self, size: usize) -> Self {
        let Self { inner } = self;
        Self {
            inner: inner.with_batch_size(size),
        }
    }

    /// Rows per EVAL batch — the ranking signal.
    ///
    /// eli5: `next_token_accuracy` divides hits by `batch × time`, so raising
    /// this refines every fitness reading (and makes ties between nets rarer).
    pub fn with_eval_batch_size(self, size: usize) -> Self {
        let Self { inner } = self;
        Self {
            inner: inner.with_eval_batch_size(size),
        }
    }
}

impl Default for NlpTrainer {
    fn default() -> Self {
        Self::new()
    }
}

/// Reach every tabular knob (optimizer, schedule, clipping) without a second set of
/// builder methods that could drift from the tabular ones.
impl std::ops::Deref for NlpTrainer {
    type Target = TabularTrainer;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl std::ops::DerefMut for NlpTrainer {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

impl TabularStep for NlpTrainer {
    fn make_optimizer(
        &self,
        net: &crate::graph::network::Network,
    ) -> Box<dyn flodl::nn::optim::Optimizer> {
        self.inner.make_optimizer(net)
    }

    fn restore_optimizer(
        &self,
        net: &crate::graph::network::Network,
        path: &std::path::Path,
    ) -> Option<Box<dyn flodl::nn::optim::Optimizer>> {
        self.inner.restore_optimizer(net, path)
    }

    fn state(&self, net_hash: &str) -> Option<serde_json::Value> {
        self.inner.state(net_hash)
    }

    fn restore(&mut self, net_hash: &str, state: &serde_json::Value) {
        self.inner.restore(net_hash, state)
    }

    fn describe(&self) -> Option<serde_json::Value> {
        self.inner.describe()
    }

    fn loss(&self) -> crate::trainer::LossFn<'_> {
        self.inner.loss()
    }

    fn scheduled_lr(&self, step: usize, max_steps: Option<usize>) -> Option<f64> {
        self.inner.scheduled_lr(step, max_steps)
    }

    fn stream_shape(&self) -> Option<crate::trainer::StreamShape> {
        self.inner.stream_shape()
    }

    fn train_step(
        &mut self,
        net: &mut crate::graph::network::Network,
        optimizer: &mut dyn flodl::nn::optim::Optimizer,
        step: usize,
        ctx: &TabularContext<'_>,
    ) -> flodl::tensor::Result<TabularStepReport> {
        self.inner.train_step(net, optimizer, step, ctx)
    }
}

/// The loss this trainer trains — re-exported so an example can print the same name the
/// record carries.
pub fn loss_label() -> &'static str {
    "next_token_nll"
}

/// A convenience re-export: the prediction/target signature an NLP step compares.
pub type Logits = Variable;
