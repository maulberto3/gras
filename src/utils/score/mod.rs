//! Scoring — what a prediction is worth, split by role.
//!
//! [`fitness`] ranks individuals, [`metric`] describes a prediction and
//! [`loss`] is what training differentiates. The three re-exports below mean
//! `utils::score::accuracy_score`, `utils::score::r2_score` and
//! `utils::score::cross_entropy_onehot_loss` keep resolving from this module.

pub mod fitness;
pub mod loss;
pub mod metric;

pub use fitness::*;
pub use loss::*;
pub use metric::*;

#[cfg(test)]
mod tests;
