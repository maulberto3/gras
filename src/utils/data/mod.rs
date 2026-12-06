//! Data loading — the two dataset shapes the engine reads.
//!
//! [`tabular`] is the flat `[n, features]` table; [`seq`] is the rank-3 token
//! batch (`[n, time, vocab]`) with its vocabulary and on-disk cache.

pub mod seq;
pub mod tabular;
