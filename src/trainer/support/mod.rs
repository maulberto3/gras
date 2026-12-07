//! The machinery the schemes are built from: the step contracts, the loss and
//! metric menus, optimizers, LR schedules, batch streams, challenges and envs.
//!
//! None of these is a scheme on its own — a run picks one of the schemes one
//! directory up and these are what it calls.

pub mod challenge;
pub mod contracts;
pub mod env;
pub mod menu;
pub mod optimizer;
pub mod schedule;
pub mod stream;
