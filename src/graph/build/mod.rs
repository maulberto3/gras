//! Build — how a blueprint becomes an executable network.
//!
//! * [`plan`] — work out the wiring and dims before allocating anything.
//! * [`build`] — construct the layers, bridges, masks and assemble the net.
//! * [`weights`] — seeded init and every move of a finished net's weights.
//! * [`network`] — the `Network` type itself and its forward pass.

pub mod build;
pub mod network;
pub mod plan;
pub mod weights;
