//! The computational graph — blueprints (data + genetics), the network built from
//! one, and the node bodies both use.

/// Frozen reference numbers for the graph (the attention plan's N0 step) —
/// test-only, so no runtime cost and no public surface.
#[cfg(test)]
mod golden;
pub mod blueprint;
pub mod build;
pub mod inventory;
pub mod op;

// The old flat module paths stay as aliases so nothing that names them breaks.
pub use blueprint::node;
pub use blueprint::topology;
pub use build::network;
