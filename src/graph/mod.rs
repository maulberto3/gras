//! The computational graph — nodes, topologies (blueprints), and networks.

/// Frozen reference numbers for the graph (the attention plan's N0 step) —
/// test-only, so no runtime cost and no public surface.
#[cfg(test)]
mod golden;
pub mod inventory;
pub mod network;
pub mod node;
pub mod op;
pub mod topology;
