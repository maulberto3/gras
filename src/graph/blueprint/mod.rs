//! Blueprints — what a genome IS: nodes, wiring, dims, validity and the genes a
//! crossover can move. Pure data and genetics; nothing here touches a tensor.
//!
//! * [`node`] — one node and its genes (kind, body, activation, standardize).
//! * [`topology`] — the graph, its options, its JSON; creation and serialization.
//! * [`wiring`] — finalize, port relief, de-orphaning, trimming.
//! * [`dims`] — the widths a blueprint implies and the parameter estimate.
//! * [`validate`] — what makes a blueprint illegal.
//! * [`search`] — the genetic half: drawing nodes, activations, masks, crossover.

pub mod dims;
pub mod node;
pub mod search;
pub mod topology;
pub mod validate;
pub mod wiring;
