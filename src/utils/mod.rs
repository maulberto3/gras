//! Utilities — the crate's shared helpers, grouped by role.
//!
//! * [`data`] — the two dataset shapes the engine reads.
//! * [`score`] — fitness ranking, metrics and losses.
//! * [`support`] — seeds, console rendering, errors, float tensors and markdown.
//!
//! The rest stay at this level: rendering that only the reporting layer uses
//! (`ascii`, `mermaid`, `markdown`'s helpers), the graph/weight bridges
//! (`graph_utils`, `safetensors`) and the training primitives (`race_steps`).

pub mod ascii;
pub mod data;
pub mod graph_utils;
pub mod mermaid;
pub mod race_steps;
pub mod safetensors;
pub mod score;
pub mod support;
pub mod training;

// The old flat module paths stay as aliases so nothing that names them breaks.
pub use data::seq as seq_data;
pub use data::tabular as tabular_data;
pub use score::fitness;
pub use support::cfy;
pub use support::display;
pub(crate) use support::error;
pub use support::markdown;
pub use support::seed;
