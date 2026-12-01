//! The execution-precision knob: one setter, because one number decides every
//! net's weight width for the whole run.

use super::super::Precision;
use super::RaceConfigBuilder;

impl RaceConfigBuilder {
    /// Build every net at `precision` (`F32` default, `Bf16` opt-in).
    ///
    /// Recorded in `engine.json` and re-adopted on resume, so a run's header
    /// always states the width its numbers came from.
    pub fn set_precision(mut self, precision: Precision) -> Self {
        self.cfg.precision = precision;
        self
    }
}
