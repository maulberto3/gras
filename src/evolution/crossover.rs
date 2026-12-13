//! Crossover operators — strategies for combining two parent topologies.

/// The two-parent crossover operators, drawn from `crossover_ops_pool` (empty ⇒ every variant)
/// per attempt; parent A's post-swap body becomes the child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrossoverOp {
    /// Swap the hidden-node tail after a matching pivot node.
    OnePoint,
    /// Per-node independent swap (requires equal hidden-node counts).
    Uniform,
    /// Same pivot gate as [`Self::OnePoint`], but each child takes the donor's WHOLE hidden tail
    /// instead of a same-length slice, so its node count can differ from both parents'. The two
    /// children conserve the parents' total (`child + sibling == a + b`), so sizes are
    /// redistributed rather than inflated, and the run's `min/max_hidden_num_nodes` bounds are
    /// enforced before either topology is written.
    OnePointTail,
}

impl CrossoverOp {
    /// How many parent topologies this operator combines. All current operators
    /// binary, so both return 2 (the engine derives parent count
    pub fn required_parents(&self) -> usize {
        match self {
            CrossoverOp::OnePoint | CrossoverOp::Uniform | CrossoverOp::OnePointTail => 2,
        }
    }
}

impl std::fmt::Display for CrossoverOp {
    /// The STABLE spelling the pool record, the log and `engine.json` use: HYPHENATED, like the
    /// flags. Pre-2.5 headers and pool entries wrote `one_point`; `TryFrom` folds both.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CrossoverOp::OnePoint => "one-point",
            CrossoverOp::Uniform => "uniform",
            CrossoverOp::OnePointTail => "one-point-tail",
        })
    }
}

// `TryFrom<&str>` lives with the enum: the parse sits where the type is, gives
// `?`-compatible conversion, and is reachable for users' own tooling.
impl TryFrom<&str> for CrossoverOp {
    type Error = String;
    fn try_from(s: &str) -> Result<Self, Self::Error> {
        // `-` and `_` are the same key, so a recorded `one-point` and a legacy `one_point` pool
        // entry both land here.
        match s.trim().to_lowercase().replace([' ', '-'], "_").as_str() {
            "one_point" | "onepoint" => Ok(CrossoverOp::OnePoint),
            "uniform" => Ok(CrossoverOp::Uniform),
            "one_point_tail" | "onepointtail" => Ok(CrossoverOp::OnePointTail),
            other => Err(format!(
                "unknown crossover op '{other}' (use \"one-point\", \"uniform\" or \"one-point-tail\")"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CrossoverOp;

    /// The wire name is what `engine.json` records and what a resume parses back, so the
    /// spelling has to round-trip — including the no-underscore alias and the pre-2.5
    /// underscore form a older header and an older pool entry carry.
    #[test]
    fn tail_operator_round_trips_its_wire_name() {
        assert_eq!(CrossoverOp::OnePointTail.to_string(), "one-point-tail");
        assert_eq!(
            CrossoverOp::try_from("one-point-tail").unwrap(),
            CrossoverOp::OnePointTail
        );
        assert_eq!(
            CrossoverOp::try_from("one_point_tail").unwrap(),
            CrossoverOp::OnePointTail
        );
        assert_eq!(
            CrossoverOp::try_from("OnePointTail").unwrap(),
            CrossoverOp::OnePointTail
        );
        assert_eq!(CrossoverOp::OnePointTail.required_parents(), 2);
        assert!(CrossoverOp::try_from("two_point").is_err());
    }
}
