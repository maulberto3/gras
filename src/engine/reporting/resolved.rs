//! The `Resolved` card's rows: what the run's structural knobs actually become.
//!
//! eli5: the `Search space` card lists what a founder MAY draw; this says what the run
//! WILL do once pool aliases are read and defaults filled in. It lives here, not in the
//! engine loop, because it is a reading of the config — same as every other card.

/// The RESOLVED form of the run's structural knobs.
///
/// Three surprises are invisible in the raw names, and each gets a row: `mha` is `attn`,
/// an empty heads pool is `[2, 4]`, and `attn` without a time axis cannot be drawn at all.
pub(crate) fn resolved_rows(
    config: &crate::engine::config::RaceConfig,
) -> Vec<(String, String)> {
    let bodies = config.resolved_body_pool().unwrap_or_else(|_| vec![false]);
    let has_attn = bodies.contains(&true);
    // Canonical names, so `dense` / `mha` / duplicates in the pool read as the two
    // bodies that exist rather than as whatever was typed.
    let mut names: Vec<&str> = Vec::new();
    if bodies.iter().any(|attn| !*attn) {
        names.push("linear");
    }
    if has_attn {
        names.push("attn");
    }
    let body = if names.is_empty() {
        "linear (fallback)".to_string()
    } else {
        names.join(", ")
    };
    let heads = if !has_attn {
        "n/a — linear only".to_string()
    } else if config.topology.heads_pool.is_empty() {
        "2, 4 (default)".to_string()
    } else {
        config
            .topology
            .heads_pool
            .iter()
            .map(|h| h.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let axis = match config.topology.options.seq_len {
        Some(t) => format!("{t} steps (attention available)"),
        None if has_attn => "none — the pool asks for attn, which needs one".to_string(),
        None => "none (linear bodies only)".to_string(),
    };
    vec![
        ("body".to_string(), body),
        ("heads".to_string(), heads),
        ("time axis".to_string(), axis),
        (
            "recur".to_string(),
            if config.topology.options.recur {
                "on"
            } else {
                "off"
            }
            .to_string(),
        ),
        (
            "budget".to_string(),
            match config.stop.max_steps {
                Some(n) => format!("{n} clocks"),
                None => "unbounded".to_string(),
            },
        ),
    ]
}
