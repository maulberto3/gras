//! The stop-time TABLE: the plan both cards render from, its rows, cells and summary.

use super::*;

/// The plan BOTH stop-time cards render from: one column list, one crown, one live population, one
/// clock.
pub(crate) struct StopPlan {
    /// The shared header — `rank … Δcrown · Δpop · origin`, plus the informative-metric columns.
    pub(crate) header: Vec<String>,
    /// The columns the header, the rows and the `final-field.csv` export share, in reading
    /// order — `STOP_HEADER_FIXED` minus the cells this run cannot fill.
    pub(crate) columns: Vec<&'static str>,
    /// Whether the run supplied an exam, i.e. whether `exam (X)` is a column
    pub(crate) has_exam: bool,
    /// The last clock the lottery dealt: the `seat` and `age` columns count
    pub(crate) dealt_clock: usize,
    /// The reported champions' shapes, in elite rank order — what `Δcrown` measures
    pub(crate) crown: Vec<NetShape>,
    /// By hash, that champion's index in `crown` (`None`: unreadable blueprint; absent:
    /// the row is not an elite).
    pub(crate) crown_idx: std::collections::HashMap<String, Option<usize>>,
    /// Every live net's shape, by hash — what `Δpop` measures
    pub(crate) population: Vec<(String, NetShape)>,
}

/// How one final-field column reduces to a single summary cell.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SummaryKind {
    /// `#`: report the range, not a mean rank.
    Rank,
    /// `hash` / `origin`: report how many distinct values there are.
    Text,
    /// `params`: values carry `K`/`M`/`B`, so parse to a base count.
    Params,
    /// `split`: policy label + numeric keep share, so summarize both halves.
    Split,
    /// Everything else numeric: mean ± population spread.
    Number,
}

pub(crate) fn summary_kind(header: &str) -> SummaryKind {
    let h = header.replace('\n', " ");
    let h = h.trim();
    if h == "#" {
        SummaryKind::Rank
    } else if h == "hash" || h == "origin" {
        SummaryKind::Text
    } else if h == "params" {
        SummaryKind::Params
    } else if h.starts_with("split") {
        SummaryKind::Split
    } else {
        SummaryKind::Number
    }
}

/// The short label a `Summ` digest uses for a final-field column: `D`/`H`/`F` stay the letters
/// the card already teaches, while the long equation headers collapse to their first noun.
pub(crate) fn short_column(header: &str) -> String {
    let h = header.replace('\n', " ");
    let h = h.trim();
    let short = if h == "#" {
        "#"
    } else if h.starts_with("thickness") {
        "H"
    } else if h.starts_with("depth") {
        "D"
    } else if h.starts_with("eval time") {
        "t"
    } else if h.starts_with("split") {
        "split"
    } else if h.starts_with("fit minmax") {
        "Fm"
    } else if h.starts_with("updates minmax") {
        "Um"
    } else if h.starts_with("ticket minmax") {
        "T"
    } else if h.starts_with("fit (") {
        "F"
    } else if h.starts_with("loss (") {
        "L"
    } else if h.starts_with("slope") {
        "S"
    } else if h.starts_with("age") {
        "A"
    } else if h.starts_with("updates (") {
        "U"
    } else if h.starts_with("evals (") {
        "E"
    } else if h.starts_with("exam") {
        "X"
    } else if h.starts_with("m:") {
        h
    } else {
        h.split([' ', '(']).next().unwrap_or(h)
    };
    short.to_string()
}

pub(crate) fn summary_number(cell: &str, kind: SummaryKind) -> Option<f64> {
    let cell = cell.trim();
    if kind == SummaryKind::Params {
        for (suffix, scale) in [("B", 1e9_f64), ("M", 1e6), ("K", 1e3)] {
            if let Some(number) = cell.strip_suffix(suffix) {
                return number.parse::<f64>().ok().map(|v| v * scale);
            }
        }
    }
    cell.parse::<f64>().ok()
}

/// One compact `Summ` digest of the final field: every column, reduced to a range, a distinct
/// count, or mean ± spread. Built from the same header and plain cells as `final-field.csv`.
pub(crate) fn final_field_summary(header: &[String], rows: &[Vec<String>]) -> String {
    let mut parts = vec![format!("{} net(s)", rows.len())];
    for (col, head) in header.iter().enumerate() {
        let label = short_column(head);
        let kind = summary_kind(head);
        let values: Vec<&str> = rows
            .iter()
            .filter_map(|row| row.get(col))
            .map(|cell| cell.trim())
            .filter(|cell| {
                !cell.is_empty()
                    && *cell != crate::utils::cfy::NO_VALUE
                    && *cell != "—"
                    && *cell != "?"
            })
            .collect();
        if values.is_empty() {
            parts.push(format!("{label} na"));
            continue;
        }
        if kind == SummaryKind::Text {
            let unique: std::collections::HashSet<&str> = values.iter().copied().collect();
            parts.push(format!("{label} {} uniq", unique.len()));
            continue;
        }
        let numbers: Vec<f64> = match kind {
            SummaryKind::Split => values
                .iter()
                .filter_map(|cell| {
                    cell.rsplit_once(" · ")
                        .and_then(|(_, keep)| keep.parse().ok())
                })
                .collect(),
            _ => values
                .iter()
                .filter_map(|cell| summary_number(cell, kind))
                .collect(),
        };
        if numbers.len() != values.len() {
            // A mixed column is still a value distribution; count its distinct spellings rather
            // than inventing a mean from the subset that happened to parse.
            let unique: std::collections::HashSet<&str> = values.iter().copied().collect();
            parts.push(format!("{label} {} uniq", unique.len()));
            continue;
        }
        let missing = rows.len().saturating_sub(values.len());
        let mut text = match kind {
            SummaryKind::Rank => {
                let min = numbers.iter().copied().fold(f64::INFINITY, f64::min);
                let max = numbers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                format!("{label} {min}..{max}")
            }
            SummaryKind::Params => {
                let mean = numbers.iter().sum::<f64>() / numbers.len() as f64;
                format!("{label} {}", fmt_units(mean.round() as i64))
            }
            SummaryKind::Split => {
                let policies: std::collections::HashSet<&str> = values
                    .iter()
                    .filter_map(|cell| cell.split_once(" · ").map(|(policy, _)| policy))
                    .collect();
                let mean = numbers.iter().sum::<f64>() / numbers.len() as f64;
                let var =
                    numbers.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / numbers.len() as f64;
                format!(
                    "{label} {} policy · keep {}±{}",
                    policies.len(),
                    fmt_line(mean as f32),
                    fmt_line(var.sqrt() as f32)
                )
            }
            SummaryKind::Text => unreachable!("text columns return above"),
            SummaryKind::Number => {
                let mean = numbers.iter().sum::<f64>() / numbers.len() as f64;
                if numbers.len() > 1 {
                    let var = numbers.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                        / numbers.len() as f64;
                    format!(
                        "{label} {}±{}",
                        fmt_line(mean as f32),
                        fmt_line(var.sqrt() as f32)
                    )
                } else {
                    format!("{label} {}", fmt_line(mean as f32))
                }
            }
        };
        if missing > 0 {
            text.push_str(&format!(" (na {missing})"));
        }
        parts.push(text);
    }
    parts.join(" · ")
}

/// One row of a stop-time card.
pub(crate) struct StopCells {
    pub(crate) inlined: Vec<String>,
    pub(crate) plain: Vec<String>,
}

pub(crate) struct StopRow<'a> {
    /// 1-based rank in the race, best FIT first; `None` for an UNMEASURED net, which has
    /// no FIT to be ranked by (it prints `na` there and rides at the bottom of the table).
    pub(crate) rank: Option<usize>,
    /// The saved-set mark: `★` saved as a champion, `·` not saved.
    pub(crate) mark: &'a str,
    /// The net, by full hash (the `hash` cell prints the first eight).
    pub(crate) hash: &'a str,
    /// The ranking value (FIT) the `fit (F)` column prints; `None` when never measured.
    pub(crate) fit: Option<f32>,
    /// This net's structure, parsed once by the caller (`None`: unreadable blueprint).
    /// Borrowed, not owned: the card's shapes live in its `StopPlan` for its whole life.
    pub(crate) shape: Option<&'a NetShape>,
    /// The plan the whole card prints
    pub(crate) plan: &'a StopPlan,
    /// The EXAM reading `exam (X)`: the same ranking scorer over rows the race never
    /// read. `None` = no exam supplied, or this net could not be scored.
    pub(crate) exam: Option<f32>,
    /// The field the LAST dealt clock drew from, shared by every row of the card
    /// ticket cell costs no extra walk. `None` = the lottery was off / never armed.
    pub(crate) lottery: Option<LotteryFrame>,
    /// The crossover channel's next victim, as its own selector picks it — the `←` glyph
    /// inside the `cull cross` column. `false` = not that row (or a `random` arm, which has
    /// no ranking to name).
    pub(crate) cross_victim: bool,
    /// The same for the mutation channel, whose policy is set by its own flag.
    pub(crate) mut_victim: bool,
}

/// One card's own structural summary: the mean `Δcrown` and `Δpop` over the rows it printed.
/// Returned by `log_final_field` so the stop record can persist the two numbers the card showed.
#[derive(Clone, Debug, Default)]
pub(crate) struct CardStats {
    pub(crate) delta_crown: Option<f32>,
    pub(crate) delta_pop: Option<f32>,
}

impl CardStats {
    /// `card mean: Δcrown 0.31 · Δpop 0.55` — `na` when no row carried the number.
    pub(crate) fn line(&self) -> String {
        format!(
            "card mean: Δcrown {} · Δpop {}",
            opt_cfg(self.delta_crown),
            opt_cfg(self.delta_pop)
        )
    }
}

/// The one spelling of "no value here" every stop-time cell uses.
pub(crate) fn dash() -> String {
    crate::utils::cfy::NO_VALUE.to_string()
}

/// A formatted scalar, or `na` when there is none.
pub(crate) fn opt_cfg(v: Option<f32>) -> String {
    v.map(fmt_cfg).unwrap_or_else(dash)
}

/// Mean of the values that EXIST (`None` legs are unreadable blueprints, not zeros),
/// `None` when no row carried one.
pub(crate) fn mean_of(values: &[Option<f32>]) -> Option<f32> {
    let kept: Vec<f32> = values.iter().flatten().copied().collect();
    if kept.is_empty() {
        return None;
    }
    Some(kept.iter().sum::<f32>() / kept.len() as f32)
}

/// `Δcrown` for one row: the mean multiset-Jaccard distance to the reported champions.
pub(crate) fn delta_crown(
    shape: Option<&NetShape>,
    plan: &StopPlan,
    self_idx: Option<usize>,
) -> Option<f32> {
    let shape = shape?;
    match self_idx {
        Some(i) => mean_delta_to(
            shape,
            plan.crown
                .iter()
                .take(i)
                .chain(plan.crown.iter().skip(i + 1)),
        ),
        None => mean_delta_to(shape, plan.crown.iter()),
    }
}

/// `Δpop` for one row: the mean distance to every OTHER live net — "does this net look like
/// crowd?".
pub(crate) fn delta_pop(shape: Option<&NetShape>, hash: &str, plan: &StopPlan) -> Option<f32> {
    let shape = shape?;
    mean_delta_to(
        shape,
        plan.population
            .iter()
            .filter(|(h, _)| h != hash)
            .map(|(_, s)| s),
    )
}

/// One net's origin cell for the final elite table: WHO made it, without parent-hash
/// ids, with the birth clock when non-zero. Stored lineage is unchanged.
pub(crate) fn origin_cell(created_from: Option<&str>, born: usize) -> String {
    let Some(raw) = created_from else {
        return format!("unknown@{born}");
    };
    let short8 = |hash: &str| hash[..8.min(hash.len())].to_string();
    // `crossover-one-point:parents=h1,h2[+mut]` → `cx one-point@<born>[+mut]` —
    // crossover TYPE is useful; the parent ids are not (widest column by far).
    if let Some(rest) = raw.strip_prefix("crossover-") {
        let (head, mutated) = rest
            .strip_suffix("+mut")
            .map(|p| (p, true))
            .unwrap_or((rest, false));
        let mut segs = head.split(':');
        let kind = segs.next().unwrap_or("one-point");
        // How much of the child the other parent contributed: under one-point the cut's hidden nodes,
        // under uniform the per-gene coins — `3/6` is the honest cousin of `fit`.
        let swapped = segs
            .find_map(|s| s.strip_prefix("swapped="))
            .map(|n| format!(" · {n}"))
            .unwrap_or_default();
        return format!(
            "cx {kind}@{born}{swapped}{}",
            if mutated { "+mut" } else { "" }
        );
    }
    // `clone:parents=h1` — asexual single-parent child: type + step, no id.
    if raw == "clone" || raw.starts_with("clone:") {
        return format!("clone@{born}");
    }
    if let Some(rest) = raw.strip_prefix("seed:") {
        // `seed:<run_id>:<champion_hash>` → `seed:<run_id>:<hash8>` —
        // run id is the provenance that matters for inheritance, keep
        let mut parts = rest.splitn(2, ':');
        let run_id = parts.next().unwrap_or("?");
        return match parts.next() {
            Some(hash) => format!("seed:{run_id}:{}", short8(hash)),
            None => format!("seed:{run_id}"),
        };
    }
    if raw == "random" {
        // A bare `random` tells nothing about WHEN — tag the birth clock.
        return format!("random@{born}");
    }
    // `founder-N` and anything else: verbatim — a founder's birth clock is 0
    // by definition, so a `@0` suffix would be pure noise.
    raw.to_string()
}

/// Run-accounting population tally as `field | count` rows for the CFY stop card.
/// Every counter the old prose carried is one cell; `alive` is passed in at stop.
/// The same tally, plus the rolls THIS clock dealt and, when a learning pace dealt none, the `⏱`
/// that says the card's `←` marks are the NEXT deal's victims rather than this clock's.
pub(crate) fn accounting_population_paced(
    a: &crate::state::RunAccounting,
    alive: usize,
    rolls: Option<(usize, usize)>,
) -> Vec<(String, String)> {
    let mut rows = vec![
        ("born".to_string(), a.born.to_string()),
        ("  founders (random)".to_string(), a.founders.to_string()),
        (
            "  founders (inherited)".to_string(),
            a.inherited_founders.to_string(),
        ),
        ("  mutations (random)".to_string(), a.immigrants.to_string()),
        (
            "  crossover children".to_string(),
            a.crossover_children.to_string(),
        ),
        (
            "    of them uniform (swaps/birth)".to_string(),
            if a.uniform_cx_births == 0 {
                crate::utils::cfy::NO_VALUE.to_string()
            } else {
                format!(
                    "{:.1} of {:.1} genes",
                    a.uniform_cx_swaps as f32 / a.uniform_cx_births as f32,
                    a.uniform_cx_pairs as f32 / a.uniform_cx_births as f32,
                )
            },
        ),
        ("culled".to_string(), a.culls.to_string()),
        (
            "  culled (crossover roll)".to_string(),
            a.culls_crossover.to_string(),
        ),
        (
            "  culled (mutation roll)".to_string(),
            a.culls_immigrant.to_string(),
        ),
        // The evolution-critical split of the two rows above: a champion-rank cull took a net
        // that stood inside `champion_count`, i.e. one the stop card would have marked `★`.
        (
            "  of them champion-rank".to_string(),
            format!(
                "{} ({} crossover · {} mutation){}",
                a.champion_culls,
                a.champion_culls_crossover,
                a.champion_culls_immigrant,
                // `⚠` is the trail: this run has spent at least one net that stood inside
                // `champion_count`, which is the event the counter exists for.
                if a.champion_culls > 0 { " ⚠" } else { "" }
            ),
        ),
        ("alive at stop".to_string(), alive.to_string()),
        (
            "evolution-deferred clocks".to_string(),
            a.deferred_clocks.to_string(),
        ),
    ];
    if let Some((cross, mutate)) = rolls {
        rows.push((
            "rolls (this clock)".to_string(),
            format!(
                "{cross} crossover · {mutate} mutation{}",
                if cross == 0 && mutate == 0 {
                    " ⏱ quiet: the learning pace has not accrued a roll yet, so the \
                     `←` marks name the NEXT deal's nets"
                } else {
                    ""
                }
            ),
        ));
    }
    rows
}

/// Run-accounting rolls MATRIX (CFY-C): one row per roll kind, one column per outcome.
/// Returns `(header, rows)` ready for [`crate::utils::cfy::table`].
pub(crate) fn accounting_rolls(
    a: &crate::state::RunAccounting,
) -> (Vec<&'static str>, Vec<Vec<String>>) {
    let dash = || crate::utils::cfy::NO_VALUE.to_string();
    let header = vec![
        "event",
        "rolls",
        "fired",
        "attempts",
        "built",
        "discarded",
        "blocked",
    ];
    let rows = vec![
        vec![
            "crossover-lowest-fitness".to_string(),
            a.crossover_rolls.to_string(),
            a.crossover_fired.to_string(),
            a.crossover_attempts.to_string(),
            a.crossover_children.to_string(),
            a.crossover_discarded.to_string(),
            dash(),
        ],
        vec![
            "mutation".to_string(),
            a.mutation_rolls.to_string(),
            a.mutation_fired.to_string(),
            dash(),
            a.immigrants.to_string(),
            dash(),
            a.mutation_blocked.to_string(),
        ],
    ];
    (header, rows)
}

/// Flatten a trainer's `describe()` blob into `field | value` ROWS for a CFY table (`nested.key`
/// for nested objects; arrays join into one cell).
pub(crate) fn summarize_rows(v: &serde_json::Value) -> Vec<(String, String)> {
    /// Max facts rendered before an explicit `… +n more` row.
    pub(crate) const MAX_FIELDS: usize = 12;

    /// Flatten a nested JSON object into `(key, value)` fragments.
    pub(crate) fn flat(out: &mut Vec<(String, String)>, prefix: &str, v: &serde_json::Value) {
        let key = |k: &str| {
            if prefix.is_empty() {
                k.to_string()
            } else {
                format!("{prefix}.{k}")
            }
        };
        match v {
            serde_json::Value::Object(map) => {
                for (k, val) in map {
                    flat(out, &key(k), val);
                }
            }
            serde_json::Value::String(s) => out.push((prefix.to_string(), s.clone())),
            // Display-only: a float shows 4 decimals (an f32 round-trips as f64
            // `0.10000000149011612`); integers stay integers.
            serde_json::Value::Number(n) => {
                let text = if n.is_f64() {
                    format!("{:.4}", n.as_f64().unwrap_or(0.0))
                } else {
                    n.to_string()
                };
                out.push((prefix.to_string(), text));
            }
            serde_json::Value::Bool(b) => out.push((prefix.to_string(), b.to_string())),
            // Arrays: the elements are already short scalars in practice
            // (`["linear", "relu"]`), so one comma-joined cell beats N lines.
            serde_json::Value::Array(items) => {
                let cells: Vec<String> = items.iter().map(|x| x.to_string()).collect();
                out.push((prefix.to_string(), format!("[{}]", cells.join(","))));
            }
            // Null carries no information; `{}` (an empty object) flattens
            // nothing, which is how an empty `describe()` reads as "no table".
            serde_json::Value::Null => {}
        }
    }

    let mut parts = Vec::new();
    flat(&mut parts, "", v);
    if parts.len() > MAX_FIELDS {
        let extra = parts.len() - MAX_FIELDS;
        parts.truncate(MAX_FIELDS);
        parts.push(("…".to_string(), format!("+{extra} more")));
    }
    parts
}

/// How the `Summ` line spells its window legs, per family: `(separator, centre noun, spread noun, short spread noun, note)`.
pub(crate) fn window_legs(
    family: crate::engine::config::MeanType,
) -> (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
) {
    use crate::engine::config::MeanType;
    match family {
        MeanType::Arithmetic => ("=", "window avg", "window spread", "spread", ""),
        // The header's spelling (`COL_FIT_MEDIAN`): `F = median`.
        MeanType::Median => ("=", "window median", "1.4826·MAD", "1.4826·MAD", ""),
        MeanType::SignedLog => (
            "≈",
            "window g-avg",
            "window g-spread",
            "g-spread",
            " · F = g⁻¹(legs)",
        ),
    }
}

/// The `Summ` line's `score↑` cell: the population's mean score, the spread ACROSS nets, and the window legs that produced it — in the FAMILY the ranking used, so the…
pub(crate) fn step_score_cell(
    fit_m: f32,
    fit_spread: &str,
    leg_center: f32,
    leg_spread: f32,
    direction: crate::utils::fitness::Direction,
    family: crate::engine::config::MeanType,
) -> String {
    let (sep, leg, spread_noun, _spread_short, note) = window_legs(family);
    // No net read twice ⇒ no observable spread: `na`, never a `0.0000` that reads as steadiness
    // (the same rule the arithmetic pair applies).
    let spread = if leg_spread.is_finite() {
        fmt_line(leg_spread)
    } else {
        crate::utils::cfy::NO_VALUE.to_string()
    };
    format!(
        "score{} avg {} ± {} (σ over nets) {} {} {} │ {} {}{}",
        direction.arrow(),
        fmt_line(fit_m),
        fit_spread,
        sep,
        leg,
        fmt_line(leg_center),
        spread_noun,
        spread,
        note,
    )
}

/// The `Minimal` frame's score cell: the population's mean score with the arithmetic that produced
/// it (`score = the window centre`).
pub(crate) fn minimal_score_cell(
    fit_m: f32,
    fit_delta: &str,
    direction: crate::utils::fitness::Direction,
) -> String {
    // The score is the window centre: there is no charge to spell out, so the cell is the number plus its delta (the `Minimal` frame has no room for the diagnostic legs, and…
    format!(
        "score{} {}{}",
        direction.arrow(),
        fmt_line(fit_m),
        fit_delta
    )
}

#[cfg(test)]
mod tests {
    use super::lineage::*;
    use super::{
        CardStats, NetShape, StopPlan, delta_crown, delta_pop, mean_of, minimal_score_cell,
        origin_cell, step_score_cell,
    };
    use crate::utils::fitness::Direction;

    #[test]
    pub(crate) fn lineage_parents_reads_the_ids_a_tree_walks() {
        // Crossover: two full hashes, in recorded order, `+mut` is a child flag not a parent.
        assert_eq!(
            lineage_parents(Some(
                "crossover-one-point:parents=aaaaaaaaaaaaaaaa,bbbbbbbbbbbbbbbb+mut"
            )),
            vec![
                "aaaaaaaaaaaaaaaa".to_string(),
                "bbbbbbbbbbbbbbbb".to_string()
            ]
        );
        // Asexual clone: one parent still walks like a tree edge.
        assert_eq!(
            lineage_parents(Some("clone:parents=cccccccccccccccc")),
            vec!["cccccccccccccccc".to_string()]
        );
        // Roots name no in-run parent: a founder, an inherited seed, or no record
        assert!(lineage_parents(Some("random")).is_empty());
        assert!(lineage_parents(Some("founder-2")).is_empty());
        assert!(lineage_parents(Some("seed:1793334914211:de1f105d")).is_empty());
        assert!(lineage_parents(None).is_empty());
    }

    /// A for the `Summ` line: the legs it prints are the FAMILY pair the score came from, so the
    /// row stays readable — but no charge is printed, because the score IS the centre.
    #[test]
    pub(crate) fn the_step_score_cell_prints_the_legs_that_made_the_score() {
        // Arithmetic: the centre and its σ, with no `λ × spread` charge between them.
        assert_eq!(
            step_score_cell(
                17.4,
                "18.9",
                18.8,
                1.05,
                Direction::Maximize,
                crate::engine::config::MeanType::Arithmetic
            ),
            "score↑ avg 17.4 ± 18.9 (σ over nets) = window avg 18.8 │ window spread 1.05"
        );
        // Direction no longer changes the arithmetic: there is no charge to sign.
        let minimized = step_score_cell(
            17.4,
            "18.9",
            18.8,
            1.05,
            Direction::Minimize,
            crate::engine::config::MeanType::Arithmetic,
        );
        assert!(minimized.contains("= window avg 18.8 │"), "{minimized}");
        assert!(!minimized.contains('λ'), "no charge is named: {minimized}");
        // No net read twice (`leg_spread` = NaN): `na`, never a confident `0.0000`.
        let once = step_score_cell(
            17.4,
            crate::utils::cfy::NO_VALUE,
            18.8,
            f32::NAN,
            Direction::Maximize,
            crate::engine::config::MeanType::Arithmetic,
        );
        assert!(once.contains("window spread na"), "{once}");
        assert!(once.ends_with("│ window spread na"), "{once}");
    }

    /// A median run ranks on the median: the cell must print THAT leg, not the arithmetic pair,
    /// and the spread it prints beside it must be the MAD (diagnostic, never charged).
    #[test]
    pub(crate) fn the_median_step_cell_closes_on_the_median_not_the_mean() {
        use crate::engine::clock::smoothing::{RollingBuffer, rolling_stats_with};
        use crate::engine::config::MeanType;
        // One net, four readings: mean 25.75 / σ 14.77, but median 12 and MAD 2.
        let stats = rolling_stats_with(
            &RollingBuffer::from_values(4, &[10.0, 12.0, 40.0, 41.0]),
            MeanType::Median,
        )
        .unwrap();
        let fit = stats.score();
        assert!((fit - 12.0).abs() < 1e-3, "F is the centre: {fit}");
        let cell = step_score_cell(
            fit,
            crate::utils::cfy::NO_VALUE,
            stats.fam_center,
            stats.fam_spread,
            Direction::Maximize,
            MeanType::Median,
        );
        assert!(
            cell.contains("= window median 12.0 │ 1.4826·MAD 2.97"),
            "{cell}"
        );
        assert!(!cell.contains('λ'), "no charge is named: {cell}");
        // The leg the cell prints is the score itself, and the MAD is the diagnostic beside it.
        assert!((stats.fam_center - fit).abs() < 1e-6, "{cell}");
        assert!(
            (stats.mean - fit).abs() > 9.0,
            "the arithmetic mean cannot be the printed centre"
        );
    }

    /// `signed_log` averages in `g`, where `g⁻¹` is nonlinear: the cell reads `≈` and names `g`
    /// rather than claiming an identity it cannot have.
    #[test]
    pub(crate) fn the_signed_log_step_cell_names_the_space_it_averaged_in() {
        let cell = step_score_cell(
            41.2,
            "18.9",
            3.12,
            0.41,
            Direction::Maximize,
            crate::engine::config::MeanType::SignedLog,
        );
        assert!(cell.contains("≈ window g-avg 3.12"), "{cell}");
        assert!(cell.contains("│ window g-spread 0.4100"), "{cell}");
        assert!(cell.ends_with("· F = g⁻¹(legs)"), "{cell}");
        assert!(!cell.contains('λ'), "no charge is named: {cell}");
    }

    #[test]
    pub(crate) fn minimal_score_cell_prints_the_centre_it_ranked() {
        // The Minimal frame has no room for the diagnostic legs, and there is no charge left to
        // spell out: the cell is the score itself plus its delta.
        let cell = minimal_score_cell(37.4, "", Direction::Maximize);
        assert_eq!(cell, "score↑ 37.4");
        // A step-over-step delta rides the score it belongs.
        assert_eq!(cell_with_delta(), "score↑ 37.4 (∆+4.50)");
        assert_eq!(
            minimal_score_cell(37.4, "", Direction::Minimize),
            "score↓ 37.4",
            "the arrow is the only direction-dependent part left"
        );
    }

    /// The delta case for the test above, kept separate so the primary assertion reads as one
    /// golden string.
    pub(crate) fn cell_with_delta() -> String {
        minimal_score_cell(37.4, " (∆+4.50)", Direction::Maximize)
    }

    use super::{accounting_population_paced, accounting_rolls, summarize_rows};
    use crate::state::RunAccounting;

    #[test]
    pub(crate) fn summarize_rows_flattens_a_trainer_description() {
        let blob = serde_json::json!({
            "trainer": "cartpole",
            "lr": 0.01,
            "challenge_prob": 0.25,
            "optimizer": { "kind": "Adam", "weight_decay": 0.0 },
            "activations": ["relu", "tanh"],
            "schedules": null
        });
        let rows = summarize_rows(&blob);
        let get = |k: &str| {
            rows.iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.clone())
        };
        assert_eq!(get("trainer").as_deref(), Some("cartpole"));
        // Floats display with 4 decimals (an f32 round-trips as a noisy f64).
        assert_eq!(get("lr").as_deref(), Some("0.0100"));
        assert_eq!(get("challenge_prob").as_deref(), Some("0.2500"));
        assert_eq!(get("optimizer.weight_decay").as_deref(), Some("0.0000"));
        assert_eq!(
            get("optimizer.kind").as_deref(),
            Some("Adam"),
            "nested keys flatten: {rows:?}"
        );
        assert_eq!(get("activations").as_deref(), Some("[\"relu\",\"tanh\"]"));
        // Nulls carry nothing and empty objects produce no rows
        assert!(get("schedules").is_none(), "{rows:?}");
        assert!(summarize_rows(&serde_json::json!({})).is_empty());
        assert!(summarize_rows(&serde_json::json!(null)).is_empty());
        // Bounded: a dump-heavy describe() gets an explicit marker row, not a screenful.
        let big: serde_json::Map<String, serde_json::Value> = (0..30)
            .map(|i| (format!("k{i}"), serde_json::json!(i)))
            .collect();
        let rows = summarize_rows(&serde_json::Value::Object(big));
        assert!(
            rows.iter().any(|(k, v)| k == "…" && v == "+18 more"),
            "{rows:?}"
        );
    }

    #[test]
    pub(crate) fn accounting_tables_tally_births_deaths_and_wasted_rolls() {
        let a = RunAccounting {
            born: 214,
            founders: 45,
            inherited_founders: 5,
            crossover_children: 65,
            // The uniform operator's exchange tally: 30 of its 65 births reported
            // count, 78 genes swapped of 180 compared.
            uniform_cx_births: 30,
            uniform_cx_swaps: 78,
            uniform_cx_pairs: 180,
            immigrants: 99,
            culls: 164,
            culls_crossover: 65,
            culls_immigrant: 99,
            // One of those 164 stood inside the champion slice when it was taken.
            champion_culls: 1,
            champion_culls_crossover: 1,
            champion_culls_immigrant: 0,
            crossover_rolls: 250,
            crossover_fired: 62,
            crossover_attempts: 171,
            crossover_discarded: 7,
            mutation_rolls: 250,
            mutation_fired: 49,
            mutation_blocked: 0,
            deferred_clocks: 12,
        };
        // Population tally: every counter the old prose carried, one cell each.
        let pop = accounting_population_paced(&a, 50, None);
        let get = |k: &str| pop.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone());
        assert_eq!(get("born").as_deref(), Some("214"));
        assert_eq!(get("  founders (random)").as_deref(), Some("45"));
        assert_eq!(get("  founders (inherited)").as_deref(), Some("5"));
        assert_eq!(
            get("  of them champion-rank").as_deref(),
            Some("1 (1 crossover · 0 mutation) ⚠"),
            "the champion-rank culls are a split of the cull rows, not a new total, and the ⚠ is the \
             per-run trail beside the count"
        );
        assert_eq!(get("  mutations (random)").as_deref(), Some("99"));
        assert_eq!(get("  crossover children").as_deref(), Some("65"));
        assert_eq!(get("culled").as_deref(), Some("164"));
        assert_eq!(get("  culled (crossover roll)").as_deref(), Some("65"));
        assert_eq!(get("  culled (mutation roll)").as_deref(), Some("99"));
        assert_eq!(get("alive at stop").as_deref(), Some("50"));
        assert_eq!(get("evolution-deferred clocks").as_deref(), Some("12"));
        // No pace in this fixture ⇒ no roll row at all (the card only names rolls it was told).
        assert_eq!(get("rolls (this clock)"), None);
        // With the clock's dealt budget the row appears, and a silent clock says WHY it was
        // silent instead of leaving the reader to guess at a card full of `←`.
        let paced = accounting_population_paced(&a, 50, Some((0, 0)));
        let quiet = paced
            .iter()
            .find(|(k, _)| k == "rolls (this clock)")
            .map(|(_, v)| v.clone())
            .expect("the paced card names the clock's rolls");
        assert!(quiet.starts_with("0 crossover · 0 mutation"), "{quiet}");
        assert!(quiet.contains('⏱'), "a quiet clock is marked: {quiet}");
        // Rolls matrix: one row per roll kind, one column per outcome. A roll
        // bought nothing is reported, not hidden.
        let (header, rows) = accounting_rolls(&a);
        assert_eq!(
            header,
            vec![
                "event",
                "rolls",
                "fired",
                "attempts",
                "built",
                "discarded",
                "blocked"
            ]
        );
        assert_eq!(
            rows[0],
            vec![
                "crossover-lowest-fitness",
                "250",
                "62",
                "171",
                "65",
                "7",
                crate::utils::cfy::NO_VALUE
            ]
        );
        assert_eq!(
            rows[1],
            vec![
                "mutation",
                "250",
                "49",
                crate::utils::cfy::NO_VALUE,
                "99",
                crate::utils::cfy::NO_VALUE,
                "0"
            ]
        );
    }

    /// The origin cell: crossover → TYPE + birth clock (no parent ids),
    /// random → birth clock, seeds keep the source run id + champion hash.
    #[test]
    pub(crate) fn origin_cell_names_type_and_birth_without_parent_ids() {
        assert_eq!(origin_cell(None, 7), "unknown@7");
        // A bare `random` says WHEN it entered.
        assert_eq!(origin_cell(Some("random"), 14), "random@14");
        // A founder's birth clock is 0 by definition; the label stands.
        assert_eq!(origin_cell(Some("founder-2"), 0), "founder-2");
        // Seeds keep the source run id + the champion hash (short8) —
        // is the inheritance provenance, not a parent id.
        assert_eq!(
            origin_cell(Some("seed:1791759444988:257486c8abcdef"), 0),
            "seed:1791759444988:257486c8"
        );
        // Crossovers: the OP (not the parents) + the birth clock;
        // `+mut` flag survives.
        assert_eq!(
            origin_cell(
                Some("crossover-one-point:parents=aaaaaaaaaaaaaaaa,bbbbbbbbbbbbbbbb"),
                14
            ),
            "cx one-point@14"
        );
        assert_eq!(
            origin_cell(
                Some("crossover-uniform:parents=aaaaaaaaaaaaaaaa,bbbbbbbbbbbbbbbb+mut"),
                9
            ),
            "cx uniform@9+mut"
        );
        // A uniform birth that recorded its exchange says HOW MUCH of the child came
        // from the other parent; the `+mut` flag keeps its place at the end.
        assert_eq!(
            origin_cell(
                Some("crossover-uniform:swapped=3/6:parents=aaaaaaaaaaaaaaaa,bbbbbbbbbbbbbbbb"),
                40
            ),
            "cx uniform@40 · 3/6"
        );
        // One-point reports its cut now, and old runs' strings have no `swapped=`
        // segment at all — both keep the exact old spelling either way.
        assert_eq!(
            origin_cell(
                Some(
                    "crossover-one-point:swapped=2/9:parents=aaaaaaaaaaaaaaaa,bbbbbbbbbbbbbbbb+mut"
                ),
                7
            ),
            "cx one-point@7 · 2/9+mut"
        );
        // Single-parent asexual child: same treatment.
        assert_eq!(
            origin_cell(Some("clone:parents=aaaaaaaaaaaaaaaa"), 5),
            "clone@5"
        );
        // Short hashes are not chopped further.
        assert_eq!(origin_cell(Some("seed:42:abc"), 0), "seed:42:abc");
    }

    // ── the shared structural legs of the two stop-time cards ─────────────

    /// A shape with one gene token — enough for `delta` to tell the cases below apart
    /// without building a blueprint.
    pub(crate) fn shape(token: &str) -> NetShape {
        NetShape {
            reach: 1.0,
            depth: 1,
            thickness: 1.0,
            split: None,
            genome: [(token.to_string(), 1usize)].into_iter().collect(),
            nodes: 1,
            wires: 1,
            input_wires: 1,
            dim: 4.0,
            mask: Some(1.0),
        }
    }

    #[test]
    pub(crate) fn split_cell_carries_both_the_policy_and_the_share() {
        use crate::graph::topology::FeatureSplitPolicy;
        let mut shape = shape("W:Tanh");
        shape.input_wires = 4;
        shape.split = Some(FeatureSplitPolicy::Random);
        shape.mask = Some(0.75);
        assert_eq!(shape.split_cell().as_deref(), Some("Random · 4 · 75.0"));
        shape.split = Some(FeatureSplitPolicy::Crossover);
        assert_eq!(shape.split_cell().as_deref(), Some("Crossover · 4 · 75.0"));
        shape.split = None;
        shape.mask = Some(1.0);
        assert_eq!(shape.split_cell().as_deref(), Some("Full · 4 · 100.0"));
    }

    /// A shape with two gene tokens, ONE of them `W:Tanh` — so its Δ to [`shape`]
    /// lands on 0.5 (one shared gene out of two) rather than 0 or 1.
    pub(crate) fn shape_pair() -> NetShape {
        NetShape {
            reach: 1.0,
            depth: 2,
            thickness: 1.5,
            split: None,
            genome: [("W:Tanh".to_string(), 1usize), ("W:SiLU".to_string(), 1)]
                .into_iter()
                .collect(),
            nodes: 1,
            wires: 2,
            input_wires: 2,
            dim: 8.0,
            mask: Some(0.5),
        }
    }

    /// A plan whose crown is `W:Tanh`, `W:Tanh+W:SiLU`, `W:ReLU` by hash `a/b/c` — the reference
    /// set both Δ legs are measured against, WITH the hash→crown-slot map the row builder actually
    pub(crate) fn plan_of_three() -> StopPlan {
        let crown_idx = crown_idx_of(&["a", "b", "c"]);
        StopPlan {
            header: Vec::new(),

            columns: Vec::new(),
            has_exam: false,
            dealt_clock: 7,
            crown: vec![shape("W:Tanh"), shape_pair(), shape("W:ReLU")],
            crown_idx,
            population: vec![
                ("a".to_string(), shape("W:Tanh")),
                ("b".to_string(), shape_pair()),
                ("c".to_string(), shape("W:ReLU")),
            ],
        }
    }

    /// The crown slot of each hash, in rank order — the same map `stop_plan` builds.
    pub(crate) fn crown_idx_of(
        hashes: &[&str],
    ) -> std::collections::HashMap<String, Option<usize>> {
        hashes
            .iter()
            .enumerate()
            .map(|(i, h)| (h.to_string(), Some(i)))
            .collect()
    }

    /// The two Δ legs must compare against the RIGHT set — the whole point of putting them on both
    /// cards: a champion skips its own row (against itself every champion would read a meaningless
    #[test]
    pub(crate) fn delta_crown_skips_the_champions_own_row() {
        let plan = plan_of_three();
        let me = shape("W:Tanh");
        // The row looks its OWN slot up by hash (what `stop_card` does) —
        // position in the printed table.
        let slot = |hash: &str| plan.crown_idx.get(hash).copied().flatten();
        // Hash `a` IS champion 0: 0.5 to `W:Tanh+W:SiLU`, 1.0 to `W:ReLU` ⇒ 0.75.
        assert_eq!(slot("a"), Some(0));
        assert_eq!(delta_crown(Some(&me), &plan, slot("a")), Some(0.75));
        // Champion 1 skips ITS own slot the same way: 0.5 to Tanh, 1.0 to ReLU ⇒ 0.75.
        assert_eq!(
            delta_crown(Some(&shape_pair()), &plan, slot("b")),
            Some(0.75)
        );
        // A net with NO crown slot (any other hash) is measured against all three,
        // coincidence with champion 0 counts: (0 + 0.5 + 1.0) / 3.
        assert_eq!(slot("zz"), None);
        assert_eq!(delta_crown(Some(&me), &plan, slot("zz")), Some(0.5));
        // An unreadable blueprint prints `na`, never a number.
        assert_eq!(delta_crown(None, &plan, slot("a")), None);
        // `k = 1`: a champion has no OTHER champion to be measured against ⇒ `na`.
        let solo = StopPlan {
            header: Vec::new(),

            columns: Vec::new(),
            has_exam: false,
            dealt_clock: 7,
            crown: vec![shape("W:Tanh")],
            crown_idx: crown_idx_of(&["a"]),
            population: Vec::new(),
        };
        assert_eq!(delta_crown(Some(&me), &solo, solo.crown_idx["a"]), None);
    }

    /// `Δpop` is the crowd, minus the row itself — and `na` (never `0.00`) when there
    /// nothing to compare against.
    #[test]
    pub(crate) fn delta_pop_skips_the_row_itself() {
        let plan = plan_of_three();
        let me = shape("W:Tanh");
        // Live at `a`: the other two are 0.5 and 1.0 away ⇒ 0.75.
        assert_eq!(delta_pop(Some(&me), "a", &plan), Some(0.75));
        // A hash that is not in the population (or not live) is compared to all three.
        assert_eq!(delta_pop(Some(&me), "zz", &plan), Some(0.5));
        assert_eq!(delta_pop(None, "a", &plan), None);
        // A lone net has no other live net to be unlike ⇒ `na`.
        let lone = StopPlan {
            population: vec![("a".to_string(), shape("W:Tanh"))],
            ..plan
        };
        assert_eq!(delta_pop(Some(&me), "a", &lone), None);
    }

    /// The card's own means: `na` legs are unreadable blueprints, not zeros,
    /// empty card says `na` rather than inventing a `0.00`.
    #[test]
    pub(crate) fn card_stats_average_only_the_rows_that_have_a_number() {
        assert_eq!(mean_of(&[Some(1.0), None, Some(0.5)]), Some(0.75));
        assert_eq!(mean_of(&[None, None]), None, "nothing to average");
        assert_eq!(mean_of(&[]), None);
        let stats = CardStats {
            delta_crown: Some(0.5),
            delta_pop: None,
        };
        assert_eq!(stats.line(), "card mean: Δcrown 0.50 · Δpop na");
    }
}
