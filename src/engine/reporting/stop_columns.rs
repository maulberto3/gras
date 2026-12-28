//! The stop table\x27s COLUMN NAMES and legend rows — one spelling per column, so a rename
//! cannot leave the header, the legend, the glyph placement or the CSV on an old one.

use super::*;

/// The printed column names, spelled ONCE: the header cell, the legend key, the glyph placement
/// the CSV header all read these strings, so a rename cannot leave one of them on an old spelling.
pub(crate) const COL_FIT: &str = "fit (F = mean)";
/// The same column when the run averages in a SIGNED-LOG space (`MeanType::SignedLog`).
pub(crate) const COL_FIT_SIGNED_LOG: &str = "fit (F = g⁻¹(ḡ), g = sign(x)·ln(1+|x|))";
/// The same column for the order-statistic family (`MeanType::Median`).
pub(crate) const COL_FIT_MEDIAN: &str = "fit (F = median)";

/// The header cell for `fit (F)`, in the equation of the family this run averages
/// ONE function, so the header, the glyph target and the legend key are the same string.
pub(crate) fn fit_column(mean_type: crate::engine::config::MeanType) -> &'static str {
    match mean_type {
        crate::engine::config::MeanType::Arithmetic => COL_FIT,
        crate::engine::config::MeanType::SignedLog => COL_FIT_SIGNED_LOG,
        crate::engine::config::MeanType::Median => COL_FIT_MEDIAN,
    }
}
/// The net's held-out LOSS, printed immediately LEFT of `fit (F)`: `L` is the number the trainer
/// MINIMIZED, `F` the number the race RANKED. They are the same quantity on a loss-fitness run
/// (NLP), and different on an accuracy-fitness one (MNIST: accuracy vs cross-entropy).
pub(crate) const COL_LOSS: &str = "loss (L)";

/// The whole-run TREND, printed immediately right of `fit (F)`: `F` says where the net is now,
/// `S` says which way it has been moving.
pub(crate) const COL_SLOPE: &str = "slope (S)";

/// The `slope (S)` cell: `fmt_cell`'s precision, EXCEPT a nonzero trend too fine to show in four
/// decimals — `0.0000` beside `F` would claim the net is flat when its own readings say otherwise.
pub(crate) fn fmt_slope(v: f32) -> String {
    if v != 0.0 && v.abs() < 0.0001 {
        format!("{v:+.1e}")
    } else {
        fmt_cell(v)
    }
}

pub(crate) const COL_FIT_MINMAX: &str = "fit minmax (Fm⁺)";
/// The same column under the INVERTED ordering: the tilt mirrors the place, so the equation
/// header states has to mirror with it (`1 −` the best-first place).
pub(crate) const COL_FIT_MINMAX_TILTED: &str = "fit minmax (Fm⁻)";
pub(crate) const COL_AGE: &str = "age (A)";
/// The U leg's cell (`set_train_ticket`): `0.99` at the field's fewest updates, `0.01` at its
/// most, so the ticket falls for a net that has spent its budget. Every leg keeps its SIGN.
pub(crate) const COL_UPMINMAX: &str = "updates minmax (Um⁻)";
/// The same cell under a `most_updates` leg: the updates are graded the other way round, so the
/// header names the mirror it now prints (`Um⁺ = (U − U_min) ÷ (U_max − U_min)`).
pub(crate) const COL_UPMINMAX_PLUS: &str = "updates minmax (Um⁺)";
pub(crate) const COL_TICKET: &str = "ticket minmax (T = p_min + (p_max − p_min) × Fm⁺)";
/// The ticket under the INVERTED ordering: it multiplies the MIRRORED place, so the equation must
/// name the cell actually on its left (`Fm⁻`), not the best-first `Fm` it no longer reads.
pub(crate) const COL_TICKET_TILTED: &str = "ticket minmax (T = p_min + (p_max − p_min) × Fm⁻)";
/// The ticket with a `fewest_updates` leg (`train_ticket`): the product is the place times `Um`.
pub(crate) const COL_TICKET_UP: &str = "ticket minmax (T = p_min + (p_max − p_min) × Fm⁺ × Um⁻)";
pub(crate) const COL_TICKET_UP_TILTED: &str =
    "ticket minmax (T = p_min + (p_max − p_min) × Fm⁻ × Um⁻)";
/// The ticket with a `most_updates` leg: the updates factor is read forward, so the equation names
/// `Um⁺` and the cell FALLS for the net that has trained least.
pub(crate) const COL_TICKET_UP_PLUS: &str =
    "ticket minmax (T = p_min + (p_max − p_min) × Fm⁺ × Um⁺)";
pub(crate) const COL_TICKET_UP_PLUS_TILTED: &str =
    "ticket minmax (T = p_min + (p_max − p_min) × Fm⁻ × Um⁺)";

/// The CROSSOVER channel's victim score (`--crossover-cull-policy`), in the same min-max form as
/// the ticket: the cell each channel ranks, so a reader can see WHICH net the next slot takes
/// before it is taken. The placeholder; the printed header names the configured criterion.
pub(crate) const COL_CULL_CROSS: &str = "cull cross minmax";
/// The letter the cull cells carry: `V` for VICTIM. Never `C` — `C` is the age column in this
/// same legend (`age (C) = clock − born + 1`), and two meanings for one letter is how a row stops
/// being readable.
/// The MUTATION channel's victim score (`--mutation-cull-policy`). A separate column because the
/// two channels cull on separate policies and can disagree about the same net.
pub(crate) const COL_CULL_MUT: &str = "cull mut minmax";

const CULL_CROSS_SPENT: &str = "cull cross minmax (V = Fm⁻ × (1 − Um⁻))";
const CULL_CROSS_LEAST_FIT: &str = "cull cross minmax (V = Fm⁻)";
const CULL_CROSS_MOST_FIT: &str = "cull cross minmax (V = Fm⁺)";
const CULL_CROSS_MOST_FIT_LEAST_UPDATES: &str = "cull cross minmax (V = Fm⁺ × Um⁻)";
const CULL_CROSS_MOST_TICKETS: &str = "cull cross minmax (V = T)";
const CULL_CROSS_RANDOM: &str = "cull cross minmax (V = random)";
const CULL_CROSS_FITNESS: &str = "cull cross prob (P = Fm⁺ ÷ ΣFm⁺)";
const CULL_CROSS_INVERSE_FITNESS: &str = "cull cross prob (P = (1 − Fm⁺) ÷ Σ(1 − Fm⁺))";
const CULL_MUT_SPENT: &str = "cull mut minmax (V = Fm⁻ × (1 − Um⁻))";
const CULL_MUT_LEAST_FIT: &str = "cull mut minmax (V = Fm⁻)";
const CULL_MUT_MOST_FIT: &str = "cull mut minmax (V = Fm⁺)";
const CULL_MUT_MOST_FIT_LEAST_UPDATES: &str = "cull mut minmax (V = Fm⁺ × Um⁻)";
const CULL_MUT_MOST_TICKETS: &str = "cull mut minmax (V = T)";
const CULL_MUT_RANDOM: &str = "cull mut minmax (V = random)";
const CULL_MUT_FITNESS: &str = "cull mut prob (P = Fm⁺ ÷ ΣFm⁺)";
const CULL_MUT_INVERSE_FITNESS: &str = "cull mut prob (P = (1 − Fm⁺) ÷ Σ(1 − Fm⁺))";

/// The crossover cull column this run prints — named after the policy that actually ranks, so the
/// equation names exactly the number the channel evicts the highest of.
pub(crate) fn cross_cull_column(policy: crate::engine::config::CrossCullPolicy) -> &'static str {
    use crate::engine::config::CrossCullPolicy as P;
    match policy {
        P::LeastFit => CULL_CROSS_LEAST_FIT,
        P::Random => CULL_CROSS_RANDOM,
        P::MostTicketsProb => CULL_CROSS_MOST_TICKETS,
        P::LeastFitMostUpdates => CULL_CROSS_SPENT,
        P::MostFit => CULL_CROSS_MOST_FIT,
        P::MostFitLeastUpdates => CULL_CROSS_MOST_FIT_LEAST_UPDATES,
        P::Fitness => CULL_CROSS_FITNESS,
        P::InverseFitness => CULL_CROSS_INVERSE_FITNESS,
    }
}

/// The mutation cull column this run prints — the mutation channel's own policy, not the
/// crossover one's, because the two are set by two flags.
pub(crate) fn mut_cull_column(policy: crate::engine::config::MutationCullPolicy) -> &'static str {
    use crate::engine::config::MutationCullPolicy as P;
    match policy {
        P::LeastFit => CULL_MUT_LEAST_FIT,
        P::Random => CULL_MUT_RANDOM,
        P::MostTicketsProb => CULL_MUT_MOST_TICKETS,
        P::LeastFitMostUpdates => CULL_MUT_SPENT,
        P::MostFit => CULL_MUT_MOST_FIT,
        P::MostFitLeastUpdates => CULL_MUT_MOST_FIT_LEAST_UPDATES,
        P::Fitness => CULL_MUT_FITNESS,
        P::InverseFitness => CULL_MUT_INVERSE_FITNESS,
    }
}

/// The legend row for one cull column: what `V` ranks, under the policy this channel is set to,
/// so the table says WHICH net the next slot takes and why.
fn cull_legend(channel: &str, policy: &str, probation: usize, shield_rank_one: bool) -> String {
    let rank_clause = if shield_rank_one {
        ", the net holding RANK 1 of the live ranking is exempt for the whole run (the champion \
         seat moves with the place, so whoever stands first is what no cull may spend)"
    } else {
        ", rank 1 is cullable like every other row (rank-one immunity is off)"
    };
    let tail = format!(
        "The policy is `{policy}`; a net inside its channel probation ({probation} updates) is \
         exempt and cannot be taken{rank_clause}, and `na` = not graded (no reading, born shield, \
         lottery off)"
    );
    // The fitness-draw arms print each net's chance `P` and mark the seeded draw's victim with
    // `←`; `random` still prints `na` (its dice belong to the roll's own clock).
    let draw = match policy {
        "random" => Some("a uniform draw over every cullable net"),
        _ => None,
    };
    if let Some(draw) = draw {
        return format!(
            "`V`: no ranking — the `{channel}` channel's next victim is {draw}, so every cullable \
             net reads `na` and the `←` mark is not used. {tail}"
        );
    }
    if policy == "fitness" || policy == "inverse-fitness" {
        let weight = if policy == "fitness" {
            "`Fm⁺` (the fitter the net, the larger its slice)"
        } else {
            "`(1 − Fm⁺)` (the weaker the net, the larger its slice)"
        };
        return format!(
            "`P`: this net's chance to be the `{channel}` channel's next victim — the draw weights \
             every cullable net with a reading by {weight}, so `P = weight ÷ Σ weights` over the \
             cullable field; every cullable net keeps a positive chance, and a flat field draws \
             uniformly (`1/n`). The policy is `{policy}`; a net inside its channel probation \
             ({probation} updates) is exempt and cannot be taken{rank_clause}, and `na` = not \
             graded (no reading, born shield) · `←` marks the row the seeded draw picks next \
             (crossover rolls run before mutation, so the two marks never name the same net)"
        );
    }
    let criterion = match policy {
        // Every criterion carries the same worked example, one decimal in and two out, so the
        // number in the cell can be redone in your head with the row's own two places.
        "least-fit" => {
            "`V = Fm⁻`: the weakest net leaves. There is no updates term, so a net that trained and \
             stayed weak ranks exactly like a newborn that has never been paid (one decimal: \
             `V = 0.90` = a net holding the field's worst place)"
        }
        "most-fit" => {
            "`V = Fm⁺`: the strongest net leaves. There is no updates term, so a fresh strong net \
             ranks like one that trained and stayed strong (one decimal: `V = 0.90` = a net holding \
             the field's best place)"
        }
        "least-fit-most-updates" => {
            "`V = Fm⁻ × (1 − Um⁻)`: the weak net that has ALREADY spent its updates leaves. A weak \
             newborn ranks BELOW it, because the lottery has not paid it yet (one decimal: \
             `0.7 × 0.8 ≈ 0.56` = a bad place times a spent budget; the products are the row's own \
             `Fm⁻` and `1 − Um⁻`, rounded)"
        }
        "most-fit-least-updates" => {
            "`V = Fm⁺ × Um⁻`: the strong net that has spent the FEWEST updates leaves. A strong \
             net the lottery has already paid ranks below it (one decimal: `0.7 × 0.8 ≈ 0.56` = a \
             good place times a fresh budget; the products are the row's own `Fm⁺` and `Um⁻`, \
             rounded)"
        }
        "most-tickets-prob" => {
            "`V = T`: the coin's own favourite leaves — the highest ticket chance in the field (one \
             decimal: `0.3 + 0.5 × 0.4 ≈ 0.50` = the band's floor plus its span times the place)"
        }
        _ => "no ranking: every cullable net reads `na`",
    };
    format!(
        "`V`: the score the `{channel}` channel's cull evicts the HIGHEST of (the VICTIM score — \
         graded clock — so the next slot this channel needs takes that row. {criterion}. Never \
         confused with `age (A)`, which counts clocks. {tail} · `←` marks the FIRST row this \
         channel takes — this clock's roll if it deals one, otherwise the next deal's; crossover \
         rolls run before mutation, so the two marks never name the same net"
    )
}

/// The place cell this run prints — ONE function, so the header and its legend key cannot drift.
pub(crate) fn fit_minmax_column(inverted: bool) -> &'static str {
    if inverted {
        COL_FIT_MINMAX_TILTED
    } else {
        COL_FIT_MINMAX
    }
}

/// The ticket cell this run prints — named after the legs `set_train_ticket` actually armed, so the
/// equation names exactly the factors the row multiplies.
pub(crate) fn ticket_column(legs: crate::engine::config::TrainTicket) -> &'static str {
    use crate::engine::config::TrainTicket as L;
    match legs {
        L::MostFit => COL_TICKET,
        L::LeastFit => COL_TICKET_TILTED,
        L::MostFitFewestUpdates => COL_TICKET_UP,
        L::LeastFitFewestUpdates => COL_TICKET_UP_TILTED,
        L::MostFitMostUpdates => COL_TICKET_UP_PLUS,
        L::LeastFitMostUpdates => COL_TICKET_UP_PLUS_TILTED,
    }
}

/// BREAK a header over lines at its joints — after `=`, before `minmax`, before a `(`, between
/// `split`/`keep`/`%`. A column is as wide as its longest LINE, not as wide as the label was on
/// one line, so the header's height is what buys every ROW its width.
pub(crate) fn wrap_header(cell: &str) -> String {
    cell.replace("split (wires) · keep", "split\n(wires)\nkeep")
        .replace(" = ", " =\n")
        .replace(" minmax", "\nminmax")
        .replace(" + (", " +\n(")
        .replace(" × ", "\n× ")
        .replace(" (", "\n(")
        .replace("split · keep", "split\nkeep")
}

/// The U leg's cell under the leg's own polarity — `Um⁻` pays the fewest updates, `Um⁺` the most.
/// A disarmed leg has no polarity to name, so the bare cell stands.
pub(crate) fn updates_minmax_column(legs: crate::engine::config::TrainTicket) -> &'static str {
    if legs.updates_armed() && !legs.updates_inverted() {
        COL_UPMINMAX_PLUS
    } else {
        COL_UPMINMAX
    }
}
pub(crate) const COL_UPDATES: &str = "updates (U)";
/// `E`: every time the net ran the trainer and was SCORED — `U` (the updates that stuck) plus the act-only passes the lottery denied under `train_merit_learn_only`.
pub(crate) const COL_EVALS: &str = "evals (E)";
/// `H`: mean wire hop distance in topological levels — the drawn thickness as a number. `1.0` =
/// every wire joins adjacent levels; larger = skips. Report-only.
pub(crate) const COL_THICKNESS: &str = "thickness (H)";
/// `D`: the longest wire path from an Input node to any node; Input = 0, so
/// `Input → H1 → H2 → Output` reads `3`. Report-only: no ranking, seat, ticket or cull reads it.
pub(crate) const COL_DEPTH: &str = "depth (D)";
/// `t`: the wall-clock cost of ONE eval-mode forward pass, measured once at stop — per SAMPLE
/// in tabular mode, per TURN in RL. The unit (`µs`) is stated ONCE here, in the header, so the
/// cells hold bare numbers; the legend's row states what one unit was priced over. The header
/// says `time` because the cell is a DURATION: `evals (E)` right of it is a count of passes, and
/// two adjacent columns both called "eval" read as the same quantity.
pub(crate) const COL_EVAL: &str = "eval time (µs)";
pub(crate) const COL_EXAM: &str = "exam (X)";
/// `split (wires) · keep %`: the policy, how many wires leave the Input node, then the mean share
/// of the input each Input port reads. `Full` carries no masks (`100.0`), `Exclusive`/`Chunks` are
/// partitions (`1/P × 100`), `Random` is a repaired coin flip, and `Crossover` is a blended split.
/// The `%` is stated once, in the header; the parenthetical names the middle value, because the
/// share alone only names a partition's wire count.
pub(crate) const COL_MASK: &str = "split (wires) · keep %";

/// The columns the card actually PRINTS, in reading order — `STOP_HEADER_FIXED` minus the cells
/// this run cannot fill.
pub(crate) fn printed_columns(
    updates_leg: bool,
    has_exam: bool,
    has_loss: bool,
) -> Vec<&'static str> {
    STOP_HEADER_FIXED
        .iter()
        .copied()
        .filter(|c| match *c {
            COL_UPMINMAX => updates_leg,
            COL_EXAM => has_exam,
            // A held-out loss only exists for a supervised trainer; RL has no
            // (prediction, target) pair, so the cell would be `na` on every row.
            COL_LOSS => has_loss,
            _ => true,
        })
        .collect()
}

/// The fixed left-hand columns of the stop-time table, in NARRATIVE order: what the net IS (`#`, `hash`, `origin`, census) → what it was TRAINED against (`loss (L)`) → how it is RANKED (`fit (F)`, its whole-run…
pub(crate) const STOP_HEADER_FIXED: &[&str] = &[
    "#",
    "hash",
    "origin",
    "params",
    "reach",
    // `H` and `D` sit right of the wiring gene: how thick its wires are, how deep the net is,
    // then what one eval pass of it COSTS — all properties of the blueprint, all read before
    // the census.
    COL_THICKNESS,
    COL_DEPTH,
    COL_EVAL,
    "nodes",
    COL_MASK,
    "wires",
    "width",
    // The trainer's own held-out loss sits immediately left of the ranking score it is NOT: `L`
    // answers "what did the optimizer minimize", `F` "what did the race sort on".
    COL_LOSS,
    // The word AND its letter, so a legend equation can be read straight off the row; the DERIVED column is named by the value it produces (`ticket`).
    COL_FIT,
    // The trend sits immediately right of `F`: `F` is the level the field ranked on, `S` the
    // direction its own readings have been going — the second thing a reader wants…
    COL_SLOPE,
    // ── the coin's own arithmetic, in the order it runs ── `fit minmax (Fm⁺)` = this net's `fit
    // (F)` as a 0..1 place in the last field (the tilt already applied: `1` = the end that earns),
    COL_FIT_MINMAX,
    COL_UPMINMAX,
    COL_TICKET,
    // ── what the NEXT slot takes, per channel ── the same min-max arithmetic read the other way:
    // `T` is who the coin PAYS, `V` is who the cull EVICTS. Two columns because the crossover and
    // mutation channels are two flags and can disagree about the same net.
    COL_CULL_CROSS,
    COL_CULL_MUT,
    // `A` (clocks lived) closes the ranking run, right of the ticket: `T` is the chance the coin paid per clock and `A` is how many clocks this net was there to be paid for —…
    COL_AGE,
    // The learning budget, then the eval cost: `E` already holds the act-only passes, so these
    // are the only two cost columns — `A` stays the only count of clocks the net lived.
    COL_UPDATES,
    COL_EVALS,
    // The EXAM: rows no clock ever read, scored ONCE at stop on the reported nets.
    COL_EXAM,
    // The Δ columns are NOT here: a raw multiset-Jaccard distance sits at 0.7–0.9 between any two
    // unrelated nets, so a per-row value had no reference scale.
];

/// Everything the stop-time legend reads, bundled so its rows can be built (and checked
/// against the header) without a live engine.
pub(crate) struct LegendCtx<'a> {
    pub(crate) window: usize,
    /// The family the window is averaged in — its header equation and its legend row
    /// picked by this, so the two cannot disagree (`set_fitness_mean_type`).
    pub(crate) mean_type: crate::engine::config::MeanType,
    /// The lottery's two LEGS (`set_train_ticket`): the place cell, the U cell and the ticket
    /// equation all name the side this one value pays, so they cannot disagree.
    pub(crate) legs: crate::engine::config::TrainTicket,

    /// The two cull policies (`--crossover-cull-policy`, `--mutation-cull-policy`): each cull
    /// column's header and legend row names the criterion the channel actually ranks on.
    pub(crate) cross_cull: crate::engine::config::CrossCullPolicy,
    pub(crate) mut_cull: crate::engine::config::MutationCullPolicy,
    /// Whether rank 1 is cull-immune (`set_pop_shield_rank_one`).
    pub(crate) shield_rank_one: bool,

    /// The last clock the lottery dealt — which clock the ticket column is read
    /// against.
    pub(crate) dealt_clock: usize,
    /// The lottery's band and ordering: the stop table's field row states them, because
    /// the two ends it names are not the two ends that earn the tickets when tilted.
    pub(crate) p_min: f32,
    pub(crate) p_max: f32,
    pub(crate) tilt: &'a str,
    pub(crate) direction: crate::utils::fitness::Direction,
    /// The trainer's loss name (`next_token_nll`, `label_smoothing_ce_0.1`, …), read
    /// from its `describe()` blob. `None` when the scheme records no loss (RL).
    pub(crate) loss_label: Option<String>,
    pub(crate) lottery: Option<LotteryFrame>,
    pub(crate) k: usize,
    pub(crate) crossover_probation: usize,
    pub(crate) mutation_probation: usize,
}

/// The stop-time legend: `abbrev | description`, one row per column, keyed
pub(crate) fn stop_legend_rows(ctx: &LegendCtx<'_>) -> Vec<(String, String)> {
    // The symbol the printed table uses for the place, and the header that cell carries.
    let place = if ctx.legs.fitness_inverted() {
        "Fm⁻"
    } else {
        "Fm⁺"
    };
    let minmax = fit_minmax_column(ctx.legs.fitness_inverted());
    let family = match ctx.mean_type {
        crate::engine::config::MeanType::Arithmetic => "the window mean",
        crate::engine::config::MeanType::SignedLog => {
            "`g⁻¹` of the mean of `g(x) = sign(x)·ln(1+|x|)`"
        }
        crate::engine::config::MeanType::Median => "the window's weighted median",
    };
    let ticket = match ctx.lottery.as_ref() {
        Some(_) => format!(
            "`T`: the chance the coin gave this net on the last dealt clock (clock {}), paid inside the band — it trains iff `d < T`, `d` uniform on [0,1). One decimal, so the cell can be redone by hand: `T = 0.3 + 0.5 × 0.4 ≈ 0.50` is the band's floor, its span, and the place (`Fm` as the header names it); an armed `Um` leg adds one multiplicand, `0.3 + 0.5 × 0.4 × 0.3 ≈ 0.36`. The band's exact ends are in the `F field · band` row, so a hand-redo can land about 0.05 off. `na` when it was not graded (born shield, no reading, lottery off)",
            ctx.dealt_clock
        ),
        None => "`na` on every row: no lottery field was graded at the last clock".to_string(),
    };
    let band = match ctx.lottery.as_ref() {
        // The frame is stored direction-adjusted, so convert back into the COLUMN's direction.
        Some(f) => {
            let (best, worst) = match ctx.direction {
                crate::utils::fitness::Direction::Maximize => (f.best, f.worst),
                crate::utils::fitness::Direction::Minimize => (-f.best, -f.worst),
            };
            format!(
                "the last clock's lottery field: best `F = {}`, worst `F = {}` over the graded nets; band [p_min {}, p_max {}] = each clock's chance (the worst-graded net is paid `p_min`, the best `p_max`); tilt {} picks which end earns",
                fmt_cell(best),
                fmt_cell(worst),
                fmt_cfg(ctx.p_min),
                fmt_cfg(ctx.p_max),
                ctx.tilt,
            )
        }
        None => format!(
            "no lottery field at the last clock (floor 1.0, everyone trains, or the field was never armed): band [p_min {}, p_max {}], tilt {}",
            fmt_cfg(ctx.p_min),
            fmt_cfg(ctx.p_max),
            ctx.tilt,
        ),
    };
    let mut rows = vec![
        (
            "#".to_string(),
            "rank by `fit (F)`, best first; `na` = a live net with no reading yet (listed last, unranked)"
                .to_string(),
        ),
        (
            "hash".to_string(),
            "first 8 hex of the blueprint's xxh3 — its key in `nets/<hash>.json`, `champions.json` and the CSV"
                .to_string(),
        ),
        // ── what this net IS ────────────────────────────────────────────
        (
            "origin".to_string(),
            "a founder slot, or the crossover/mutation op and birth clock (a child's first ticket is the NEXT clock)"
                .to_string(),
        ),
        (
            "params".to_string(),
            "trainable parameters in K/M/B units (`40.2K` = 40 200); the exact count is in `nets/<hash>.json`"
                .to_string(),
        ),
        (
            "reach".to_string(),
            "the `input_reach` gene: share of hidden nodes wired straight from the Input node; lower = fewer Input ports, deeper net"
                .to_string(),
        ),
        (
            COL_THICKNESS.to_string(),
            "`H`: mean wire hop distance in topological levels — `1.0` = every wire joins adjacent levels, larger = skips. Report-only: no ranking, seat, ticket or cull reads it"
                .to_string(),
        ),
        (
            COL_DEPTH.to_string(),
            "`D`: the longest wire path from an Input node to any node (`Input` = 0). A chain `Input → H1 → H2 → Output` reads `3`; hidden-layer count is `D − 1`. Report-only: no ranking, seat, ticket or cull reads it"
                .to_string(),
        ),
        (
            COL_EVAL.to_string(),
            format!(
                "`t`: wall-clock cost of ONE eval-mode forward, per sample (tabular) or per turn (RL) — {EVAL_BENCH_WARMUP} warm-up + {EVAL_BENCH_REPS} timed passes, run once at stop and kept in `meta.eval`. Report-only: no ranking, seat, ticket or cull reads it"
            ),
        ),
        (
            "nodes".to_string(),
            "blueprint size: input + hidden + output".to_string(),
        ),
        (
            COL_MASK.to_string(),
            "the split policy, the wires leaving the Input node and the mean share of the input each Input port reads, in percent: `Full · 1 · 100.0` = no masks, `Exclusive · P · 1/P×100` = a partition (the middle number is the wire count), `Chunks · 100/P` = an ordered partition, `Random`/`Crossover` = a coin-flipped or blended split, where the share alone would not name the wire count"
                .to_string(),
        ),
        (
            "wires".to_string(),
            "blueprint connections, one per output-port → input-port wire".to_string(),
        ),
        (
            "width".to_string(),
            "mean `hidden_dim` across the hidden nodes".to_string(),
        ),
        (
            COL_AGE.to_string(),
            "`A = clock − born + 1`: clocks lived, birth clock included — the clocks there were to take a ticket in"
                .to_string(),
        ),
        // ── what it was TRAINED against, then how it is RANKED ───────────
        (
            COL_LOSS.to_string(),
            match &ctx.loss_label {
                Some(label) => format!(
                    "`L`: the trainer's held-out loss (`{label}`) on this net's LAST graded clock — report-only, never ranked; `na` = the scheme reports no eval loss (RL) or the net was never graded"
                ),
                None => "`L`: the trainer's held-out loss on this net's LAST graded clock — report-only, never ranked; `na` = the scheme reports no eval loss"
                    .to_string(),
            },
        ),
        (
            fit_column(ctx.mean_type).to_string(),
            format!(
                "`F` = {family} over the last `n = min(B, K)` readings, K = {}; `selection_metrics` terms are added. No spread charge",
                ctx.window
            ),
        ),
        (
            COL_SLOPE.to_string(),
            "`S`: least-squares slope of the net's own readings, per READING (not per clock); sign follows `direction`. Report-only; `na` = fewer than two readings"
                .to_string(),
        ),
        (
            minmax.to_string(),
            format!(
                "`{place} = (F − F_worst) ÷ (F_best − F_worst)`: `F` as a 0..1 place in the last field (clock {}), tilt {} already applied — `0.99` is the end that earns. Both ends sit inside `[0.01, 0.99]`; their numbers are in the `F field · band` row",
                ctx.dealt_clock, ctx.tilt
            ),
        ),
        (ticket_column(ctx.legs).to_string(), ticket),
        (
            COL_CULL_CROSS.to_string(),
            cull_legend(
                "crossover",
                &ctx.cross_cull.to_string(),
                ctx.crossover_probation,
                ctx.shield_rank_one,
            ),
        ),
        (
            COL_CULL_MUT.to_string(),
            cull_legend(
                "mutation",
                &ctx.mut_cull.to_string(),
                ctx.mutation_probation,
                ctx.shield_rank_one,
            ),
        ),
        (
            updates_minmax_column(ctx.legs).to_string(),
            "the U leg: `U` as a 0..1 place in the graded field (`Um⁻` pays the fewest updates, `Um⁺` the most), NOT mirrored by the tilt. Printed only while the leg is armed and the net graded"
                .to_string(),
        ),
        // ── what its learning COST ──────────────────────────────────────
        (
            COL_EVALS.to_string(),
            "`E`: eval passes — `U` plus the act-only passes a withheld ticket still ran; an idle clock is in neither, so `E` can trail `A` (and a recovery streak can push it ahead)"
                .to_string(),
        ),
        ("F field · band".to_string(), band),
        (
            COL_UPDATES.to_string(),
            "`U`: real optimizer updates applied (normally one per clock, more inside a recovery streak); `r<n>` = retries taken; `n` = never learned yet"
                .to_string(),
        ),
        // ── the age identity, as far as the row can show it now that `idle` is not printed ──
        (
            "A = E + withheld (+1 if born mid-run)".to_string(),
            "each clock lived is an eval pass or a clock the lottery withheld; a mid-run child also sits out its birth clock"
                .to_string(),
        ),
        (
            "B = E".to_string(),
            "every ticket is an eval pass".to_string(),
        ),
        // ── what this net IS (the verdict) ────────────────────────────
        (
            COL_EXAM.to_string(),
            "`X`: the same scorer over rows no clock ever read, scored once at stop into `exam.json`; ranks nothing — read it against `F`"
                .to_string(),
        ),
        (
            "mark".to_string(),
            format!(
                "`★` on the RANK cell = inside the champion slice (top-{}), the nets a cull would spend · `★` on `fit` = saved champion, `·` = not saved; inline in the deciding column, and not carried by the CSV",
                ctx.k
            ),
        ),
        (
            "mark b · e · r · n".to_string(),
            format!(
                "`b` = inside its born cull shield (crossover {} / mutation {} updates of `U`): cannot be culled; serving it takes training · `·` beside it = NOT shielded, cullable now (every row carries one of the two, so the state is never implied) · `e` = ran without a ticket this clock (its shield exempts it) · `r<n>` = recovery retries spent inside single clocks · `n` = no update yet",
                ctx.crossover_probation, ctx.mutation_probation,
            ),
        ),
        (
            "mark ← · → · ↑↓ · ⏱ · ⚠".to_string(),
            "`←` = the net this channel's cull takes next (crossover rolls run before mutation, so the two marks never name the same row) · `→` = the net the next ticket draw is most likely to pay · `↑`/`↓` = the window centre's direction, read in the run's own metric direction, so `↑` is always getting better · `⏱` on the card's roll row = the learning pace dealt nothing this clock, so `←` names the NEXT deal's net · `⚠` = a champion-rank cull has happened (see `of them champion-rank`)"
                .to_string(),
        ),
        // ── the informative band (appended after the last fixed column) ────
        (
            "m:<name>".to_string(),
            "an informative metric from `set_run_metrics`: measured on the eval batch, in `history.csv`, ranked by nothing — appended after `exam (X)` in config order"
                .to_string(),
        ),
    ];
    // The legend follows the HEADER: a reader with the table and the legend side by side finds
    // same column in the same relative place.
    let slot = |key: &str| -> usize {
        STOP_HEADER_FIXED
            .iter()
            .position(|c| *c == key)
            .unwrap_or(STOP_HEADER_FIXED.len())
    };
    rows.sort_by_key(|(key, _)| slot(key));
    rows
}

#[cfg(test)]
mod stop_legend_tests {
    use super::*;

    pub(crate) fn ctx() -> LegendCtx<'static> {
        LegendCtx {
            window: 10,
            mean_type: crate::engine::config::MeanType::Arithmetic,
            legs: crate::engine::config::TrainTicket::MostFit,
            cross_cull: crate::engine::config::CrossCullPolicy::LeastFit,
            mut_cull: crate::engine::config::MutationCullPolicy::LeastFit,
            shield_rank_one: false,
            dealt_clock: 0,
            p_min: 0.0,
            p_max: 1.0,
            tilt: "best-first",
            direction: crate::utils::fitness::Direction::Maximize,
            loss_label: Some("next_token_nll".to_string()),
            lottery: None,
            k: 1,
            crossover_probation: 5,
            mutation_probation: 5,
        }
    }

    /// The legend and the table are ONE contract: every column the header prints has a row
    /// explains
    #[test]
    pub(crate) fn every_column_has_a_legend_row() {
        let rows = stop_legend_rows(&ctx());
        for cell in STOP_HEADER_FIXED {
            assert!(
                rows.iter().any(|(key, _)| key == cell),
                "column `{cell}` has no legend row — keys: {:?}",
                rows.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>()
            );
        }
        // The conditional columns (`m:<name>`, the informative metrics) are the only ones outside
        // the 1:1 rule: they exist only when a trainer reports them.
        assert!(
            rows.iter().any(|(k, _)| k == "m:<name>"),
            "the `m:` metric prefix needs a legend row"
        );
    }

    /// Thickness and depth are read beside the wiring gene they follow, each with its own
    /// explanation.
    #[test]
    pub(crate) fn thickness_and_depth_sit_right_of_reach_and_have_legend_rows() {
        let cols = printed_columns(true, true, true);
        let reach = cols
            .iter()
            .position(|c| *c == "reach")
            .expect("reach is a printed column");
        assert_eq!(cols[reach + 1], COL_THICKNESS, "columns: {cols:?}");
        assert_eq!(cols[reach + 2], COL_DEPTH, "columns: {cols:?}");
        let rows = stop_legend_rows(&ctx());
        for col in [COL_THICKNESS, COL_DEPTH] {
            assert!(
                rows.iter().any(|(k, _)| k == col),
                "{col} has no legend row: {:?}",
                rows.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>()
            );
        }
    }

    /// The card prints NO window leg beside `F`: with the spread charge gone `F` IS the window centre, so a `mean`/`median` column held the same number twice, and the…
    #[test]
    pub(crate) fn the_card_prints_no_window_leg_beside_the_score() {
        use crate::engine::clock::smoothing::{RollingBuffer, rolling_stats_with};
        use crate::engine::config::MeanType;
        // The window that started it: two good readings and one low one.
        let buf = RollingBuffer::from_values(10, &[0.828125, 0.859375, 0.859375]);
        let stats = rolling_stats_with(&buf, MeanType::Median).unwrap();
        // `F` is the centre, so the dropped column carried exactly the cell `fit (F)` carries.
        assert_eq!(stats.score(), stats.fam_center, "F is the centre");
        // Nothing named like a window leg survives in the header the rows, the CSV export and the
        // legend all share.
        let cols = printed_columns(true, true, true);
        for gone in [
            "mean",
            "spread",
            "window median",
            "1.4826·MAD",
            "window g-avg",
            "window g-spread",
        ] {
            assert!(
                !cols.contains(&gone),
                "`{gone}` is still a column: {cols:?}"
            );
        }
        // The family still rides the `fit` header, so the row says which window the number is.
        assert_eq!(fit_column(MeanType::Median), COL_FIT_MEDIAN);
        assert_eq!(fit_column(MeanType::Arithmetic), COL_FIT);
        assert_eq!(fit_column(MeanType::SignedLog), COL_FIT_SIGNED_LOG);
        assert!(COL_FIT_MEDIAN.contains("median") && COL_FIT.contains("mean"));
    }

    /// The clock columns are `age (A)` (beside the ticket) and `updates (U) | evals (E)` — `E` holds the act-only passes, so a reader has no third number to add up (and none to…
    #[test]
    pub(crate) fn the_clock_columns_are_age_updates_and_evals() {
        let rows = stop_legend_rows(&ctx());
        let keys: Vec<&str> = rows.iter().map(|(k, _)| k.as_str()).collect();
        assert!(
            keys.contains(&COL_EVALS),
            "the evals column has no legend row: {keys:?}"
        );
        assert!(
            keys.iter().all(|k| !k.contains("act (O)")),
            "the act column has no legend row of its own: {keys:?}"
        );
        // The plan's column list drives the header, the rows and the export, so dropping a column
        // somewhere it is still listed would break all three at once.
        let cols = printed_columns(true, true, true);
        assert!(cols.contains(&COL_UPDATES), "{cols:?}");
        assert!(cols.contains(&COL_EVALS), "{cols:?}");
        assert!(
            STOP_HEADER_FIXED.iter().all(|c| !c.contains("act (O)")),
            "the act column is still in the header: {STOP_HEADER_FIXED:?}"
        );
    }

    /// `L` sits immediately left of `F`, `S` immediately right of `F`, the two cull columns
    /// immediately right of the ticket (payout, then eviction), and `A` right of them: the
    /// placements the row's left-to-right reading depends on.
    #[test]
    pub(crate) fn loss_sits_left_of_fit_and_slope_right_of_it_and_age_right_of_the_ticket() {
        let cols = printed_columns(true, true, true);
        let at = |c: &str| cols.iter().position(|x| *x == c).expect(c);
        assert_eq!(at(COL_LOSS), at(COL_FIT) - 1, "{cols:?}");
        assert_eq!(at(COL_SLOPE), at(COL_FIT) + 1, "{cols:?}");
        assert_eq!(at(COL_FIT_MINMAX), at(COL_SLOPE) + 1, "{cols:?}");
        // `T` (who the coin PAYS) then `C` (who the cull EVICTS), then the age: the ranking run
        // is read as payout → victim → how long it had to be paid.
        assert_eq!(at(COL_CULL_CROSS), at(COL_TICKET) + 1, "{cols:?}");
        assert_eq!(at(COL_CULL_MUT), at(COL_CULL_CROSS) + 1, "{cols:?}");
        assert_eq!(at(COL_AGE), at(COL_CULL_MUT) + 1, "{cols:?}");
        // The column is dynamic: no supervised loss reported means no column.
        assert!(
            !printed_columns(true, true, false).contains(&COL_LOSS),
            "an RL run must not print an all-`na` loss column"
        );
        // The legend orders itself off the same header, so the two cannot drift apart.
        let rows = stop_legend_rows(&ctx());
        let keys: Vec<&str> = rows.iter().map(|(k, _)| k.as_str()).collect();
        let k = |c: &str| keys.iter().position(|x| *x == c).expect(c);
        assert_eq!(k(COL_LOSS), k(fit_column(ctx().mean_type)) - 1, "{keys:?}");
        assert_eq!(k(COL_SLOPE), k(fit_column(ctx().mean_type)) + 1, "{keys:?}");
        assert_eq!(
            k(COL_CULL_CROSS),
            k(ticket_column(ctx().legs)) + 1,
            "{keys:?}"
        );
        assert_eq!(k(COL_CULL_MUT), k(COL_CULL_CROSS) + 1, "{keys:?}");
        assert_eq!(k(COL_AGE), k(COL_CULL_MUT) + 1, "{keys:?}");
    }

    /// A trend too fine for four decimals is not printed as `0.0000`.
    #[test]
    pub(crate) fn a_tiny_slope_is_printed_in_exponent_form() {
        assert_eq!(fmt_slope(0.0), fmt_cell(0.0));
        assert_eq!(fmt_slope(0.0123), fmt_cell(0.0123));
        assert!(fmt_slope(0.00003).contains('e'), "{}", fmt_slope(0.00003));
        assert!(
            fmt_slope(-0.00003).contains("e-"),
            "{}",
            fmt_slope(-0.00003)
        );
    }

    /// Under tilt BOTH equation cells name the mirror: the ticket multiplies `Fm⁻`, so it must not
    /// print a `Fm` its neighbour no longer holds.
    #[test]
    pub(crate) fn tilted_ticket_names_the_mirrored_place() {
        let mut c = ctx();
        c.legs = crate::engine::config::TrainTicket::LeastFit;
        let rows = stop_legend_rows(&c);
        let keys: Vec<&str> = rows.iter().map(|(k, _)| k.as_str()).collect();
        assert!(keys.contains(&COL_FIT_MINMAX_TILTED), "{keys:?}");
        assert!(keys.contains(&COL_TICKET_TILTED), "{keys:?}");
        assert!(!keys.contains(&COL_FIT_MINMAX), "{keys:?}");
        assert!(!keys.contains(&COL_TICKET), "{keys:?}");
        assert!(COL_TICKET_TILTED.contains("× Fm⁻"));
        assert!(COL_TICKET.contains("× Fm⁺"));
        assert!(
            COL_TICKET_UP.contains("× Fm⁺ × Um⁻"),
            "a leg without a sign is a leg a reader cannot place"
        );
        assert!(COL_UPMINMAX.contains("Um⁻"));
        // The header rewrite and the legend key read the SAME helper, so the cell and its row agree.
        assert_eq!(fit_minmax_column(true), COL_FIT_MINMAX_TILTED);
        assert_eq!(
            ticket_column(crate::engine::config::TrainTicket::MostFit),
            COL_TICKET
        );
    }

    /// ONE value names both legs: every `TrainTicket` spelling has its own equation, and the header
    /// a reader sees is the key its legend row carries.
    #[test]
    pub(crate) fn the_ticket_equation_follows_the_legs() {
        use crate::engine::config::TrainTicket;
        let mut headers: Vec<&'static str> = Vec::new();
        for legs in [
            TrainTicket::MostFit,
            TrainTicket::MostFitFewestUpdates,
            TrainTicket::MostFitMostUpdates,
            TrainTicket::LeastFit,
            TrainTicket::LeastFitFewestUpdates,
            TrainTicket::LeastFitMostUpdates,
        ] {
            let mut c = ctx();
            c.legs = legs;
            let header = ticket_column(legs);
            let rows = stop_legend_rows(&c);
            assert!(
                rows.iter().any(|(k, _)| k == header),
                "`{header}` has no legend row — keys: {:?}",
                rows.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>()
            );
            assert_eq!(header.contains("Fm⁻"), legs.fitness_inverted(), "{header}");
            assert_eq!(header.contains("× Um"), legs.updates_armed(), "{header}");
            assert_eq!(
                header.contains("Um⁺"),
                legs.updates_armed() && !legs.updates_inverted(),
                "{header}"
            );
            headers.push(header);
        }
        headers.sort_unstable();
        headers.dedup();
        assert_eq!(
            headers.len(),
            6,
            "every leg must print its own equation: {headers:?}"
        );
    }

    /// Each mean family prints ITS OWN equation, and that exact string is the legend key:
    /// a reader of a `median` run never sees the arithmetic row, and vice versa.
    #[test]
    pub(crate) fn each_mean_family_has_its_own_header_and_legend_row() {
        use crate::engine::config::MeanType;
        let mut headers: Vec<&'static str> = Vec::new();
        for family in [MeanType::Arithmetic, MeanType::SignedLog, MeanType::Median] {
            let mut c = ctx();
            c.mean_type = family;
            let rows = stop_legend_rows(&c);
            let header = fit_column(family);
            assert!(
                rows.iter().any(|(k, _)| k == header),
                "{family} prints `{header}` but has no legend row keyed the same"
            );
            headers.push(header);
        }
        headers.sort_unstable();
        headers.dedup();
        assert_eq!(
            headers.len(),
            3,
            "the three families must print three different equations"
        );
        // The recorded spelling round-trips, and `""` (a pre-knob header)
        // spelling but a LEGACY value the caller resolves to the arithmetic default.
        for family in [MeanType::Arithmetic, MeanType::SignedLog, MeanType::Median] {
            assert_eq!(MeanType::parse(family.as_str()), Some(family));
        }
        assert_eq!(MeanType::parse(""), None);
        assert_eq!(MeanType::default(), MeanType::Median);
    }

    /// The `Summ` digest names every column and reduces it to a range, a distinct count, or a
    /// mean ± spread — the same shape as the table, in one line.
    #[test]
    pub(crate) fn the_final_field_summary_reduces_every_column() {
        let header = vec![
            "#".to_string(),
            "hash".to_string(),
            "origin".to_string(),
            "params".to_string(),
            "thickness (H)".to_string(),
            "depth (D)".to_string(),
            "split (wires) · keep %".to_string(),
            "fit (F = mean)".to_string(),
            "slope (S)".to_string(),
        ];
        let rows = vec![
            vec![
                "1",
                "aaaa",
                "founder@0",
                "1.0K",
                "1.0",
                "2",
                "Exclusive · 4 · 50.0",
                "0.50",
                "0.01",
            ],
            vec![
                "2",
                "bbbb",
                "founder@0",
                "2.0K",
                "1.5",
                "3",
                "Random · 2 · 75.0",
                "0.70",
                "na",
            ],
        ]
        .into_iter()
        .map(|row| row.into_iter().map(str::to_string).collect::<Vec<_>>())
        .collect::<Vec<_>>();
        let line = final_field_summary(&header, &rows);
        assert!(line.starts_with("2 net(s) · # 1..2"), "{line}");
        for part in [
            "hash 2 uniq",
            "origin 1 uniq",
            "params 1.5K",
            "H 1.25",
            "D 2.50",
            "split 2 policy · keep 62.5",
            "F 0.6000",
            "S 0.0100 (na 1)",
        ] {
            assert!(line.contains(part), "missing `{part}` in {line}");
        }
    }

    /// One key, one explanation — two rows for a column can disagree with each other.
    #[test]
    pub(crate) fn legend_keys_are_unique() {
        let rows = stop_legend_rows(&ctx());
        let mut seen = std::collections::HashSet::new();
        for (key, _) in &rows {
            assert!(seen.insert(key.clone()), "duplicate legend key `{key}`");
        }
    }
}
