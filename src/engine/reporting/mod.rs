//! The engine's user-facing output: the per-step rollup (`Summ`), the framed in-place table
//! (`Minimal`), and the stop-time summary.

pub mod format;
pub mod logging;
pub mod reports;

use tracing::info;

use self::format::{ReadingStyle, fmt_cell, fmt_census, fmt_cfg, fmt_line, fmt_micros, fmt_units};
use super::core::CoreEngine;
use crate::engine::clock::smoothing::rolling_mean;
use crate::engine::clock::step::LotteryFrame;
use crate::engine::diversity::{NetShape, mean_delta_to, shape_of};

mod lineage;
pub(crate) mod resolved;

/// Untimed eval passes before the bench's clock starts — the first forward pays for allocator
/// and kernel selection, which is not what the cell should report.
const EVAL_BENCH_WARMUP: usize = 3;
/// Timed eval passes. The reading is a PRICE PER ROW, and the sweep pays it for every live net,
/// so the sweep is `pop × (warm-up + reps)` forwards: 8 is enough to average out scheduler noise
/// without turning the stop into the run's most expensive phase (64 reps cost 115 s at pop 500).
const EVAL_BENCH_REPS: usize = 8;
/// Rows in the benchmark input: the run's eval batch, capped so one huge batch cannot turn the
/// stop sweep into a long job. The cell prints cost per ROW, so the cap changes no reading.
const EVAL_BENCH_MAX_ROWS: usize = 256;

/// Which channel's cull a `V` belongs to. The two channels carry their own policy (and their own
/// probation window), so "the victim" is a per-channel answer, never one shared number.
#[derive(Clone, Copy)]
enum CullChannel {
    Cross,
    Mutation,
}

impl CoreEngine {
    /// Price every live net's eval forward ONCE, at the terminal stop, and stamp it into
    /// `meta.eval` — the number the `eval time (µs)` column and `nets/<hash>.json` carry.
    ///
    /// Deliberately NOT a per-step timer: timing a forward inside the loop would cost the race
    /// more than the reading is worth, and the price is a property of the blueprint + device +
    /// batch, not of the weights, so one measurement at the end is the number the loop would
    /// have averaged. RL has no shared batch: one pass = one TURN, a single observation.
    pub(crate) fn stamp_eval_bench(&mut self) {
        let hashes = self.state.live_hashes();
        if hashes.is_empty() {
            return;
        }
        let (unit, rows) = if self.trainer.is_rl() {
            ("turn", 1usize)
        } else {
            (
                "sample",
                self.stream
                    .as_ref()
                    .map(|s| s.eval_batch_size())
                    .unwrap_or(1)
                    .clamp(1, EVAL_BENCH_MAX_ROWS),
            )
        };
        let dim = self.meta_ctx.input_dim.max(1);
        // Values never change a forward's cost, so zeros keep the sweep off the RNG and off the
        // dataset: a timing run must not perturb the race's own streams.
        //
        // eli5: mimic ONE sample of the run's own dataset instead of assuming a flat float
        // row. An embedding run reads Int64 ids `[rows, time]`, and a one-hot sequence keeps
        // its own time axis; zero is a legal id (row 0) and a legal feature value, so the
        // timing input stays synthetic without changing rank or dtype.
        let (shape, dtype) = match &self.dataset {
            Some(ds) => {
                let mut shape = ds.inputs.shape().to_vec();
                if let Some(row) = shape.first_mut() {
                    *row = rows as i64;
                }
                (shape, ds.inputs.dtype())
            }
            None => (vec![rows as i64, dim as i64], flodl::DType::Float32),
        };
        let opts = flodl::TensorOptions {
            dtype,
            device: self.config.device(),
        };
        let input = match flodl::Tensor::zeros(&shape, opts) {
            Ok(t) => t,
            Err(e) => {
                tracing::warn!("eval bench input build failed: {e}");
                return;
            }
        };
        for hash in hashes {
            let Some(net) = self.networks.get_mut(hash.as_str()) else {
                continue;
            };
            match crate::utils::race_steps::bench_eval_forward(
                net,
                &input,
                EVAL_BENCH_WARMUP,
                EVAL_BENCH_REPS,
            ) {
                Ok(secs) => {
                    if let Some(state) = self.state.net_mut(&hash) {
                        state.meta.eval = crate::state::EvalBench {
                            secs_per_pass: Some(secs),
                            units_per_pass: Some(rows),
                            unit: unit.to_string(),
                            passes: EVAL_BENCH_REPS,
                        };
                    }
                }
                Err(e) => tracing::warn!("eval bench failed for {hash}: {e}"),
            }
        }
    }

    /// One rollup line per step: pop size, train-loss mean ± std, the mode's middle
    /// column, and the fitness column. Printed LAST, so it lands at the terminal bottom.
    pub(crate) fn log_step_rollup(&mut self, clock: usize) {
        // Smoothed (K-step rolling mean) population stats — raw per-step
        // values bounce with batch difficulty; the trend is what matters.
        let mut trains = Vec::new();
        let mut evals = Vec::new();
        for h in self.state.live_hashes() {
            if let Some(buf) = self.rolling_train.get(h.as_str()) {
                trains.push(rolling_mean(buf));
            }
            if let Some(buf) = self.rolling_eval.get(h.as_str()) {
                if !buf.is_empty() {
                    evals.push(rolling_mean(buf));
                }
            }
        }
        // Population mean ± population std via the census spelling: every net in the population
        // measured, so this is not a sample and carries no `SE` (see `format::fmt_census`).
        let stats = |v: &[f32]| {
            if v.is_empty() {
                crate::utils::cfy::NO_VALUE.to_string()
            } else {
                let n = v.len() as f32;
                let mean = v.iter().sum::<f32>() / n;
                let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n;
                fmt_census(mean, var.sqrt(), ReadingStyle::Line)
            }
        };
        // Per-step wall time: the step's own cost (train + evolve), not time
        // since run start. Matters most in RL (one step = many full matches).
        let step_secs = self.step_started_at_wall.elapsed().as_secs_f32();
        // Fitness column: same mean ± std shape so all three read alike.
        let readings: Vec<_> = self
            .state
            .live_hashes()
            .iter()
            .filter_map(|h| self.race_reading_of(h))
            .collect();
        let direction = self.fitness.direction();
        let fits: Vec<f32> = readings.iter().map(|r| r.score()).collect();
        // A window with n = 1 has no observable spread — `WindowStats::std` is 0 by construction
        // there, and printing that 0 as `window spread 0.0000` would claim a steadiness nobody
        let spread_readable = readings.iter().any(|r| r.n > 1);
        // A plain average (not `stats`): these are single population aggregates,
        // distribution being described.
        let avg = |v: &[f32]| {
            if v.is_empty() {
                f32::NAN
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        };
        // The mode's middle column: tabular reports the held-out eval loss,
        // RL reports the environment volume it actually played.
        let mid = if !self.trainer.is_rl() {
            format!("eval_loss↓ {}", stats(&evals))
        } else {
            self.step_rl.label(step_secs)
        };
        // Per-step rollup: Summ = compact one-liner; Minimal = framed table (step 2+).
        let centers: Vec<f32> = readings.iter().map(|r| r.fam_center).collect();
        let fam_spreads: Vec<f32> = readings.iter().map(|r| r.fam_spread).collect();
        let leg_center = avg(&centers);
        let leg_spread = if spread_readable {
            avg(&fam_spreads)
        } else {
            f32::NAN
        };
        // The spread ACROSS the per-net scores: how wide the field is in ranking terms.
        let fits_spread = {
            let n = fits.len();
            if n < 2 {
                crate::utils::cfy::NO_VALUE.to_string()
            } else {
                let mean = avg(&fits);
                let var = fits.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n as f32;
                fmt_line(var.sqrt())
            }
        };
        let score_cell = if readings.is_empty() {
            let (_, leg, _, _, _) = window_legs(self.config.ranking.mean_type);
            format!(
                "score{} avg — (no reading yet) │ {leg} —",
                direction.arrow()
            )
        } else if !self.config.ranking.selection_metrics.is_empty() {
            // A COMPOSITE ranking: the fitness centre plus weighted metric centres. Printing the
            // `= window avg …` identity here would be false, so the terms are named instead.
            let terms: Vec<String> = self
                .config
                .ranking
                .selection_metrics
                .iter()
                .map(|t| format!("{}·{}", t.label, fmt_cfg(t.weight)))
                .collect();
            format!(
                "score{} avg {} ± {} (σ over nets) = fitness centre + {} (COMPOSITE)",
                direction.arrow(),
                fmt_line(avg(&fits)),
                &fits_spread,
                terms.join(" + ")
            )
        } else {
            step_score_cell(
                avg(&fits),
                &fits_spread,
                leg_center,
                leg_spread,
                direction,
                self.config.ranking.mean_type,
            )
        };
        if self.log_level == crate::engine::config::LogLevel::Minimal {
            self.log_minimal_table(&trains, &evals, &fits, step_secs);
        } else {
            info!(
                "step {} │ nets {} │ loss↓ {} │ {} │ {} │ {}s{}",
                clock,
                self.state.live_count(),
                stats(&trains),
                mid,
                score_cell,
                fmt_line(step_secs),
                self.informative_rollup(),
            );
        }
    }

    /// The configured informative metrics as a rollup segment: the POPULATION MEAN of each,
    /// config order (the order `history.csv` writes its columns in), `na` until somebody reports
    fn informative_rollup(&self) -> String {
        if self.metrics.is_empty() {
            return String::new();
        }
        let parts: Vec<String> = (0..self.metrics.len())
            .map(|i| {
                let values: Vec<f32> = self
                    .state
                    .live_hashes()
                    .iter()
                    .filter_map(|h| self.state.net(h))
                    .filter_map(|s| s.last_metrics.as_ref())
                    .filter_map(|m| m.informative.get(i).copied())
                    .filter(|v| v.is_finite())
                    .collect();
                if values.is_empty() {
                    format!("{} —", self.metrics[i].label())
                } else {
                    let mean = values.iter().sum::<f32>() / values.len() as f32;
                    format!(
                        "{} avg {} ({} net(s))",
                        self.metrics[i].label(),
                        fmt_line(mean),
                        values.len()
                    )
                }
            })
            .collect();
        format!(" │ {}", parts.join(" │ "))
    }

    /// `Minimal` mode: one boxed vitals table per step (step 2+), redrawn in place
    /// terminal. Row 1's tail is mode-dependent (eval_loss / env volume).
    pub(crate) fn log_minimal_table(
        &mut self,
        trains: &[f32],
        evals: &[f32],
        fits: &[f32],
        step_secs: f32,
    ) {
        let mean = |v: &[f32]| {
            if v.is_empty() {
                f32::NAN
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        };
        let (train_m, eval_m, fit_m) = (mean(trains), mean(evals), mean(fits));
        // Delta vs the previous step's mean; omitted when 0 or when it dies at 2-decimal rounding
        // (the first render sets the baseline).
        let delta = |cur: f32, prev: Option<f32>| match prev {
            Some(p) => {
                let d = cur - p;
                let s = fmt_line(d);
                if !d.is_finite() || s.parse::<f32>() == Ok(0.0) {
                    String::new()
                } else if d > 0.0 {
                    format!(" (∆+{s})")
                } else {
                    format!(" (∆{s})")
                }
            }
            None => String::new(),
        };
        let (pt, pe, pf) = self
            .minimal_prev_means
            .unwrap_or((f32::NAN, f32::NAN, f32::NAN));
        let pop = self.state.live_count();
        let e = self.step_evolve;
        // Rows first, THEN size the box; padding counts chars, not bytes (↓/↑/∆
        // are 3 bytes but one column wide).
        let rows: Vec<String> = vec![
            if !self.trainer.is_rl() {
                format!(
                    "pop {:>3} │ train_loss↓ {}{} │ eval_loss↓ {}{}",
                    pop,
                    fmt_line(train_m),
                    delta(train_m, Some(pt)),
                    fmt_line(eval_m),
                    delta(eval_m, Some(pe)),
                )
            } else {
                format!(
                    "pop {:>3} │ train_loss↓ {}{} │ {}",
                    pop,
                    fmt_line(train_m),
                    delta(train_m, Some(pt)),
                    self.step_rl.label(step_secs),
                )
            },
            // The population MEAN of smoothed per-net scores, printed with the arithmetic the Summ
            // line uses — the two sinks must not disagree.
            format!(
                "{} │ culls {} │ inserts {}",
                minimal_score_cell(fit_m, &delta(fit_m, Some(pf)), self.fitness.direction()),
                e.culls,
                e.inserts,
            ),
            format!(
                "crossover fired {} ({} born, {} spent) │ mutation fired {} ({} born)",
                e.cross_fired, e.cross_survived, e.cross_discarded, e.mutate_fired, e.mutate_fired,
            ),
            format!("step took {}s", fmt_line(step_secs)),
        ];
        // Display width: count chars, not bytes (↓/↑/∆ are 3 bytes, 1 char).
        let inner = rows
            .iter()
            .map(|r| r.chars().count())
            .max()
            .unwrap_or(0)
            .max(20);
        // `&str` over `&String`: the closure only READS the text, so `&str` suffices
        // and accepts literals too — one deref less.
        let pad = |s: &str| {
            let visible = s.chars().count();
            format!("│ {}{} │", s, " ".repeat(inner.saturating_sub(visible)))
        };
        let rule = |left: char, right: char| format!("{left}{}{right}", "─".repeat(inner + 2));

        // One boxed block handed to the frame sink whole, so it can be redrawn
        // place: the divider splits population state from engine activity.
        let mut frame: Vec<String> = vec![rule('┌', '┐')];
        for (i, row) in rows.iter().enumerate() {
            if i == 2 {
                frame.push(rule('├', '┤'));
            }
            frame.push(pad(row));
        }
        frame.push(rule('└', '┘'));
        logging::frame(&frame.join("\n"));
        // Baseline for the next step's deltas.
        self.minimal_prev_means = Some((train_m, eval_m, fit_m));
    }

    /// Stop-time summary: which JSONs were written as the live frontier
    /// the resume command to continue from here.
    pub(crate) fn log_stop_summary(&self) -> flodl::tensor::Result<()> {
        let live = self.state.live_hashes();
        // CFY: the stop block is comfy tables — an artifact/resume card, the accounting matrix, then the elite card.
        let artifact_rows = vec![
            (
                "frontier snapshots".to_string(),
                format!(
                    "{} → nets/<hash>.json (one per live net) · pass pop_size {} to resume",
                    live.len(),
                    live.len()
                ),
            ),
            ("resume dir".to_string(), self.run_dir.display().to_string()),
            (
                "smoothing_window (K)".to_string(),
                self.config.ranking.smoothing_window.to_string(),
            ),
        ];
        crate::utils::cfy::emit(&crate::utils::cfy::card(
            "Artifacts & resume",
            &crate::utils::cfy::kv(&artifact_rows),
            Some(
                "resume parity: the one-argument resume takes every knob from engine.json — a STRUCTURAL mismatch (mode, pop_size, dataset, trainer blob) is refused, a BEHAVIOURAL one (K, the mean family, any selection terms, the ticket band, parent draw, cull policies, probation) resumes and warns with BOTH values, so a caller who wants a different race passes its own config (TabularEngine::resume(dir, data_dir, config, …)) and reads the warning",
            ),
        ));

        // What the run DID comes before what it produced: a population tally
        // rolls matrix, both read from the engine's own persisted counters.
        let (rolls_header, rolls_rows) = accounting_rolls(&self.accounting);
        let accounting_body = format!(
            "{}\n{}",
            crate::utils::cfy::kv(
                &crate::engine::reporting::stop_table::accounting_population_paced(
                    &self.accounting,
                    live.len(),
                    Some((
                        self.rolls_at(crate::engine::breed::evolve::RollKind::Crossover),
                        self.rolls_at(crate::engine::breed::evolve::RollKind::Mutation),
                    )),
                )
            ),
            crate::utils::cfy::table(&rolls_header, &rolls_rows),
        );
        crate::utils::cfy::emit(&crate::utils::cfy::card(
            "Run accounting",
            &accounting_body,
            Some(&format!(
                "built = nets admitted; discarded = crossover rolls whose attempts ran out with no viable child; blocked = mutation rolls stopped by the cull shield; {} crossover child(ren) were separately rejected as duplicates of a live topology — the roll is spent, the attempt budget is not, which is why they are named here instead of `discarded` (the old `Births & novelty` row, merged)",
                self.births.duplicates
            )),
        ));

        // What the DRAW did, not just what it cost: the novelty gate's own reading at birth.
        if self.births.births > 0 || self.births.duplicates > 0 {
            let b = &self.births;
            let dash = || crate::utils::cfy::NO_VALUE.to_string();
            let rows = vec![
                ("immigrants born".to_string(), b.births.to_string()),
                (
                    "candidates spent".to_string(),
                    format!(
                        "{} = {:.2} per birth · max {}",
                        b.draws,
                        b.draws_per_birth(),
                        b.draws_max
                    ),
                ),
                (
                    "re-drawn (first refused)".to_string(),
                    b.redrawn.to_string(),
                ),
                (
                    "Δ to nearest archive".to_string(),
                    match (b.mean_delta(), b.delta_min) {
                        (Some(mean), Some(min)) => format!(
                            "mean {} · min {} over {} judged",
                            fmt_cfg(mean),
                            fmt_cfg(min),
                            b.delta_births
                        ),
                        _ => dash(),
                    },
                ),
                ("novelty floor (Δ)".to_string(), fmt_cfg(self.novelty.min())),
                (
                    "archive (blueprints seen)".to_string(),
                    self.novelty.len().to_string(),
                ),
            ];
            crate::utils::cfy::emit(&crate::utils::cfy::card(
                "Births & novelty",
                &crate::utils::cfy::kv(&rows),
                Some(
                    "Δ = multiset-Jaccard distance from the child's blueprint to the CLOSEST one the run has ever seen (0 = identical, 1 = nothing in common); a mutation draw spends up to `mutation_novelty_draws` candidates to clear the floor and takes the most novel refusal when it cannot",
                ),
            ));
        }

        // NOT here: the final-field TABLE is an artifact first — it is written at every log level,
        // `None` included — so `finish_race` renders it after this block, gating only the card
        Ok(())
    }

    /// The summary of the WHOLE measured field: one table, every live net, ranked by FIT, with the
    /// saved elite set marked in place. `final_table` says which MOMENT this is: the stop (artifacts
    /// written, footer says "stopped") or a checkpoint tick of a long race (a reading only — the
    /// table's cells are the same either way, but `final-field.csv`/`exam.json` stay stop-time).
    pub(crate) fn log_final_field(
        &self,
        clock: usize,
        verbose: bool,
        final_table: bool,
    ) -> CardStats {
        // ONE ranking for the whole card.
        let ranked = self.ranked_live();
        let mut rows: Vec<(String, Option<f32>)> = ranked
            .iter()
            .map(|(hash, fit)| (hash.clone(), Some(*fit)))
            .collect();
        // EVERY individual, not only the measured ones: a live net with no reading yet still
        // exists, and dropping it would make the table's count disagree with the pop size
        let measured = rows.len();
        let seen: std::collections::HashSet<String> =
            rows.iter().map(|(hash, _)| hash.clone()).collect();
        let mut unmeasured: Vec<String> = self
            .state
            .live_hashes()
            .into_iter()
            .filter(|hash| !seen.contains(hash))
            .collect();
        unmeasured.sort();
        rows.extend(unmeasured.into_iter().map(|hash| (hash, None)));
        // No live net at all ⇒ nothing to print: an empty table says less than nothing.
        if rows.is_empty() {
            return CardStats::default();
        }
        let k = self.config.population.champion_count.max(1); // report at least the champion
        let top: Vec<(String, f32)> = self.champion_slice(&ranked);
        let mut marks: std::collections::HashMap<String, &'static str> =
            std::collections::HashMap::new();
        // ONE glyph answers "what did the run do with this net": `★` = saved as a CHAMPION —
        // the inheritable top-k. Nothing else can mark a champion, because nothing else exists.
        for (hash, _) in &top {
            marks.insert(hash.clone(), "★");
        }
        let arrow = self.fitness.direction().arrow();
        // The lottery field the LAST clock drew from (`dealt_clock` = the clock the nets actually
        // stepped

        // ONE exam pass, here, for the reported nets: the same scorer the race ranked with, over
        // rows no ranking clock ever read.
        let exam_fits: Vec<f32> = top.iter().map(|(_, fit)| *fit).collect();
        let exam_report = self.exam_report(
            &top.iter().map(|(h, _)| h.clone()).collect::<Vec<_>>(),
            &exam_fits,
        );
        let exam_scores = exam_report
            .as_ref()
            .map(|r| r.scores.clone())
            .unwrap_or_default();
        if final_table {
            if let Some(report) = &exam_report {
                self.write_exam_json(report, &top);
            }
        }
        // The plan comes AFTER the exam: whether `exam (X)` is a column is a fact the exam
        // pass decides, and the header, the rows and the legend all read it here. The
        // loss column is the same kind of fact: a supervised scheme reports a held-out
        // loss, an RL one has none.
        let has_loss = self.state.live_hashes().iter().any(|hash| {
            self.state
                .net(hash)
                .and_then(|s| s.last_metrics.as_ref())
                .and_then(|m| m.eval_loss)
                .is_some()
        });
        let loss_label = self.trainer.describe().and_then(|blob| {
            blob.get("loss")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        });
        let plan = self.stop_plan(&top, exam_report.is_some(), has_loss);
        // The lottery field the LAST clock drew from (`dealt_clock` = the clock the nets actually
        // stepped
        let lottery = self.lottery_frame();
        let (table, stats, grid) = self.stop_card(&rows, &plan, &marks, &exam_scores, lottery);
        let baseline = self.stop_baseline(clock);
        // The legend is a TABLE that assigns each column its LETTER and states the relations
        // those letters: `A` is checked against the `fit`, the centre leg and `spread`
        let legend_ctx = LegendCtx {
            window: self.config.ranking.smoothing_window,
            mean_type: self.config.ranking.mean_type,
            legs: self.config.lottery.train_ticket,
            cross_cull: self.config.evolution.crossover_cull_policy,
            mut_cull: self.config.evolution.mutation_cull_policy,
            shield_rank_one: self.config.population.shield_rank_one,
            p_min: self.train_merit_p_min(),
            p_max: self.train_merit_p_max(),
            tilt: self.lottery_tilt(),
            direction: self.fitness.direction(),
            loss_label,
            lottery,
            k,
            dealt_clock: plan.dealt_clock,
            crossover_probation: self.config.population.crossover_probation_steps,
            mutation_probation: self.config.population.mutation_probation_steps,
        };
        // A column that is not printed has no legend row: an explanation for a cell the reader
        // cannot find is noise.
        let legend_rows: Vec<(String, String)> = stop_legend_rows(&legend_ctx)
            .into_iter()
            .filter(|(key, _)| {
                !STOP_HEADER_FIXED.contains(&key.as_str())
                    || plan.columns.iter().any(|c| *c == key.as_str())
            })
            .collect();
        let legend = crate::utils::cfy::table_wrapped(&["abbrev", "description"], &legend_rows);
        // The run's seed rides the card: it is the one input a replay cannot recover
        // once the run dir is gone, and the console output is what a reader keeps.
        let run_seed = self.header.run_seed;
        // The exam line states its size and its AGREEMENT with the score the table ranks
        let exam_note = match &exam_report {
            Some(r) => match r.correlation {
                Some(corr) => format!(
                    "exam: {} row(s) no clock read · r(fit, exam) = {} over {} net(s) · report only",
                    r.rows,
                    format!("{corr:.3}"),
                    r.scores.values().filter(|v| v.is_some()).count()
                ),
                None => format!(
                    "exam: {} row(s) no clock read · r not reported (fewer than 3 scored nets, or no spread) · report only",
                    r.rows
                ),
            },
            None => "exam: none supplied (`exam/` next to the dataset turns this column on — or a `test/` beside a ranking `val/`, which is the row set no clock read)".to_string(),
        };
        // The FILE first, and unconditionally at the STOP: `final-field.csv` is run data, written
        // from the very cells the card would print (one `StopPlan`, no second query). A checkpoint
        // card leaves it alone — `final-field.csv` names the end of the race, not one tick of it.
        if final_table {
            self.write_final_field_csv(&plan.header, &grid);
        }
        // `Summ` gets one compact digest of every column; the card below is the human table.
        // Built from the SAME header and grid the CSV just used, so it costs no second pass.
        if self.log_level == crate::engine::config::LogLevel::Summ {
            info!(
                "final-field summary │ {}",
                final_field_summary(&plan.header, &grid)
            );
        }
        // The title and the tail name the MOMENT: a checkpoint card must not claim the race
        // stopped, nor point at a file it did not write.
        let title = if final_table {
            format!(
                "Final field ({} nets — {} measured, ranked by F{arrow} · ★ {})",
                rows.len(),
                measured,
                top.len(),
            )
        } else {
            format!(
                "Field at checkpoint {clock} ({} nets — {} measured, ranked by F{arrow} · ★ {})",
                rows.len(),
                measured,
                top.len(),
            )
        };
        let moment = if final_table {
            format!(
                "stopped at clock {clock} · run seed {run_seed} (`--seed {run_seed}` replays this run bit-for-bit) · the same table is written to `final-field.csv` under this header"
            )
        } else {
            format!(
                "still running at clock {clock} · run seed {run_seed} · a reading of the field as it stands; `final-field.csv` is written when the race stops"
            )
        };
        let field_card = crate::utils::cfy::card(
            &title,
            &format!("{legend}\n{table}"),
            Some(&format!(
                "Δcrown = mean multiset-Jaccard distance to the {} reported champion(s): 0.00 = structurally identical to one of them, 1.00 = shares no gene with any · Δpop = mean distance to every other live net: 0.00 = a clone of the crowd, 1.00 = unlike everything alive · read the two AGAINST the baseline: Δcrown ≈ Δpop means the champion is structurally ordinary (selection is ranking numbers, not designs), Δcrown below it means the champions are a structural cluster · {} · {baseline} · {moment} · {exam_note}",
                plan.crown.len(),
                stats.line(),
            )),
        );
        if verbose {
            // The table is the LAST thing the console prints.
            crate::utils::cfy::emit(&field_card);
        }
        stats
    }

    /// The plan the ONE stop-time table renders from: one header, one champion set, one live
    /// population, one clock.
    fn stop_plan(&self, top: &[(String, f32)], has_exam: bool, has_loss: bool) -> StopPlan {
        // The champion set `Δcrown` measures to, in rank order; `crown_idx` maps a hash to its index
        // in it, so a champion's own row can skip itself.
        let mut shapes: std::collections::HashMap<String, NetShape> =
            std::collections::HashMap::new();
        for hash in self.state.live_hashes() {
            if let Some(shape) = self.stop_shape(&hash) {
                shapes.insert(hash, shape);
            }
        }
        let mut crown: Vec<NetShape> = Vec::new();
        let mut crown_idx: std::collections::HashMap<String, Option<usize>> =
            std::collections::HashMap::new();
        for (hash, _) in top {
            match shapes.get(hash) {
                Some(shape) => {
                    crown_idx.insert(hash.clone(), Some(crown.len()));
                    crown.push(shape.clone());
                }
                None => {
                    crown_idx.insert(hash.clone(), None);
                }
            }
        }
        // The `Δpop` reference set: the same parsed shapes, taken in the state's live
        // order so the pair sampling stays the one a replay expects.
        let mut population: Vec<(String, NetShape)> = Vec::new();
        for hash in self.state.live_hashes() {
            if let Some(shape) = shapes.remove(&hash) {
                population.push((hash, shape));
            }
        }
        // The columns this run can actually fill: the U leg's cell and the exam are columns
        // only when the run supplies them.
        let mut columns = printed_columns(
            self.config.lottery.train_ticket.updates_armed(),
            has_exam,
            has_loss,
        );
        let fit = fit_column(self.config.ranking.mean_type);
        // The window legs are GONE from the card (2026-11-14): with the spread charge removed, `F` IS the window centre, so a `mean`/`median` column beside it printed the same…
        for c in columns.iter_mut() {
            if *c == COL_FIT {
                *c = fit;
            }
        }
        let header = self.stop_header(&columns);
        StopPlan {
            header,
            columns,
            has_exam,
            dealt_clock: self.step_clock().saturating_sub(1),
            crown,
            crown_idx,
            population,
        }
    }

    /// The table's header, in NARRATIVE order: what the net IS (`#`/`hash`/`origin`, age, census) →
    /// how it is RANKED (fit and its min-max place) → what the coin paid it (the U leg,
    fn stop_header(&self, columns: &[&'static str]) -> Vec<String> {
        let mut header: Vec<String> = columns.iter().map(|s| s.to_string()).collect();
        // TWO setters shape these cells, so BOTH are read here: the tilt mirrors the place, and the U leg decides whether `Um` is a factor at all.
        let legs = self.config.lottery.train_ticket;
        let (place, u_cell, ticket) = (
            fit_minmax_column(legs.fitness_inverted()),
            updates_minmax_column(legs),
            ticket_column(legs),
        );
        for cell in header.iter_mut() {
            if cell == COL_FIT_MINMAX {
                *cell = place.to_string();
            } else if cell == COL_UPMINMAX {
                *cell = u_cell.to_string();
            } else if cell == COL_TICKET {
                *cell = ticket.to_string();
            } else if cell == COL_CULL_CROSS {
                *cell = cross_cull_column(self.config.evolution.crossover_cull_policy).to_string();
            } else if cell == COL_CULL_MUT {
                *cell = mut_cull_column(self.config.evolution.mutation_cull_policy).to_string();
            }
            // BREAK the label at every joint: the header is the widest thing in the table, so its
            // height is what buys the rows their width.
            let wrapped = wrap_header(cell);
            *cell = wrapped;
        }
        for m in &self.metrics {
            // `m:` marks the informative band: measured on the same eval batch as `fit (F)`,
            // printed, and never ranked.
            header.push(format!("m:{}", m.label()));
        }
        header
    }

    /// Render the stop-time table from the shared plan: one row per ranked net, and the field's own
    /// Δ means.
    fn stop_card(
        &self,
        rows: &[(String, Option<f32>)],
        plan: &StopPlan,
        marks: &std::collections::HashMap<String, &'static str>,
        exam: &std::collections::HashMap<String, Option<f32>>,
        lottery: Option<LotteryFrame>,
    ) -> (comfy_table::Table, CardStats, Vec<Vec<String>>) {
        let mut table = comfy_table::Table::new();
        table.load_preset(comfy_table::presets::UTF8_FULL_CONDENSED);
        table.set_header(plan.header.clone());
        // The same cells, kept: the CSV export is written from THIS grid, so the printed
        // table and the file can never describe two different fields.
        let mut grid: Vec<Vec<String>> = Vec::with_capacity(rows.len());
        let mut crowns: Vec<Option<f32>> = Vec::with_capacity(rows.len());
        let mut pops: Vec<Option<f32>> = Vec::with_capacity(rows.len());
        // The RANK counts the ranked nets only: an unmeasured net prints `na` there (it has
        // no FIT to be ranked by), so the numbers keep meaning "rank in the race".
        let mut rank = 0usize;
        // The plan already parsed every live net's blueprint for `Δpop`.
        let shapes: std::collections::HashMap<&str, &NetShape> = plan
            .population
            .iter()
            .map(|(h, s)| (h.as_str(), s))
            .collect();
        // The two nets this clock's culls would take, in the order the clock deals the rolls, so
        // the marks cannot name a net the engine would not evict (or the same net twice).
        let victims = self.next_cull_victims(plan.dealt_clock, lottery);
        for (hash, fit) in rows {
            if fit.is_some() {
                rank += 1;
            }
            let self_idx = plan.crown_idx.get(hash).copied().flatten();
            // `None` on an unreadable blueprint, which the cells render `na` rather than pretending
            // the net is structureless.
            let shape = shapes.get(hash.as_str()).copied();
            crowns.push(delta_crown(shape, plan, self_idx));
            pops.push(delta_pop(shape, hash, plan));
            let cells = self.stop_row(StopRow {
                rank: fit.is_some().then_some(rank),
                mark: marks.get(hash).copied().unwrap_or("·"),
                hash,
                fit: *fit,
                shape,
                plan,
                exam: exam.get(hash).copied().flatten(),
                lottery,
                cross_victim: victims.0.as_deref() == Some(hash.as_str()),
                mut_victim: victims.1.as_deref() == Some(hash.as_str()),
            });
            table.add_row(cells.inlined);
            // `final-field.csv` carries no verdict cell: every column stays the plain
            // value (or `na`), and the marks live in the console card
            grid.push(cells.plain);
        }
        (
            table,
            CardStats {
                delta_crown: mean_of(&crowns),
                delta_pop: mean_of(&pops),
            },
            grid,
        )
    }

    /// One channel's cull score `V` for one net — the SAME three-branch number the cell prints,
    /// so the arrow and the number beside it can never disagree. For the fitness-draw arms the
    /// cell is the net's draw probability `P` (weight over the field's total weight), computed by
    /// the selector's own weights. `None` = this channel does not score the net (`random` arm, or
    /// not graded: no reading, born shield, lottery off).
    fn cull_v(
        &self,
        channel: CullChannel,
        hash: &str,
        frame: Option<LotteryFrame>,
        score: Option<f32>,
    ) -> Option<f32> {
        use crate::engine::config::{CrossCullPolicy, MutationCullPolicy};
        // The draw arms do not read the lottery frame: their weights are the smoothed fitness
        // itself, so a lottery-off run still has a probability to print.
        let fitness_draw = match channel {
            CullChannel::Cross => match self.config.evolution.crossover_cull_policy {
                CrossCullPolicy::Fitness => Some(true),
                CrossCullPolicy::InverseFitness => Some(false),
                _ => None,
            },
            CullChannel::Mutation => match self.config.evolution.mutation_cull_policy {
                MutationCullPolicy::Fitness => Some(true),
                MutationCullPolicy::InverseFitness => Some(false),
                _ => None,
            },
        };
        if let Some(fitter_more_likely) = fitness_draw {
            return self.fitness_roulette_probability(fitter_more_likely, hash);
        }
        let frame = frame?;
        // The same gate the cell uses: an ungraded net has no `V` at all.
        self.train_lottery_parts(hash, Some(frame), score)?;
        match channel {
            CullChannel::Cross => match self.config.evolution.crossover_cull_policy {
                CrossCullPolicy::Random => None,
                CrossCullPolicy::MostTicketsProb => {
                    Some(self.train_lottery_p_eff_from(hash, Some(frame), score))
                }
                CrossCullPolicy::LeastFit => Some(self.cull_badness(hash, frame, score)?),
                CrossCullPolicy::LeastFitMostUpdates => {
                    self.train_lottery_spent_fraction(hash, Some(frame), score)
                }
                CrossCullPolicy::MostFit => Some(self.cull_goodness(hash, frame, score)?),
                CrossCullPolicy::MostFitLeastUpdates => {
                    self.train_lottery_most_fit_least_updates_fraction(hash, Some(frame), score)
                }
                CrossCullPolicy::Fitness | CrossCullPolicy::InverseFitness => None,
            },
            CullChannel::Mutation => match self.config.evolution.mutation_cull_policy {
                MutationCullPolicy::Random => None,
                MutationCullPolicy::MostTicketsProb => {
                    Some(self.train_lottery_p_eff_from(hash, Some(frame), score))
                }
                MutationCullPolicy::LeastFit => Some(self.cull_badness(hash, frame, score)?),
                MutationCullPolicy::LeastFitMostUpdates => {
                    self.train_lottery_spent_fraction(hash, Some(frame), score)
                }
                MutationCullPolicy::MostFit => Some(self.cull_goodness(hash, frame, score)?),
                MutationCullPolicy::MostFitLeastUpdates => {
                    self.train_lottery_most_fit_least_updates_fraction(hash, Some(frame), score)
                }
                MutationCullPolicy::Fitness | MutationCullPolicy::InverseFitness => None,
            },
        }
    }

    /// `Fm⁻` — the worst-first place, whichever end the ticket's band pays.
    fn cull_badness(&self, hash: &str, frame: LotteryFrame, score: Option<f32>) -> Option<f32> {
        let (f, _, _) = self.train_lottery_parts(hash, Some(frame), score)?;
        Some(if self.config.lottery.train_ticket.fitness_inverted() {
            f
        } else {
            1.0 - f
        })
    }

    /// `Fm⁺` — the best-first place, whichever end the ticket's band pays.
    fn cull_goodness(&self, hash: &str, frame: LotteryFrame, score: Option<f32>) -> Option<f32> {
        let (f, _, _) = self.train_lottery_parts(hash, Some(frame), score)?;
        Some(if self.config.lottery.train_ticket.fitness_inverted() {
            1.0 - f
        } else {
            f
        })
    }

    /// The nets each channel's cull takes FIRST on the card's clock, in the order the clock
    /// actually deals them. Crossover rolls run before mutation rolls (`core/mod.rs` 3a then 3b),
    /// and every accepted roll evicts its victim at once, so the mutation arrow is read off a
    /// field the crossover victims have already left — the two arrows are never the same net.
    ///
    /// For the deterministic arms the order is the selectors' own: highest `V`, lowest hash on a
    /// tie (`breed/cull.rs`). For the fitness-draw arms the mark is the seeded draw's own victim
    /// (at the next clock, the clock the next roll runs on), walked roll by roll like the engine
    /// does. A `random` arm marks nothing: its draw is the uniform one and keeps `na` cells.
    pub(crate) fn next_cull_victims(
        &self,
        clock: usize,
        frame: Option<LotteryFrame>,
    ) -> (Option<String>, Option<String>) {
        use crate::engine::config::{CrossCullPolicy, MutationCullPolicy};
        if clock < self.config.population.init_probation_steps || !self.has_cull_eligible() {
            return (None, None);
        }
        let live = self.state.live_hashes();
        // `marked_rolls`, not `rolls_at`: under a learning pace a clock that deals nothing still
        // aims the axe, and the mark says which net the NEXT deal takes.
        let cross_rolls = self.marked_rolls(crate::engine::breed::evolve::RollKind::Crossover);
        let mut_rolls = self.marked_rolls(crate::engine::breed::evolve::RollKind::Mutation);
        let draw_clock = clock.saturating_add(1);
        let channel_fitness_arm = |channel: CullChannel| -> Option<bool> {
            match channel {
                CullChannel::Cross => match self.config.evolution.crossover_cull_policy {
                    CrossCullPolicy::Fitness => Some(true),
                    CrossCullPolicy::InverseFitness => Some(false),
                    _ => None,
                },
                CullChannel::Mutation => match self.config.evolution.mutation_cull_policy {
                    MutationCullPolicy::Fitness => Some(true),
                    MutationCullPolicy::InverseFitness => Some(false),
                    _ => None,
                },
            }
        };
        // The rank-1 champion is uncullable for the whole run, so the axe cannot name it: the
        // marks point at the net the deal would actually take.
        let top = self.top_ranked_net();
        let rank = |channel: CullChannel, taken: &[String]| -> Vec<String> {
            let mut scored: Vec<(String, f32)> = live
                .iter()
                .filter(|h| !taken.contains(*h))
                .filter(|h| {
                    !(self.config.population.shield_rank_one && Some(h.as_str()) == top.as_deref())
                })
                .filter_map(|h| {
                    let score = self.ranking_score_of(h);
                    self.cull_v(channel, h, frame, score)
                        .map(|v| (h.clone(), v))
                })
                .collect();
            scored.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            scored.into_iter().map(|(h, _)| h).collect()
        };
        // Every crossover slot this clock empties; the mutation rolls see the field after them.
        // The fitness arm walks its rolls with the selector's own seed so the exclusion list is
        // the actual field those draws leave, not one sorted guess.
        let mut evicted: Vec<String> = Vec::new();
        let cross = if let Some(fitter_more_likely) = channel_fitness_arm(CullChannel::Cross) {
            if cross_rolls == 0 {
                None
            } else {
                for _ in 0..cross_rolls {
                    let Some(victim) = self.select_fitness_roulette_victim_on(
                        draw_clock,
                        0,
                        fitter_more_likely,
                        &evicted,
                    ) else {
                        break;
                    };
                    evicted.push(victim);
                }
                evicted.first().cloned()
            }
        } else {
            let cross_order = rank(CullChannel::Cross, &[]);
            evicted = cross_order.iter().take(cross_rolls).cloned().collect();
            cross_order.first().cloned()
        };
        let mutation = if mut_rolls == 0 {
            None
        } else if let Some(fitter_more_likely) = channel_fitness_arm(CullChannel::Mutation) {
            // First mutation roll of the clock is roll 0 ⇒ salt `roll + 1` = 1.
            self.select_fitness_roulette_victim_on(draw_clock, 1, fitter_more_likely, &evicted)
        } else {
            rank(CullChannel::Mutation, &evicted).first().cloned()
        };
        (cross, mutation)
    }

    /// The net the NEXT train-ticket draw is most likely to pay (`→`): the highest chance in the
    /// field, ties broken by hash, so the mark is deterministic and names one row per card.
    fn next_ticket_net(&self) -> Option<String> {
        let frame = self.lottery_frame()?;
        let mut best: Option<(String, f32)> = None;
        for h in self.state.live_hashes() {
            // A shielded net runs without a draw, so it cannot be "paid next".
            if self.on_probation(&h) {
                continue;
            }
            let p = self.train_lottery_p_eff(&h, Some(frame));
            let better = match &best {
                None => true,
                Some((best_hash, best_p)) => {
                    p > *best_p + f32::EPSILON
                        || ((p - *best_p).abs() <= f32::EPSILON && h < *best_hash)
                }
            };
            if better {
                best = Some((h, p));
            }
        }
        best.map(|(h, _)| h)
    }

    /// ONE row of the stop-time table: the cells, in header order, with the single `na`
    /// rule for "no value".
    fn stop_row(&self, row: StopRow<'_>) -> StopCells {
        let state = self.state.net(row.hash);
        // The RANKING value, not just the fitness half: with selection terms the two differ, and
        // `fit (F)` must print the number the run actually sorted on.
        let score = self.ranking_score_of(row.hash).or(row.fit);
        // The lottery's three grading numbers, derived ONCE for the three cells that print them;
        // `None` = the lottery did not grade this net (off, exempt, no reading, flat field),
        let parts = row
            .lottery
            .and_then(|frame| self.train_lottery_parts(row.hash, Some(frame), score));
        // TWO different counts, deliberately: `E` is what the table PRINTS (every pass that
        // scored the net: `U + O`), `U` (`state.step`) is the learning budget a ticket bought.
        let evals = state.map(|s| s.measured_clocks());
        let metrics = state.and_then(|s| s.last_metrics.as_ref());
        let born = state.map(|s| s.entered_at_step).unwrap_or(0);
        // Clocks lived INCLUSIVE of the birth clock and the last run — the convention
        // freeze lines use (`clock − entered_at_step`).
        let age = row.plan.dealt_clock.saturating_sub(born) + 1;
        let shape = row.shape;
        // The saved-set mark plus the net's GATE LETTERS, in one cell: the mark says what the run
        // DID with the net, the letters say what the net is still subject
        let shielded = self.on_probation(row.hash);
        let gate_born = if shielded { "b" } else { "" };
        let mut cells = vec![
            row.rank.map(|r| r.to_string()).unwrap_or_else(dash),
            row.hash[..8.min(row.hash.len())].to_string(),
            // ── what this net IS ─────────────────────────────────────── `origin` beside the hash:
            // where it came from, before the numbers it would otherwise be blamed
            origin_cell(state.and_then(|s| s.created_from.as_deref()), born),
            // `40.2K`, not `40242`: a parameter count is read at a glance
            // (the exact value stays in the net's JSON and `engine.json`).
            state
                .and_then(|s| s.meta.params)
                .map(fmt_units)
                .unwrap_or_else(|| "?".to_string()),
            // The wiring GENE, read beside the census it shaped: `1.00` = one Input port per
            // hidden node (the historical wiring), lower = fewer raw-input wires, deeper net.
            shape
                .map(|s| format!("{:.2}", s.reach))
                .unwrap_or_else(dash),
            // `H` — mean hop distance over the wires, right beside the gene that shapes them.
            shape.map(|s| fmt_cell(s.thickness)).unwrap_or_else(dash),
            // `D` — the longest wire path in this net's live blueprint. Report-only.
            shape.map(|s| s.depth.to_string()).unwrap_or_else(dash),
            // `t` — what ONE eval pass costs on this net's live blueprint, measured ONCE at
            // stop (`meta.eval`): seconds per SAMPLE (tabular) or per TURN (RL). Report-only.
            state
                .and_then(|s| s.meta.eval.secs_per_unit())
                .map(fmt_micros)
                .unwrap_or_else(dash),
            shape.map(|s| s.nodes.to_string()).unwrap_or_else(dash),
            // The split's POLICY and mean kept share: the label alone cannot tell a fresh
            // `Random` draw from `Exclusive`, and the number alone cannot tell either.
            shape.and_then(|s| s.split_cell()).unwrap_or_else(dash),
            shape.map(|s| s.wires.to_string()).unwrap_or_else(dash),
            // Mean hidden width is a MEASURED number like every other cell, so it takes the band
            // rule (`fmt_cell`) instead of a hand-picked `{:.1}` — a 3.5-wide net used to print
            shape.map(|s| fmt_cell(s.dim)).unwrap_or_else(dash),
        ];
        // ── the trainer's own held-out loss, immediately LEFT of the score it is NOT ── `L` is
        // what the optimizer minimized; `F` is what the run ranked (accuracy on MNIST, NLL on
        // NLP). Report-only, and only present when a supervised trainer reports one: the header
        // and the row read the SAME plan, so an RL run cannot grow a cell it has no column for.
        if row.plan.columns.contains(&COL_LOSS) {
            cells.push(
                metrics
                    .and_then(|m| m.eval_loss)
                    .map(fmt_cell)
                    .unwrap_or_else(dash),
            );
        }
        // ── how it is RANKED ─────────────────────────────────────── ONE number: `F`, the
        // window's centre — the value `WindowStats::score` returns, plus any
        // `selection_metrics` terms (the Summ line names those). The centre column and the
        // diagnostic spread column that used to sit beside it were dropped 2026-11-14: with
        // nothing charging a spread, the centre printed `F`'s own number twice and the spread
        // (`σ`, `1.4826·MAD`) was a statistic no cell reads.
        cells.push(score.map(fmt_cell).unwrap_or_else(dash));
        cells.extend([
            // ── the whole-run trend, immediately right of `F` ── `F` is where the net is
            // NOW (its last `n = min(B, K)` readings); `S` is the least-squares line through EVERY
            // reading it ever took, per READING and not per clock, so a starved net's gaps cost it
            // nothing and a net measured 5 times is comparable with one measured 80. Report-only:
            // no ranking, champion, seat, ticket or cull reads it. `na` = fewer than two readings
            // (a newborn), because one point has no line to fit.
            self.rolling_trend
                .get(row.hash)
                .and_then(|t| t.slope())
                .map(fmt_slope)
                .unwrap_or_else(dash),
            // The coin's three grading numbers, from the SAME frame and score as the ticket cell
            // below — one read, so the row cannot show a fraction that disagrees
            parts.map(|(f, _, _)| fmt_cell(f)).unwrap_or_else(dash),
        ]);
        // `Um` is derived off `updates (U)`: `1` at the end the LEG pays and `0` at the other, so a `most_updates` leg prints the mirror of a `fewest_updates` one.
        if self.config.lottery.train_ticket.updates_armed() {
            let legs = self.config.lottery.train_ticket;
            let um = match (parts.is_some(), row.lottery, state) {
                (true, Some(frame), Some(s)) => {
                    let fresh =
                        Self::inverted_minmax(s.step, frame.fewest_updates, frame.most_updates);
                    Some(
                        if frame.most_updates <= frame.fewest_updates || legs.updates_inverted() {
                            fresh
                        } else {
                            1.0 - fresh
                        },
                    )
                }
                _ => None,
            };
            cells.push(um.map(fmt_cell).unwrap_or_else(dash));
        }
        // The chance the coin gave this net on the LAST dealt clock — the same `p_eff` the debug
        // card prints.
        let p_cell = self.stop_ticket_p(row.hash, row.lottery, score);
        cells.push(p_cell);
        // ── what the NEXT slot takes, per channel ── `T` is who the coin PAYS; `V` is who the cull
        // EVICTS, on the same graded clock and the same field. ONE function computes the cell and
        // the `←` arrow (`cull_v`), so a row cannot print one number and be marked by another, and
        // the number is the cull's OWN arithmetic — the selector ranks exactly this column.
        let cross_cull = self
            .cull_v(CullChannel::Cross, row.hash, row.lottery, score)
            .map(fmt_cell);
        // The mutation channel has its OWN policy, so it gets its own read of the same numbers.
        let mut_cull = self
            .cull_v(CullChannel::Mutation, row.hash, row.lottery, score)
            .map(fmt_cell);
        cells.push(cross_cull.unwrap_or_else(dash));
        cells.push(mut_cull.unwrap_or_else(dash));
        // `A` — clocks lived, inclusive of the birth clock — closes the ranking run beside the ticket: `T` is the chance per clock, `A` how many clocks this net was there to be…
        cells.push(age.to_string());
        // ── what its learning COST ─────────────────────────────────────
        // The budget it spent learning, then what it cost to MEASURE it: `U`, then `E` (every
        // pass that scored the net, act-only included). TWO cells: `E` already holds the act-only
        // passes, so there is nothing left for a reader to add up.
        cells.push(state.map(|s| s.step.to_string()).unwrap_or_else(dash));
        cells.push(evals.map(|t| t.to_string()).unwrap_or_else(dash));
        // NO `idle (I)` column: the withholding is visible in `E` versus `A`, and the debug card still prints the count for a clock that needs it.
        if row.plan.has_exam {
            cells.push(row.exam.map(fmt_cell).unwrap_or_else(dash));
        }
        debug_assert_eq!(
            cells.len(),
            row.plan.columns.len(),
            "the row must be as wide as the columns the header prints"
        );
        // ── the verdict glyphs, each INSIDE the column that decided it ── Appended to the value,
        // never substituted, and the numeric prefix stays parseable for a reader: `494.7 ★j` says
        let col = |name: &str| {
            row.plan
                .columns
                .iter()
                .position(|c| *c == name)
                .expect("every glyph target is a printed column")
        };
        // A glyph is a WORD beside the number, never part of it: one space keeps `5b` from reading
        // as a unit (`5 b`), and keeps the value the thing the eye lands on when a row is scanned.
        let mut inlined = cells.clone();
        let mut seat_marks = String::new();
        if let Some(seat) = match row.mark {
            "★" => Some('★'),
            _ => None,
        } {
            seat_marks.push(seat);
        }
        if !seat_marks.is_empty() {
            let fit = col(fit_column(self.config.ranking.mean_type));
            inlined[fit].push(' ');
            inlined[fit].push_str(&seat_marks);
        }
        if !gate_born.is_empty() {
            inlined[col(COL_AGE)].push(' ');
            inlined[col(COL_AGE)].push('b');
        }
        // ── the cull's own verdict, inside the column that ranks it ── `←` says THIS row is the
        // net the channel's next slot takes at the shown clock. Both cells are decided by the same
        // selectors `stop_cull_victims` calls, so the glyph cannot point at a net the cull skips.
        if row.cross_victim {
            let c = col(COL_CULL_CROSS);
            inlined[c].push_str(" ←");
        }
        if row.mut_victim {
            let c = col(COL_CULL_MUT);
            inlined[c].push_str(" ←");
        }
        // ── slice membership ── `★` on the RANK cell says the net stands inside `champion_count`,
        // the slice a cull would SPEND. The other `★` (on `fit`) is the saved set written at stop;
        // the two are different questions, so they sit on different columns.
        if row
            .rank
            .is_some_and(|r| r <= self.config.population.champion_count.max(1))
        {
            inlined[0].push_str(" ★");
        }
        // ── direction of travel ── the window centre's least-squares slope, read in the run's OWN
        // metric direction, so `↑` always means "getting better" on a maximize AND a minimize run.
        if let Some(slope) = self.rolling_trend.get(row.hash).and_then(|t| t.slope()) {
            if slope != 0.0 {
                let better = match self.fitness.direction() {
                    crate::utils::fitness::Direction::Maximize => slope > 0.0,
                    crate::utils::fitness::Direction::Minimize => slope < 0.0,
                };
                let fit = col(fit_column(self.config.ranking.mean_type));
                inlined[fit].push_str(if better { " ↑" } else { " ↓" });
            }
        }
        // ── the coin ── `e` = this net ran WITHOUT a ticket (its shield exempts it, so the draw
        // never had to pay it) — the companion to the `b` that says why; `→` = the net the NEXT
        // draw pays most, so the table names who learns next, not only who leaves next.
        let ticket_col = row
            .plan
            .columns
            .iter()
            .position(|c| c.starts_with("ticket minmax"));
        if let Some(t) = ticket_col {
            if self.on_probation(row.hash) {
                inlined[t].push_str(" e");
            }
            if self.next_ticket_net().as_deref() == Some(row.hash) {
                inlined[t].push_str(" →");
            }
        }

        // Two marks on the column that owns what they describe — `updates (U)`, the learning budget: `r<n>` = the recovery retries this net spent inside single clocks (each one a…
        if let Some(s) = state {
            let u = col(COL_UPDATES);
            let retries = s.recovery_retries();
            if retries > 0 {
                inlined[u].push(' ');
                inlined[u].push('r');
                inlined[u].push_str(&retries.to_string());
            }
            if s.step == 0 {
                inlined[u].push_str(" n");
            }
        }
        let mut tail: Vec<String> = Vec::new();
        // One cell per configured informative metric, in config order — the same order
        // `history.csv` writes its columns
        for i in 0..self.metrics.len() {
            tail.push(
                metrics
                    .and_then(|m| m.informative.get(i).copied())
                    .map(fmt_cell)
                    .unwrap_or_else(dash),
            );
        }
        cells.extend(tail.iter().cloned());
        inlined.extend(tail);
        // The CSV's own verdict column: the export keeps every numeric cell numeric, so the whole
        // verdict rides ONE trailing cell there (the table spells it across the columns instead).
        StopCells {
            plain: cells,
            inlined,
        }
    }

    /// The ticket cell: the chance the coin gave `hash` on the LAST dealt clock — `T = p_min +
    /// (p_max − p_min) × f`, the same `p_eff` the per-clock debug card prints, from the same band
    fn stop_ticket_p(
        &self,
        hash: &str,
        lottery: Option<LotteryFrame>,
        score: Option<f32>,
    ) -> String {
        let Some(frame) = lottery else {
            return dash();
        };
        if self.lottery_abstain(hash, Some(frame), score).is_some() {
            return dash();
        }
        fmt_cell(self.train_lottery_p_eff_from(hash, Some(frame), score))
    }

    /// One blueprint parse → the census legs plus the gene multiset the Δ columns compare.
    fn stop_shape(&self, hash: &str) -> Option<NetShape> {
        self.state
            .net(hash)
            .and_then(|s| s.topology().ok())
            .map(|t| shape_of(&t))
    }

    /// The population's own diversity reading, for the stop-time footnotes: without it a card's
    /// `Δpop` has only the other card to be read against.
    fn stop_baseline(&self, clock: usize) -> String {
        match crate::engine::diversity::measure(&self.state, self.header.run_seed, clock) {
            Some(rep) => format!(
                "population baseline: mean pairwise Δ {} over {} pair(s) · {} of {} blueprint(s) distinct",
                fmt_cfg(rep.mean_delta),
                rep.pairs,
                rep.distinct,
                rep.live
            ),
            None => "population baseline: — (fewer than two nets to compare)".to_string(),
        }
    }

    /// The training lottery's per-net card for ONE clock — the DEBUG view (the caller gates
    /// the debug filter), printed at the START of the clock's step, not once at stop,
    pub(crate) fn log_lottery_card(&self, clock: usize, frame: LotteryFrame) {
        // (exempt?, p, row): the nets the lottery actually grades come first, so the exempt rows
        // (which all grade 1.00 by construction) cannot bury the graded field at the top
        let mut rows: Vec<(bool, f32, Vec<String>)> = self
            .state
            .live_hashes()
            .into_iter()
            .map(|h| {
                let state = self.state.net(&h);
                // ONE window read per net, per clock: the score, its divisor, the ratio,
                // probability mapped from that ratio and the coin that probability implies all come
                let smt = self.smoothed_fitness_of(&h);
                // The merit is the score ITSELF; `F/U` rides beside it as the efficiency
                // clocks the net got (`U`, not `M`: an act-only pass costs no learning budget).
                let measured = state.map(|s| s.measured_clocks()).unwrap_or(0);
                let merit = Self::merit_from(smt);
                let ratio = state
                    .filter(|s| s.step > 0)
                    .and_then(|s| smt.map(|a| a / s.step as f32))
                    .filter(|v| v.is_finite());
                // The BLENDED probability — the one the coin compares against —
                // so `p` and the `ticket?` column beside it cannot disagree.
                let p = self.train_lottery_p_eff_from(&h, Some(frame), merit);
                // Why a net is outside the lottery's reach, in one word:
                // the born shield always trains (p = 1.00).
                let exempt = if self.on_probation(&h) {
                    "shield"
                } else {
                    crate::utils::cfy::NO_VALUE
                };
                // `smt / D` is ONE quantity, so it prints as its two legs and the ratio between them: the numerator here, the divisor (`updates`) and the quotient beside each A…
                let born = state.is_some_and(|s| s.step == 0);
                let trains = born || self.last_ticket_winners.contains(&h);
                let row = vec![
                    h[..8.min(h.len())].to_string(),
                    exempt.to_string(),
                    smt.map(fmt_cell)
                        .unwrap_or_else(|| crate::utils::cfy::NO_VALUE.to_string()),
                    if state.is_some() {
                        measured.to_string()
                    } else {
                        crate::utils::cfy::NO_VALUE.to_string()
                    },
                    ratio
                        .map(fmt_cfg)
                        .unwrap_or_else(|| crate::utils::cfy::NO_VALUE.to_string()),
                    fmt_cfg(p),
                    if trains { "yes" } else { "no" }.to_string(),
                    state
                        .map(|s| s.idle_clocks().to_string())
                        .unwrap_or_else(|| crate::utils::cfy::NO_VALUE.to_string()),
                ];
                (exempt != crate::utils::cfy::NO_VALUE, p, row)
            })
            .collect();
        rows.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        let idled: usize = self
            .state
            .live_hashes()
            .iter()
            .filter_map(|h| self.state.net(h))
            .map(|s| s.idle_clocks())
            .sum();
        // The field's own bounds, converted back into the COLUMN's units (the frame is stored
        // direction-adjusted): `best` is the value `p = 1` earns in either direction,
        let (best, worst) = match self.fitness.direction() {
            crate::utils::fitness::Direction::Maximize => (frame.best, frame.worst),
            crate::utils::fitness::Direction::Minimize => (-frame.best, -frame.worst),
        };
        crate::utils::cfy::emit(&crate::utils::cfy::card(
            &format!(
                "Training lottery (experimental, {}, band [{}, {}] = the chance each clock) — step {clock}",
                self.lottery_tilt(),
                fmt_cfg(self.train_merit_p_min()),
                fmt_cfg(self.train_merit_p_max())
            ),
            &crate::utils::cfy::table(
                &["net", "exempt", "F", "M", "F ÷ U", "T", "ticket?", "idle"],
                &rows.into_iter().map(|(_, _, row)| row).collect::<Vec<_>>(),
            ),
            Some(&format!(
                "F = the net's smoothed score (the K-reading window CENTRE, the ranking's number; the window spread is printed but never charged) · M = clocks the net was measured on: real updates + act-only passes (every ticket the coin denied while `train_merit_learn_only` is on) · `F ÷ U` = F ÷ its update count (this debug view only — the final table carries no efficiency column): informational — what one optimizer step bought, so a cheap net reads from an expensive one · field THIS clock drew from: best {} worst {} · T = where the net's SCORE sits between those two bounds as the graded fraction f = the product above (Fm⁺ × Um⁻ while the U leg is armed, otherwise Fm⁺; Fm = 1 at the BEST end, 0 at the worst — unless the tilt says otherwise, and this run is {}), then paid INSIDE the band — `p = p_min + (p_max − p_min) × f` over [p_min {}, p_max {}] — so the floor is literally the worst-graded net's chance per clock and the ceiling the best-graded one's (Ω retired: the band IS the payout) · the coin is a seeded `fastrand` draw `d ∈ [0,1)` compared to `p`: `d < p` sells the ticket, otherwise the coin withholds the weight UPDATE — with `train_merit_learn_only` on the net still acts and measures on a fresh batch, with it off the clock idles (no train, no eval, nothing measured) · ticket? = yes if THIS clock sells it the weight update; `no` means it did not learn, which with the flag off means it did nothing at all · exempt nets (the born shield) always run and grade 1.00 · idle = clocks the lottery left it idle BEFORE this clock ({} across the run); the step's lottery line names this clock's count",
                fmt_cfg(best),
                fmt_cfg(worst),
                self.lottery_tilt(),
                fmt_cfg(self.train_merit_p_min()),
                fmt_cfg(self.train_merit_p_max()),
                idled,
            )),
        ));
    }
}

impl CoreEngine {
    /// The clock's ONE-LINE lottery report, printed after the group loop: what the coin did
    /// aggregate, never who it happened to (the per-net list is DEBUG).
    pub(crate) fn log_diversity(&self, clock: usize) {
        let every = self.config.run.checkpoint_every;
        if every == 0
            || self.log_level == crate::engine::config::LogLevel::None
            || clock % every != 0
        {
            return;
        }
        let Some(rep) = crate::engine::diversity::measure(&self.state, self.header.run_seed, clock)
        else {
            return;
        };
        info!(
            "step {} │ diversity │ {} of {} blueprint(s) distinct │ mean pairwise Δ {} over {} pair(s) │ nodes {:.1}±{:.1} · wires {:.1}±{:.1} · dim {:.1}±{:.1}",
            clock,
            rep.distinct,
            rep.live,
            fmt_cfg(rep.mean_delta),
            rep.pairs,
            rep.nodes.mean,
            rep.nodes.spread,
            rep.wires.mean,
            rep.wires.spread,
            rep.dim.mean,
            rep.dim.spread
        );
    }

    /// The uniform operator's MIXING RATE, cumulative: of every gene it compared, how many
    /// actually took from the other parent.
    pub(crate) fn log_crossover_mix(&self, clock: usize) {
        let every = self.config.run.checkpoint_every;
        if every == 0
            || self.log_level == crate::engine::config::LogLevel::None
            || clock % every != 0
        {
            return;
        }
        let a = &self.accounting;
        if a.uniform_cx_births == 0 || a.uniform_cx_pairs == 0 {
            return;
        }
        let births = a.uniform_cx_births as f32;
        info!(
            "step {} │ crossover mix │ uniform {} birth(s) · {} gene(s) swapped of {} compared ({:.0}%) · {:.1} swapped per birth over {:.1} aligned · a pairing that swapped nothing is a spent roll, never a child",
            clock,
            a.uniform_cx_births,
            a.uniform_cx_swaps,
            a.uniform_cx_pairs,
            100.0 * a.uniform_cx_swaps as f32 / a.uniform_cx_pairs as f32,
            a.uniform_cx_swaps as f32 / births,
            a.uniform_cx_pairs as f32 / births,
        );
    }

    /// The mutation gate's reading, cumulative: how DIFFERENT the immigrants that were born turned out to be (Δ to the nearest archived blueprint) and what each birth cost in…
    pub(crate) fn log_birth_draws(&self, clock: usize) {
        let every = self.config.run.checkpoint_every;
        if every == 0
            || self.log_level == crate::engine::config::LogLevel::None
            || clock % every != 0
        {
            return;
        }
        let b = &self.births;
        if b.births == 0 && b.duplicates == 0 {
            return;
        }
        let delta = match (b.mean_delta(), b.delta_min) {
            (Some(mean), Some(min)) => format!(
                "mean Δ {} · min {} over {} judged birth(s) · floor {}",
                fmt_cfg(mean),
                fmt_cfg(min),
                b.delta_births,
                fmt_cfg(self.novelty.min())
            ),
            // Gate off (or every blueprint unreadable): say WHICH, never a fake Δ.
            _ if self.novelty.enabled() => "no Δ reading (blueprint unreadable)".to_string(),
            _ => "no Δ reading (novelty gate off)".to_string(),
        };
        info!(
            "step {} │ births │ {} immigrant(s) │ {} candidate(s) spent ({:.2} per birth, max {}) · re-drawn {} │ {} │ {} seen │ {} crossover duplicate(s) discarded",
            clock,
            b.births,
            b.draws,
            b.draws_per_birth(),
            b.draws_max,
            b.redrawn,
            delta,
            self.novelty.len(),
            b.duplicates,
        );
    }

    pub(crate) fn log_lottery_summary(
        &self,
        clock: usize,
        frame: LotteryFrame,
        ticketed: usize,
        idled: usize,
    ) {
        // The field the coin graded: live, out of the born shield,
        // reading — exactly `lottery_frame`'s filter, re-asked through the same helpers.
        let mut graded = 0usize;
        let mut p_sum = 0.0f32;
        for h in self.state.live_hashes() {
            if self.on_probation(&h) {
                continue;
            }
            // ONE read per graded net: the score, the ratio from it and the blended probability
            // the same three quantities the pre-step card prints, so they are derived here rather
            let score = self.smoothed_fitness_of(&h);
            let merit = Self::merit_from(score);
            if merit.is_some() {
                graded += 1;
                // The BLENDED probability, not the raw fraction: this line's `won` is a draw
                // against `p_eff`, so printing the raw p would make `won ≈ graded · p̄` look
                p_sum += self
                    .last_ticket_p
                    .get(&h)
                    .copied()
                    .unwrap_or_else(|| self.train_lottery_p_eff_from(&h, Some(frame), merit));
            }
        }
        // Budget spent: means over the nets that have ever had a ticket (a newborn's
        // zeros would otherwise drag the averages).
        let (mut upd_sum, mut tkt_sum, mut budgeted) = (0.0f32, 0.0f32, 0usize);
        for h in self.state.live_hashes() {
            let Some(s) = self.state.net(&h) else {
                continue;
            };
            if s.measured_clocks() == 0 {
                continue;
            }
            budgeted += 1;
            upd_sum += s.step as f32;
            tkt_sum += s.measured_clocks() as f32;
        }
        let mean = |sum: f32, n: usize| {
            if n == 0 {
                crate::utils::cfy::NO_VALUE.to_string()
            } else {
                fmt_line(sum / n as f32)
            }
        };
        // The frame is stored on the direction-adjusted (higher-is-better) scale;
        // print it back in the row's own units so ↑ and ↓ read alike.
        let (best, worst) = match self.fitness.direction() {
            crate::utils::fitness::Direction::Maximize => (frame.best, frame.worst),
            crate::utils::fitness::Direction::Minimize => (-frame.best, -frame.worst),
        };
        let (floor, ceiling) = (self.train_merit_p_min(), self.train_merit_p_max());
        let won = graded.saturating_sub(idled);
        // Runners the lottery did not grade: the born shield and the no-reading yet nets always
        // take the ticket, so the rollup's `tickets` is this much larger than `won`.
        let exempt = ticketed.saturating_sub(won);
        let p_bar = (graded > 0).then(|| p_sum / graded as f32);
        // The band rule, not 2dp: `expected` is computed from the same value, so a reader
        // multiplying the PRINTED chance by `graded` must land on the printed expectation (2dp
        let p_txt = p_bar.map_or_else(|| crate::utils::cfy::NO_VALUE.to_string(), fmt_line);
        // Expected vs drawn, side by side: `p̄ × graded` is what the coin was worth,
        // `won` is what it actually produced. The gap is the coin, not a bug.
        let expected = p_bar.map_or_else(
            || crate::utils::cfy::NO_VALUE.to_string(),
            |p| fmt_line(p * graded as f32),
        );
        // Under learn-only the denied nets RAN and were measured: the same count is named
        // "act-only" — it is the coin's loss, not a missing row.
        let lost = if self.config.lottery.train_merit_learn_only {
            "act-only"
        } else {
            "idled"
        };
        let body = format!(
            "graded {} = won {} + {} {} │ ticketed {} = won {} + exempt {} │ avg ticket chance {} over the {} graded → expected {}, drawn {} │ field: best {} worst {} │ avg updates {} and avg tickets {} over the {} measured nets │ exempt = born shield (always run)",
            graded,
            won,
            lost,
            idled,
            ticketed,
            won,
            exempt,
            p_txt,
            graded,
            expected,
            won,
            fmt_cfg(best),
            fmt_cfg(worst),
            mean(upd_sum, budgeted),
            mean(tkt_sum, budgeted),
            budgeted,
        );
        info!(
            "step {} │ lottery ({}, band [{}, {}] = the chance each clock, so ticket T = p_min + (p_max − p_min) × f) │ {}",
            clock,
            self.lottery_tilt(),
            fmt_cfg(floor),
            fmt_cfg(ceiling),
            body,
        );
    }
}

mod stop_columns;
mod stop_table;

pub(crate) use self::stop_columns::*;
pub(crate) use self::stop_table::*;
