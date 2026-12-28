//! Evolution: the two independent roll groups that reshape the population.

use flodl::tensor::{Result, TensorError};
use tracing::info;

use super::child::RaceChild;
use crate::engine::clock::smoothing::RollingBuffer;
use crate::engine::core::{CoreEngine, RollOutcome};
use crate::engine::diversity::shape_of;
use crate::engine::reporting::format::{csv_field, fmt_cfg};
use crate::state::write_net_state;

/// Whether a lineage string names a crossover-born net (`crossover-one-point`,
/// `crossover-uniform`, …). Founders/immigrants use the mutation probation.
fn is_crossover_origin(created_from: Option<&str>) -> bool {
    // EVERY child a crossover attempt births is named `crossover-<op>[:parents=…]`
    // (`breed::child`), and a mutated descendant keeps that head with a `+mut` tail. The old
    // prefix here (`crossover-lowest-fitness`) names a CULL REASON, not a child, so every
    // crossover child fell through to the immigrant arm and served the MUTATION window: with
    // `mutation_probation_steps = 5` a `cx` row showed the `b` shield for 5 updates that
    // `crossover_probation_steps` never granted it.
    created_from.is_some_and(|s| s.starts_with("crossover-"))
}

/// A score as the roll lines print it: one decimal, `na` when the net had no reading yet.
fn fmt_score(score: Option<f32>) -> String {
    score.map_or_else(
        || crate::utils::cfy::NO_VALUE.to_string(),
        |s| format!("{s:.1}"),
    )
}

/// Which roll group a roll belongs to. Kept apart so a crossover roll
/// mutation roll at the same `(clock, roll)` never draw the same number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RollKind {
    /// A crossover roll (recombined child).
    Crossover,
    /// A mutation roll (random immigrant).
    Mutation,
}

/// One mutation draw's outcome: the accepted child, its nearest-Δ reading and the draws spent.
pub(crate) struct RandomDraw {
    /// The accepted candidate.
    pub(crate) child: RaceChild,
    /// Δ to the NEAREST archived blueprint; `None` when the gate is off or it cannot be read.
    pub(crate) delta: Option<f32>,
    /// Candidates spent (one when the gate is off).
    pub(crate) draws: usize,
}

/// Clocks the fitness pace averages the field's gain over (an exponential moving average with
/// weight `1 / FITNESS_SPEED_WINDOW`): a single jump is spread over this many clocks, and a
/// steady gain reaches the steady-state rate after roughly this many clocks.
pub(crate) const FITNESS_SPEED_WINDOW: usize = 5;

/// How many rolls a SHARE-driven channel deals: `round(share · pop)`, the SAME count every clock — deterministic, no carry, nothing to persist.  `0.1` at pop 100 deals 10…
pub(crate) fn share_rolls(share: f32, pop: usize) -> usize {
    if !share.is_finite() || share <= 0.0 || pop == 0 {
        return 0;
    }
    ((share.clamp(0.0, 1.0) * pop as f32).round() as usize).max(1)
}

/// The crossover line's parent note: the operator kind, the parents at the same 8-hex width
/// every other identity on the line, and how many genes the operator actually exchanged (both
fn lineage_note(created_from: &str) -> String {
    let (head, mutated) = match created_from.strip_suffix("+mut") {
        Some(h) => (h, true),
        None => (created_from, false),
    };
    let (origin, parents) = head.split_once(":parents=").unwrap_or((head, ""));
    // `uniform:swapped=3/6` — the count sits in the origin segment, so it is split
    // off here rather than mistaken for part of the parent list.
    let (kind_raw, swapped) = match origin.split_once(":swapped=") {
        Some((k, n)) => (k, Some(n)),
        None => (origin, None),
    };
    let kind = kind_raw.strip_prefix("crossover-").unwrap_or(kind_raw);
    let parents = parents
        .split(',')
        .filter(|p| !p.is_empty())
        .map(|p| &p[..8.min(p.len())])
        .collect::<Vec<_>>()
        .join(" ");
    let suffix = if mutated { "+mut" } else { "" };
    let swaps = swapped.map(|n| format!("; swaps {n}")).unwrap_or_default();
    if parents.is_empty() {
        format!("{kind}{swaps}{suffix}")
    } else {
        format!("{kind}; parents {parents}{swaps}{suffix}")
    }
}

impl CoreEngine {
    /// Fresh empty rolling buffer for a net about to be inserted, so its per-step
    /// pushes land somewhere.
    fn pre_insert_buffer(&mut self, hash: &str) {
        self.rolling_fitness.insert(
            hash.to_string(),
            RollingBuffer::new(self.config.ranking.smoothing_window),
        );
        self.rolling_train.insert(
            hash.to_string(),
            RollingBuffer::new(self.config.ranking.smoothing_window),
        );
        self.rolling_eval.insert(
            hash.to_string(),
            RollingBuffer::new(self.config.ranking.smoothing_window),
        );
        let metric_bufs = self.metric_buffers();
        self.rolling_metrics.insert(hash.to_string(), metric_bufs);
        // Born: no reading has been taken on these weights yet.
        self.rolling_epoch.insert(hash.to_string(), 0);
        self.rolling_trend
            .insert(hash.to_string(), Default::default());
    }

    /// One mutation draw: up to `draws` candidates, each its own seed ordinal. The first that
    /// clears the novelty floor wins; when none does, the most novel candidate is taken anyway.
    fn generate_random_at(&mut self, clock: usize, start_idx: usize) -> Result<RandomDraw> {
        let draws = self.novelty.draws();
        let mut best: Option<(RaceChild, f32)> = None;
        let mut used = 0;
        for attempt in 0..draws {
            used = attempt + 1;
            let child = self.random_child(clock, start_idx + attempt)?;
            if self.state.net(&child.state.hash).is_some() {
                if self.verbose_detail() {
                    info!(
                        "step {} │ random child {} is a duplicate topology → re-rolling unique seed",
                        clock,
                        &child.state.hash[..8],
                    );
                }
                continue;
            }
            // Gate off: the first fresh candidate wins and no blueprint is parsed.
            if !self.novelty.enabled() {
                *self.children_born_at_clock.get_mut(&clock).unwrap() = start_idx + used;
                return Ok(RandomDraw {
                    child,
                    delta: None,
                    draws: used,
                });
            }
            let Some(shape) = child.state.topology().ok().map(|t| shape_of(&t)) else {
                // An unreadable blueprint cannot be judged: take it rather than shorten the pop.
                *self.children_born_at_clock.get_mut(&clock).unwrap() = start_idx + used;
                return Ok(RandomDraw {
                    child,
                    delta: None,
                    draws: used,
                });
            };
            if self.novelty.admits(&shape) {
                let delta = self.novelty.nearest(&shape);
                *self.children_born_at_clock.get_mut(&clock).unwrap() = start_idx + used;
                return Ok(RandomDraw {
                    child,
                    delta,
                    draws: used,
                });
            }
            // Keep the most novel refusal so a cap cannot leave the slot empty.
            let d = self.novelty.nearest(&shape).unwrap_or(1.0);
            if best.as_ref().map_or(true, |(_, b)| d > *b) {
                best = Some((child, d));
            }
        }
        let Some((child, delta)) = best else {
            return Err(TensorError::new(
                "race: could not generate a unique random child",
            ));
        };
        *self.children_born_at_clock.get_mut(&clock).unwrap() = start_idx + used;
        Ok(RandomDraw {
            child,
            delta: Some(delta),
            draws: used,
        })
    }

    /// Insert a newborn child into the live maps (state, network, optimizer; its rolling
    /// buffer was pre-inserted and is NOT reset).
    fn insert_child(&mut self, child: RaceChild, _clock: usize, _group: &str) {
        // NO per-event log here: inserts are reported on the calling roll's single line — one roll, one line.
        if let Ok(topo) = child.state.topology() {
            self.novelty.push(&topo);
        }
        let child_fitness = child.state.last_metrics.as_ref().map(|m| m.fitness);
        self.state.insert(child.state.clone(), child_fitness);
        self.networks.insert(child.state.hash.clone(), child.net);
        self.optimizers
            .insert(child.state.hash.clone(), child.optimizer);
    }

    /// One crossover roll: generate a child, cull a victim, insert the child fresh
    /// (no replay, no checkpoint gate).
    pub(crate) fn evolve_crossover_child(
        &mut self,
        clock: usize,
        _roll: usize,
        attempt: usize,
    ) -> Result<RollOutcome> {
        // HARD SHIELD before any work: with no cull-eligible slot the child would
        // have nowhere to go, so the roll is spent up front.
        if !self.has_cull_eligible() {
            return Ok(RollOutcome::no_slot(
                self.no_cull_roll_detail("crossover-lowest-fitness"),
            ));
        }
        let idx = self.next_child_ordinal(clock);
        // Ok(spent) = spent roll (crossover produced nothing viable
        // duplicate of a live net): no cull, no insert, move
        let mut child = match self.generate_child(clock, idx)? {
            Some(c) => c,
            None => {
                return Ok(RollOutcome::spent(format!(
                    "no child: {} parent-pairing draw(s) × {} attempt(s) all incompatible (no compatible pivot/dims)",
                    crate::engine::breed::child::MAX_PARENT_PAIRINGS,
                    attempt,
                )));
            }
        };
        if self.state.net(&child.state.hash).is_some() {
            self.births.duplicates += 1;
            // Duplicate of a live topology → the roll is spent: discard, no
            // replacement. Random whole nets enter only via mutation.
            self.record_attempt(
                clock,
                "crossover-lowest-fitness",
                attempt,
                None,
                None,
                "duplicate-discarded",
                "rejected_duplicate",
                None,
                None,
                None,
                None,
                None,
                None,
            );
            return Ok(RollOutcome::spent(format!(
                "child {} duplicates a live topology → discarded",
                &child.state.hash[..8.min(child.state.hash.len())],
            )));
        }

        // A newborn joins fresh: step 0, no replay — its first optimizer update
        // next group step.
        self.pre_insert_buffer(&child.state.hash);
        {
            child.state.step = 0;
            child.state.last_metrics = None;
            let inserted_hash = child.state.hash[..8.min(child.state.hash.len())].to_string();
            let lineage = child
                .state
                .created_from
                .clone()
                .unwrap_or_else(|| "?".into());
            let victim_for_log: Option<String> = self.select_crossover_victim(clock)?;
            // Defensive: a `None` victim means the selection filter disagreed —
            // discard the child and spend the roll (probation is never broken).
            if victim_for_log.is_none() {
                self.rolling_fitness.remove(&child.state.hash);
                self.rolling_train.remove(&child.state.hash);
                self.rolling_eval.remove(&child.state.hash);
                self.rolling_metrics.remove(&child.state.hash);
                self.rolling_epoch.remove(&child.state.hash);
                self.rolling_trend.remove(&child.state.hash);
                return Ok(RollOutcome::no_slot(
                    self.no_cull_roll_detail("crossover-lowest-fitness"),
                ));
            }
            let victim_net_seed = victim_for_log
                .as_ref()
                .and_then(|v| self.state.net(v))
                .map(|s| s.net_seed);
            // The victim's own score, read while it is STILL live: `cull_net` below drops its
            // rolling window, and with it the reading the ranking priced the victim by.
            let victim_fitness = victim_for_log
                .as_deref()
                .and_then(|v| self.smoothed_fitness_of(v));
            // Same read, same reason: the row records the PLACE the victim held when it was taken.
            let victim_rank = victim_for_log
                .as_deref()
                .and_then(|v| self.ranking_rank_of(v));
            self.record_attempt(
                clock,
                "crossover-lowest-fitness",
                attempt,
                Some(&child.state.hash),
                Some(child.state.net_seed),
                &child.state.created_from.clone().unwrap_or_default(),
                "inserted",
                None,
                victim_for_log.as_deref(),
                victim_net_seed,
                None,
                victim_fitness,
                victim_rank,
            );
            // The population the victim was the worst OF — read before the cull,
            // because `cull_net` shrinks
            let live_before = self.state.live_count();
            if let Some(victim) = &victim_for_log {
                self.cull_net(
                    victim,
                    clock,
                    self.config.evolution.crossover_cull_policy.cull_reason(),
                )?;
            }
            // The operator's own exchange count, tallied as the child is ADMITTED: a pairing
            // produced no child (zero swaps, mismatched shapes) never reaches here, so `births`
            if let Some(ref rep) = child.cx {
                self.accounting.uniform_cx_births += 1;
                self.accounting.uniform_cx_swaps += rep.swaps;
                self.accounting.uniform_cx_pairs += rep.pairs;
            }
            self.insert_child(child, clock, "crossover-lowest-fitness");
            let victim_note = self
                .config
                .evolution
                .crossover_cull_policy
                .victim_note(live_before);
            return Ok(RollOutcome::survived(format!(
                "child {} ({}) │ culled {} (F {}, {victim_note}) │ first step at {clock}",
                inserted_hash,
                lineage_note(&lineage),
                victim_for_log
                    .as_deref()
                    .map(|v| v[..8.min(v.len())].to_string())
                    .unwrap_or_else(|| "none".into()),
                fmt_score(victim_fitness),
            )));
        }
    }

    /// Append one evolution-event row to the `attempts.csv` buffer: every attempt is recorded (inserted or rejected), so the failed-draw rate stays queryable.  `gate` is the…
    #[allow(clippy::too_many_arguments)] // one row of the attempt ledger — fields, not logic
    pub(crate) fn record_attempt(
        &mut self,
        step: usize,
        branch: &str,
        attempt: usize,
        child_hash: Option<&str>,
        child_net_seed: Option<usize>,
        origin: &str,
        outcome: &str,
        child_fitness: Option<f32>,
        victim: Option<&str>,
        victim_net_seed: Option<usize>,
        gate: Option<(f32, usize)>,
        // The culled net's score AT CULL TIME (`smoothed_fitness_of` — the risk-adjusted number the ranking reads, the same one `final-field.csv` prints), `None` when it had no…
        victim_fitness: Option<f32>,
        // The victim's PLACE in the live ranking at cull time (`1` = best), `None` when it had no
        // reading to be ranked by. Both callers read it before the cull, because `cull_net` drops
        // the net from every map the ranking walks. `<= champion_count` is a champion-rank cull:
        // the same test `cull_net` tallies, recorded per row so the count can be audited net by net.
        victim_rank: Option<usize>,
    ) {
        if !self.config.run.csv_export {
            return;
        }
        // `attempts.csv` columns (see `flush_csv_exports`) with FULL hashes +
        // net_seed — (hash, net_seed) is the unique individual key.
        let mut row = format!(
            "{},{},{},{},{},{},{},{},{},{},{}",
            step,
            branch,
            attempt,
            outcome,
            child_hash.unwrap_or_default(),
            child_net_seed.map(|s| s.to_string()).unwrap_or_default(),
            csv_field(origin),
            child_fitness.map(|v| v.to_string()).unwrap_or_default(),
            victim.unwrap_or_default(),
            victim_net_seed.map(|s| s.to_string()).unwrap_or_default(),
            self.state.live_count(),
        );
        // The gate's reading, appended LAST so every existing column keeps its position: the Δ to the NEAREST archived blueprint, the candidates this draw spent, and the floor it…
        match gate {
            Some((delta, draws)) => {
                row.push_str(&format!(",{delta},{draws},{}", self.novelty.min()))
            }
            None => row.push_str(",,,"),
        }
        // The culled net's score, appended LAST for the same reason as the gate's columns: every
        // existing column keeps its position. Blank when the victim had no reading at cull time.
        row.push_str(&format!(
            ",{}",
            victim_fitness.map(|v| v.to_string()).unwrap_or_default()
        ));
        // The victim's ranking place, appended after `victim_fitness` for the same reason: every
        // existing column keeps its position.
        row.push_str(&format!(
            ",{}",
            victim_rank.map(|r| r.to_string()).unwrap_or_default()
        ));
        row.push('\n');
        self.attempts_csv_buffer.push_str(&row);
    }

    /// Whether ANY live net is cull-eligible right now (past its channel
    /// probation AND, when the rank-one shield is on, not rank 1). Consulted before
    /// building a child, so the check saves work.
    pub(crate) fn has_cull_eligible(&self) -> bool {
        let top = self.top_ranked_net();
        self.state
            .live_hashes()
            .iter()
            .any(|h| !self.cull_shielded(h, top.as_deref()))
    }

    /// Whether a cull may NOT take `hash`: the born shield (`on_probation`) OR, when
    /// `shield_rank_one` is on, rank 1 of the live ranking. `top` is
    /// [`Self::top_ranked_net`], read ONCE per cull decision so every candidate is
    /// measured against the same champion.
    pub(crate) fn cull_shielded(&self, hash: &str, top: Option<&str>) -> bool {
        (self.config.population.shield_rank_one && Some(hash) == top)
            || self.on_probation(hash)
    }

    /// The one-line detail for a roll skipped by the hard shield — shared
    /// both channels so the log reads identically.
    pub(crate) fn no_cull_roll_detail(&self, branch: &str) -> String {
        let k = if branch == "crossover-lowest-fitness" {
            self.config.population.crossover_probation_steps
        } else {
            self.config.population.mutation_probation_steps
        };
        let rank_note = if self.config.population.shield_rank_one {
            "the rank-1 champion or "
        } else {
            ""
        };
        format!(
            "no cull-eligible net — every live net is {rank_note}inside its {branch} cull shield window (k={k} updates); roll spent, nothing culled/born"
        )
    }

    /// One mutation roll: cull a net per `MutationCullPolicy` (worst, random, lottery arms, lowest-fitness-most-updates) and insert a fully-random immigrant, fresh from the…
    pub(crate) fn evolve_random_immigrant(
        &mut self,
        clock: usize,
        roll: usize,
    ) -> Result<Option<String>> {
        // Checked BEFORE any work: a child with no slot would be discarded.
        if !self.has_cull_eligible() {
            return Ok(None);
        }
        // Pick a victim per the mutation cull policy (`Worst` default, `Random`, the lottery
        // arms); the probation shield applies in every arm.
        let Some(victim) = self.select_mutation_victim(clock, roll)? else {
            return Ok(None);
        };
        // Identity and score are read BEFORE the cull: `cull_net` drops the net from every live map (its rolling window included), so both are gone afterwards — which is why…
        let victim_net_seed = self.state.net(&victim).map(|s| s.net_seed);
        let victim_fitness = self.smoothed_fitness_of(&victim);
        // Its place in the ranking goes with the two above, for the same reason: after the cull the
        // net is gone from the maps the ranking walks, so the row would record a blank place.
        let victim_rank = self.ranking_rank_of(&victim);
        // The population the victim was the worst OF — read before the cull shrinks it, exactly as
        // the crossover line does, so both channels price their eviction the same way.
        let live_before = self.state.live_count();
        self.cull_net(&victim, clock, "immigrant-slot")?;
        let idx = self.next_child_ordinal(clock);
        let draw = self.generate_random_at(clock, idx)?;
        // The gate's reading is only taken at birth, so the tally is taken here — the one place
        // the Δ and the candidates spent are both in hand.
        self.births.record_draw(draw.delta, draw.draws);
        let novelty_note = match (draw.delta, self.novelty.enabled()) {
            (Some(d), true) => format!(
                " │ novelty Δ {d:.2} · draw {} of {}",
                draw.draws,
                self.novelty.draws()
            ),
            _ => String::new(),
        };
        let mut child = draw.child;
        self.pre_insert_buffer(&child.state.hash);
        // A newborn immigrant joins fresh: step 0, no replay. Empty buffers mean "no
        // verdict yet"; its first optimizer update is the next group step.
        child.state.step = 0;
        child.state.last_metrics = None;
        // The same shape the crossover line prints — `culled <hash> (F <score>, <why this net>)` — so a reader can weigh what the field GAVE UP for an immigrant. `F —` is honest…
        let victim_note = self
            .config
            .evolution
            .mutation_cull_policy
            .victim_note(live_before);
        let detail = format!(
            "culled {} (F {}, {victim_note}) │ mutation {} born (fresh, first step at {clock}){novelty_note}",
            &victim[..8.min(victim.len())],
            fmt_score(victim_fitness),
            &child.state.hash[..8.min(child.state.hash.len())],
        );
        self.record_attempt(
            clock,
            "mutation",
            1,
            Some(&child.state.hash),
            Some(child.state.net_seed),
            &child.state.created_from.clone().unwrap_or_default(),
            "inserted",
            child.state.last_metrics.as_ref().map(|m| m.fitness),
            Some(&victim),
            victim_net_seed,
            // The gate's own reading: `None` when it is off, else the Δ of the accepted draw
            // (or of the most novel refusal, once the cap is spent) and its candidate count.
            draw.delta.map(|d| (d, draw.draws)),
            victim_fitness,
            victim_rank,
        );
        self.insert_child(child, clock, "mutation");
        Ok(Some(detail))
    }

    /// The next child ordinal at this clock (across all evolution branches).
    fn next_child_ordinal(&mut self, clock: usize) -> usize {
        let idx = *self.children_born_at_clock.entry(clock).or_insert(0);
        *self.children_born_at_clock.get_mut(&clock).unwrap() = idx + 1;
        idx
    }

    /// Cull one net: final state snapshot to disk, drop from all live maps.
    pub(crate) fn cull_net(&mut self, hash: &str, clock: usize, reason: &str) -> Result<()> {
        // NO per-event log here: culls are reported on the calling roll's single line
        // (crossover/mutation) — one roll, one line.
        let reading = self.race_reading_of(hash);
        let smoothed = reading.map(|r| r.mean).unwrap_or(f32::NAN);
        let smoothed_std = reading.map(|r| r.std);
        let risk_score = self.smoothed_fitness_of(hash);
        let samples = reading.map(|r| r.n).unwrap_or(0);
        // The run's accounting tallies culls by the slot freed — the one funnel every cull passes through.
        self.accounting.culls += 1;
        match reason {
            r if r.starts_with("crossover") => self.accounting.culls_crossover += 1,
            "immigrant-slot" => self.accounting.culls_immigrant += 1,
            _ => {}
        }
        // CHAMPION-RANK culls, counted HERE because this is the one funnel every cull passes
        // through: a victim whose place in the live ranking is inside `champion_count` would have
        // been saved as a champion had the run stopped on that clock. Read before `state.remove`.
        if self
            .ranking_rank_of(hash)
            .is_some_and(|rank| rank <= self.config.population.champion_count.max(1))
        {
            self.accounting.champion_culls += 1;
            match reason {
                r if r.starts_with("crossover") => self.accounting.champion_culls_crossover += 1,
                "immigrant-slot" => self.accounting.champion_culls_immigrant += 1,
                _ => {}
            }
        }
        if let Some(mut state) = self.state.net(hash).cloned() {
            state.is_alive = false;
            // Cull metadata turns the tombstone into a complete record
            // when/why this net left the population, not just a dead snapshot.
            state.culled_at_step = Some(clock);
            state.cull_reason = Some(reason.to_string());
            state.final_fitness_mean = Some(smoothed);
            state.final_fitness_std = smoothed_std;
            state.final_risk_score = risk_score;
            state.final_fitness_samples = samples;
            write_net_state(&self.run_dir, &state)?;
        }
        self.state.remove(hash);
        self.networks.remove(hash);
        self.optimizers.remove(hash);
        self.rolling_fitness.remove(hash);
        self.rolling_train.remove(hash);
        self.rolling_eval.remove(hash);
        self.rolling_metrics.remove(hash);
        self.rolling_epoch.remove(hash);
        self.rolling_trend.remove(hash);
        // Decision-lag state dies with the net (shadow + promotion clock
        // per-individual).
        self.culls += 1;
        Ok(())
    }

    /// The rolls this clock offers on `kind`: `round(share · pop)`, the SAME count every clock. A
    /// share of `0.0` switches the channel off.
    ///
    /// Under a LEARNING PACE (`evolve_every_updates > 0`) or a FITNESS PACE
    /// (`evolve_every_fitness > 0`) this reads the budget the clock actually dealt
    /// ([`Self::deal_rolls`]), so the rollup, the stop card and the `←` cull marks price the same
    /// rolls the loop ran.
    pub(crate) fn rolls_at(&self, kind: RollKind) -> usize {
        if let Some((cross, mutate)) = self.clock_rolls {
            return match kind {
                RollKind::Crossover => cross,
                RollKind::Mutation => mutate,
            };
        }
        let share = match kind {
            RollKind::Crossover => self.config.evolution.crossover_share,
            RollKind::Mutation => self.config.evolution.mutation_share,
        };
        share_rolls(share, self.state.live_count())
    }

    /// The unit the turnover cells are priced in: `% of pop per clock at <gain> fitness/clock`
    /// under a fitness pace, `% of pop per 5 updates` under a learning pace, `% of pop per clock`
    /// without one. One string, so the manifest and the log cannot disagree.
    pub(crate) fn pace_unit_cell(&self) -> String {
        let fitness = self.config.evolution.evolve_every_fitness;
        if fitness > 0.0 {
            let updates = self.config.evolution.evolve_every_updates;
            if updates > 0 {
                return format!(
                    "% of pop per clock at {} fitness/clock (after {updates} updates)",
                    fmt_cfg(fitness)
                );
            }
            return format!("% of pop per clock at {} fitness/clock", fmt_cfg(fitness));
        }
        match self.config.evolution.evolve_every_updates {
            0 => "% of pop per clock".to_string(),
            d => format!("% of pop per {d} updates"),
        }
    }

    /// The rolls a channel's `←` mark stands for: the count this clock DEALS, or `1` when the
    /// channel is on but a learning pace dealt nothing — the mark names the net the next deal
    /// takes, so a quiet clock still shows where the axe is aimed.
    pub(crate) fn marked_rolls(&self, kind: RollKind) -> usize {
        let share = match kind {
            RollKind::Crossover => self.config.evolution.crossover_share,
            RollKind::Mutation => self.config.evolution.mutation_share,
        };
        if !share.is_finite() || share <= 0.0 {
            return 0;
        }
        self.rolls_at(kind).max(1)
    }

    /// The MEDIAN `U` over the live field — how much learning the population has actually had, the
    /// quantity a learning pace is denominated in (not the clock).
    pub(crate) fn median_updates(&self) -> f32 {
        let mut updates: Vec<f32> = self
            .state
            .live_hashes()
            .iter()
            .filter_map(|h| self.state.net(h).map(|s| s.step as f32))
            .collect();
        if updates.is_empty() {
            return 0.0;
        }
        updates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = updates.len() / 2;
        if updates.len().is_multiple_of(2) {
            (updates[mid - 1] + updates[mid]) / 2.0
        } else {
            updates[mid]
        }
    }

    /// The field's direction-adjusted learning SPEED in fitness per clock: the smoothed gain of
    /// the best smoothed fitness over the previous clock, averaged over the last few clocks with
    /// an exponential moving average (`1 / FITNESS_SPEED_WINDOW` weight). A field that is flat or
    /// falling earns `0.0`, and an old speed decays as the flat stretch continues, so rolls go
    /// big on a real learning burst and small (to zero) when learning stalls.
    fn take_fitness_pace_speed(&mut self) -> f32 {
        let forward = |v: f32| match self.fitness.direction() {
            crate::utils::fitness::Direction::Maximize => v,
            crate::utils::fitness::Direction::Minimize => -v,
        };
        let best = self
            .state
            .live_hashes()
            .into_iter()
            .filter_map(|h| self.smoothed_fitness_of(&h))
            .map(forward)
            .fold(f32::NEG_INFINITY, f32::max);
        let instant = match self.pace_best_quality {
            Some(prev) if best.is_finite() => (best - prev).max(0.0),
            _ => 0.0,
        };
        if best.is_finite() {
            self.pace_best_quality = Some(best);
        }
        self.pace_speed += (instant - self.pace_speed) / FITNESS_SPEED_WINDOW as f32;
        self.pace_speed = self.pace_speed.max(0.0);
        self.pace_speed
    }

    /// Deal this clock's rolls, and record them for the reporting layer.
    ///
    /// Clock-paced (both `evolve_every_fitness == 0.0` and `evolve_every_updates == 0`):
    /// `round(share · pop)` per channel, unchanged.
    ///
    /// Fitness-paced (`evolve_every_fitness > 0.0`): each channel scales its rolls with the
    /// field's learning SPEED (`speed / d`, where `speed` is the smoothed direction-aware gain of
    /// best smoothed fitness per clock). A steady gain of `d` per clock deals the full clock
    /// batch, half that deals half, and a flat field deals none. A channel's deal is capped at
    /// one full population per clock, and the fraction is carried so a slow steady gain still
    /// buys occasional small rolls. When `evolve_every_updates > 0` is ALSO set, it acts as a
    /// training GATE: no rolls deal until the median net has gained that many updates since the
    /// last deal, so a population that has not trained enough cannot evolve on inherited fitness.
    ///
    /// Learning-paced (`evolve_every_updates > 0` and `evolve_every_fitness == 0.0`): each
    /// channel earns `share · pop · Δmedian_U / d` rolls, where `Δmedian_U` is the learning the
    /// FIELD did since the last deal.
    ///
    /// In both paces the fraction is carried, so a slow improvement accrues credit instead of
    /// losing it to rounding. There is no clock-based fallback: a field that has stopped
    /// learning simply deals no rolls until the formula earns them again.
    pub(crate) fn deal_rolls(&mut self, _clock: usize) -> (usize, usize) {
        let cross_share = self.config.evolution.crossover_share;
        let mut_share = self.config.evolution.mutation_share;
        let pop = self.state.live_count();
        let fitness_d = self.config.evolution.evolve_every_fitness;
        let updates_d = self.config.evolution.evolve_every_updates;
        if fitness_d <= 0.0 && updates_d == 0 {
            self.clock_rolls = None;
            return (share_rolls(cross_share, pop), share_rolls(mut_share, pop));
        }

        let mut median = 0.0;
        let earned = if fitness_d > 0.0 {
            let speed = self.take_fitness_pace_speed();
            if updates_d > 0 {
                // Training gate: the field must have trained this much since the last deal
                // before fitness-scaled rolls may fire.
                median = self.median_updates();
                let learned = (median - self.pace_last_deal_u).max(0.0);
                if learned < updates_d as f32 {
                    0.0
                } else {
                    speed / fitness_d
                }
            } else {
                speed / fitness_d
            }
        } else {
            median = self.median_updates();
            let learned = (median - self.pace_last_deal_u).max(0.0);
            learned / updates_d as f32
        };
        let max_rolls = pop as f32;
        let deal = |share: f32, carry: &mut f32| -> usize {
            if !share.is_finite() || share <= 0.0 || pop == 0 {
                *carry = 0.0;
                return 0;
            }
            let per_unit = share.clamp(0.0, 1.0) * pop as f32;
            *carry += per_unit * earned;
            let rolls = carry.floor().min(max_rolls);
            *carry -= rolls;
            rolls as usize
        };
        let cross = deal(cross_share, &mut self.pace_carry_cross);
        let mutate = deal(mut_share, &mut self.pace_carry_mut);

        if cross > 0 || mutate > 0 {
            if updates_d > 0 {
                self.pace_last_deal_u = median;
            }
        }
        self.clock_rolls = Some((cross, mutate));
        (cross, mutate)
    }

    /// Whether this clock may EVOLVE at all: the run's INIT PROBATION has passed (`clock >= init_probation_steps`) AND somebody is cull-eligible.
    pub(crate) fn evolution_allowed(&self, clock: usize) -> bool {
        clock >= self.config.population.init_probation_steps && self.has_cull_eligible()
    }

    /// Whether `hash` is still under its **cull shield** — what the log calls `cull shield` (NOT the cull shield, which is the born/probation window): cull-IMMUNE until the net…
    pub(crate) fn on_probation(&self, hash: &str) -> bool {
        let Some(state) = self.state.net(hash) else {
            return false;
        };
        let window = if is_crossover_origin(state.created_from.as_deref()) {
            self.config.population.crossover_probation_steps
        } else {
            self.config.population.mutation_probation_steps
        };
        window > 0 && state.step < window
    }
}
