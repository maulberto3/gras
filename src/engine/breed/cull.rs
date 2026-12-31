//! Cull policies: who each evolution channel evicts, and the selector behind every variant.
//! The policy and the victim it picks are one decision, so they share this file.

use flodl::tensor::Result as TensorResult;

use crate::engine::core::CoreEngine;
use crate::utils::support::roulette::weighted_index;

/// Who gets evicted when a crossover child takes a slot. **Crossover-only** — the mutation channel has its own policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum CrossCullPolicy {
    /// **LeastFit** — evict the net with the lowest smoothed fitness; strictly
    /// merit-based. Risk: the population can ossify around one lineage, and it is
    /// the arm that kills a NEWBORN: a fresh net has one reading and no updates, so
    /// it is the lowest-fitness net by construction.
    LeastFit,
    /// **Random** — evict a uniformly random live net; keeps slots turning over and
    /// prevents a long-lived leader from starving diversity. Risk: losing a strong net.
    Random,
    /// **MostTicketsProb** — evict the net the coin pays MOST: the highest ticket chance `p = p_min + (p_max - p_min) x f` among the graded nets, deterministic with the…
    MostTicketsProb,
    /// **LeastFitMostUpdates** — evict the net with the highest `Fm⁻ × (1 − Um⁻)`: the lowest-fitness net that has ALSO spent its updates. The crossover default: a weak net the lottery has NOT paid yet outranks a weak net that trained and stayed weak, so a newborn gets its updates before it gets a tombstone. A crossover child replaces a net that has already been judged, which is why this channel carries the accountability leg.
    #[default]
    LeastFitMostUpdates,
    /// **MostFit** — evict the net with the highest smoothed fitness (with rank-one
    /// immunity on, this takes the best cullable net). Mirror of `LeastFit`: it
    /// opens a strong slot for the newcomer.
    MostFit,
    /// **MostFitLeastUpdates** — evict the net with the highest `Fm⁺ × Um⁻`: the
    /// strongest net that has spent the FEWEST updates (mirror of
    /// `LeastFitMostUpdates`).
    MostFitLeastUpdates,
    /// **Fitness** — a fitness-proportionate roulette over cullable nets: the
    /// fitter the net, the more likely it is culled, but every cullable net keeps
    /// a chance. Mirror of [`Self::InverseFitness`].
    Fitness,
    /// **InverseFitness** — a fitness-inverse roulette over cullable nets: the
    /// better the net, the less likely it is culled, but every cullable net keeps
    /// a chance. Mirror of [`Self::Fitness`].
    InverseFitness,
}

impl CrossCullPolicy {
    /// The spelling `engine.json` records, the log prints and every flag value uses:
    /// HYPHENATED, like the flags themselves (`--crossover-cull-policy least-fit`). Every
    /// pre-2.5 header wrote the underscores; [`FromStr`](std::str::FromStr) folds `-` to `_`,
    /// so those still parse and an old run resumes with no drift.
    pub fn as_str(self) -> &'static str {
        match self {
            CrossCullPolicy::LeastFit => "least-fit",
            CrossCullPolicy::Random => "random",
            CrossCullPolicy::MostTicketsProb => "most-tickets-prob",
            CrossCullPolicy::LeastFitMostUpdates => "least-fit-most-updates",
            CrossCullPolicy::MostFit => "most-fit",
            CrossCullPolicy::MostFitLeastUpdates => "most-fit-least-updates",
            CrossCullPolicy::Fitness => "fitness",
            CrossCullPolicy::InverseFitness => "inverse-fitness",
        }
    }
}

impl std::fmt::Display for CrossCullPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The reverse of [`Display`](std::fmt::Display): the policy a `--…-cull-policy` flag names.
impl std::str::FromStr for CrossCullPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // `-` and `_` are the same key: the recorded spelling is hyphenated, and every header
        // written before 2.5 is not, so both must land on one arm.
        match s
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '-'], "_")
            .as_str()
        {
            "least_fit" | "lowest_fitness" | "worst" => Ok(Self::LeastFit),
            "random" => Ok(Self::Random),
            "most_tickets_prob" | "most_tickets" | "highest_ticket_chance" | "unfed" => {
                Ok(Self::MostTicketsProb)
            }
            "least_fit_most_updates" | "lowest_fitness_most_updates" | "spent" => {
                Ok(Self::LeastFitMostUpdates)
            }
            "most_fit" | "highest_fitness" | "best" => Ok(Self::MostFit),
            "most_fit_least_updates" | "highest_fitness_least_updates" | "best_least_updates" => {
                Ok(Self::MostFitLeastUpdates)
            }
            "fitness" | "fitness_roulette" | "fitness_weighted" => Ok(Self::Fitness),
            "inverse_fitness" | "inverse" | "fitness_inverse" => Ok(Self::InverseFitness),
            _ => Err(format!(
                "{s}: expected least-fit, most-fit, fitness, inverse-fitness, random, most-tickets-prob, least-fit-most-updates or most-fit-least-updates"
            )),
        }
    }
}

impl CrossCullPolicy {
    /// The tag `cull_net` writes on the victim's tombstone.
    ///
    /// FROZEN IDs: these strings predate the 2026-12 rename of the variants, and they stay.
    /// `created_from` is matched by prefix (`breed::evolve`), and a tombstone already on disk
    /// names the arm it was culled by — re-spelling an ID would re-read old runs as a different
    /// arm. The vocabularies a USER types are the enum's `Display`/`FromStr`; these are keys.
    pub(crate) fn cull_reason(self) -> &'static str {
        match self {
            CrossCullPolicy::LeastFit => "crossover-lowest-fitness",
            CrossCullPolicy::Random => "crossover-random",
            CrossCullPolicy::MostTicketsProb => "crossover-highest-ticket-chance",
            CrossCullPolicy::LeastFitMostUpdates => "crossover-lowest-fitness-most-updates",
            CrossCullPolicy::MostFit => "crossover-highest-fitness",
            CrossCullPolicy::MostFitLeastUpdates => "crossover-highest-fitness-least-updates",
            CrossCullPolicy::Fitness => "crossover-fitness",
            CrossCullPolicy::InverseFitness => "crossover-inverse-fitness",
        }
    }

    /// The parenthetical the roll line prints after the victim's score.
    pub(crate) fn victim_note(self, live_before: usize) -> String {
        match self {
            CrossCullPolicy::LeastFit => format!("lowest score of {live_before}"),
            CrossCullPolicy::Random => "random draw".to_string(),
            CrossCullPolicy::MostTicketsProb => format!("highest ticket chance of {live_before}"),
            CrossCullPolicy::LeastFitMostUpdates => format!("most spent of {live_before}"),
            CrossCullPolicy::MostFit => format!("highest score of {live_before}"),
            CrossCullPolicy::MostFitLeastUpdates => {
                format!("highest score, least spent of {live_before}")
            }
            CrossCullPolicy::Fitness => format!("fitness draw of {live_before}"),
            CrossCullPolicy::InverseFitness => {
                format!("inverse-fitness draw of {live_before}")
            }
        }
    }
}

/// Who gets evicted when a MUTATION roll inserts a fresh random immigrant.
/// **Mutation-only** — the crossover channel has its own policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, strum::IntoStaticStr)]
#[strum(serialize_all = "snake_case")]
pub enum MutationCullPolicy {
    /// **LeastFit** — evict the net with the lowest smoothed fitness, deterministically
    /// (mirrors [`CrossCullPolicy::LeastFit`]). Risk: a newborn, which is the lowest-fitness
    /// net until it has been paid, is exactly the victim — the lottery pays it first, and its
    /// born shield covers the gap.
    LeastFit,
    /// **Random** — evict a uniformly random live net, at the cost of occasionally
    /// losing a good one.
    Random,
    /// **MostTicketsProb** — the SAME selector as [`CrossCullPolicy::MostTicketsProb`]: evict the net the train-eval lottery pays the most (the highest `p` among the…
    MostTicketsProb,
    /// **LeastFitMostUpdates** — the SAME selector as [`CrossCullPolicy::LeastFitMostUpdates`]: evict the net with the highest `Fm⁻ × (1 − Um⁻)` — the weakest net that has ALREADY spent its updates. The mutation default, matching the crossover channel's default: a proven-bad architecture gives up its slot before a weak net that has not been paid yet.
    #[default]
    LeastFitMostUpdates,
    /// **MostFit** — the SAME selector as [`CrossCullPolicy::MostFit`].
    MostFit,
    /// **MostFitLeastUpdates** — the SAME selector as [`CrossCullPolicy::MostFitLeastUpdates`].
    MostFitLeastUpdates,
    /// **Fitness** — the SAME selector as [`CrossCullPolicy::Fitness`].
    Fitness,
    /// **InverseFitness** — the SAME selector as [`CrossCullPolicy::InverseFitness`].
    InverseFitness,
}

impl MutationCullPolicy {
    /// The spelling `engine.json` records, the log prints and every flag value uses:
    /// HYPHENATED, like the flags themselves. Pre-2.5 underscore spellings still parse.
    pub fn as_str(self) -> &'static str {
        match self {
            MutationCullPolicy::LeastFit => "least-fit",
            MutationCullPolicy::Random => "random",
            MutationCullPolicy::MostTicketsProb => "most-tickets-prob",
            MutationCullPolicy::LeastFitMostUpdates => "least-fit-most-updates",
            MutationCullPolicy::MostFit => "most-fit",
            MutationCullPolicy::MostFitLeastUpdates => "most-fit-least-updates",
            MutationCullPolicy::Fitness => "fitness",
            MutationCullPolicy::InverseFitness => "inverse-fitness",
        }
    }
}

impl std::fmt::Display for MutationCullPolicy {
    /// The STABLE spelling recorded in `engine.json` and the run manifest.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The reverse of [`Display`](std::fmt::Display) — the same spellings and the same legacy aliases as [`CrossCullPolicy`], so the mutation channel's flag parses exactly like…
impl std::str::FromStr for MutationCullPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // `-` and `_` are the same key: the recorded spelling is hyphenated, and every header
        // written before 2.5 is not, so both must land on one arm.
        match s
            .trim()
            .to_ascii_lowercase()
            .replace([' ', '-'], "_")
            .as_str()
        {
            "least_fit" | "lowest_fitness" | "worst" => Ok(Self::LeastFit),
            "random" => Ok(Self::Random),
            "most_tickets_prob" | "most_tickets" | "highest_ticket_chance" | "unfed" => {
                Ok(Self::MostTicketsProb)
            }
            "least_fit_most_updates" | "lowest_fitness_most_updates" | "spent" => {
                Ok(Self::LeastFitMostUpdates)
            }
            "most_fit" | "highest_fitness" | "best" => Ok(Self::MostFit),
            "most_fit_least_updates" | "highest_fitness_least_updates" | "best_least_updates" => {
                Ok(Self::MostFitLeastUpdates)
            }
            "fitness" | "fitness_roulette" | "fitness_weighted" => Ok(Self::Fitness),
            "inverse_fitness" | "inverse" | "fitness_inverse" => Ok(Self::InverseFitness),
            _ => Err(format!(
                "{s}: expected least-fit, most-fit, fitness, inverse-fitness, random, most-tickets-prob, least-fit-most-updates or most-fit-least-updates"
            )),
        }
    }
}

impl MutationCullPolicy {
    /// The parenthetical the immigrant line prints after the victim's score.
    pub(crate) fn victim_note(self, live_before: usize) -> String {
        match self {
            MutationCullPolicy::LeastFit => format!("lowest score of {live_before}"),
            MutationCullPolicy::Random => "random draw".to_string(),
            MutationCullPolicy::MostTicketsProb => {
                format!("highest ticket chance of {live_before}")
            }
            MutationCullPolicy::LeastFitMostUpdates => format!("most spent of {live_before}"),
            MutationCullPolicy::MostFit => format!("highest score of {live_before}"),
            MutationCullPolicy::MostFitLeastUpdates => {
                format!("highest score, least spent of {live_before}")
            }
            MutationCullPolicy::Fitness => format!("fitness draw of {live_before}"),
            MutationCullPolicy::InverseFitness => {
                format!("inverse-fitness draw of {live_before}")
            }
        }
    }
}

impl CoreEngine {
    /// The crossover channel's victim, per the configured policy.
    pub(crate) fn select_crossover_victim(&self, clock: usize) -> TensorResult<Option<String>> {
        match self.config.evolution.crossover_cull_policy {
            CrossCullPolicy::LeastFit => self.select_least_fit_victim(),
            CrossCullPolicy::Random => self.select_random_victim(clock),
            CrossCullPolicy::MostTicketsProb => self.select_most_tickets_victim(),
            CrossCullPolicy::LeastFitMostUpdates => self.select_least_fit_most_updates_victim(),
            CrossCullPolicy::MostFit => self.select_most_fit_victim(),
            CrossCullPolicy::MostFitLeastUpdates => self.select_most_fit_least_updates_victim(),
            CrossCullPolicy::Fitness => self.select_fitness_roulette_victim_at(clock, 0, true),
            CrossCullPolicy::InverseFitness => {
                self.select_fitness_roulette_victim_at(clock, 0, false)
            }
        }
    }
}

impl CoreEngine {
    /// The mutation channel's victim, per `MutationCullPolicy`. Every arm
    /// probation-aware and the shield is HARD: `None` = skip the roll.
    pub(crate) fn select_mutation_victim(
        &self,
        clock: usize,
        roll: usize,
    ) -> TensorResult<Option<String>> {
        let picked = match self.config.evolution.mutation_cull_policy {
            MutationCullPolicy::LeastFit => self.mutation_victim_fallback(),
            // The SAME selector the crossover channel's `Unfed` arm runs: the loop that starves
            // net closes on both channels, so a net the lottery never feeds loses its place
            MutationCullPolicy::MostTicketsProb => self.select_most_tickets_victim()?,
            // And `Spent` is the same pairing on the evidence side: the worst net that has already
            // spent its updates goes, whichever channel is looking for a slot.
            MutationCullPolicy::LeastFitMostUpdates => {
                self.select_least_fit_most_updates_victim()?
            }
            MutationCullPolicy::MostFit => self.select_most_fit_victim()?,
            MutationCullPolicy::MostFitLeastUpdates => {
                self.select_most_fit_least_updates_victim()?
            }
            MutationCullPolicy::Fitness => {
                self.select_fitness_roulette_victim_at(clock, roll + 1, true)?
            }
            MutationCullPolicy::InverseFitness => {
                self.select_fitness_roulette_victim_at(clock, roll + 1, false)?
            }
            // Salt `roll + 1`: the crossover path draws with salt 0, so a mutation
            // roll never mirrors a crossover victim.
            MutationCullPolicy::Random => self
                .select_random_victim_at(clock, roll + 1)?
                .or_else(|| self.mutation_victim_fallback()),
        };
        Ok(picked)
    }

    /// Mutation victim last resorts: worst by smoothed fitness, else first live
    /// hash. `None` only when the population is empty.
    fn mutation_victim_fallback(&self) -> Option<String> {
        let top = self.top_ranked_net();
        let cullable = |h: &str| !self.cull_shielded(h, top.as_deref());
        let live = self.state.live_hashes();
        // The worst net that has ALSO served its channel probation and is not the rank-1
        // champion; no "first live" fallback — when nobody qualifies the caller SKIPS the roll.
        self.worst_nets_by_smoothed_fitness(live.len())
            .ok()?
            .into_iter()
            .find(|h| cullable(h))
    }

    /// The seeded draw stream for one cull roll: deterministic in
    /// `(run_seed, clock, salt)`, where crossover passes salt 0 and mutation `roll + 1`.
    fn cull_draw_rng(&self, clock: usize, salt: usize) -> fastrand::Rng {
        let seed = crate::utils::seed::derive_seed(
            self.header.run_seed,
            clock.wrapping_mul(7919).wrapping_add(salt),
        );
        fastrand::Rng::with_seed(seed)
    }

    /// Uniformly random **cullable** live net (the `Random` arm of both policies):
    /// deterministic in `(run_seed, clock, salt)`; probation nets excluded.
    fn select_random_victim_at(&self, clock: usize, salt: usize) -> TensorResult<Option<String>> {
        // `clock` here is the SALTED seed input only: the shield is read off the net's own `U`,
        // so no clock has to be looked up for it.
        let top = self.top_ranked_net();
        let hashes: Vec<String> = self
            .state
            .live_hashes()
            .into_iter()
            .filter(|h| !self.cull_shielded(h, top.as_deref()))
            .collect();
        if hashes.is_empty() {
            return Ok(None);
        }
        let idx = self.cull_draw_rng(clock, salt).usize(..hashes.len());
        Ok(Some(hashes[idx].clone()))
    }

    /// [`Self::select_random_victim_at`] with salt 0 — the crossover path's original
    /// derivation, kept verbatim so its victim draws are unchanged.
    pub(crate) fn select_random_victim(&self, clock: usize) -> TensorResult<Option<String>> {
        self.select_random_victim_at(clock, 0)
    }

    /// The **Fitness** / **InverseFitness** victim, shared by both channels: one
    /// weighted draw over cullable nets with a reading, weighted by their
    /// best-first fitness place `Fm⁺`. `fitter_more_likely = true` (the `Fitness`
    /// arm) gives the fitter end the larger slice; `false` (the `InverseFitness`
    /// arm) gives the weaker end the larger slice. Every cullable net keeps a
    /// positive chance, and a flat field falls back to a uniform draw.
    pub(crate) fn select_fitness_roulette_victim_at(
        &self,
        clock: usize,
        salt: usize,
        fitter_more_likely: bool,
    ) -> TensorResult<Option<String>> {
        Ok(self.select_fitness_roulette_victim_on(clock, salt, fitter_more_likely, &[]))
    }

    /// The same seeded draw with `exclude` removed from the field first — the
    /// reporting layer walks a clock's earlier rolls with it, so the `←` mark
    /// reads the same remaining field and the same weights the next roll will.
    pub(crate) fn select_fitness_roulette_victim_on(
        &self,
        clock: usize,
        salt: usize,
        fitter_more_likely: bool,
        exclude: &[String],
    ) -> Option<String> {
        let scored = self.fitness_roulette_weights_excluding(fitter_more_likely, exclude);
        let weights: Vec<f32> = scored.iter().map(|(_, w)| *w).collect();
        let mut rng = self.cull_draw_rng(clock, salt);
        weighted_index(&weights, &mut rng).and_then(|i| scored.get(i).map(|(h, _)| h.clone()))
    }

    /// The fitness draw's candidates and weights: cullable live nets with a
    /// smoothed reading, in `live_hashes()` order, weighted by `Fm⁺`
    /// (`fitter_more_likely`) or its complement. `exclude` removes nets already
    /// taken by an earlier roll of the same clock, and the remaining field's
    /// best/worst are recomputed on what is left.
    fn fitness_roulette_weights_excluding(
        &self,
        fitter_more_likely: bool,
        exclude: &[String],
    ) -> Vec<(String, f32)> {
        let forward = |v: f32| match self.fitness.direction() {
            crate::utils::fitness::Direction::Maximize => v,
            crate::utils::fitness::Direction::Minimize => -v,
        };
        let top = self.top_ranked_net();
        let scored: Vec<(String, f32)> = self
            .state
            .live_hashes()
            .into_iter()
            .filter(|h| !exclude.iter().any(|e| e == h))
            .filter(|h| !self.cull_shielded(h, top.as_deref()))
            .filter_map(|h| self.smoothed_fitness_of(&h).map(|s| (h, forward(s))))
            .collect();
        if scored.is_empty() {
            return Vec::new();
        }
        let best = scored
            .iter()
            .map(|(_, q)| *q)
            .fold(f32::NEG_INFINITY, f32::max);
        let worst = scored.iter().map(|(_, q)| *q).fold(f32::INFINITY, f32::min);
        scored
            .into_iter()
            .map(|(h, q)| {
                let place = Self::merit_fraction_inverted(q, best, worst, false);
                (
                    h,
                    if fitter_more_likely {
                        place
                    } else {
                        1.0 - place
                    },
                )
            })
            .collect()
    }

    /// This net's probability in the fitness draw of its channel: its weight
    /// over the field's total weight (`1/n` on a flat field). `None` when the net
    /// is not a candidate (shielded, no reading). The stop table prints this as
    /// the cull column, so the cell cannot disagree with the draw.
    pub(crate) fn fitness_roulette_probability(
        &self,
        fitter_more_likely: bool,
        hash: &str,
    ) -> Option<f32> {
        let scored = self.fitness_roulette_weights_excluding(fitter_more_likely, &[]);
        let idx = scored.iter().position(|(h, _)| h == hash)?;
        let weights: Vec<f32> = scored.iter().map(|(_, w)| *w).collect();
        crate::utils::support::roulette::weighted_probabilities(&weights)
            .get(idx)
            .copied()
    }
}

impl CoreEngine {
    /// The **Unfed** victim, shared by both channels' `Unfed` arm: the net with the HIGHEST ticket chance `p` this clock — deterministic, taken from the coin's own number, so…
    pub(crate) fn select_most_tickets_victim(&self) -> TensorResult<Option<String>> {
        let Some(frame) = self.lottery_frame() else {
            return self.select_least_fit_victim();
        };
        // THE HIGHEST TICKET CHANCE GOES: the victim is the net the coin is about to pay the most, read off the SAME `p = p_min + (p_max − p_min) × f` the step draws against.
        let top = self.top_ranked_net();
        let mut worst: Option<(String, f32)> = None;
        for h in self.state.live_hashes() {
            if self.cull_shielded(&h, top.as_deref()) {
                continue;
            }
            let merit = self.merit(&h);
            // `None` = not graded (born shield, no reading, flat field): such a net has no
            // ticket chance to rank, so it is not a victim either.
            if self.train_lottery_parts(&h, Some(frame), merit).is_none() {
                continue;
            }
            let p = self.train_lottery_p_eff_from(&h, Some(frame), merit);
            let better = match &worst {
                None => true,
                Some((held, top)) => p > *top || (p == *top && h < *held),
            };
            if better {
                worst = Some((h, p));
            }
        }
        // Nobody graded (a flat field, or every candidate inside its shield): the policy degrades
        // to `worst` instead of inventing a ranking — what it did before the lottery existed.
        match worst {
            Some((h, _)) => Ok(Some(h)),
            None => self.select_least_fit_victim(),
        }
    }

    /// The **LeastFitMostUpdates** victim, shared by both channels' arm of that name: the net with the HIGHEST `Fm⁻ × (1 − Um)` — lowest-fitness AND most spent, so the…
    pub(crate) fn select_least_fit_most_updates_victim(&self) -> TensorResult<Option<String>> {
        let Some(frame) = self.lottery_frame() else {
            return self.select_least_fit_victim();
        };
        let top = self.top_ranked_net();
        let mut worst: Option<(String, f32)> = None;
        for h in self.state.live_hashes() {
            if self.cull_shielded(&h, top.as_deref()) {
                continue;
            }
            let merit = self.merit(&h);
            // `None` = not graded, exactly the coin's own gates — so a net the lottery refuses to
            // grade is never a victim of this arm either.
            let Some(spent) = self.train_lottery_spent_fraction(&h, Some(frame), merit) else {
                continue;
            };
            let better = match &worst {
                None => true,
                Some((held, top)) => spent > *top || (spent == *top && h < *held),
            };
            if better {
                worst = Some((h, spent));
            }
        }
        // Nobody graded: degrade to `least_fit` rather than inventing a ranking, as the
        // ticket arm does.
        match worst {
            Some((h, _)) => Ok(Some(h)),
            None => self.select_least_fit_victim(),
        }
    }

    /// The crossover Worst-policy victim: the worst net that has served its
    /// crossover probation and is not the rank-1 champion. `None` when nobody is
    /// cullable (both shields are HARD).
    pub(crate) fn select_least_fit_victim(&self) -> TensorResult<Option<String>> {
        let top = self.top_ranked_net();
        Ok(self
            .worst_nets_by_smoothed_fitness(self.state.live_count())?
            .into_iter()
            .find(|h| !self.cull_shielded(h, top.as_deref())))
    }

    /// The **MostFit** victim, shared by both channels: the net with the HIGHEST
    /// smoothed fitness that is not shielded. Mirror of `select_least_fit_victim`;
    /// rank 1 is shielded, so the best cullable net leaves. `None` when nobody is
    /// cullable.
    pub(crate) fn select_most_fit_victim(&self) -> TensorResult<Option<String>> {
        let top = self.top_ranked_net();
        Ok(self
            .best_nets_by_smoothed_fitness(self.state.live_count())?
            .into_iter()
            .find(|h| !self.cull_shielded(h, top.as_deref())))
    }

    /// The **MostFitLeastUpdates** victim, shared by both channels: the net with
    /// the HIGHEST `Fm⁺ × Um⁻` — the strongest net that has spent the FEWEST
    /// updates (mirror of `select_least_fit_most_updates_victim`). Degrades to
    /// `select_most_fit_victim` when no net is graded.
    pub(crate) fn select_most_fit_least_updates_victim(&self) -> TensorResult<Option<String>> {
        let Some(frame) = self.lottery_frame() else {
            return self.select_most_fit_victim();
        };
        let top = self.top_ranked_net();
        let mut worst: Option<(String, f32)> = None;
        for h in self.state.live_hashes() {
            if self.cull_shielded(&h, top.as_deref()) {
                continue;
            }
            let merit = self.merit(&h);
            let Some(fresh) =
                self.train_lottery_most_fit_least_updates_fraction(&h, Some(frame), merit)
            else {
                continue;
            };
            let better = match &worst {
                None => true,
                Some((held, top)) => fresh > *top || (fresh == *top && h < *held),
            };
            if better {
                worst = Some((h, fresh));
            }
        }
        // Nobody graded: degrade to the strongest cullable net, as the spent arm
        // degrades to the weakest.
        match worst {
            Some((h, _)) => Ok(Some(h)),
            None => self.select_most_fit_victim(),
        }
    }
}

#[cfg(test)]
mod spelling_pins {
    use super::*;
    use std::str::FromStr;

    /// One spelling table, both channels: the cull policy a flag names is the one recorded, and
    /// the pre-2.5 underscore spelling of every arm still parses to that same arm.
    #[test]
    fn cull_policy_spellings_hold() {
        for (v, s, legacy) in [
            (CrossCullPolicy::LeastFit, "least-fit", "least_fit"),
            (CrossCullPolicy::Random, "random", "random"),
            (
                CrossCullPolicy::MostTicketsProb,
                "most-tickets-prob",
                "most_tickets",
            ),
            (
                CrossCullPolicy::LeastFitMostUpdates,
                "least-fit-most-updates",
                "least_fit_most_updates",
            ),
            (CrossCullPolicy::MostFit, "most-fit", "most_fit"),
            (
                CrossCullPolicy::MostFitLeastUpdates,
                "most-fit-least-updates",
                "most_fit_least_updates",
            ),
            (CrossCullPolicy::Fitness, "fitness", "fitness_roulette"),
            (
                CrossCullPolicy::InverseFitness,
                "inverse-fitness",
                "inverse_fitness",
            ),
        ] {
            assert_eq!(v.to_string(), s);
            assert_eq!(CrossCullPolicy::from_str(s).unwrap(), v);
            assert_eq!(CrossCullPolicy::from_str(legacy).unwrap(), v);
            assert_eq!(MutationCullPolicy::from_str(s).unwrap().to_string(), s);
            assert_eq!(MutationCullPolicy::from_str(legacy).unwrap().to_string(), s);
        }
        // The pre-rename hyphen spelling still records the same arm.
        assert_eq!(
            CrossCullPolicy::from_str("most-tickets").unwrap(),
            CrossCullPolicy::MostTicketsProb
        );
        assert_eq!(
            MutationCullPolicy::from_str("most-tickets").unwrap(),
            MutationCullPolicy::MostTicketsProb
        );
        assert!(
            CrossCullPolicy::from_str("nope")
                .unwrap_err()
                .contains("expected least-fit")
        );
    }
}
