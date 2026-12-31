//! The one thing both examples can get silently wrong: a flag that PARSES and is then
//! dropped between `EngineArgs` and the `RaceConfig` `engine_config` builds.
//!
//! Nothing in the type system couples the two. `engine_config` takes `&EngineArgs`, reads
//! the fields it remembers to read, and returns a builder — a forgotten field is not an
//! unused variable (the struct IS used), so it compiles without a warning. The bug that
//! prompted this file: `.set_champion_previous_load(false)` sat in the chain, so the
//! parsed `--champion-previous-load true` went nowhere. Hence: parse a CLI whose every
//! value is NON-default, then read the built config back field by field. A knob added to
//! `EngineArgs` without a setter, or wired to a constant, fails here.

use clap::Parser;
use gras::engine::config::{LogLevel, Precision};
use gras::prelude::*;
use std::path::Path;

use crate::common::{EngineArgs, TrainerArgs, bar_reached, engine_config, no_bar, stop_bar};
use gras::engine::clock::stop::Plateau;

/// `EngineArgs` is a `clap::Args` (a fragment), not a `Parser` (a command) — flatten it
/// into one to parse it on its own.
#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    engine: EngineArgs,
}

/// The config `engine_config` builds from a real CLI parse, with the dims the example
/// would add on its own half.
/// The default parent draw is the new fitness × updates roulette, and the flag reaches the config.
#[test]
fn roulette_updates_is_the_example_selection_default() {
    use gras::SelectionMethod;
    assert_eq!(
        config_from(&[]).evolution.crossover_selection,
        SelectionMethod::RouletteUpdates
    );
    assert_eq!(
        config_from(&["--crossover-selection", "roulette-updates"])
            .evolution
            .crossover_selection,
        SelectionMethod::RouletteUpdates
    );
    assert_eq!(
        config_from(&["--crossover-selection", "roulette"])
            .evolution
            .crossover_selection,
        SelectionMethod::Roulette
    );
}

fn config_from(args: &[&str]) -> RaceConfig {
    let cli = Cli::try_parse_from(std::iter::once(&"t").chain(args)).expect("the CLI must parse");
    engine_config(rl_race_config_builder(), &cli.engine, LogLevel::Summ)
        .set_topology_input_dim(4)
        .set_topology_output_dim(2)
        .build()
}

/// One flag per section of the chain, each at a value the default is not: every one must
/// land in the config. This is the regression test for "the flag parsed but the literal
/// in the builder won".
#[test]
fn every_engine_flag_reaches_the_built_config() {
    let cfg = config_from(&[
        // Run
        "--pop",
        "7",
        "--max-steps",
        "123",
        "--checkpoint-every",
        "9",
        "--batch-resample",
        "--precision",
        "bf16",
        // Tickets
        "--ticket-p-min",
        "0.11",
        "--ticket-p-max",
        "0.22",
        "--ticket-max",
        "0.33",
        "--learn-only",
        // Culling & recovery
        "--shield-rank-one",
        "--recovery-retries",
        "3",
        "--recovery-tol",
        "0.5",
        "--recovery-same-seed",
        "false",
        // Ranking
        "--smoothing-window",
        "5",
        // Crossover & mutation
        "--crossover-turnover",
        "0.031",
        "--mutation-turnover",
        "0.011",
        "--crossover-fitter-base",
        "false",
        // The pace the two turnovers are read at
        "--evolve-every-updates",
        "3",
        "--evolve-every-fitness",
        "0.25",
        // Search space (`--hidden-min` and the other node-count MINs are the examples' own
        // fields, declared beside their MAX, so they are not reachable from here)
        "--hidden-dim-min",
        "24",
        "--unique-source-per-target",
        "false",
        "--feature-split-pool",
        "full",
        "--combine-op-pool",
        "add",
        "--activation-pool",
        "relu",
        "--standardize-pool",
        "identity",
        // Elites & artifacts
        "--champion-count",
        "2",
        "--champion-previous-load",
        "--champion-previous-dir",
        "results/some-run",
        "--champion-save-topology",
        "false",
        "--worst-save-topology",
        "false",
        "--csv-export",
        "false",
        "--trace-file",
        "--save-optim",
        "false",
        "--save-weights-at-stop",
        "true",
    ]);

    // Run
    assert_eq!(cfg.stop.max_steps, Some(123));
    assert_eq!(cfg.run.checkpoint_every, 9);
    assert_eq!(
        cfg.precision,
        Precision::Bf16,
        "`--precision bf16` must reach the config, not just the CLI"
    );
    assert!(cfg.run.trace_file);
    assert!(!cfg.run.csv_export);
    assert!(!cfg.run.save_optim);
    assert!(cfg.run.save_weights_at_stop);

    // Population
    assert!(cfg.population.shield_rank_one);
    assert_eq!(cfg.population.pop_size, 7);
    assert_eq!(cfg.population.champion_count, 2);
    assert_eq!(cfg.population.recovery_retries, 3);
    assert_eq!(cfg.population.recovery_tolerance, 0.5);
    assert!(!cfg.population.recovery_same_seed);

    assert!(
        cfg.run.batch_resample,
        "`--batch-resample` alone must mean ON"
    );

    // Lottery
    assert_eq!(cfg.lottery.train_merit_p_min, 0.11);
    assert_eq!(cfg.lottery.train_merit_p_max, 0.22);
    assert_eq!(cfg.lottery.train_ticket_max, 0.33);
    assert!(
        cfg.lottery.train_merit_learn_only,
        "`--learn-only` alone must mean ON"
    );

    // Ranking
    assert_eq!(cfg.ranking.smoothing_window, 5);

    // Evolution
    assert_eq!(cfg.evolution.crossover_share, 0.031);
    assert_eq!(cfg.evolution.mutation_share, 0.011);
    assert!(!cfg.evolution.crossover_fitter_base);
    assert_eq!(
        (
            cfg.evolution.evolve_every_updates,
            cfg.evolution.evolve_every_fitness
        ),
        (3, 0.25),
        "the pace flags must reach the config, not just the CLI"
    );

    // Topology
    assert_eq!(cfg.topology.options.input_dim, Some(4));
    assert_eq!(
        cfg.topology.hidden_dim_pool,
        Some(24..=64),
        "`--hidden-dim-min` must move the lower bound of the width range"
    );
    assert!(!cfg.topology.options.unique_source_per_target);
    assert_eq!(cfg.topology.feature_split_pool, vec!["full".to_string()]);
    assert_eq!(cfg.topology.combine_op_pool, vec!["add".to_string()]);
    assert_eq!(cfg.topology.activation_pool, vec!["relu".to_string()]);
    assert_eq!(
        cfg.topology.standardize_op_pool,
        vec!["identity".to_string()]
    );

    // Inheritance — the fields the hard-coded `false` used to swallow.
    assert!(
        cfg.run.champion_previous_load,
        "a parsed --champion-previous-load must reach the config"
    );
    assert_eq!(
        cfg.run.champion_previous_dir.as_deref(),
        Some(Path::new("results/some-run"))
    );
    assert!(!cfg.run.champion_save_topology);
    assert!(!cfg.run.worst_save_topology);
}

/// The other half of the same trap: `num_args = 0..=1` bools decide what a BARE flag
/// means via `default_missing_value`. If that spells the default, the flag is a no-op.
/// Every bool in the shared args must therefore mean ON when written alone — and still
/// honour an explicit `false`.
#[test]
fn a_bare_bool_flag_means_on_and_still_takes_false() {
    let on = config_from(&["--champion-previous-load", "--learn-only"]);
    assert!(on.run.champion_previous_load, "bare flag must turn it ON");
    assert!(on.lottery.train_merit_learn_only);

    let off = config_from(&["--champion-previous-load", "false", "--learn-only", "false"]);
    assert!(
        !off.run.champion_previous_load,
        "an explicit false must win"
    );
    assert!(!off.lottery.train_merit_learn_only);
}

/// The minimum a stop predicate reads: a best score, a clock, and which end is better.
fn snap(best: f32, step: usize, direction: Direction) -> RaceSnapshot {
    RaceSnapshot {
        live_count: 1,
        step,
        best_smoothed_fitness: best,
        worst_smoothed_fitness: best,
        mean_smoothed_fitness: best,
        culls: 0,
        elapsed_seconds: 0,
        direction,
    }
}

/// The bar must mean "at least this good", not "`best >= bar`": on a minimize metric the
/// fixed comparison either never fires or fires on clock 0.
#[test]
fn the_bar_stop_reads_the_runs_own_direction() {
    // Maximize (accuracy): 0.86 clears a 0.85 bar, 0.84 does not.
    assert!(bar_reached(0.85, &snap(0.86, 0, Direction::Maximize)));
    assert!(!bar_reached(0.85, &snap(0.84, 0, Direction::Maximize)));
    // Minimize (a loss): 0.19 clears a 0.20 bar, 0.21 does not.
    assert!(bar_reached(0.20, &snap(0.19, 0, Direction::Minimize)));
    assert!(!bar_reached(0.20, &snap(0.21, 0, Direction::Minimize)));
    // Reaching the bar exactly counts as reached, in both directions.
    assert!(bar_reached(0.5, &snap(0.5, 0, Direction::Maximize)));
    assert!(bar_reached(0.5, &snap(0.5, 0, Direction::Minimize)));
}

/// The deadline arm: `--stop-not-reached-by N` ends the race at clock N when the bar was NOT
/// crossed by then, and never before it — the whole point is that a runaway race gets a bound.
#[test]
fn the_deadline_arm_only_fires_when_the_bar_is_still_unmet() {
    let deadline = |bar: f32, by: usize| stop_bar(bar, by);
    // Clock 4 of 5, bar unmet: keep racing.
    assert!(!deadline(0.9, 5)(&snap(0.4, 4, Direction::Maximize)));
    // Clock 5, bar still unmet: give up.
    assert!(deadline(0.9, 5)(&snap(0.4, 5, Direction::Maximize)));
    // Clock 5, bar reached: the REACH arm fires first — the deadline never contradicts it.
    assert!(deadline(0.9, 5)(&snap(0.95, 5, Direction::Maximize)));
    // A minimize metric reads the same way round.
    assert!(deadline(0.2, 5)(&snap(0.4, 5, Direction::Minimize)));
    // `0` = off: no deadline, the reach arm alone.
    assert!(!deadline(0.9, 0)(&snap(0.4, 999, Direction::Maximize)));
}

/// The no-change stop has no bar of its own, so its plateau target must be the always-reached
/// end of the direction — a fixed `0.0` never arms on a loss.
#[test]
fn the_no_change_stop_is_armed_in_either_direction() {
    for direction in [Direction::Maximize, Direction::Minimize] {
        let target = no_bar(direction);
        assert!(
            target.is_infinite(),
            "{direction:?}: no bar ⇒ an infinite target"
        );
        let mut plateau = Plateau::new(target, 2);
        // Armed on the first reading, then two flat clocks with no gain over epsilon.
        assert!(!plateau.observe(&snap(0.5, 0, direction)), "{direction:?}");
        assert!(!plateau.observe(&snap(0.5, 1, direction)), "{direction:?}");
        assert!(plateau.observe(&snap(0.5, 2, direction)), "{direction:?}");
    }
}

/// Precision defaults to f32: the examples must never change a run's arithmetic
/// unless the user asked. (The engine's default is the same value; this pins the
/// parse — a typo'd `default_value` would silently move every example run to bf16.)
/// `--optimizer` must mean the SAME thing to `clap` and to `OptimizerKind::parse`: a name
/// the CLI accepts but the crate rejects would silently fall back to Adam, and the run's
/// `engine.json` would then disagree with the flag the user typed.
#[test]
fn optimizer_flag_names_the_trainers_update_rule() {
    #[derive(Parser)]
    struct TrainCli {
        #[command(flatten)]
        train: TrainerArgs,
    }

    let default = TrainCli::try_parse_from(["t"]).expect("the default must parse");
    assert_eq!(default.train.kind(), gras::trainer::OptimizerKind::Adam);

    for name in gras::trainer::OptimizerKind::NAMES {
        let cli = TrainCli::try_parse_from(["t", "--optimizer", name]).expect(name);
        let kind = cli.train.kind();
        assert_eq!(kind.label(), *name, "`--optimizer {name}` must round-trip");
        assert_eq!(
            gras::trainer::OptimizerKind::parse(name),
            Some(kind),
            "`{name}` must parse identically in the CLI and in the crate"
        );
    }

    assert!(
        TrainCli::try_parse_from(["t", "--optimizer", "adamw2"]).is_err(),
        "a typo must be refused by the CLI, not silently fall back to Adam"
    );
}

#[test]
fn precision_defaults_to_f32() {
    let cfg = config_from(&[]);
    assert_eq!(cfg.precision, Precision::F32);
}

/// Inheritance OFF stays the example's default, so a plain run still starts all-random
/// (the engine's own default is ON — the examples choose the quieter one).
#[test]
fn inheritance_is_off_unless_the_flag_is_given() {
    let cfg = config_from(&[]);
    assert!(!cfg.run.champion_previous_load);
    assert_eq!(cfg.run.champion_previous_dir, None);
}

/// The examples cap tickets at a quarter of the graded field unless `--ticket-max` says otherwise,
/// and draw fresh random batches each clock unless `--batch-resample false` is passed.
#[test]
fn examples_default_the_ticket_cap_to_a_quarter() {
    let cfg = config_from(&[]);
    assert_eq!(cfg.lottery.train_ticket_max, 0.25);
    assert!(cfg.run.batch_resample);
}
