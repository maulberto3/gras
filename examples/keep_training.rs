//! `keep_training` — take ONE net out of a finished race and keep training it.
//!
//! eli5: a race spreads its clocks over a hundred nets. Once the winner is known,
//! that is wasted — the champion is the only net you care about, and it can use
//! every clock. This example loads that one net (topology + weights + optimizer
//! moments) from a previous run's directory and steps it forward alone, so the
//! compute of a whole population goes into a single model.
//!
//! Run:
//!   cargo run --release --example keep_training -- --run results/1796861180906
//!
//! Flags default to what the SOURCE RUN recorded (`engine.json`'s trainer blob and
//! split ratio), so a bare invocation continues the net under the recipe it was
//! trained with. The optimizer moments in `nets/<hash>.optim` ride along when the
//! source run saved them; without them the net still continues, just with a cold
//! Adam.
//!
//! This is the successor to the deleted `train_by_hash` example: that one rebuilt
//! the weights by replaying the stream, which is no longer needed now that the
//! weights are on disk (`--save-weights-at-stop`).
//!
//! `--prompt <TEXT>` adds a `sample` column showing what the net writes now;
//! `--help` prints example commands at the end.

use std::path::{Path, PathBuf};

use gras::prelude::*;
use gras::state::{load_engine_json, load_net_state};
use gras::trainer::{LrSchedule, OptimizerKind};
use gras::utils::safetensors::{export_safetensors, load_safetensors};
use gras::{Dataset, Sampling, generate_text_with, load_cache, next_token_accuracy};

/// Updates a bare invocation spends on the champion.
const DEFAULT_STEPS: usize = 500;
/// Updates between printed rows — the trainer still evaluates every update.
const DEFAULT_REPORT_EVERY: usize = 10;
/// Trainer defaults, used only when the source run's record has no value.
const FALLBACK_LEARNING_RATE: f32 = 1e-3;
const FALLBACK_GRAD_CLIP: f32 = 1.0;
const FALLBACK_BATCH_SIZE: usize = 16;
const FALLBACK_EVAL_SHARE: f32 = 0.2;

/// Example commands shown at the end of `--help`.
const EXAMPLE_COMMANDS: &str = "\
Example commands:
  Continue the top champion with the recipe the source run recorded:
    cargo run --release --example keep_training -- --run results/1797310554022
  Pick a net, train 1000 updates, and print a generated sample column:
    cargo run --release --example keep_training -- --run results/1797310554022 --hash 1384ba7eda95c080 --steps 1000 --prompt \"The \" --sample 0.8 --generate 48
  Save the continued weights to a file:
    cargo run --release --example keep_training -- --run results/1797310554022 --hash 1384ba7eda95c080 --steps 1000 --save trash/continued.safetensors";

#[derive(clap::Parser, Debug)]
#[command(
    name = "keep_training",
    about = "Keep training ONE net from a finished run — the champion by default.",
    after_help = EXAMPLE_COMMANDS,
    term_width = 200
)]
struct Cli {
    /// Run directory to continue (`results/<run>` with `engine.json` and `nets/`).
    #[arg(long, value_name = "DIR")]
    run: PathBuf,

    /// Net hash to continue. Omitted, the top-ranked net in `champions.json`.
    #[arg(long, value_name = "HEX")]
    hash: Option<String>,

    /// Optimizer updates to spend on the net.
    #[arg(long, value_name = "N", default_value_t = DEFAULT_STEPS)]
    steps: usize,

    /// Print one row every N updates.
    #[arg(long, value_name = "N", default_value_t = DEFAULT_REPORT_EVERY)]
    report_every: usize,

    /// Cache directory to read instead of the one `engine.json` records.
    #[arg(long, value_name = "DIR")]
    data_dir: Option<PathBuf>,

    /// Learning rate (the optimizer step size). Omitted, the source run's `learning_rate`.
    #[arg(long, value_name = "F32")]
    lr: Option<f32>,

    /// Gradient-norm clip; `0` disables it. Omitted, the source run's value.
    #[arg(long, value_name = "F32")]
    grad_clip: Option<f32>,

    /// Text segments per TRAIN update. Omitted, the source run's value.
    #[arg(long, value_name = "N")]
    batch_size: Option<usize>,

    /// Text segments per EVAL reading. Omitted, the source run's value.
    #[arg(long, value_name = "N")]
    eval_batch_size: Option<usize>,

    /// Which optimizer to build. Omitted, the source run's choice.
    #[arg(long, value_name = "NAME")]
    optimizer: Option<String>,

    /// Named LR schedule over THIS continuation: `constant` (default), `cosine`, …
    #[arg(long, value_name = "NAME", default_value = "constant")]
    lr_schedule: String,

    /// Train eval split ratio for the batch pools. Omitted, the source run's value.
    #[arg(long, value_name = "F32")]
    eval_share: Option<f32>,

    /// Write the continued net's weights here (a `.safetensors` file) at the end.
    #[arg(long, value_name = "PATH")]
    save: Option<PathBuf>,

    /// Initial text the net continues in the `sample` column. Omitted, no sample column.
    #[arg(long, value_name = "TEXT")]
    prompt: Option<String>,

    /// Characters to generate after the prompt in each printed sample.
    #[arg(long, value_name = "N", default_value_t = 48)]
    generate: usize,

    /// Decoding temperature for the sample column: `0` = greedy argmax, `1` = draw
    /// from the net's own softmax, lower = sharper.
    #[arg(long, value_name = "T", default_value_t = 0.0)]
    sample: f32,

    /// Seed of the sampled draw, so a sampled column repeats bit-for-bit.
    #[arg(long, value_name = "U64", default_value_t = 0x5EED)]
    sample_seed: u64,
}

fn main() {
    let cli = <Cli as clap::Parser>::parse();
    match run(&cli) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("keep_training: {e}");
            std::process::exit(1);
        }
    }
}

fn run(cli: &Cli) -> Result<(), String> {
    let header = load_engine_json(&cli.run).map_err(|e| {
        format!(
            "cannot read {}: {e} (--run must point at a run directory holding engine.json)",
            cli.run.display()
        )
    })?;
    let hash = match &cli.hash {
        Some(h) => h.clone(),
        None => top_champion(&cli.run)?,
    };
    let state = load_net_state(&cli.run, &hash)
        .map_err(|e| format!("cannot load net {hash} from {}: {e}", cli.run.display()))?;

    // The recipe: the source run's own record, unless a flag overrides it.
    let recorded = header.trainer.clone().unwrap_or_default();
    let recorded_lr = recorded
        .get("learning_rate")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let recorded_clip = recorded
        .get("grad_clip")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let recorded_batch = recorded
        .get("batch_size")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let recorded_eval = recorded
        .get("eval_batch_size")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let recorded_optimizer = recorded
        .get("optimizer")
        .and_then(|v| v.as_str())
        .map(|v| v.to_string());

    let lr = cli.lr.or(recorded_lr).unwrap_or(FALLBACK_LEARNING_RATE);
    let clip = cli
        .grad_clip
        .or(recorded_clip)
        .unwrap_or(FALLBACK_GRAD_CLIP);
    let batch_size = cli
        .batch_size
        .or(recorded_batch)
        .unwrap_or(FALLBACK_BATCH_SIZE);
    let eval_batch_size = cli
        .eval_batch_size
        .or(recorded_eval)
        .unwrap_or(FALLBACK_BATCH_SIZE);
    let optimizer_kind = match cli.optimizer.as_ref().or(recorded_optimizer.as_ref()) {
        Some(name) => OptimizerKind::parse(name).ok_or_else(|| {
            format!(
                "--optimizer {name:?}: expected one of {}",
                OptimizerKind::NAMES.join(", ")
            )
        })?,
        None => OptimizerKind::default(),
    };
    let eval_share = cli
        .eval_share
        .or(header.train_eval_split_ratio)
        .unwrap_or(FALLBACK_EVAL_SHARE);
    let schedule = LrSchedule::parse(&cli.lr_schedule).ok_or_else(|| {
        format!(
            "--lr-schedule {:?}: expected one of {}",
            cli.lr_schedule,
            LrSchedule::NAMES.join(", ")
        )
    })?;

    // STEP 1 — the net: blueprint from its own file, then the saved tensors on top.
    let topology = Topology::from_json(&state.topology)
        .map_err(|e| format!("net {hash}: unreadable topology: {e}"))?;
    let device = gras::auto_device();
    let mut net =
        Network::build(&topology, device).map_err(|e| format!("net {hash}: cannot build: {e}"))?;
    let weights = nets_dir(&cli.run).join(format!("{hash}.safetensors"));
    load_safetensors(&mut net, &weights).map_err(|e| {
        format!(
            "cannot load {}: {e} (the source run must save weights — \
             `--save-weights-at-stop true` — and the net must still have its `.safetensors`)",
            weights.display()
        )
    })?;

    // STEP 2 — the data: the cache the source run trained on, no corpus needed.
    let data_dir = match cli
        .data_dir
        .clone()
        .or_else(|| header.data_dir.clone().map(PathBuf::from))
    {
        Some(dir) => dir,
        None => {
            return Err(format!(
                "run {} records no data_dir (an RL run?) — pass --data-dir",
                cli.run.display()
            ));
        }
    };
    let cache = load_cache(&data_dir).map_err(|e| {
        format!(
            "cannot load the sequence cache at {}: {e}",
            data_dir.display()
        )
    })?;
    let vocab_size = cache.vocab.len();
    let dataset: Dataset = cache
        .dataset
        .to_device(device)
        .map_err(|e| format!("cannot move the dataset to {device:?}: {e}"))?;
    let stream = BatchStream::new(
        header.run_seed,
        batch_size,
        PoolSplit::of(&dataset, eval_share, header.run_seed),
    )
    .with_batch_resample(header.config.batch_resample);

    // STEP 3 — the trainer, rebuilt from the recorded recipe.
    let mut trainer = NlpTrainer::new()
        .with_learning_rate(lr)
        .with_grad_clip(clip)
        .with_batch_size(batch_size)
        .with_eval_batch_size(eval_batch_size)
        .with_lr_schedule(schedule)
        .with_optimizer(optimizer_kind);
    let fitness = Fitness::maximize("token_accuracy", next_token_accuracy);

    // The optimizer's own state is what makes this a CONTINUATION rather than a
    // restart: Adam's two moments carry the direction it was already moving in.
    let optim_path = nets_dir(&cli.run).join(format!("{hash}.optim"));
    let (mut optimizer, restored) = match trainer.restore_optimizer(&net, &optim_path) {
        Some(opt) => (opt, true),
        None => (trainer.make_optimizer(&net), false),
    };

    let start = state.step;
    let end = start + cli.steps;
    println!(
        "Continuing {hash} from `{}` (V={vocab_size}, dataset {:?})",
        cli.run.display(),
        dataset.inputs.shape()
    );
    println!(
        "Recipe: lr {lr} · clip {clip} · batch {batch_size}/{eval_batch_size} · {} · \
         schedule {} · optimizer state {}",
        optimizer_kind.label(),
        cli.lr_schedule,
        if restored { "restored" } else { "cold" }
    );
    println!("Updates: {start} → {end}");
    let seq_len = dataset.inputs.shape().get(1).copied().unwrap_or(0) as usize;
    if cli.prompt.is_some() && seq_len == 0 {
        return Err("cannot generate a sample: the dataset has no time axis".to_string());
    }
    let sampling = Sampling::new(cli.sample, cli.sample_seed);
    if cli.prompt.is_some() {
        println!(
            "{:>8}  {:>10}  {:>10}  {:>8}  {}",
            "step", "train", "eval", "acc", "sample"
        );
    } else {
        println!(
            "{:>8}  {:>10}  {:>10}  {:>8}",
            "step", "train", "eval", "acc"
        );
    }

    let mut first_eval: Option<f32> = None;
    let mut last_eval: Option<f32> = None;
    let metrics: Vec<Metric> = Vec::new();
    for step in start..end {
        let ctx = TabularContext {
            data: RunData {
                dataset: &dataset,
                stream: &stream,
            },
            fitness: &fitness,
            metrics: &metrics,
            env: StepEnv {
                step,
                net_step: step,
                run_seed: header.run_seed,
                pop_size: 1,
                live_count: 1,
                checkpoint_every: 100,
                smoothing_window: 0,
                max_steps: Some(end),
                attempt: 0,
            },
            net_hash: &hash,
            net_seed: state.net_seed as u64,
        };
        let report = trainer
            .train_step(&mut net, optimizer.as_mut(), step, &ctx)
            .map_err(|e| format!("step {step} failed: {e}"))?;
        if let Some(eval) = report.eval_loss {
            first_eval.get_or_insert(eval);
            last_eval = Some(eval);
            let done = step - start + 1;
            if done % cli.report_every.max(1) == 0 || step + 1 == end {
                let sample = match &cli.prompt {
                    Some(prompt) => match generate_text_with(
                        &net,
                        &cache.vocab,
                        prompt,
                        cli.generate,
                        seq_len,
                        device,
                        sampling,
                    ) {
                        Ok(text) => {
                            let one_line = text.replace('\n', " ↵ ").replace('\r', "");
                            format!("  {one_line}")
                        }
                        Err(e) => format!("  (generation failed: {e})"),
                    },
                    None => String::new(),
                };
                println!(
                    "{:>8}  {:>10.4}  {:>10.4}  {:>8.4}{sample}",
                    step + 1,
                    report.train_loss,
                    eval,
                    report.fitness
                );
            }
        }
    }

    // STEP 4 — the verdict, and the net written back out for the next continuation.
    if let (Some(a), Some(b)) = (first_eval, last_eval) {
        println!(
            "Eval loss: {a:.4} → {b:.4} ({:+.4}) over {} updates",
            b - a,
            cli.steps
        );
    }
    if let Some(path) = &cli.save {
        let written = export_safetensors(&net, path)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        println!("Weights: {}", written.display());
    }
    Ok(())
}

/// The run's `nets/` folder.
fn nets_dir(run: &Path) -> PathBuf {
    run.join("nets")
}

/// The rank-1 hash from `champions.json`.
fn top_champion(run: &Path) -> Result<String, String> {
    let path = run.join("champions.json");
    let json = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let rows: Vec<serde_json::Value> = serde_json::from_str(&json)
        .map_err(|e| format!("{} is not a JSON array: {e}", path.display()))?;
    rows.iter()
        .find(|row| row.get("rank").and_then(|r| r.as_u64()) == Some(1))
        .or_else(|| rows.first())
        .and_then(|row| row.get("hash"))
        .and_then(|h| h.as_str())
        .map(|h| h.to_string())
        .ok_or_else(|| format!("{} names no champion — pass --hash", path.display()))
}
