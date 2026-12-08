//! `transformer` — the language-model race. A corpus becomes cached text segments,
//! and the engine races nets that predict the next character.
//!
//! eli5: every other example starts from numbers someone else prepared. This one
//! starts from TEXT: it learns the alphabet, cuts the text into fixed-length
//! segments, caches them, and then runs the ordinary `TabularEngine` over that
//! cache. Nothing about the engine is special-cased for language — the only
//! differences are the data shape, the loss, and the width.
//!
//! Defaults: every hidden node is a `hidden_attn` body, and the Input node is a
//! `[V, 32]` embedding table reading token ids. `--body-pool linear` restores the
//! historical dense body (one character at a time, no context), and `--emb 0`
//! restores one-hot rows.

// eli5: the shared CLI module carries helpers the other example uses; this one
// only needs its structs. Allow the unused-fn warning instead of forking the file.
#[allow(dead_code)]
mod common;

use std::path::PathBuf;

use gras::prelude::*;
use gras::utils::cfy;
use gras::{
    InputForm, NlpTrainer, TextSegmentSpec, build_or_load_seq_cache_with, generate_text,
    next_token_accuracy, next_token_nll,
};

/// The crate's own README — real English prose, no download, no licence question.
const DEFAULT_CORPUS: &str = "README.md";

/// Where the cached text segments live. Each `T`/segment count gets its own hashed folder.
const DEFAULT_CACHE_DIR: &str = "data/attn";

/// Characters of context per segment. Also the time axis every attn table is built for.
const DEFAULT_SEQ_LEN: usize = 64;

/// Rows cached. Segments are drawn across the corpus, not one per position.
const DEFAULT_TEXT_SEGMENTS: usize = 1024;

/// The run's name in `engine.json` (informational).
const RUN_NAME: &str = "transformer";

/// Embedding width the Input node is born with. `--emb 0` turns the table off.
const DEFAULT_EMB_DIM: usize = 32;

/// The `NlpTrainer`'s own defaults, mirrored here so `--help` states the numbers a run uses.
/// eli5: lr comes from the crate's `DEFAULT_LR`; clip and both batch sizes are
/// `TabularTrainer::default()`'s, which `NlpTrainer` inherits untouched.
const DEFAULT_LEARNING_RATE: f32 = gras::utils::training::DEFAULT_LR;
const DEFAULT_GRAD_CLIP: f32 = 1.0;
const DEFAULT_BATCH_SIZE: usize = 16;
const DEFAULT_EVAL_BATCH_SIZE: usize = 16;

/// Hidden nodes per net — the same range MNIST runs, so both examples search alike.
const DEFAULT_HIDDEN_MIN: usize = 2;
/// See [`DEFAULT_HIDDEN_MIN`].
const DEFAULT_HIDDEN_MAX: usize = 15;

/// Text the champion continues by default: a real README sentence, long enough to
/// show whether the model learned words rather than just a capital letter. `--prompt`
/// accepts any string, so this is a starting point, not a limit.
const DEFAULT_PROMPT: &str =
    "**Neuroevolution for Rust** — evolve the architecture while gradient descent";

/// Stop bar when the run ranks on token accuracy. A bar nothing reaches never fires;
/// the patience window still ends a plateau.
const DEFAULT_STOP_ACCURACY: f32 = 0.5;
/// Clocks the best score may sit still before the race stops.
const DEFAULT_STOP_PATIENCE: usize = 40;

/// Every knob the run has; each flag carries the value this example runs with.
#[derive(clap::Parser, Debug)]
#[command(
    name = "transformer",
    about = "Language-model race over a cached corpus: every knob is a flag, each carrying the value the run uses.",
    term_width = 200,
    next_line_help = false
)]
struct Cli {
    /// Pin the run seed. Omitted, one is DRAWN and printed, so the run stays replayable.
    #[arg(long, value_name = "U64", help_heading = "Run")]
    seed: Option<u64>,

    /// Name recorded in `engine.json` (informational only).
    #[arg(long, value_name = "NAME", default_value = RUN_NAME, help_heading = "Run")]
    run_name: String,

    /// Bar the smoothed score must reach to END the race (window centre). Read in the
    /// run's own direction: an accuracy bar the field reaches, or a loss bar it falls to.
    /// Unset = the fitness default (accuracy `0.5`, loss `0.0` = no loss bar).
    #[arg(long, value_name = "F32", help_heading = "Stop")]
    stop_score: Option<f32>,

    /// Clocks the best score may sit still (no gain over 0.001) before the race stops —
    /// no bar of its own, so it also fires below the bar above; `0` = no-change stop off.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_STOP_PATIENCE,
        help_heading = "Stop"
    )]
    stop_patience: usize,

    /// Text file to learn from. Any UTF-8 file works; markdown is fine.
    #[arg(long, value_name = "PATH", default_value = DEFAULT_CORPUS, help_heading = "Data")]
    corpus: PathBuf,

    /// Characters of context per training segment (the model's maximum time axis).
    #[arg(long, value_name = "T", default_value_t = DEFAULT_SEQ_LEN, help_heading = "Data")]
    seq_len: usize,

    /// How many text segments to cut. More segments = more signal and a bigger cache.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_TEXT_SEGMENTS,
        help_heading = "Data"
    )]
    text_segments: usize,

    /// Root of the sequence cache (a hashed subfolder is created per knob set).
    #[arg(long, value_name = "DIR", default_value = DEFAULT_CACHE_DIR, help_heading = "Data")]
    cache_dir: PathBuf,

    /// EMBEDDING front-end: build the Input node as a `[V, dim]` lookup table and
    /// feed it token ids instead of one-hot rows. `0` disables it (one-hot input).
    /// eli5: the table stores one vector per character, so the huge
    /// `[n, T, V]` one-hot tensor never exists — the same maths, far less memory,
    /// and the only way a big vocabulary stays buildable.
    #[arg(
        long,
        value_name = "DIM",
        default_value_t = DEFAULT_EMB_DIM,
        help_heading = "Model (NLP)"
    )]
    emb: usize,

    /// Bodies a hidden node may be born with: `attn` (the default) and/or `linear`
    /// (the historical dense layer). An `attn`-only pool refuses odd hidden widths,
    /// because those cannot split into an even head slice.
    /// eli5: this is the switch the whole feature exists for — with both names here,
    /// the race itself decides whether a node looks across time.
    #[arg(
        long,
        value_name = "NAMES",
        value_delimiter = ',',
        default_value = "attn",
        help_heading = "Model (NLP)"
    )]
    body_pool: Vec<String>,

    /// Head counts an `attn` draw picks from. A count the node's width cannot split
    /// evenly (with an even slice per head) is repaired to a smaller one.
    #[arg(
        long,
        value_name = "N",
        value_delimiter = ',',
        default_value = "4",
        help_heading = "Model (NLP)"
    )]
    heads_pool: Vec<usize>,

    /// Adam step size the trainer is built with.
    #[arg(
        long,
        value_name = "F32",
        default_value_t = DEFAULT_LEARNING_RATE,
        help_heading = "Model (NLP)"
    )]
    lr: f32,

    /// Gradient-norm clip before the optimizer step; 0 disables it.
    #[arg(
        long,
        value_name = "F32",
        default_value_t = DEFAULT_GRAD_CLIP,
        help_heading = "Model (NLP)"
    )]
    grad_clip: f32,

    /// Text segments per TRAIN batch.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_BATCH_SIZE,
        help_heading = "Model (NLP)"
    )]
    batch_size: usize,

    /// Text segments per EVAL batch — the ranking signal; raising it refines fitness (more positions per reading).
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_EVAL_BATCH_SIZE,
        help_heading = "Model (NLP)"
    )]
    eval_batch_size: usize,

    /// Hidden nodes per net: the lower sampling bound.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_HIDDEN_MIN,
        help_heading = "Search space"
    )]
    hidden_min: usize,

    /// Hidden nodes per net: the upper sampling bound.
    #[arg(
        long,
        value_name = "N",
        default_value_t = DEFAULT_HIDDEN_MAX,
        help_heading = "Search space"
    )]
    hidden_max: usize,

    /// Input PORTS per hidden node: the lower sampling bound. `1` keeps every node a
    /// single-stream stage; it is not the number of Input nodes (there is always one).
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        help_heading = "Search space"
    )]
    inputs_min: usize,

    /// Input ports per hidden node: the upper sampling bound.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        help_heading = "Search space"
    )]
    inputs_max: usize,

    /// Output PORTS per hidden node: the lower sampling bound.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        help_heading = "Search space"
    )]
    outputs_min: usize,

    /// Output ports per hidden node: the upper sampling bound.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 1,
        help_heading = "Search space"
    )]
    outputs_max: usize,

    /// Counter stride of the hidden-width range (`16` = 16, 32, 48, …). Attention
    /// needs an even slice per head, so `16` keeps every default width 4-head safe.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 16,
        help_heading = "Search space"
    )]
    hidden_dim_stride: usize,

    /// Drift on a crossover child's inherited genes — mask bits, activations, combine/standardize,
    /// port activations, hidden width, the `input_reach` wiring gene and dropout (`0` = exact
    /// inheritance).
    #[arg(
        long,
        value_name = "P",
        default_value_t = gras::engine::config::DEFAULT_TOPOLOGY_DRIFT,
        help_heading = "Search space"
    )]
    drift: f32,

    /// Dropout probability applied when building the run's networks.
    #[arg(
        long,
        value_name = "P",
        default_value_t = 0.20,
        help_heading = "Search space"
    )]
    dropout: f32,

    /// Recurrence: every hidden node whose input width equals its output width feeds its
    /// pre-activation back through its OWN layer once. With an embedding input the
    /// whole-graph sweep is off automatically; the hidden-node loops stay.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Search space"
    )]
    recur: bool,

    /// Candidates one mutation may spend clearing the floor; the most novel refusal is taken anyway.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 5,
        help_heading = "Search space"
    )]
    mutation_novelty_draws: usize,

    /// What the race RANKS on: `accuracy` (next-token top-1, maximized — the default)
    /// or `loss` (`next_token_nll`, minimized). The other number is still reported in
    /// the final table's `loss (L)` column.
    #[arg(
        long,
        value_name = "KIND",
        value_parser = ["accuracy", "loss"],
        default_value = "accuracy",
        help_heading = "Train"
    )]
    fitness: String,

    /// Trainer flags (optimizer choice).
    #[command(flatten)]
    train: common::TrainerArgs,

    /// The shared engine flags (pop, resume, run dir, precision, …).
    #[command(flatten)]
    engine: common::EngineArgs,

    /// Characters the champion writes after the race (greedy, one at a time).
    /// eli5: `0` turns the card off; anything else is appended to `--prompt` and
    /// printed once the race's final table is done.
    #[arg(
        long,
        value_name = "N",
        default_value_t = 240,
        help_heading = "Inference"
    )]
    generate: usize,

    /// Text the champion continues. Its last `--seq-len` characters are the window;
    /// any length works, and the card also shows what the corpus says next.
    #[arg(
        long,
        value_name = "TEXT",
        default_value = DEFAULT_PROMPT,
        help_heading = "Inference"
    )]
    prompt: String,
}

impl std::ops::Deref for Cli {
    type Target = common::EngineArgs;
    fn deref(&self) -> &common::EngineArgs {
        &self.engine
    }
}

/// The corpus text that follows `prompt` for `chars` characters, or a note when the
/// prompt is not in the corpus. Last occurrence wins, because "The " appears everywhere
/// and the end of the file is the least surprising anchor.
fn corpus_continuation(corpus: &str, prompt: &str, chars: usize) -> String {
    let Some(start) = corpus.rfind(prompt).map(|i| i + prompt.len()) else {
        return "(prompt not found in corpus)".to_string();
    };
    if chars == 0 {
        return String::new();
    }
    corpus[start..]
        .chars()
        .take(chars)
        .collect::<String>()
        .replace('\n', " ↵ ")
}

fn main() {
    let cli = <Cli as clap::Parser>::parse();
    let log_level = common::init_logging(&cli.log_level);

    // STEP 1 — data: corpus → vocabulary → cached `[n, T, V]` (or `[n, T]` ids) segments.
    // eli5: the cache is keyed by the corpus and the knobs, so a rerun is a disk
    // read; changing `T` gets a different folder instead of stale tensors.
    let spec = TextSegmentSpec {
        seq_len: cli.seq_len,
        text_segments: cli.text_segments,
    };
    // eli5: an embedding net reads ids, a Linear Input node reads one-hot rows, so
    // the cache's input shape follows the body — the two never share a folder.
    let embedding = cli.emb > 0;
    let form = if embedding {
        InputForm::Ids
    } else {
        InputForm::OneHot
    };
    let cache = match build_or_load_seq_cache_with(&cli.corpus, &cli.cache_dir, spec, form) {
        Ok(cache) => cache,
        Err(e) => common::die(format!("cannot build the sequence cache: {e}")),
    };
    let vocab_size = cache.vocab.len();
    println!(
        "Corpus: {} → {} tokens, V={}, segments {:?}{}",
        cli.corpus.display(),
        gras::load_tokens(&cache.dir).map(|t| t.len()).unwrap_or(0),
        vocab_size,
        cache.dataset.inputs.shape(),
        if cache.rebuilt {
            " (built)"
        } else {
            " (cached)"
        }
    );

    // STEP 2 — the objective: rank on being right, train on the cross-entropy. The two
    // numbers are kept apart on purpose: `accuracy` is coarse and bounded, while the
    // NLL is the smooth signal the optimizer differentiates. `--fitness loss` ranks on
    // the NLL itself (the old behavior).
    let fitness = match cli.fitness.as_str() {
        "loss" => Fitness::minimize("token_loss", next_token_nll),
        _ => Fitness::maximize("token_accuracy", next_token_accuracy),
    };
    let direction = fitness.direction();
    let trainer = NlpTrainer::new()
        .with_learning_rate(cli.lr)
        .with_grad_clip(cli.grad_clip)
        .with_batch_size(cli.batch_size)
        .with_eval_batch_size(cli.eval_batch_size)
        .with_optimizer(cli.train.kind());

    // STOP 2 of 3: the bar. `None` resolves to the fitness's own default, so a switch
    // from accuracy to loss does not leave an accuracy bar behind.
    let bar = cli.stop_score.unwrap_or(match direction {
        Direction::Maximize => DEFAULT_STOP_ACCURACY,
        Direction::Minimize => 0.0,
    });

    // STEP 3 — the race, with the data's own widths: V characters in, V out.
    let builder = common::engine_config(nlp_race_config_builder(), &cli.engine, log_level)
        .set_run_name(cli.run_name.clone())
        .set_topology_min_hidden_num_nodes(cli.hidden_min)
        .set_topology_max_hidden_num_nodes(cli.hidden_max)
        .set_topology_min_inputs_per_node(cli.inputs_min)
        .set_topology_max_inputs_per_node(cli.inputs_max)
        .set_topology_min_outputs_per_node(cli.outputs_min)
        .set_topology_max_outputs_per_node(cli.outputs_max)
        .set_topology_hidden_dim_stride(cli.hidden_dim_stride)
        .set_topology_drift(cli.drift)
        .set_topology_dropout_prob(cli.dropout)
        .set_mutation_novelty_draws(cli.mutation_novelty_draws)
        .set_topology_input_dim(vocab_size)
        .set_topology_output_dim(vocab_size)
        // eli5: the fixed tables (rope rows, causal mask) are sized from `seq_len`; a
        // net built for one `T` refuses any other.
        .set_topology_seq_len(cli.seq_len)
        // eli5: with an embedding input, `input_dim` is the vocabulary and the output is
        // the vocabulary, so the whole-graph sweep is switched off at build; the
        // hidden-node loops this gene asks for still run.
        .set_topology_recur(cli.recur)
        // The BODY pool: which transform a hidden node may get. `attn` alone is the
        // transformer; `linear` restores the historical dense baseline.
        .set_topology_body_pool(&cli.body_pool)
        .set_topology_heads_pool(cli.heads_pool.iter().copied())
        .set_stop_custom(move |snap: &RaceSnapshot| common::bar_reached(bar, snap));
    // eli5: the embedding is a front-end, not a hidden body — it is turned on by
    // its own knob, and `input_dim` above is already the vocabulary it indexes.
    let builder = if embedding {
        builder.set_topology_embedding_dim(cli.emb)
    } else {
        builder
    };
    // STOP 3 of 3: the no-change stop, with NO bar of its own — `common::no_bar` opens
    // its target gate in this run's direction, so only the patience window decides.
    let mut builder = builder;
    if cli.stop_patience > 0 {
        builder = builder.set_stop_plateau(common::no_bar(direction), cli.stop_patience);
    }
    let config = builder.build();

    let engine = match &cli.engine.resume {
        Some(dir) => NlpEngine::resume_from(dir.clone(), fitness, trainer).map(|mut engine| {
            let budget = common::extended_budget(engine.max_steps(), cli.max_steps);
            engine.set_stop_max_steps(budget);
            engine
        }),
        None => {
            let run_seed = common::run_seed(cli.seed);
            NlpEngine::from_spec(NlpSpec {
                data_dir: cache.dir.clone(),
                config,
                fitness,
                trainer: Box::new(trainer),
                seed: Some(run_seed),
                run_dir: cli.run_dir.clone(),
            })
        }
    };

    let mut engine = match engine {
        Ok(engine) => engine,
        Err(e) => common::die(format!("engine construction failed: {e}")),
    };

    println!("Run Dir: {}", engine.run_dir().display());
    match engine.run() {
        Ok(reason) => println!("Race stopped: {reason:?}"),
        Err(e) => eprintln!("race error: {e}"),
    }

    // STEP 4 — inference: what the champion actually writes.
    // eli5: the table above ranked nets by next-character accuracy and reported the
    // loss. This is that model made readable — the winner reads the last T characters
    // of the prompt and appends one character at a time. It runs AFTER the final table
    // on purpose: the table answers "which net won", this answers "what did it learn".
    if cli.generate > 0 {
        let Some(net) = engine.champion_network() else {
            eprintln!("generation skipped: no champion was graded");
            return;
        };
        match generate_text(
            net,
            &cache.vocab,
            &cli.prompt,
            cli.generate,
            cli.seq_len,
            engine.device(),
        ) {
            Ok(text) => {
                // A table cell is one line, so a generated newline is printed as ` ↵ `
                // rather than breaking the frame.
                // eli5: the generated card is only useful if there is something to
                // compare it to, so the same number of characters that follow the prompt
                // in the corpus sit beside the model's continuation.
                let corpus = std::fs::read_to_string(&cli.corpus).unwrap_or_default();
                let expected = corpus_continuation(&corpus, &cli.prompt, cli.generate);
                let body = cfy::kv(&[
                    ("prompt".to_string(), cli.prompt.clone()),
                    ("chars".to_string(), cli.generate.to_string()),
                    ("continuation".to_string(), text.replace('\n', " ↵ ")),
                    ("next in corpus".to_string(), expected),
                ]);
                println!(
                    "{}",
                    cfy::card(
                        "Generation (greedy)",
                        &body,
                        Some("the champion's own text, one argmax character at a time"),
                    )
                );
            }
            Err(e) => eprintln!("generation failed: {e}"),
        }
    }
}
