//! `transformer` — the language-model race. A corpus becomes cached token windows,
//! and the engine races nets that predict the next character.
//!
//! eli5: every other example starts from numbers someone else prepared. This one
//! starts from TEXT: it learns the alphabet, cuts the text into fixed-length
//! windows, caches them, and then runs the ordinary `TabularEngine` over that
//! cache. Nothing about the engine is special-cased for language — the only
//! differences are the data shape, the loss, and the width.
//!
//! Status: both runs are here. With `--body-pool linear` (the default) every net is
//! the historical dense body — one character at a time, no context: the baseline.
//! With `--body-pool linear,attn` the race may also draw a `hidden_attn` node, so
//! the search itself decides whether a net looks across time.

// eli5: the shared CLI module carries helpers the other example uses; this one
// only needs its structs. Allow the unused-fn warning instead of forking the file.
#[allow(dead_code)]
mod common;

use std::path::PathBuf;

use gras::prelude::*;
use gras::utils::cfy;
use gras::{
    InputForm, NlpTrainer, WindowSpec, build_or_load_seq_cache_with, generate_text,
    next_token_nll,
};

/// The crate's own README — real English prose, no download, no licence question.
const DEFAULT_CORPUS: &str = "README.md";

/// Where the cached windows live. Each `T`/window count gets its own hashed folder.
const DEFAULT_CACHE_DIR: &str = "data/attn";

/// Characters of context per window. Also the time axis every attn table is built for.
const DEFAULT_SEQ_LEN: usize = 64;

/// Rows cached. Windows are drawn across the corpus, not one per position.
const DEFAULT_WINDOWS: usize = 1024;

/// The run's name in `engine.json` (informational).
const RUN_NAME: &str = "transformer";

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

    /// Text file to learn from. Any UTF-8 file works; markdown is fine.
    #[arg(long, value_name = "PATH", default_value = DEFAULT_CORPUS, help_heading = "Data")]
    corpus: PathBuf,

    /// Characters of context per training window (the model's maximum time axis).
    #[arg(long, value_name = "T", default_value_t = DEFAULT_SEQ_LEN, help_heading = "Data")]
    seq_len: usize,

    /// How many windows to cut. More windows = more signal and a bigger cache.
    #[arg(long, value_name = "N", default_value_t = DEFAULT_WINDOWS, help_heading = "Data")]
    windows: usize,

    /// Root of the sequence cache (a hashed subfolder is created per knob set).
    #[arg(long, value_name = "DIR", default_value = DEFAULT_CACHE_DIR, help_heading = "Data")]
    cache_dir: PathBuf,

    /// Smallest hidden width the search may draw.
    #[arg(long, value_name = "N", default_value_t = 8, help_heading = "Search space")]
    hidden_min: usize,

    /// Largest hidden width the search may draw.
    #[arg(long, value_name = "N", default_value_t = 32, help_heading = "Search space")]
    hidden_max: usize,

    /// Smallest number of hidden nodes per net.
    #[arg(long, value_name = "N", default_value_t = 1, help_heading = "Search space")]
    nodes_min: usize,

    /// Largest number of hidden nodes per net.
    #[arg(long, value_name = "N", default_value_t = 3, help_heading = "Search space")]
    nodes_max: usize,

    /// Bodies a hidden node may be born with: `linear` (the historical dense layer)
    /// and `attn` (multi-head self-attention over the token axis).
    /// eli5: this is the switch the whole feature exists for — with both names here,
    /// the race itself decides whether a node looks across time.
    #[arg(
        long,
        value_name = "NAMES",
        value_delimiter = ',',
        default_value = "linear",
        help_heading = "Search space"
    )]
    body_pool: Vec<String>,

    /// Head counts an `attn` draw picks from. A count the node's width cannot split
    /// evenly (with an even slice per head) is repaired, and an odd width stays dense.
    #[arg(
        long,
        value_name = "N",
        value_delimiter = ',',
        default_value = "4",
        help_heading = "Search space"
    )]
    heads_pool: Vec<usize>,

    /// Dropout applied when building a net.
    #[arg(long, value_name = "P", default_value_t = 0.0, help_heading = "Search space")]
    dropout: f32,

    /// EMBEDDING front-end: build the Input node as a `[V, dim]` lookup table and
    /// feed it token ids instead of one-hot rows.
    /// eli5: the table stores one vector per character, so the huge
    /// `[n, T, V]` one-hot tensor never exists — the same maths, far less memory,
    /// and the only way a big vocabulary stays buildable.
    #[arg(long, value_name = "DIM", help_heading = "Search space")]
    emb: Option<usize>,

    /// Characters the champion writes after the race (greedy, one at a time).
    /// eli5: `0` turns the card off; anything else is appended to `--prompt` and
    /// printed once the race's final table is done.
    #[arg(long, value_name = "N", default_value_t = 240, help_heading = "Inference")]
    generate: usize,

    /// Text the champion continues. Its last `--seq-len` characters are the window.
    #[arg(long, value_name = "TEXT", default_value = "The ", help_heading = "Inference")]
    prompt: String,

    /// The shared engine flags (pop, resume, run dir, optimizer, precision, …).
    #[command(flatten)]
    engine: common::EngineArgs,

    /// Trainer flags (optimizer choice).
    #[command(flatten)]
    train: common::TrainerArgs,
}

impl std::ops::Deref for Cli {
    type Target = common::EngineArgs;
    fn deref(&self) -> &common::EngineArgs {
        &self.engine
    }
}

fn main() {
    let cli = <Cli as clap::Parser>::parse();
    let log_level = common::init_logging(&cli.log_level);

    // STEP 1 — data: corpus → vocabulary → cached `[n, T, V]` windows.
    // eli5: the cache is keyed by the corpus and the knobs, so a rerun is a disk
    // read; changing `T` gets a different folder instead of stale tensors.
    let spec = WindowSpec {
        seq_len: cli.seq_len,
        windows: cli.windows,
    };
    // eli5: an embedding net reads ids, a Linear Input node reads one-hot rows, so
    // the cache's input shape follows the body — the two never share a folder.
    let form = match cli.emb {
        Some(_) => InputForm::Ids,
        None => InputForm::OneHot,
    };
    let cache = match build_or_load_seq_cache_with(&cli.corpus, &cli.cache_dir, spec, form) {
        Ok(cache) => cache,
        Err(e) => common::die(format!("cannot build the sequence cache: {e}")),
    };
    let vocab_size = cache.vocab.len();
    println!(
        "Corpus: {} → {} tokens, V={}, windows {:?}{}",
        cli.corpus.display(),
        gras::load_tokens(&cache.dir).map(|t| t.len()).unwrap_or(0),
        vocab_size,
        cache.dataset.inputs.shape(),
        if cache.rebuilt { " (built)" } else { " (cached)" }
    );

    // STEP 2 — the objective: next-token log-likelihood, minimized.
    // eli5: the ranking number and the training number must be the same quantity,
    // or the race optimizes something it does not report. `NlpTrainer` already
    // carries that loss, so the example cannot pick the wrong one.
    let fitness = Fitness::minimize("token_loss", next_token_nll);
    let trainer = NlpTrainer::new().with_optimizer(cli.train.kind());

    // STEP 3 — the race, with the data's own widths: V characters in, V out.
    let builder = common::engine_config(nlp_race_config_builder(), &cli.engine, log_level)
        .set_run_name(cli.run_name.clone())
        .set_topology_min_hidden_num_nodes(cli.nodes_min)
        .set_topology_max_hidden_num_nodes(cli.nodes_max)
        .set_topology_hidden_dim_stride(1)
        .set_topology_dropout_prob(cli.dropout)
        .set_topology_input_dim(vocab_size)
        .set_topology_output_dim(vocab_size)
        .set_topology_min_outputs_per_node(cli.hidden_min)
        .set_topology_max_outputs_per_node(cli.hidden_max)
        // eli5: the fixed tables (rope rows, causal mask) are sized from `seq_len`; a
        // net built for one `T` refuses any other.
        .set_topology_seq_len(cli.seq_len)
        // eli5: with `V -> V`, input and output widths are equal, which would switch on
        // the whole-graph recurrence sweep — an extra pass nobody asked for.
        .set_topology_recur(false)
        // The BODY pool: which transform a hidden node may get. `linear` alone keeps the
        // historical nets, so a run without `--body-pool attn` reproduces what it always was.
        .set_topology_body_pool(&cli.body_pool)
        .set_topology_heads_pool(cli.heads_pool.iter().copied());
    // eli5: the embedding is a front-end, not a hidden body — it is turned on by
    // its own knob, and `input_dim` above is already the vocabulary it indexes.
    let builder = match cli.emb {
        Some(dim) => builder.set_topology_embedding_dim(dim),
        None => builder,
    };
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
    // eli5: the table above ranked nets by next-character loss. This is that number
    // made readable — the winner reads the last T characters of the prompt and
    // appends one character at a time. It runs AFTER the final table on purpose: the
    // table answers "which net won", this answers "what did it learn".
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
                let body = cfy::kv(&[
                    ("prompt".to_string(), cli.prompt.clone()),
                    ("chars".to_string(), cli.generate.to_string()),
                    ("continuation".to_string(), text.replace('\n', " ↵ ")),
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
