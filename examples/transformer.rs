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
//!
//! The same flags restrict the search to one shape of net, so the race evolves
//! only over that family (`--help` prints both recipes at the end):
//!
//! ```text
//! # Short fat nets: few nodes, wide layers, every node reads the raw input.
//! cargo run --release --example transformer -- \
//!   --hidden-min 2 --hidden-max 4 \
//!   --hidden-dim-min 96 --hidden-dim-max 160 --hidden-dim-stride 16 \
//!   --inputs-min 1 --inputs-max 2 --outputs-min 2 --outputs-max 3 \
//!   --input-reach-min 1.0 --input-reach-max 1.0
//!
//! # Long thin nets: many nodes, narrow layers, hidden nodes chained together.
//! cargo run --release --example transformer -- \
//!   --hidden-min 12 --hidden-max 20 \
//!   --hidden-dim-min 16 --hidden-dim-max 32 --hidden-dim-stride 16 \
//!   --inputs-min 1 --inputs-max 1 --outputs-min 1 --outputs-max 1 \
//!   --input-reach-min 0.0 --input-reach-max 0.1
//! ```

// eli5: the shared CLI module carries helpers the other example uses; this one
// only needs its structs. Allow the unused-fn warning instead of forking the file.
#[allow(dead_code)]
mod common;

use std::path::PathBuf;

use gras::prelude::*;
use gras::utils::cfy;
use gras::{
    InputForm, NlpTrainer, Sampling, TextPrep, TextSegmentSpec,
    build_or_load_seq_cache_with_prep, generate_text_with, next_token_accuracy,
    next_token_mean_prob, next_token_nll,
};

/// The crate's own README — real English prose, no download, no licence question.
const DEFAULT_CORPUS: &str = "README.md";

/// Where the cached text segments live. Each `T`/segment count gets its own hashed folder.
const DEFAULT_CACHE_DIR: &str = "data/attn";

/// Characters of context per segment. Also the time axis every attn table is built for — short,
/// so a clock buys many next-token judgements instead of one long one.
const DEFAULT_SEQ_LEN: usize = 16;

/// Rows cached. Segments are drawn across the corpus, not one per position — wide, so the short
/// windows cover the whole corpus rather than re-reading the same stretch of it.
const DEFAULT_TEXT_SEGMENTS: usize = 8192;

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
/// Clocks the best score may sit still before the race stops. `0` = off: a stall in the
/// ranking score is not evidence the loss stopped falling, so the race runs to `--max-steps`.
const DEFAULT_STOP_PATIENCE: usize = 0;

/// Two shapes the same flags can pin, shown at the end of `--help`.
const SHAPE_RECIPES: &str = "\
Shape recipes (restrict the race to one family of net):
  Short fat  — few nodes, wide layers, every node reads the raw input:
    cargo run --release --example transformer -- \
      --hidden-min 2 --hidden-max 4 \
      --hidden-dim-min 96 --hidden-dim-max 160 --hidden-dim-stride 16 \
      --inputs-min 1 --inputs-max 2 --outputs-min 2 --outputs-max 3 \
      --input-reach-min 1.0 --input-reach-max 1.0
  Long thin  — many nodes, narrow layers, hidden nodes chained together:
    cargo run --release --example transformer -- \
      --hidden-min 12 --hidden-max 20 \
      --hidden-dim-min 16 --hidden-dim-max 32 --hidden-dim-stride 16 \
      --inputs-min 1 --inputs-max 1 --outputs-min 1 --outputs-max 1 \
      --input-reach-min 0.0 --input-reach-max 0.1";

/// Every knob the run has; each flag carries the value this example runs with.
#[derive(clap::Parser, Debug)]
#[command(
    name = "transformer",
    about = "Language-model race over a cached corpus: every knob is a flag, each carrying the value the run uses.",
    after_help = SHAPE_RECIPES,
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
    /// run's own direction: an accuracy/soft bar the field reaches, or a loss bar it falls
    /// to. Unset = the fitness default (`0.5` for accuracy/soft, `0.0` = no loss bar).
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

    /// VOCAB PREP: fold the corpus to lower case before building the character vocabulary.
    /// ON by default: README drops from V≈92 to V≈69 with no change to the text's words.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Data"
    )]
    lowercase: bool,

    /// VOCAB PREP: replace every non-ASCII character with a space (default off). README with
    /// `--lowercase true --ascii-only true` gives V≈50.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = false,
        help_heading = "Data"
    )]
    ascii_only: bool,

    /// VOCAB PREP: drop fenced code blocks and flatten markdown markers to spaces (default off).
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = false,
        help_heading = "Data"
    )]
    strip_markdown: bool,

    /// VOCAB PREP: map characters seen fewer than N times in the prepared corpus to a space.
    /// `0` (default) keeps every character.
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Data")]
    vocab_min_count: usize,

    /// VOCAB PREP: keep only these literal characters; all others become spaces (default: keep
    /// all). For a ~30-token alphabet: --keep-chars "abcdefghijklmnopqrstuvwxyz .,"
    #[arg(long, value_name = "CHARS", help_heading = "Data")]
    keep_chars: Option<String>,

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

    /// Give every attention node a residual SwiGLU: `x + attn(x)` then
    /// `x + ffn(x + attn(x))`, inner width ~8/3·d — MiniMind's block shape.
    /// eli5: attention alone has no per-token MLP and no identity path through a
    /// node. On by default for this example; `--attn-ffn false` is the old body.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        help_heading = "Model (NLP)"
    )]
    attn_ffn: bool,

    /// Learning rate (the optimizer step size) the trainer is built with.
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

    /// What the race RANKS on: `accuracy` (next-token top-1, maximized — the default),
    /// `soft` (mean probability of the gold token, maximized — same 0–1 scale, but
    /// continuous, so nets that agree on the hit count no longer tie) or `loss`
    /// (`next_token_nll`, minimized). The other numbers are still reported in the
    /// final table's `loss (L)` column.
    #[arg(
        long,
        value_name = "KIND",
        value_parser = ["accuracy", "soft", "loss"],
        default_value = "accuracy",
        help_heading = "Train"
    )]
    fitness: String,

    /// Exponent of the inverse-frequency (STRATIFIED) token weight on the TRAINING
    /// loss: `0` = plain `next_token_nll` (the default), `0.5` = gentle correction,
    /// `1` = full inverse frequency (mean-normalised, capped at 10×). Ranking is
    /// unchanged — only the gradient a rare character pays changes.
    #[arg(
        long,
        value_name = "ALPHA",
        default_value_t = 0.0,
        help_heading = "Train"
    )]
    loss_balance: f32,

    /// CONTEXT WEIGHTING on the TRAINING next-token NLL: `0` = plain equal
    /// weight for every window position (the default); `0.5` = mild blend where
    /// later positions with more left context pay more; `1` = full linear ramp
    /// (last position = seq_len × first). Mean-normalised, so the NLL scale stays
    /// comparable. Fitness/ranking is unchanged — only the training gradient
    /// changes. Combine with `--loss-balance` if you want both weights; they
    /// multiply per position.
    #[arg(
        long,
        value_name = "BLEND",
        default_value_t = 0.0,
        help_heading = "Train"
    )]
    position_weight: f32,

    /// Named LR schedule over the run: `constant` (default), `step_decay`,
    /// `exponential`, `multistep`, `cosine`, `onecycle`, `cyclic`, `warmup`.
    /// Bare names take the crate defaults; the parameterised form is accepted too
    /// (`cosine(0.1)`, `step_decay(10,0.5)`, `warmup(50)`).
    #[arg(
        long,
        value_name = "NAME",
        default_value = "constant",
        help_heading = "Train"
    )]
    lr_schedule: String,

    /// Trainer flags (optimizer choice).
    #[command(flatten)]
    train: common::TrainerArgs,

    /// The shared engine flags (pop, resume, run dir, precision, …).
    #[command(flatten)]
    engine: common::EngineArgs,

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
        default_value_t = 2,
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
        default_value_t = 2,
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

    /// Dropout probability applied when building the run's networks. `0.1` is mild
    /// regularization; `0` turns dropout off. On a 16-token window, high dropout can hide
    /// the token the next one has to be predicted from.
    #[arg(
        long,
        value_name = "P",
        default_value_t = 0.1,
        help_heading = "Search space"
    )]
    dropout: f32,

    /// Recurrence: every hidden node whose own layer input width (the max output width of
    /// its wired sources) equals its own output width feeds its pre-activation back through
    /// its OWN layer once. With an embedding input the whole-graph sweep is off
    /// automatically; the hidden-node loops stay.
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
        help_heading = "Mutation"
    )]
    mutation_novelty_draws: usize,

    /// Characters each generation card writes (one at a time). `0` turns every
    /// card off. Otherwise cards are printed at checkpoint ticks, and after the
    /// final table the champion is shown twice: greedy (`--sample 0`) and sampled
    /// at T=1 (`--sample 1`) with the same seed, so the difference is visible.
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

    /// Decoding temperature for CHECKPOINT generation cards: `0` = greedy argmax
    /// (the default), `1` = draw from the net's own softmax, lower = sharper. The
    /// final stop cards always show both: greedy (`0`) and T=1 (`1`). Sampling
    /// shows what the loss actually trained; an argmax loop on one character is
    /// the mode of an underfit distribution.
    #[arg(
        long,
        value_name = "T",
        default_value_t = 0.0,
        help_heading = "Inference"
    )]
    sample: f32,

    /// Seed of the sampled draw, so a sampled card replays bit-for-bit.
    #[arg(
        long,
        value_name = "U64",
        default_value_t = 0x5EED,
        help_heading = "Inference"
    )]
    sample_seed: u64,
}

impl std::ops::Deref for Cli {
    type Target = common::EngineArgs;
    fn deref(&self) -> &common::EngineArgs {
        &self.engine
    }
}

/// Print the champion's continuation. `moment` names WHEN the reading was taken
/// (`at stop`, `at checkpoint 50`) so two cards in one run are not confused, and
/// `sampling` says HOW the character was picked (greedy or a softmax draw).
fn print_generation(
    moment: &str,
    net: &Network,
    vocab: &gras::Vocab,
    prompt: &str,
    chars: usize,
    seq_len: usize,
    device: Device,
    corpus: &str,
    sampling: Sampling,
) {
    match generate_text_with(net, vocab, prompt, chars, seq_len, device, sampling) {
        Ok(text) => {
            // The generated card is only useful if there is something to compare it
            // to, so the same number of characters that follow the prompt in the
            // corpus sit beside the model's continuation.
            let expected = corpus_continuation(corpus, prompt, chars);
            let body = cfy::kv(&[
                ("prompt".to_string(), prompt.to_string()),
                ("chars".to_string(), chars.to_string()),
                ("continuation".to_string(), text.replace('\n', " ↵ ")),
                ("next in corpus".to_string(), expected),
            ]);
            println!(
                "{}",
                cfy::card(
                    &format!("Generation {moment} ({})", decode_label(sampling)),
                    &body,
                    Some(if sampling.is_sampling() {
                        "the champion's own text, drawn from its softmax one character at a time"
                    } else {
                        "the champion's own text, one argmax character at a time"
                    }),
                )
            );
        }
        Err(e) => eprintln!("generation failed: {e}"),
    }
}

/// The decoding rule as a card label: `greedy`, or `sampled T=0.80`.
fn decode_label(sampling: Sampling) -> String {
    if sampling.is_sampling() {
        format!("sampled T={:.2}", sampling.temperature)
    } else {
        "greedy".to_string()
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
    // `--batch-resample` defaults ON in `common::EngineArgs`: sentence segments come from
    // random places in the corpus every clock unless `--batch-resample false` is passed.
    let cli = <Cli as clap::Parser>::parse();
    let log_level = common::init_logging(&cli.log_level);

    // STEP 1 — data: corpus → prepared text → vocabulary → cached `[n, T, V]` (or `[n, T]` ids)
    // segments. The preparation runs BEFORE the vocabulary exists, so its rules decide the
    // alphabet; the cache key hashes the prepared text. `--lowercase` is ON by default.
    let prep = TextPrep {
        lowercase: cli.lowercase,
        ascii_only: cli.ascii_only,
        strip_markdown: cli.strip_markdown,
        min_count: cli.vocab_min_count,
        keep_chars: cli.keep_chars.clone(),
    };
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
    let cache =
        match build_or_load_seq_cache_with_prep(&cli.corpus, &cli.cache_dir, spec, form, prep.clone()) {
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
    // `soft` is the same eval as `accuracy` with the coin flip replaced by the
    // gold token's probability: 0–1 like accuracy, but no `1/(batch × time)`
    // lattice — the tie-breaker accuracy cannot express.
    let fitness = match cli.fitness.as_str() {
        "loss" => Fitness::minimize("token_loss", next_token_nll),
        "soft" => Fitness::maximize("token_soft_accuracy", next_token_mean_prob),
        _ => Fitness::maximize("token_accuracy", next_token_accuracy),
    };
    let direction = fitness.direction();
    let lr_schedule = gras::trainer::LrSchedule::parse(&cli.lr_schedule).unwrap_or_else(|| {
        common::die(format!(
            "--lr-schedule {:?}: expected one of {}",
            cli.lr_schedule,
            gras::trainer::LrSchedule::NAMES.join(", ")
        ))
    });
    let trainer = NlpTrainer::new()
        .with_learning_rate(cli.lr)
        .with_grad_clip(cli.grad_clip)
        .with_batch_size(cli.batch_size)
        .with_eval_batch_size(cli.eval_batch_size)
        .with_lr_schedule(lr_schedule)
        .with_optimizer(cli.train.kind());
    // STEP 2b — optional stratified loss: the corpus's character counts become
    // per-token weights, so a character seen once is not drowned by the space.
    // The WEIGHTS are built from the whole cached token stream (the same one the
    // segments were cut from), not from a single batch.
    let position_weight = if cli.position_weight.is_finite() {
        cli.position_weight.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let trainer = if cli.loss_balance > 0.0 || position_weight > 0.0 {
        let weights = if cli.loss_balance > 0.0 {
            let tokens = gras::load_tokens(&cache.dir).unwrap_or_default();
            let mut counts = vec![0u64; vocab_size];
            for &t in &tokens {
                if let Some(c) = counts.get_mut(t) {
                    *c += 1;
                }
            }
            gras::inverse_frequency_weights(&counts, cli.loss_balance, 10.0)
        } else {
            vec![1.0f32; vocab_size]
        };
        let label = match (cli.loss_balance > 0.0, position_weight > 0.0) {
            (true, true) => format!(
                "next_token_nll_balanced{}_position{}",
                cli.loss_balance, position_weight
            ),
            (true, false) => format!("next_token_nll_balanced{}", cli.loss_balance),
            (false, true) => format!("next_token_nll_position{position_weight}"),
            (false, false) => unreachable!("the branch requires one loss weight"),
        };
        let loss: BoxedLossFn = Box::new(move |pred, y| {
            gras::next_token_weighted_nll_loss_with_position(pred, y, &weights, position_weight)
        });
        trainer.with_loss(loss, label)
    } else {
        trainer
    };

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
        // eli5: the body becomes a whole block (residual attention + gated MLP),
        // so a 92-wide node spends 2.7× more parameters per node — an A/B switch.
        .set_topology_attn_ffn(cli.attn_ffn)
        // eli5: with an embedding input, `input_dim` is the vocabulary and the output is
        // the vocabulary, so the whole-graph sweep is switched off at build; the
        // hidden-node loops this gene asks for still run.
        .set_topology_recur(cli.recur)
        // The BODY pool: which transform a hidden node may get. `attn` alone is the
        // transformer; `linear` restores the historical dense baseline.
        .set_topology_body_pool(&cli.body_pool)
        .set_topology_heads_pool(cli.heads_pool.iter().copied())
        .set_stop_custom(common::stop_bar(bar, cli.engine.stop_not_reached_by));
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

    // The SAME generation card at every checkpoint tick, not only at stop: a
    // long race can only be judged by watching what the champion writes as it
    // evolves. The vocab/prompt are cloned in, because the hook outlives them.
    if cli.generate > 0 {
        let vocab = cache.vocab.clone();
        // Prepare the prompt and the corpus with the SAME rules the vocabulary was built from,
        // so a lower-cased model sees lower-cased context and the chat card compares alike.
        let prompt = prep.prepare_prompt(&cli.prompt);
        let corpus = prep.prepare(&std::fs::read_to_string(&cli.corpus).unwrap_or_default());
        let chars = cli.generate;
        let seq_len = cli.seq_len;
        let sampling = Sampling::new(cli.sample, cli.sample_seed);
        engine.set_checkpoint_hook(move |eng, clock| {
            if let Some(net) = eng.champion_network() {
                print_generation(
                    &format!("at checkpoint {clock}"),
                    net,
                    &vocab,
                    &prompt,
                    chars,
                    seq_len,
                    eng.device(),
                    &corpus,
                    sampling,
                );
            }
        });
    }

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
        let corpus = prep.prepare(&std::fs::read_to_string(&cli.corpus).unwrap_or_default());
        let prompt = prep.prepare_prompt(&cli.prompt);
        // The final table gets both arms side by side: greedy (sample 0) and a
        // temperature-1 draw (sample 1) with the same seed, so the difference is visible.
        for (moment, temperature) in [("at stop · sample 0", 0.0), ("at stop · sample 1", 1.0)] {
            print_generation(
                moment,
                net,
                &cache.vocab,
                &prompt,
                cli.generate,
                cli.seq_len,
                engine.device(),
                &corpus,
                Sampling::new(temperature, cli.sample_seed),
            );
        }
    }
}
