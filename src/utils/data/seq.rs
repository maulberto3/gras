//! Sequence data for language modelling — vocab, token text segments, and the on-disk
//! cache the engine loads as a plain [`Dataset`].
//!
//! eli5: a language model learns from `[batch, time, vocab]` blocks of text, but
//! the engine only knows how to load `inputs.bin` + `targets.bin` from a
//! directory. This module is the bridge: it turns a text file into those two
//! tensors, once, and remembers the result under a key derived from the exact
//! settings so the next run is a disk read instead of a rebuild.
//!
//! Two ideas carry the whole file:
//!
//! 1. **One token = one character.** The vocabulary is just the sorted set of
//!    characters in the corpus, so there is no tokenizer to install, and
//!    `vocab_size` is small enough (`≈ 65`) that one-hot rows stay cheap.
//! 2. **A text segment is the unit, not a sentence.** Row `i` of the dataset is
//!    `tokens[start .. start + T]` and its target is the same slice shifted one
//!    token left — "given these T characters, what comes next at each of the T
//!    positions". That shape is what attention wants and what the tabular trainer
//!    already consumes once [`Dataset::dims`] looks at the last axis.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use flodl::tensor::Result;
use flodl::{Device, Tensor, Variable};

use crate::utils::error::DataError;
use crate::utils::tabular_data::{
    Dataset, load_dataset, load_tensor, one_hot, save_dataset, save_tensor,
};

/// Id reserved for "a character the vocabulary has never seen".
///
/// eli5: real id 0 is taken by this placeholder, so the corpus characters start
/// at 1. A model that meets a new character then predicts the placeholder
/// instead of crashing or silently shifting every id.
pub const UNK_ID: usize = 0;

/// The character a decode prints for [`UNK_ID`].
const UNK_CHAR: char = '\u{FFFD}';

// ── vocabulary ────────────────────────────────────────────────────────────

/// One token per character, built from the corpus itself.
///
/// eli5: this is the alphabet, plus an id for "not in the alphabet". Sorted
/// order (not appearance order) means the same text always yields the same ids,
/// whatever the machine or the run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vocab {
    /// The real characters, in id order — id `i + 1` is `chars[i]`.
    chars: Vec<char>,
}

impl Vocab {
    /// Build from raw text: every distinct character becomes one token.
    pub fn from_text(text: &str) -> Vocab {
        // eli5: a sorted set, so ids depend on which characters exist and not
        // on which one the corpus happens to show first.
        let chars: BTreeSet<char> = text.chars().collect();
        Vocab {
            chars: chars.into_iter().collect(),
        }
    }

    /// Rebuild from the saved character list (the `vocab.json` load path).
    pub fn from_chars(chars: Vec<char>) -> Vocab {
        Vocab { chars }
    }

    /// Number of ids the model must predict, placeholder included.
    pub fn len(&self) -> usize {
        self.chars.len() + 1
    }

    /// True when the corpus had no characters at all (only the placeholder).
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// The real characters in id order.
    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    /// Text → ids. Unknown characters become [`UNK_ID`] rather than an error:
    /// a corpus always has one more byte than the vocab you froze.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .map(|c| {
                self.chars
                    .binary_search(&c)
                    .map(|i| i + 1)
                    .unwrap_or(UNK_ID)
            })
            .collect()
    }

    /// Ids → text. The placeholder prints as `�` so a round-trip on a corpus
    /// with an unseen character is visibly lossy, not silently wrong.
    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&id| match id {
                0 => UNK_CHAR,
                i => self.chars.get(i - 1).copied().unwrap_or(UNK_CHAR),
            })
            .collect()
    }

    /// `vocab.json` — a JSON array of one-character strings, in id order.
    pub fn to_json(&self) -> std::result::Result<String, serde_json::Error> {
        let as_strings: Vec<String> = self.chars.iter().map(|c| c.to_string()).collect();
        serde_json::to_string_pretty(&as_strings)
    }

    /// Read the saved character list back.
    pub fn from_json(json: &str) -> std::result::Result<Vocab, serde_json::Error> {
        let as_strings: Vec<String> = serde_json::from_str(json)?;
        // eli5: a "character" entry that is not exactly one char means the file
        // was edited by hand into something we cannot encode with.
        let chars = as_strings
            .into_iter()
            .filter_map(|s| {
                let mut it = s.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => Some(c),
                    _ => None,
                }
            })
            .collect();
        Ok(Vocab { chars })
    }
}

// ── text preparation ──────────────────────────────────────────────────────

/// Text preparation applied BEFORE the character vocabulary is built.
///
/// eli5: the vocabulary is every distinct character the prepared text uses. These switches
/// shrink it on purpose — fold case, drop non-ASCII, flatten markdown, map rare characters
/// to space, or keep a fixed alphabet — so a model has fewer classes to learn on a small
/// machine. The crate default is the identity, so existing caches and runs replay bit for bit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextPrep {
    /// Fold every character to lower case before the vocabulary is built.
    pub lowercase: bool,
    /// Replace every non-ASCII character with a space.
    pub ascii_only: bool,
    /// Drop fenced code blocks and flatten markdown markers (# * _ [ ] ( ) > | and backticks) to spaces.
    pub strip_markdown: bool,
    /// Replace every character seen fewer than this many times in the prepared corpus with a
    /// space (`0` or `1` = keep every character).
    pub min_count: usize,
    /// Keep only the characters in this literal set; every other character becomes a space.
    /// `None` = keep every character. Example: `Some("abcdefghijklmnopqrstuvwxyz .,".to_string())`.
    pub keep_chars: Option<String>,
}

impl TextPrep {
    /// Prepare raw corpus text for vocabulary building and tokenisation.
    pub fn prepare(&self, text: &str) -> String {
        self.prepare_inner(text, true)
    }

    /// Prepare text fed through an existing vocabulary (a generation prompt): run the same
    /// character rules, but skip the corpus-frequency cutoff so the prompt is not rewritten by
    /// its own character counts. A character missing from the prepared vocabulary still encodes
    /// as `UNK_ID`.
    pub fn prepare_prompt(&self, text: &str) -> String {
        self.prepare_inner(text, false)
    }

    fn prepare_inner(&self, text: &str, apply_min_count: bool) -> String {
        // Order: markdown -> lower case -> ASCII/keep set -> rare-char cutoff. The same order
        // runs for the corpus and a prompt, so the prompt meets the alphabet it was trained on.
        let mut out = if self.strip_markdown {
            strip_markdown(text)
        } else {
            text.to_string()
        };
        if self.lowercase {
            out = out.chars().flat_map(char::to_lowercase).collect();
        }
        if self.ascii_only || self.keep_chars.is_some() {
            out = out
                .chars()
                .map(|c| {
                    if self.ascii_only && !c.is_ascii() {
                        ' '
                    } else if let Some(keep) = &self.keep_chars {
                        if keep.contains(c) { c } else { ' ' }
                    } else {
                        c
                    }
                })
                .collect();
        }
        if apply_min_count && self.min_count > 1 {
            let mut counts: HashMap<char, usize> = HashMap::new();
            for c in out.chars() {
                *counts.entry(c).or_insert(0) += 1;
            }
            out = out
                .chars()
                .map(|c| {
                    if counts.get(&c).copied().unwrap_or(0) < self.min_count {
                        ' '
                    } else {
                        c
                    }
                })
                .collect();
        }
        out
    }
}

/// Flatten markdown to plain prose: drop fenced code blocks, replace marker characters with
/// spaces. Deterministic and allocation-light; no markdown parser needed.
fn strip_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_fence = false;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            if !in_fence && !out.is_empty() && !out.ends_with('\n') {
                out.push('\n');
            }
            continue;
        }
        if in_fence {
            continue;
        }
        for c in line.chars() {
            if matches!(c, '#' | '*' | '_' | '`' | '[' | ']' | '(' | ')' | '>' | '|') {
                out.push(' ');
            } else {
                out.push(c);
            }
        }
    }
    out
}

// ── text segments ─────────────────────────────────────────────────────────

/// How many text segments to cut and how long each one is.
///
/// eli5: `seq_len` is the context the model reads; `text_segments` is how many
/// rows we show it. Segments are *drawn* across the corpus rather than one per
/// position, or a 1 MB corpus would expand into gigabytes of one-hot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextSegmentSpec {
    /// Tokens per text segment `T`.
    pub seq_len: usize,
    /// Rows to cut `n`.
    pub text_segments: usize,
}

impl TextSegmentSpec {
    /// Gap between consecutive segment starts — at least one token, so no two
    /// rows are the same segment.
    ///
    /// eli5: spread `text_segments` across the corpus. A short corpus gets
    /// stride 1 (overlapping segments), a long one skips ahead.
    pub fn stride(&self, token_count: usize) -> usize {
        (token_count / self.text_segments.max(1)).max(1)
    }
}

/// Which shape a cached INPUT takes.
///
/// eli5: the same text segments can be handed to the net two ways — as one-hot rows for
/// a `Linear` Input node, or as plain token ids for an embedding table. Only the
/// input changes; targets are ids either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputForm {
    /// `[n, T, V]`, one float per token in the vocabulary.
    OneHot,
    /// `[n, T]` `Int64` token ids — one number per position.
    Ids,
}

impl InputForm {
    /// The tag `meta.json` records, so a cache says which shape it holds.
    pub fn tag(self) -> &'static str {
        match self {
            InputForm::OneHot => "one_hot",
            InputForm::Ids => "ids",
        }
    }
}

/// Cut a token stream into one-hot `[n, T, V]` text segments, targets shifted
/// one token ahead.
///
/// eli5: each row is "these T characters" and the answer is "these same T
/// characters, each replaced by the one that follows it". The last token of the
/// corpus has no follower, so the final segment stops one short.
pub fn text_segments(
    tokens: &[usize],
    vocab_size: usize,
    spec: TextSegmentSpec,
) -> Result<Dataset> {
    text_segments_with(tokens, vocab_size, spec, InputForm::OneHot)
}

/// [`text_segments`], with the input shape chosen by the caller.
pub fn text_segments_with(
    tokens: &[usize],
    vocab_size: usize,
    spec: TextSegmentSpec,
    form: InputForm,
) -> Result<Dataset> {
    if spec.seq_len == 0 {
        return Err(DataError::Csv("text-segment seq_len must be at least 1".into()).into());
    }
    if spec.text_segments == 0 {
        return Err(DataError::Csv("text-segment count must be at least 1".into()).into());
    }
    if vocab_size == UNK_ID {
        return Err(DataError::Csv("vocabulary is empty (no ids to predict)".into()).into());
    }
    // eli5: every segment needs its own T tokens PLUS the one token the last
    // position predicts, so the corpus must be at least T + 1 long.
    if tokens.len() < spec.seq_len + 1 {
        return Err(DataError::Csv(format!(
            "corpus has {} tokens, a T={} text segment needs at least {}",
            tokens.len(),
            spec.seq_len,
            spec.seq_len + 1
        ))
        .into());
    }

    let stride = spec.stride(tokens.len());
    let last_start = tokens.len() - spec.seq_len - 1;
    // eli5: never claim more rows than the stride can actually reach; a corpus
    // shorter than `text_segments × stride` yields fewer rows instead of repeats.
    let n = spec.text_segments.min(last_start / stride + 1);

    let mut inputs = Vec::with_capacity(n * spec.seq_len);
    let mut targets = Vec::with_capacity(n * spec.seq_len);
    for w in 0..n {
        let start = w * stride;
        inputs.extend_from_slice(&tokens[start..start + spec.seq_len]);
        targets.extend_from_slice(&tokens[start + 1..start + spec.seq_len + 1]);
    }

    // eli5: a one-hot INPUT is `[n, T, V]` — one float per token in the vocabulary
    // — for a `Linear` Input node. An ID input is `[n, T]` (Int64): the embedding
    // table does the lookup, so the huge rectangular tensor never exists. The
    // TARGET is ids either way: one number per position.
    let x = match form {
        InputForm::OneHot => {
            let shape = [n as i64, spec.seq_len as i64, vocab_size as i64];
            one_hot(&inputs, vocab_size, Device::CPU)?.reshape(&shape)?
        }
        InputForm::Ids => {
            let ids: Vec<i64> = inputs.iter().map(|&t| t as i64).collect();
            Tensor::from_i64(&ids, &[n as i64, spec.seq_len as i64], Device::CPU)?
        }
    };
    let ids: Vec<i64> = targets.iter().map(|&t| t as i64).collect();
    let y = Tensor::from_i64(&ids, &[n as i64, spec.seq_len as i64], Device::CPU)?;
    Dataset::from_tensors(x, y)
}

// ── the cache ─────────────────────────────────────────────────────────────

/// A loaded cache directory: the tensors plus the alphabet they were made with.
#[derive(Clone, Debug)]
pub struct SeqCache {
    /// The directory the tensors came from — pass this to the engine as `data_dir`.
    pub dir: PathBuf,
    /// The vocabulary needed to read predictions back as text.
    pub vocab: Vocab,
    /// `inputs [n, T, V]` / `targets [n, T, V]`.
    pub dataset: Dataset,
    /// True when this call built the cache instead of reading it.
    pub rebuilt: bool,
}

/// `meta.json` — the freshness check, not documentation.
///
/// eli5: this file is how the next run knows the cache on disk was built with
/// the settings it is asking for. A mismatch is a rebuild; a match without
/// reading this file would be a guess.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct CacheMeta {
    /// Hash of the exact corpus text — edit one character and the key moves.
    corpus_hash: String,
    /// Tokens per text segment.
    seq_len: usize,
    /// Rows requested (the file may hold fewer if the corpus is short).
    /// `windows` is the pre-rename key, accepted so old caches are reused.
    #[serde(alias = "windows")]
    text_segments: usize,
    /// Gap between text-segment starts.
    stride: usize,
    /// Ids the tensors one-hot over (placeholder included).
    vocab_size: usize,
    /// Rows actually written.
    rows: usize,
    /// What `targets.bin` holds: `"ids"` today, `"one_hot"` in older caches.
    /// eli5: a cache from before this change must be rebuilt, not misread.
    targets: String,
    /// What `inputs.bin` holds: `"one_hot"` (the default, and every old cache) or
    /// `"ids"` for an embedding front-end.
    #[serde(default = "default_input_form")]
    inputs: String,
}

/// Older caches predate the field and always held a one-hot input.
fn default_input_form() -> String {
    InputForm::OneHot.tag().to_string()
}

/// Written into every cache made by this version.
const TARGET_FORMAT: &str = "ids";

/// The cache directory name: `xxh3(corpus ‖ T ‖ n ‖ stride)`, 16 hex chars.
///
/// eli5: same corpus and same knobs land in the same folder; change any one of
/// them and the folder name changes, so stale data can never be read by mistake.
pub fn cache_key(corpus: &str, spec: TextSegmentSpec, stride: usize) -> String {
    cache_key_for(corpus, spec, stride, InputForm::OneHot)
}

/// [`cache_key`], with the input shape as part of the identity.
pub fn cache_key_for(
    corpus: &str,
    spec: TextSegmentSpec,
    stride: usize,
    form: InputForm,
) -> String {
    let mut bytes = Vec::with_capacity(corpus.len() + 32);
    bytes.extend_from_slice(corpus.as_bytes());
    // eli5: the target format is part of the key, so switching one-hot → ids
    // cannot silently load yesterday's folder. So is the INPUT format: the same
    // corpus cut into one-hot rows and into ids must never share a folder.
    bytes.extend_from_slice(TARGET_FORMAT.as_bytes());
    bytes.extend_from_slice(form.tag().as_bytes());
    for v in [spec.seq_len, spec.text_segments, stride] {
        bytes.extend_from_slice(&(v as u64).to_le_bytes());
    }
    format!("{:016x}", xxhash_rust::xxh3::xxh3_64(&bytes))
}

/// Build the cache for `corpus` under `root`, or load it when it is already
/// there and still matches the requested settings.
///
/// eli5: read the text, derive the key, look in `root/<key>/`. If the folder has
/// a `meta.json` that matches what we are asking for, load it; otherwise build
/// it and leave it for next time.
pub fn build_or_load(corpus: &Path, root: &Path, spec: TextSegmentSpec) -> Result<SeqCache> {
    build_or_load_with(corpus, root, spec, InputForm::OneHot)
}

/// [`build_or_load`], with the input shape chosen by the caller.
pub fn build_or_load_with(
    corpus: &Path,
    root: &Path,
    spec: TextSegmentSpec,
    form: InputForm,
) -> Result<SeqCache> {
    build_or_load_with_prep(corpus, root, spec, form, TextPrep::default())
}

/// [`build_or_load_with`], with [`TextPrep`] applied before the vocabulary is built.
///
/// The cache key hashes the PREPARED text, so two preparations that change the characters
/// land in their own folders and never share stale tokens or a vocabulary.
pub fn build_or_load_with_prep(
    corpus: &Path,
    root: &Path,
    spec: TextSegmentSpec,
    form: InputForm,
    prep: TextPrep,
) -> Result<SeqCache> {
    let raw = fs::read_to_string(corpus).map_err(|source| DataError::Io {
        path: corpus.display().to_string(),
        source,
    })?;
    let text = prep.prepare(&raw);
    let vocab = Vocab::from_text(&text);
    let tokens = vocab.encode(&text);
    let stride = spec.stride(tokens.len());
    let key = cache_key_for(&text, spec, stride, form);
    let dir = root.join(&key);

    let wanted = CacheMeta {
        corpus_hash: key.clone(),
        seq_len: spec.seq_len,
        text_segments: spec.text_segments,
        stride,
        vocab_size: vocab.len(),
        // eli5: `0` = "not built yet", filled in after the cut so the check can
        // also catch a truncated file set.
        rows: 0,
        targets: TARGET_FORMAT.to_string(),
        inputs: form.tag().to_string(),
    };

    if let Some(meta) = read_meta(&dir) {
        // eli5: saturating, because a corpus shorter than one text segment must reach
        // the build path and its loud error — not panic on subtraction here.
        let rows = tokens.len().saturating_sub(spec.seq_len).div_ceil(stride);
        let expected = CacheMeta {
            rows: spec.text_segments.min(rows),
            ..wanted.clone()
        };
        if meta == expected {
            let dataset = load_dataset(&dir)?;
            let saved_vocab = load_vocab(&dir)?;
            return Ok(SeqCache {
                dir,
                vocab: saved_vocab,
                dataset,
                rebuilt: false,
            });
        }
    }

    let dataset = text_segments_with(&tokens, vocab.len(), spec, form)?;
    fs::create_dir_all(&dir).map_err(|source| DataError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    save_dataset(&dir, &dataset)?;
    // eli5: the token stream is stored too, so `vocab.json` + `tokens.bin` can
    // rebuild the text segments by hand and explain any row without re-reading the
    // corpus.
    let token_ids: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
    let tokens_tensor = Tensor::from_i64(&token_ids, &[token_ids.len() as i64], Device::CPU)?;
    save_tensor(&dir.join("tokens.bin"), &tokens_tensor)?;
    fs::write(
        dir.join("vocab.json"),
        vocab
            .to_json()
            .map_err(|e| DataError::Json(format!("vocab.json: {e}")))?,
    )
    .map_err(|source| DataError::Io {
        path: dir.join("vocab.json").display().to_string(),
        source,
    })?;

    let meta = CacheMeta {
        rows: dataset.len(),
        ..wanted
    };
    let meta_json = serde_json::to_string_pretty(&meta)
        .map_err(|e| DataError::Json(format!("meta.json: {e}")))?;
    fs::write(dir.join("meta.json"), meta_json).map_err(|source| DataError::Io {
        path: dir.join("meta.json").display().to_string(),
        source,
    })?;

    Ok(SeqCache {
        dir,
        vocab,
        dataset,
        rebuilt: true,
    })
}

// ── generation ────────────────────────────────────────────────────────────

/// How a generation card picks its next character.
///
/// eli5: greedy asks the net for its single best guess; sampling asks it to DRAW from
/// the distribution it was trained on. A card wants both readings: greedy shows the
/// mode (and a net that has learned nothing loops on it), sampling shows the shape
/// around it — which is what the cross-entropy actually scored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// `0` = greedy argmax. Above zero, draws from `softmax(logits / temperature)`.
    pub temperature: f32,
    /// Seed of the draw, so a sampled card replays bit-for-bit.
    pub seed: u64,
}

impl Sampling {
    /// The historical behaviour: argmax at every step.
    pub const GREEDY: Sampling = Sampling {
        temperature: 0.0,
        seed: 0,
    };

    /// A temperature-sampled draw with its own seed.
    pub fn new(temperature: f32, seed: u64) -> Self {
        Self {
            temperature: temperature.max(0.0),
            seed,
        }
    }

    /// `true` when the draw is stochastic (temperature above zero).
    pub fn is_sampling(&self) -> bool {
        self.temperature > 0.0
    }
}

/// Greedy generation: play a trained net forward, one character at a time.
///
/// eli5: training asked "given these T characters, what comes next?". This asks the
/// same question of the TRAINED net, takes its best answer, appends it, and slides
/// the window — so the result is the net's own continuation of the prompt.
///
/// Greedy (argmax) is the default; [`generate_text_with`] takes a [`Sampling`] when a
/// card should draw from the net's softmax instead of collapsing it to one character.
///
/// The window is always exactly `seq_len` wide, because the net was built for one `T`
/// and refuses any other: a shorter prompt is padded on the LEFT with [`UNK_ID`], and
/// only the last `seq_len` ids survive once the prompt is longer.
pub fn generate_text(
    net: &crate::graph::network::Network,
    vocab: &Vocab,
    prompt: &str,
    steps: usize,
    seq_len: usize,
    device: Device,
) -> Result<String> {
    generate_text_with(net, vocab, prompt, steps, seq_len, device, Sampling::GREEDY)
}

/// [`generate_text`] with a decoding rule: `Sampling::GREEDY` is the argmax loop, a
/// positive temperature draws each next id from the net's own softmax.
///
/// eli5: the training loss is `-log p(the character that came next)`, so the net learned
/// a DISTRIBUTION, not a single answer. Argmax shows only its peak; sampling shows what
/// the loss actually built, and stops an underfit net from repeating one character.
pub fn generate_text_with(
    net: &crate::graph::network::Network,
    vocab: &Vocab,
    prompt: &str,
    steps: usize,
    seq_len: usize,
    device: Device,
    sampling: Sampling,
) -> Result<String> {
    use flodl::nn::Module;
    let classes = vocab.len();
    let mut ids = vocab.encode(prompt);
    let mut out = String::new();
    // Seeded once per card, so the same run seed prints the same text.
    let mut rng = fastrand::Rng::with_seed(sampling.seed);
    for _ in 0..steps {
        // Window = the last `seq_len` ids, left-padded with the placeholder.
        let window: Vec<usize> = if ids.len() >= seq_len {
            ids[ids.len() - seq_len..].to_vec()
        } else {
            let mut padded = vec![UNK_ID; seq_len - ids.len()];
            padded.extend_from_slice(&ids);
            padded
        };
        // The Input node decides the shape: an embedding table wants ids
        // `[1, T]`, a plain Linear wants the one-hot `[1, T, V]`.
        let x = if net.input_is_embedding() {
            let ids: Vec<i64> = window.iter().map(|&i| i as i64).collect();
            Variable::new(Tensor::from_i64(&ids, &[1, seq_len as i64], device)?, false)
        } else {
            let mut flat = vec![0.0f32; seq_len * classes];
            for (t, &id) in window.iter().enumerate() {
                flat[t * classes + id] = 1.0;
            }
            Variable::new(
                Tensor::from_f32(&flat, &[1, seq_len as i64, classes as i64], device)?,
                false,
            )
        };
        let y = net.forward(&x)?;
        let logits = y.data().to_f32_vec()?;
        // The LAST time step is the prediction for the character AFTER the window.
        let last = &logits[(seq_len - 1) * classes..seq_len * classes];
        let pick = if sampling.is_sampling() {
            draw_from_softmax(last, sampling.temperature, &mut rng)
        } else {
            argmax_id(last)
        };
        ids.push(pick);
        out.push_str(&vocab.decode(&[pick]));
    }
    Ok(out)
}

/// The highest-scoring id of a logits row; the first maximum wins, so ties are stable.
fn argmax_id(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(UNK_ID)
}

/// Draw one id from `softmax(row / temperature)`.
///
/// eli5: exponentiate the row (shifted by its max so nothing overflows), turn the
/// totals into probabilities, then pick one with a uniform draw — the standard
/// temperature sampler. A row that is all `-inf`, NaN or zero-mass is not sampler-able,
/// so it falls back to argmax instead of panicking.
fn draw_from_softmax(row: &[f32], temperature: f32, rng: &mut fastrand::Rng) -> usize {
    let inv = 1.0 / temperature;
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return argmax_id(row);
    }
    let weights: Vec<f32> = row.iter().map(|v| ((v - max) * inv).exp()).collect();
    let total: f32 = weights.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        return argmax_id(row);
    }
    let mut r = rng.f32() * total;
    for (i, w) in weights.iter().enumerate() {
        r -= *w;
        if r <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// Read `meta.json`, or `None` when the directory has none (first run, or a
/// half-written cache from a killed process).
fn read_meta(dir: &Path) -> Option<CacheMeta> {
    let json = fs::read_to_string(dir.join("meta.json")).ok()?;
    serde_json::from_str(&json).ok()
}

/// Read `vocab.json` — the alphabet the cached tensors were one-hot over.
fn load_vocab(dir: &Path) -> Result<Vocab> {
    let json = fs::read_to_string(dir.join("vocab.json")).map_err(|source| DataError::Io {
        path: dir.join("vocab.json").display().to_string(),
        source,
    })?;
    Vocab::from_json(&json).map_err(|e| DataError::Json(format!("vocab.json: {e}")).into())
}

/// Load a cache directory without touching the corpus — the engine-side read
/// path when the text is already gone.
pub fn load_cache(dir: &Path) -> Result<SeqCache> {
    Ok(SeqCache {
        vocab: load_vocab(dir)?,
        dataset: load_dataset(dir)?,
        dir: dir.to_path_buf(),
        rebuilt: false,
    })
}

/// The cached token stream as ids (`tokens.bin`), for inspection and sampling.
pub fn load_tokens(dir: &Path) -> Result<Vec<usize>> {
    let t = load_tensor(&dir.join("tokens.bin"))?;
    Ok(t.to_i64_vec()?.into_iter().map(|v| v as usize).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("gras_seq_test_{}", fastrand::u64(..)))
    }

    /// The alphabet is sorted, the placeholder exists, and ids survive a
    /// round-trip — the three things every later prediction is read through.
    #[test]
    fn vocab_roundtrips_and_reserves_zero_for_unknown() {
        let vocab = Vocab::from_text("cab");
        assert_eq!(vocab.chars(), &['a', 'b', 'c']);
        assert_eq!(vocab.len(), 4);
        assert_eq!(vocab.encode("cab"), vec![3, 1, 2]);
        assert_eq!(vocab.decode(&[3, 1, 2]), "cab");
        // eli5: an unseen character is not an error, it is the placeholder.
        assert_eq!(vocab.encode("z"), vec![UNK_ID]);
        assert_eq!(vocab.decode(&[UNK_ID]), UNK_CHAR.to_string());
    }

    /// `vocab.json` is the reload path: same ids, same text, no corpus needed.
    #[test]
    fn vocab_json_roundtrips() {
        let vocab = Vocab::from_text("hello, world");
        let reloaded = Vocab::from_json(&vocab.to_json().unwrap()).unwrap();
        assert_eq!(reloaded, vocab);
        assert_eq!(reloaded.encode("hello"), vocab.encode("hello"));
    }

    /// Each row is a text segment, each target is that segment shifted by one, and a
    /// mismatched shape is impossible because both come from the same slice.
    #[test]
    fn text_segments_shift_the_target_one_token() {
        // eli5: corpus "abcdef", T=3. The stride is 3, so only one segment fits
        // (a second would run past the end), and it reads abc with answer bcd.
        let vocab = Vocab::from_text("abcdef");
        let tokens = vocab.encode("abcdef");
        let ds = text_segments(
            &tokens,
            vocab.len(),
            TextSegmentSpec {
                seq_len: 3,
                text_segments: 2,
            },
        )
        .unwrap();
        assert_eq!(
            ds.inputs.shape(),
            &[1, 3, 7],
            "input is still one-hot [n, T, V]"
        );
        assert_eq!(
            ds.targets.shape(),
            &[1, 3],
            "target is the answer's id [n, T]"
        );

        // eli5: read one-hot rows back as ids — every row has exactly one 1.0.
        let ids = |t: &Tensor| -> Vec<usize> {
            let classes = t.shape()[2] as usize;
            let flat = t.to_f32_vec().unwrap();
            flat.chunks_exact(classes)
                .map(|row| row.iter().position(|&v| v == 1.0).expect("one-hot row"))
                .collect()
        };
        // eli5: targets are already ids, so no decoding table is needed.
        let targets: Vec<usize> = ds
            .targets
            .to_i64_vec()
            .unwrap()
            .into_iter()
            .map(|v| v as usize)
            .collect();
        assert_eq!(vocab.decode(&ids(&ds.inputs)), "abc");
        assert_eq!(vocab.decode(&targets), "bcd");
    }

    /// The ids form is the SAME segments with no one-hot at all: `[n, T]` Int64, so
    /// an embedding table reads it directly.
    #[test]
    fn id_text_segments_are_flat_ids_not_one_hot() {
        let tokens = vec![1, 2, 3, 4, 5, 6, 7];
        let ds = text_segments_with(
            &tokens,
            8,
            TextSegmentSpec {
                seq_len: 3,
                text_segments: 2,
            },
            InputForm::Ids,
        )
        .unwrap();
        assert!(ds.inputs_are_ids());
        assert_eq!(
            ds.inputs.shape(),
            &[2, 3],
            "[segments, time] — no vocab axis"
        );
        assert_eq!(ds.inputs.to_i64_vec().unwrap(), vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(ds.targets.shape(), &[2, 3]);
    }

    /// Two input forms never share a cache folder, and reloading the ids form keeps
    /// its dtype and shape (a round-trip through f32 would destroy both).
    #[test]
    fn the_id_cache_roundtrips_and_never_mixes_with_one_hot() {
        let root = temp_dir();
        let corpus = root.join("corpus.txt");
        fs::create_dir_all(&root).unwrap();
        fs::write(&corpus, "abcabcabcabcabcabcabc").unwrap();
        let spec = TextSegmentSpec {
            seq_len: 3,
            text_segments: 4,
        };
        let ids = build_or_load_with(&corpus, &root, spec, InputForm::Ids).unwrap();
        assert!(ids.rebuilt);
        assert_eq!(ids.dataset.inputs.shape(), &[4, 3]);
        assert!(ids.dataset.inputs_are_ids());

        let again = build_or_load_with(&corpus, &root, spec, InputForm::Ids).unwrap();
        assert!(!again.rebuilt, "the ids cache is reusable");
        assert!(again.dataset.inputs_are_ids());

        let one_hot = build_or_load(&corpus, &root, spec).unwrap();
        assert_ne!(one_hot.dir, ids.dir, "the two forms need separate folders");
        assert_eq!(one_hot.dataset.inputs.shape(), &[4, 3, 4]);
        let _ = fs::remove_dir_all(&root);
    }

    /// A corpus that cannot fill a text segment is a loud error, not an empty dataset.
    #[test]
    fn too_short_a_corpus_is_an_error() {
        let vocab = Vocab::from_text("ab");
        let tokens = vocab.encode("ab");
        let err = text_segments(
            &tokens,
            vocab.len(),
            TextSegmentSpec {
                seq_len: 2,
                text_segments: 1,
            },
        );
        assert!(err.is_err(), "T=2 on 2 tokens has no follower to predict");
    }

    /// First call builds, second call reads — and the bytes on disk are the same
    /// tensors either way, which is the property the engine actually relies on.
    #[test]
    fn cache_builds_once_then_reloads() {
        let root = temp_dir();
        let corpus = root.join("corpus.txt");
        fs::create_dir_all(&root).unwrap();
        fs::write(&corpus, "the quick brown fox jumps over the lazy dog").unwrap();
        let spec = TextSegmentSpec {
            seq_len: 4,
            text_segments: 6,
        };

        let first = build_or_load(&corpus, &root.join("attn"), spec).unwrap();
        assert!(first.rebuilt, "the first call has to build");
        let second = build_or_load(&corpus, &root.join("attn"), spec).unwrap();
        assert!(!second.rebuilt, "the second call must read, not rebuild");
        assert_eq!(first.dir, second.dir);
        assert_eq!(
            first.dataset.inputs.to_f32_vec().unwrap(),
            second.dataset.inputs.to_f32_vec().unwrap()
        );
        assert_eq!(first.vocab, second.vocab);

        // eli5: a different context is a different folder — never a stale read.
        let other = build_or_load(
            &corpus,
            &root.join("attn"),
            TextSegmentSpec {
                seq_len: 8,
                text_segments: 6,
            },
        )
        .unwrap();
        assert!(other.rebuilt);
        assert_ne!(other.dir, first.dir);

        let _ = fs::remove_dir_all(&root);
    }

    /// A `meta.json` that disagrees with the request is a rebuild, even when the
    /// directory name happens to match.
    #[test]
    fn stale_meta_is_rebuilt_not_trusted() {
        let root = temp_dir();
        let corpus = root.join("corpus.txt");
        fs::create_dir_all(&root).unwrap();
        fs::write(&corpus, "abcabcabcabcabcabcabc").unwrap();
        let spec = TextSegmentSpec {
            seq_len: 3,
            text_segments: 4,
        };
        let first = build_or_load(&corpus, &root.join("attn"), spec).unwrap();
        assert!(first.rebuilt);

        fs::write(
            first.dir.join("meta.json"),
            serde_json::to_string(&CacheMeta {
                corpus_hash: "forged".into(),
                seq_len: spec.seq_len,
                text_segments: spec.text_segments,
                stride: 1,
                vocab_size: first.vocab.len(),
                rows: first.dataset.len(),
                targets: TARGET_FORMAT.to_string(),
                inputs: InputForm::OneHot.tag().to_string(),
            })
            .unwrap(),
        )
        .unwrap();

        let again = build_or_load(&corpus, &root.join("attn"), spec).unwrap();
        assert!(again.rebuilt, "a forged meta must trigger a rebuild");
        let _ = fs::remove_dir_all(&root);
    }

    /// Text preparation shrinks the alphabet deterministically, and a prompt keeps its own
    /// characters (the corpus frequency cutoff is not applied twice).
    #[test]
    fn text_prep_shrinks_the_vocabulary() {
        let lower = TextPrep {
            lowercase: true,
            ..TextPrep::default()
        };
        assert_eq!(lower.prepare("Hello, World!\r\n"), "hello, world!\r\n");

        let ascii = TextPrep {
            lowercase: true,
            ascii_only: true,
            ..TextPrep::default()
        };
        assert_eq!(ascii.prepare("café — ok"), "caf    ok");

        let keep = TextPrep {
            lowercase: true,
            keep_chars: Some("abcdefghijklmnopqrstuvwxyz .,".to_string()),
            ..TextPrep::default()
        };
        assert_eq!(keep.prepare("Hi, there!"), "hi, there ");

        let rare = TextPrep {
            min_count: 2,
            ..TextPrep::default()
        };
        assert_eq!(rare.prepare("aab c"), "aa   ");
        assert_eq!(rare.prepare_prompt("aab"), "aab");

        let md = TextPrep {
            strip_markdown: true,
            ..TextPrep::default()
        };
        let flat = md.prepare("# Title *x*\n```\ncode\n```\nend\n");
        assert!(!flat.contains("code"));
        assert!(flat.contains("Title"));
        assert!(flat.contains("end"));
        assert!(!flat.contains('#') && !flat.contains('*'));
    }

    /// A prepared corpus has its own cache folder and reloads from it; the raw cache keeps
    /// the old characters and stays untouched.
    #[test]
    fn prepared_corpus_builds_its_own_cache_folder() {
        let root = temp_dir();
        let corpus = root.join("corpus.txt");
        fs::create_dir_all(&root).unwrap();
        fs::write(&corpus, "Abc ABC abc").unwrap();
        let spec = TextSegmentSpec {
            seq_len: 3,
            text_segments: 2,
        };
        let raw = build_or_load(&corpus, &root, spec).unwrap();
        let lower = TextPrep {
            lowercase: true,
            ..TextPrep::default()
        };
        let prepared =
            build_or_load_with_prep(&corpus, &root, spec, InputForm::OneHot, lower.clone())
                .unwrap();
        assert!(prepared.rebuilt);
        assert_ne!(raw.dir, prepared.dir);
        assert!(prepared.vocab.len() < raw.vocab.len());
        assert!(
            prepared
                .vocab
                .chars()
                .iter()
                .all(|c| !c.is_ascii_uppercase())
        );

        let again =
            build_or_load_with_prep(&corpus, &root, spec, InputForm::OneHot, lower).unwrap();
        assert!(!again.rebuilt, "the prepared cache is reusable");
        assert_eq!(again.dir, prepared.dir);
        let _ = fs::remove_dir_all(&root);
    }

    /// Generation is GREEDY, so two runs on the same weights and prompt must agree
    /// character for character — that is the whole determinism claim the card makes.
    /// The window is also always exactly `T` wide: a shorter prompt is padded, and a
    /// longer one keeps only its tail, or the net (built for one `T`) would refuse it.
    #[test]
    fn generation_is_deterministic_and_always_feeds_a_full_window() {
        use crate::graph::network::Network;
        use crate::graph::node::Node;
        use crate::graph::topology::{Connection, Port, Topology, TopologyOptions};

        let vocab = Vocab::from_text("abc");
        let mut g = Topology::new(
            1,
            Some(TopologyOptions {
                attn_ffn: false,
                input_dim: Some(vocab.len()),
                output_dim: Some(vocab.len()),
                dropout_prob: 0.0,
                ..Default::default()
            }),
        );
        g.nodes.push(Node::new_input(0, 1));
        g.nodes.push(Node::new_hidden(1, 1, 1));
        g.nodes.push(Node::new_output(2, 1, 1));
        g.nodes[0].hidden_dim = Some(vocab.len());
        g.nodes[1].hidden_dim = Some(vocab.len());
        g.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        g.finalize();
        let net = Network::build(&g, Device::CPU).expect("a linear genome builds");

        // A prompt LONGER than the window still runs: only the last 4 ids survive.
        let first = generate_text(&net, &vocab, "abcabcabc", 6, 4, Device::CPU).unwrap();
        assert_eq!(first.chars().count(), 6, "one character per step");
        let second = generate_text(&net, &vocab, "abcabcabc", 6, 4, Device::CPU).unwrap();
        assert_eq!(first, second, "greedy decoding is deterministic");

        // A prompt SHORTER than the window is left-padded, not refused.
        assert_eq!(
            generate_text(&net, &vocab, "a", 3, 4, Device::CPU)
                .unwrap()
                .chars()
                .count(),
            3
        );

        // A sampled card is seeded, so it replays; temperature 0 is the greedy path.
        let draw = |seed| {
            generate_text_with(
                &net,
                &vocab,
                "abcabcabc",
                6,
                4,
                Device::CPU,
                Sampling::new(1.0, seed),
            )
            .unwrap()
        };
        assert_eq!(draw(7), draw(7), "a seeded draw replays bit-for-bit");
        assert_eq!(draw(7).chars().count(), 6, "one character per step");
        assert_eq!(
            generate_text_with(
                &net,
                &vocab,
                "abcabcabc",
                6,
                4,
                Device::CPU,
                Sampling::GREEDY
            )
            .unwrap(),
            first,
            "temperature 0 is exactly the argmax loop"
        );
    }
}
