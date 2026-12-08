//! Rung 7 — the sequence cache, end to end, with nothing to download.
//!
//! eli5: this is the first runnable thing in the attention work. It writes a
//! small text file, turns it into `[segments, time, vocab]` tensors, caches them
//! under a key, and loads the cache a second time to show the difference
//! between "built" and "read". No model is trained here — the only score is
//! what blind guessing costs, which is `ln(vocab_size)`.

use std::fs;

use gras::flodl::Tensor;
use gras::{
    Device, TextSegmentSpec, Variable, Vocab, build_or_load_seq_cache, load_tokens, next_token_nll,
};

/// Fallback corpus when no path is given: the crate's own README, so the demo
/// runs on real English prose with nothing to download.
const DEFAULT_CORPUS: &str = "README.md";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // eli5: a fresh folder per run, so the first call always BUILDS and the
    // output does not depend on what a previous run left behind.
    let root = std::env::temp_dir().join(format!("gras_attn_rung7_{}", fastrand::u64(..)));
    fs::create_dir_all(&root)?;
    // eli5: pass any text file — `cargo run --example attn_7_seq_cache -- \
    // DONE.md` — and the same cache machinery runs on it.
    let corpus_path = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(DEFAULT_CORPUS));

    // eli5: T=32 is enough context for "the model could see a few words", and
    // 256 text segments is a real-sized cache rather than a toy one.
    let spec = TextSegmentSpec {
        seq_len: 32,
        text_segments: 256,
    };

    // ── first call: builds ────────────────────────────────────────────────
    let first = build_or_load_seq_cache(&corpus_path, &root.join("attn"), spec)?;
    println!(
        "corpus     {} ({} bytes), {} tokens",
        corpus_path.display(),
        fs::metadata(&corpus_path)?.len(),
        load_tokens(&first.dir)?.len()
    );
    println!(
        "vocab      V={}  {}",
        first.vocab.len(),
        alphabet(&first.vocab)
    );
    println!(
        "key        {}",
        first.dir.file_name().unwrap().to_string_lossy()
    );
    println!("inputs     {:?}", first.dataset.inputs.shape());
    println!(
        "targets    {:?} {:?} (ids, one number per position)",
        first.dataset.targets.shape(),
        first.dataset.targets.dtype()
    );
    println!(
        "built      {} (true = this call cut the segments)",
        first.rebuilt
    );

    // ── the one number that proves the loss is wired ──────────────────────
    // eli5: a model that scores every character equally is guessing, so its
    // loss must be exactly ln(V). Anything else means the loss read the wrong
    // axis or the wrong target.
    let (rows, time, vocab) = shape3(&first.dataset.inputs);
    let blind = Variable::new(
        Tensor::from_f32(
            &vec![0.0; (rows * time * vocab) as usize],
            &[rows, time, vocab],
            Device::CPU,
        )?,
        false,
    );
    let target = Variable::new(first.dataset.targets.clone(), false);
    let loss = next_token_nll(&blind, &target)?;
    println!("blind loss {loss:.4}  (ln V = {:.4})", (vocab as f32).ln());

    // ── second call: reads ────────────────────────────────────────────────
    let again = build_or_load_seq_cache(&corpus_path, &root.join("attn"), spec)?;
    println!(
        "rebuilt    {} (false = it read the cache instead)",
        again.rebuilt
    );

    // ── a different context is a different key ────────────────────────────
    let longer = TextSegmentSpec {
        seq_len: 64,
        text_segments: 256,
    };
    let other = build_or_load_seq_cache(&corpus_path, &root.join("attn"), longer)?;
    println!(
        "T={:<3} key  {}  (different folder, no stale read)",
        longer.seq_len,
        other.dir.file_name().unwrap().to_string_lossy()
    );

    // eli5: show one text segment, so the shift is visible rather than asserted.
    let tokens = load_tokens(&first.dir)?;
    // eli5: mid-corpus, so the segment is prose rather than the markdown header.
    let start = tokens.len() / 2;
    let read: Vec<usize> = tokens[start..start + spec.seq_len].to_vec();
    let answer: Vec<usize> = tokens[start + 1..start + spec.seq_len + 1].to_vec();
    println!(
        "segment    {:?} → {:?}",
        first.vocab.decode(&read),
        first.vocab.decode(&answer)
    );

    Ok(())
}

/// The three shapes of a rank-3 input tensor.
fn shape3(t: &Tensor) -> (i64, i64, i64) {
    let s = t.shape();
    (s[0], s[1], s[2])
}

/// The alphabet as readable text (placeholder shown as `?`).
fn alphabet(vocab: &Vocab) -> String {
    vocab
        .chars()
        .iter()
        .map(|c| if *c == ' ' { '_' } else { *c })
        .collect()
}
