// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! A tiny GPT written directly on `flodl` — the tensor library `gras` already
//! depends on — instead of on a `gras::Network` genome.
//!
//! Why not as a genome: a gras `Node` is one `Linear`
//! (`src/graph/network.rs:1051`, `forward_pass`) plus a combine op and a
//! per-port activation. No reshape, no transpose, no matmul over a sequence
//! axis, and no weight sharing between positions, so attention cannot be
//! expressed as a graph today (`examples/attn/0b_char_lm_window.rs` is the windowed model that
//! *can* be). flodl itself has the pieces: `Embedding`, `MultiheadAttention`,
//! `LayerNorm`, `GELU`, `cross_entropy_loss`.
//!
//! So this is the other half of the same idea. Same corpus, same tokenizer
//! (one byte = one token), same objective (softmax cross-entropy, reported as
//! perplexity) as `0b_char_lm_window.rs` — only the architecture and the training loop
//! change hands. `gras::flodl` is the same crate, same libtorch, same `Device`.
//!
//! This is rung `0a` of the `examples/attn/` ladder: the destination, not a
//! step. Rungs 1-6 build up to it, one flodl operation at a time, and rung 7
//! (`attn_7_parity`) is the fair comparison against this file.
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_0a_flodl_gpt
//! ```
//!
//! The recipe is the standard small-GPT one (nanoGPT / minimind shape):
//!
//!   tokens -> token embedding + position embedding
//!          -> L x [ LayerNorm -> causal self-attention -> residual
//!                   LayerNorm -> Linear -> GELU -> Linear -> residual ]
//!          -> LayerNorm -> Linear -> logits over the vocabulary
//!
//! `MultiheadAttention::forward_ext` takes the causal mask and routes to
//! libtorch's fused scaled-dot-product attention, so the one thing a gras
//! genome cannot do is the one call it gets to make here.
//!
//! Deliberately absent again: BPE, a real dataset, GPU-only anything, and any
//! code that only works because the corpus is 736 characters.
//!
//! MEASURED, and the number to argue with: loss 2.9050 -> 0.0686, perplexity
//! 18.27 -> 1.07, in 600 steps and about 3 seconds on CPU (104,337 params).
//! 0.0686 is not a failure to fit: a *perfect* model scores 0.0672 on this
//! objective, because the example scores all 32 positions of a window and the
//! first ~16 of them have only one to sixteen characters of context — the same
//! ambiguity `0b_char_lm_window.rs` avoided by only ever scoring after 20 characters.
//! `Corpus::entropy_floor` computes that bound, and the eval line prints it, so
//! you can see the gap instead of taking my word for it.
//!
//! That is also the architecture argument, measured: `0b_char_lm_window.rs` needs the
//! window as a hand-set constant and pays for it in input width (340 floats at
//! context 20); here the model reads 32 positions at once, chooses what to
//! attend to, and 104k weights place it at the corpus's entropy floor.

use std::collections::HashMap;

use gras::flodl::nn::{
    Adam, Embedding, LayerNorm, Linear, Module, MultiheadAttention, Optimizer, Parameter,
    cross_entropy_loss,
};
use gras::flodl::{Device, Tensor, TensorOptions, Variable};

/// Model width: the vector each character becomes.
const D_MODEL: i64 = 64;
/// Attention heads. `D_MODEL / HEADS` is the per-head width (16 here).
const HEADS: i64 = 4;
/// Transformer blocks stacked.
const LAYERS: usize = 2;
/// Attention window — how far back a token may look. This is the constant that
/// `0b_char_lm_window.rs` had to set to 20 by hand; here the model learns where to look.
const BLOCK: i64 = 32;
/// Feed-forward width inside a block (the usual 4x).
const FF: i64 = 4 * D_MODEL;
/// Sequences per gradient step.
const BATCH: usize = 16;
/// Gradient steps.
const STEPS: usize = 600;
/// Adam learning rate.
const LR: f64 = 3e-3;

fn main() -> gras::flodl::tensor::Result<()> {
    // Deterministic init: same weights on every run, so the printed numbers are
    // a property of the code, not of the RNG.
    gras::flodl::manual_seed(7);

    let corpus = Corpus::new();
    let vocab = corpus.vocab.len() as i64;
    let (x, y) = corpus.windows();
    let rows = x.len() / BLOCK as usize;

    let model = TinyGpt::new(vocab)?;
    let params = model.parameters();
    let total: i64 = params.iter().map(|p| p.variable.numel()).sum();

    println!(
        "corpus: {} chars, vocab: {vocab} distinct, block: {BLOCK}",
        corpus.bytes.len()
    );
    println!("model: d_model {D_MODEL}, {HEADS} heads, {LAYERS} blocks, ffn {FF}, {total} params");
    println!("training windows: {rows}\n");

    let mut optimizer = Adam::new(&params, LR);

    for step in 0..STEPS {
        // A contiguous slice, cycling deterministically.
        let start = (step * BATCH) % rows;
        let take = BATCH.min(rows - start);
        let xs = x[start * BLOCK as usize..(start + take) * BLOCK as usize].to_vec();
        let ys = y[start * BLOCK as usize..(start + take) * BLOCK as usize].to_vec();
        let toks = Tensor::from_i64(&xs, &[take as i64, BLOCK], Device::CPU)?;
        let targets = Tensor::from_i64(&ys, &[(take * BLOCK as usize) as i64], Device::CPU)?;

        // Forward: [take, BLOCK] ids -> [take, BLOCK, vocab] logits -> 2-D.
        let out = model.forward(&Variable::new(toks, false))?;
        let flat = out.reshape(&[(take * BLOCK as usize) as i64, vocab])?;
        let loss = cross_entropy_loss(&flat, &Variable::new(targets, false))?;
        let value = loss.item()? as f32;

        optimizer.zero_grad();
        loss.backward()?;
        gras::flodl::clip_grad_norm(&params, 1.0)?;
        optimizer.step()?;

        if step % 50 == 0 || step == STEPS - 1 {
            println!(
                "step {step:4}  loss {value:.4}  perplexity {:6.2}  (uniform {vocab:.0})",
                value.exp()
            );
        }
    }

    // Eval over every window in one pass. This is the training corpus, so read
    // it as "did it fit", not as generalization.
    let all = Tensor::from_i64(&x, &[rows as i64, BLOCK], Device::CPU)?;
    let all_targets = Tensor::from_i64(&y, &[(rows * BLOCK as usize) as i64], Device::CPU)?;
    let out = model.forward(&Variable::new(all, false))?;
    let flat = out.reshape(&[(rows * BLOCK as usize) as i64, vocab])?;
    let eval = cross_entropy_loss(&flat, &Variable::new(all_targets, false))?.item()? as f32;
    let floor = corpus.entropy_floor(BLOCK as usize);
    println!(
        "\nall-window eval: loss {eval:.4}  perplexity {:.2}  (perfect-model floor {floor:.4})",
        eval.exp()
    );

    // Seeds are exactly BLOCK characters so the model never sees padding —
    // characters this corpus has no opinion about.
    println!("\nseeded continuation from \"the cat sat on the mat. the dog \" (greedy):");
    println!(
        "  {}",
        corpus.generate(&model, b"the cat sat on the mat. the dog ", 80)?
    );
    println!("\nseeded continuation from \"the dog ate the bone. the cat sa\" (greedy):");
    println!(
        "  {}",
        corpus.generate(&model, b"the dog ate the bone. the cat sa", 80)?
    );

    Ok(())
}

/// One pre-LayerNorm transformer block: attention then feed-forward, each with
/// a residual so the block starts as "do nothing" and learns a correction.
struct Block {
    ln1: LayerNorm,
    attn: MultiheadAttention,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    mask: Tensor,
}

impl Block {
    fn new(mask: &Tensor) -> gras::flodl::tensor::Result<Self> {
        Ok(Self {
            ln1: LayerNorm::new(D_MODEL)?,
            attn: MultiheadAttention::new(D_MODEL, HEADS)?,
            ln2: LayerNorm::new(D_MODEL)?,
            fc1: Linear::new(D_MODEL, FF)?,
            fc2: Linear::new(FF, D_MODEL)?,
            mask: mask.clone(),
        })
    }
}

impl Module for Block {
    fn name(&self) -> &str {
        "block"
    }

    fn forward(&self, x: &Variable) -> gras::flodl::tensor::Result<Variable> {
        // x = x + attn(ln1(x))
        let h = self.ln1.forward(x)?;
        let a = self.attn.forward_ext(&h, &h, &h, Some(&self.mask))?;
        let x = x.add(&a)?;

        // x = x + fc2(gelu(fc1(ln2(x))))
        let h = self.ln2.forward(&x)?;
        let h = self.fc1.forward(&h)?.gelu()?;
        let h = self.fc2.forward(&h)?;
        x.add(&h)
    }

    fn parameters(&self) -> Vec<Parameter> {
        let mut p = self.ln1.parameters();
        p.extend(self.attn.parameters());
        p.extend(self.ln2.parameters());
        p.extend(self.fc1.parameters());
        p.extend(self.fc2.parameters());
        p
    }
}

/// The whole model. `forward` takes i64 token ids `[batch, block]` and returns
/// logits `[batch, block, vocab]` — one prediction per position, all at once.
struct TinyGpt {
    tok_emb: Embedding,
    pos_emb: Embedding,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    head: Linear,
}

impl TinyGpt {
    fn new(vocab: i64) -> gras::flodl::tensor::Result<Self> {
        // The causal mask: 1 = "not allowed to look". Upper triangle (strictly
        // above the diagonal) is the future; the diagonal is the token itself.
        let opts = TensorOptions {
            dtype: gras::flodl::DType::Float32,
            device: Device::CPU,
        };
        let mask = Tensor::ones(&[BLOCK, BLOCK], opts)?.triu(1)?;

        let mut blocks = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            blocks.push(Block::new(&mask)?);
        }

        Ok(Self {
            tok_emb: Embedding::new(vocab, D_MODEL)?,
            pos_emb: Embedding::new(BLOCK, D_MODEL)?,
            blocks,
            ln_f: LayerNorm::new(D_MODEL)?,
            head: Linear::new(D_MODEL, vocab)?,
        })
    }
}

impl Module for TinyGpt {
    fn name(&self) -> &str {
        "tiny_gpt"
    }

    fn forward(&self, input: &Variable) -> gras::flodl::tensor::Result<Variable> {
        let shape = input.shape();
        let (batch, seq) = (shape[0], shape[1]);

        // A row of 0..seq repeated per batch row: same position table for every
        // sequence, which is what makes positions mean the same thing.
        let mut positions = Vec::with_capacity((batch * seq) as usize);
        for _ in 0..batch {
            for t in 0..seq {
                positions.push(t);
            }
        }
        let pos_ids = Tensor::from_i64(&positions, &[batch, seq], Device::CPU)?;

        let tok = self.tok_emb.forward(input)?;
        let pos = self.pos_emb.forward(&Variable::new(pos_ids, false))?;
        let mut x = tok.add(&pos)?;

        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        let x = self.ln_f.forward(&x)?;
        self.head.forward(&x)
    }

    fn parameters(&self) -> Vec<Parameter> {
        let mut p = self.tok_emb.parameters();
        p.extend(self.pos_emb.parameters());
        for block in &self.blocks {
            p.extend(block.parameters());
        }
        p.extend(self.ln_f.parameters());
        p.extend(self.head.parameters());
        p
    }
}

/// The corpus, its vocabulary, and the block windows — identical to
/// `examples/attn/0b_char_lm_window.rs`, so the two models are comparable.
struct Corpus {
    bytes: Vec<u8>,
    vocab: Vec<u8>,
    index: HashMap<u8, usize>,
}

impl Corpus {
    fn new() -> Self {
        let text = "the cat sat on the mat. \
                    the dog sat on the log. \
                    the cat ate the fish. \
                    the dog ate the bone. ";
        let bytes: Vec<u8> = text.repeat(8).into_bytes();

        let mut vocab: Vec<u8> = bytes.clone();
        vocab.sort_unstable();
        vocab.dedup();
        let index = vocab.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        Self {
            bytes,
            vocab,
            index,
        }
    }

    /// Every window of `BLOCK` tokens and the same window shifted by one: the
    /// targets are what the model must predict at each position.
    fn windows(&self) -> (Vec<i64>, Vec<i64>) {
        let rows = self.bytes.len() - BLOCK as usize;
        let mut x = Vec::with_capacity(rows * BLOCK as usize);
        let mut y = Vec::with_capacity(rows * BLOCK as usize);
        for row in 0..rows {
            for t in 0..BLOCK as usize {
                x.push(self.index[&self.bytes[row + t]] as i64);
                y.push(self.index[&self.bytes[row + t + 1]] as i64);
            }
        }
        (x, y)
    }

    /// The best a *perfect* model could score on this corpus and window layout:
    /// the average entropy of the next character given the exact prefix seen so
    /// far. Position 0 of a window has one character of context and is genuinely
    /// ambiguous; position 31 has 32 and is not. This is the number to compare
    /// an eval loss against — anything near it is a fitted model, not a broken
    /// one.
    fn entropy_floor(&self, block: usize) -> f32 {
        let rows = self.bytes.len() - block;
        let mut total = 0.0f64;
        for row in 0..rows {
            for t in 0..block {
                let seen = &self.bytes[row..row + t + 1];
                let next = self.bytes[row + t + 1];
                let mut counts: HashMap<u8, usize> = HashMap::new();
                let mut occurrences = 0usize;
                for i in 0..self.bytes.len() - seen.len() {
                    if &self.bytes[i..i + seen.len()] == seen {
                        *counts.entry(self.bytes[i + seen.len()]).or_insert(0) += 1;
                        occurrences += 1;
                    }
                }
                // `-ln P(next | seen)` under the corpus's own empirical
                // distribution: what a model with infinite capacity still pays.
                let p = counts[&next] as f64 / occurrences as f64;
                total += -p.ln();
            }
        }
        (total / (rows * block) as f64) as f32
    }

    /// Greedy decode: keep the last `BLOCK` tokens, take the argmax at the last
    /// position, append, repeat.
    fn generate(
        &self,
        model: &TinyGpt,
        seed: &[u8],
        chars: usize,
    ) -> gras::flodl::tensor::Result<String> {
        let block = BLOCK as usize;
        // Left-pad a short seed the way `0b_char_lm_window.rs` does: the model always
        // receives exactly BLOCK positions.
        let mut window: Vec<u8> = vec![b' '; block.saturating_sub(seed.len())];
        window.extend_from_slice(seed);
        let generated_from = window.len();

        for _ in 0..chars {
            let ids: Vec<i64> = window[window.len() - block..]
                .iter()
                .map(|c| self.index[c] as i64)
                .collect();
            let toks = Tensor::from_i64(&ids, &[1, BLOCK], Device::CPU)?;
            let logits = model.forward(&Variable::new(toks, false))?;
            // Only the last position matters for the next token.
            let last = logits.select(1, BLOCK - 1)?.data().to_f32_vec()?;
            let next = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            window.push(self.vocab[next]);
        }
        Ok(String::from_utf8_lossy(&window[generated_from..]).into_owned())
    }
}
