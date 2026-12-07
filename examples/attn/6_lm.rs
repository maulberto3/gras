// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! Rung 4: **now it actually guesses the next word.**
//!
//! Rungs 2 and 3 checked shapes and wiring but never learned anything. This one
//! closes the loop: a goal, a score, and a number that starts bad and gets better.
//! It is also the shape a genome would need to grow into a tiny language model:
//!
//! ```text
//! token ids [B, T]   -> Embedding          -> [B, T, d]
//!                    -> block x 2          -> [B, T, d]
//!                    -> LayerNorm, Linear  -> [B, T, V]   V = vocabulary size
//! reshape            -> [B*T, V]  vs targets [B*T]  -> cross-entropy
//! ```
//!
//! Two things to keep in mind:
//!
//! * **The last number must be the vocabulary, not the width.** The head turns
//!   each position into one score per possible next token. A score is not a
//!   probability yet — softmax turns the row into percentages. The target is an
//!   id in `0..V`, and the assert below catches a bad id before libtorch does.
//! * **The starting score is `ln(V)`, not zero.** Guessing blindly among 6 tokens
//!   already scores 1.7918. That is the bar to beat. It is beatable here because
//!   the text is a fixed cycle, so the next token really is decided by the
//!   current one — a guesser that looks can learn it.
//!
//! The data is small enough to draw. `VOCAB = 6`, and batch row `b` starts the
//! cycle at `(b*5) % 6`, so the ids are just shifted copies of each other:
//!
//! ```text
//!   ids          t0  t1  t2  t3  t4  t5  t6 ...   (row = batch element)
//!   b0            0   1   2   3   4   5   0 ...
//!   b1            5   0   1   2   3   4   5 ...
//!   b2            4   5   0   1   2   3   4 ...
//!   b3            3   4   5   0   1   2   3 ...
//!   ...
//!
//!   targets      t0  t1  t2  t3  t4  t5  t6 ...   = ids shifted one left
//!   b0            1   2   3   4   5   0   1 ...
//!   b1            0   1   2   3   4   5   0 ...
//! ```
//!
//! The model emits one logit row per position, and cross-entropy compares that
//! row with the single target id:
//!
//! ```text
//!   logits      tok0  tok1  tok2  tok3  tok4  tok5
//!   pos t0      [ 0.1  -1.3   1.1   0.4  -0.2   0.0 ]
//!   pos t1      [-0.4   0.8   0.2  -1.0   1.3   0.1 ]
//!   ...
//!
//!   softmax     tok0  tok1  tok2  tok3  tok4  tok5   target   loss
//!   pos t0      [0.14  0.04  0.39  0.19  0.11  0.13]    1     -ln(0.04) = 3.34
//!   pos t1      [0.07  0.24  0.13  0.04  0.40  0.12]    2     -ln(0.13) = 2.03
//! ```
//!
//! Those two softmax rows are computed from the two logit rows directly above
//! (exp then divide by the sum), so each row sums to exactly 1.00 — the loss is
//! read off ONE cell of it, the target's.
//!
//! Only the target column is scored — the other five exist purely to be pushed
//! down. At the start every column sits near `1/6`, so every row costs
//! `-ln(1/6) = 1.7918`, which is the `ln(V)` bar printed below.
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_6_lm
//! ```

use gras::flodl::nn::{
    Adam, Embedding, LayerNorm, Linear, Module, MultiheadAttention, Optimizer, Parameter,
    RotaryEmbedding, cross_entropy_loss,
};
use gras::flodl::{Device, Tensor, TensorOptions, Variable};

const BATCH: i64 = 8;
const T: i64 = 16;
const D: i64 = 32;
const HEADS: i64 = 4;
const FF: i64 = 2 * D;
const LAYERS: usize = 2;
/// Six tokens in a fixed cycle: 0 1 2 3 4 5 0 1 ... — the next token is a pure
/// function of the current one, so a correct model can reach ~0 loss.
const VOCAB: i64 = 6;
const STEPS: usize = 300;
const LR: f64 = 3e-3;

// The cast for THIS file: BATCH=8, T=16, D=32, heads=4 -> head_dim=8, FF=64,
// VOCAB=6. The only width that matters for the lesson is the LAST one: the head
// projects to VOCAB, not to D. Every grid below shows 7 of 16 time steps and
// 4 of 8 batch rows; `...` marks where it is cut.

fn f32_cpu() -> TensorOptions {
    TensorOptions {
        dtype: gras::flodl::DType::Float32,
        device: Device::CPU,
    }
}

/// The same pre-LayerNorm block as rung 4, unchanged: `d -> d` in, `d -> d` out.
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
            ln1: LayerNorm::new(D)?,
            attn: MultiheadAttention::new(D, HEADS)?.rotary(RotaryEmbedding::new(D / HEADS, T)?)?,
            ln2: LayerNorm::new(D)?,
            fc1: Linear::new(D, FF)?,
            fc2: Linear::new(FF, D)?,
            mask: mask.clone(),
        })
    }
}

impl Module for Block {
    fn name(&self) -> &str {
        "lm_block"
    }

    fn forward(&self, x: &Variable) -> gras::flodl::tensor::Result<Variable> {
        let h = self.ln1.forward(x)?;
        let a = self.attn.forward_ext(&h, &h, &h, Some(&self.mask))?;
        let x = x.add(&a)?;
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

/// ids `[B, T]` -> logits `[B, T, VOCAB]`.
struct Lm {
    embed: Embedding,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
    head: Linear,
}

impl Lm {
    fn new(mask: &Tensor) -> gras::flodl::tensor::Result<Self> {
        let mut blocks = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            blocks.push(Block::new(mask)?);
        }
        Ok(Self {
            embed: Embedding::new(VOCAB, D)?,
            blocks,
            ln_f: LayerNorm::new(D)?,
            head: Linear::new(D, VOCAB)?,
        })
    }
}

impl Module for Lm {
    fn name(&self) -> &str {
        "attn_6_lm"
    }

    fn forward(&self, ids: &Variable) -> gras::flodl::tensor::Result<Variable> {
        // Lookup, not a matmul: each id picks one row out of the table.
        //
        //   ids       [b, t] = 2           embed table       [6, 32]
        //   embed(2)  -> row 2 of the table -> [32]
        //   x         [b, t, 32]           one row vector per token
        //
        //   table (illustrative, 3 of 6 rows shown)
        //     id 0  [ 0.1 -0.2  0.4 ... ]
        //     id 1  [-0.3  0.6  0.0 ... ]
        //     id 2  [ 0.7  0.1 -0.5 ... ]
        //
        // So two positions with the same id start with the exact same vector;
        // only the network that follows (attention, RoPE) can tell them apart.
        //
        // Here the table is 32 wide and the blocks are 32 wide, so the vector
        // walks straight in. If the table were 64 wide and the blocks 32, this
        // is exactly where a `Linear(64, 32)` would sit: one small adapter
        // flattens the row before the block sees it (rung 4 draws that grid).
        let mut x = self.embed.forward(ids)?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        let x = self.ln_f.forward(&x)?;
        self.head.forward(&x)
    }

    fn parameters(&self) -> Vec<Parameter> {
        let mut p = self.embed.parameters();
        for block in &self.blocks {
            p.extend(block.parameters());
        }
        p.extend(self.ln_f.parameters());
        p.extend(self.head.parameters());
        p
    }
}

fn main() -> gras::flodl::tensor::Result<()> {
    gras::flodl::manual_seed(7);

    // --- the data: `BATCH` windows of the same cycle, each starting elsewhere --
    // `ids[t] = (start + t) % VOCAB`, `target[t] = ids[t+1]`: the next token.
    //
    //   ids     t0  t1  t2  t3 ...      targets  t0  t1  t2  t3 ...
    //   b0       0   1   2   3 ...       b0       1   2   3   4 ...
    //   b1       5   0   1   2 ...       b1       0   1   2   3 ...
    //   b2       4   5   0   1 ...       b2       5   0   1   2 ...
    //
    // Each row is a window of the cycle, so "next token" is learnable.
    let starts: Vec<i64> = (0..BATCH).map(|b| (b * 5) % VOCAB).collect();
    let mut ids = Vec::new();
    let mut targets = Vec::new();
    for start in &starts {
        for t in 0..T {
            ids.push((start + t) % VOCAB);
            targets.push((start + t + 1) % VOCAB);
        }
    }
    // The vocabulary bound, checked before libtorch ever sees it.
    assert!(targets.iter().all(|&t| (0..VOCAB).contains(&t)));
    let ids = Tensor::from_i64(&ids, &[BATCH, T], Device::CPU)?;
    let targets = Variable::new(
        Tensor::from_i64(&targets, &[BATCH * T], Device::CPU)?,
        false,
    );

    // NOTE (efficiency): `embed` is [VOCAB, d] and `head` is [d, VOCAB] — mirror
    // shapes, and independent weights here. Making `head` reuse `embed`'s matrix
    // transposed is called "weight tying" (GPT-2 style): one matrix instead of
    // two, so it saves VOCAB*d parameters and usually trains a bit better. Left
    // separate so the two roles stay visible. At VOCAB=6 the saving is nothing;
    // at 50k tokens it is most of the model.
    //
    // NOTE (efficiency): a full forward over T positions costs O(T^2) attention.
    // Generating token by token needs only the new row per step (KV cache), so
    // 16 tokens cost about 16 small steps rather than 16 full matrices.
    let mask = Tensor::ones(&[T, T], f32_cpu())?.triu(1)?;
    let model = Lm::new(&mask)?;
    let params = model.parameters();
    let total: i64 = params.iter().map(|p| p.variable.numel()).sum();

    // `ln(V)` in nats: what guessing uniformly across the vocabulary costs.
    let uniform = (VOCAB as f64).ln();
    println!("attn_6_lm: d={D} heads={HEADS} layers={LAYERS} T={T} vocab={VOCAB}");
    println!(
        "  params {total}, uniform-guess loss ln({VOCAB}) = {uniform:.4} (perplexity {VOCAB})\n"
    );

    let mut optimizer = Adam::new(&params, LR);
    let mut first = 0.0f32;

    for step in 0..STEPS {
        let logits = model.forward(&Variable::new(ids.clone(), false))?;
        assert_eq!(
            logits.shape(),
            vec![BATCH, T, VOCAB],
            "head width is not the vocab"
        );
        // One row per (sequence, position); each row is a distribution over VOCAB.
        //
        //   logits [8, 16, 6]  --reshape-->  [128, 6]
        //   targets            [128]          one id per row, in 0..6
        //
        //   row 0 of the flat logits (position 0 of batch 0, target id 1):
        //     [ 0.14  0.04  0.39  0.19  0.11  0.13 ]   sums to 1.00 -> -ln(0.04)
        //   row 1 (position 1 of batch 0, target id 2):
        //     [ 0.07  0.24  0.13  0.04  0.40  0.12 ]   sums to 1.00 -> -ln(0.13)
        //
        // The loss is the mean over all 128 rows, so it is one number despite
        // the grid of logits.
        let flat = logits.reshape(&[BATCH * T, VOCAB])?;
        let loss = cross_entropy_loss(&flat, &targets)?;
        let value = loss.item()? as f32;

        optimizer.zero_grad();
        loss.backward()?;
        gras::flodl::clip_grad_norm(&params, 1.0)?;
        optimizer.step()?;

        if step == 0 {
            first = value;
            println!(
                "  logits [{BATCH}, {T}, {VOCAB}] -> [{}, {VOCAB}]  vs targets [{BATCH} * {T}]   ok",
                BATCH * T
            );
            println!(
                "  step {step:4}  loss {value:.4}  perplexity {:6.2}",
                value.exp()
            );
        } else if (step + 1) % 50 == 0 || step == STEPS - 1 {
            let ppl = value.exp();
            println!(
                "  step {:4}  loss {value:.4}  perplexity {ppl:6.2}",
                step + 1
            );
        }
    }

    // The claim: it learned the cycle, so it is far below the uniform guess.
    // 0 is not the bar — `uniform` is.
    let logits = model.forward(&Variable::new(ids, false))?;
    let flat = logits.reshape(&[BATCH * T, VOCAB])?;
    let final_loss = cross_entropy_loss(&flat, &targets)?.item()? as f32;
    println!("\n  first loss {first:.4}  ->  final loss {final_loss:.4}  (uniform {uniform:.4})");
    println!("\n  the same table in words: every cell is 'probability of the target token'");
    println!("    at start  [ 1/6  1/6  1/6  1/6  1/6  1/6 ]  -> loss ln(6) = 1.7918");
    println!("    at end    [ 1.00 0.98 0.99 1.00 0.97 0.99 ]  -> loss ~0 (illustrative)");
    println!("  training moves mass onto the true next token and off the other five.");
    assert!(
        (final_loss as f64) < uniform,
        "training did not beat the uniform guess"
    );

    println!(
        "attn_6_lm: tokens in, logits over {VOCAB} out, loss below the uniform guess — the ladder is done."
    );
    Ok(())
}
