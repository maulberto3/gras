// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! Rung 2: **a whole block that hands back exactly what it was given, same size.**
//!
//! Attention on its own only *rewrites* what it is given — it never adds anything
//! back. So a real block bolts two small things onto it: a feed-forward net, and
//! two "add the original back" steps. Without those adds the model starts life
//! with no idea what it has already seen:
//!
//! ```text
//! x -> ln1 -> attention -> + x
//!   -> ln2 -> Linear(d, ff) -> GELU -> Linear(ff, d) -> + x
//! ```
//!
//! Two things matter for the genome, and this file measures both instead of
//! hoping for them:
//!
//! 1. **same size in, same size out.** `[B, T, d] -> [B, T, d]`, so the block can
//!    sit anywhere a plain `Linear` of width `d` could sit.
//! 2. **using it twice is free.** The block owns its weights; running it three
//!    times reuses that same set, so three passes cost exactly the parameters of
//!    one. That is why `d -> d` is the right width: the engine already has a gene
//!    that repeats a same-width node, and it needs no new field.
//!
//! Rope is attached, so the block carries **no position table**: a position is a
//! turn of the dial, not a learned row. Twelve blocks in a row therefore never pay
//! for positions twice.
//!
//! Every step, as sizes, for `B=2, T=8, d=16`, plus one row of numbers — the adds
//! are just element-by-element sums, which is why they need no weights and why
//! `d -> d` is mandatory:
//!
//! ```text
//!   x              [B, T, 16]
//!   ln1(x)         [B, T, 16]    normalised, same shape
//!   attn(ln1(x))   [B, T, 16]    the correction
//!   x + attn       [B, T, 16]    <- residual 1
//!   ln2            [B, T, 16]
//!   fc1            [B, T, 64]    width grows
//!   gelu           [B, T, 64]
//!   fc2            [B, T, 16]    width shrinks back
//!   x + fc2        [B, T, 16]    <- residual 2
//! ```
//!
//! ```text
//!   one row:   x        [ 0.5  -1.2   0.3  ...]
//!              attn     [ 0.1   0.4  -0.2  ...]
//!              x + attn [ 0.6  -0.8   0.1  ...]   <- compare with the final
//!              fc2      [-0.3   0.9   0.5  ...]      output below
//!              out      [ 0.3   0.1   0.6  ...]   (numbers illustrative)
//! ```
//!
//! **A layer norm never changes shape**, and neither does a residual add, so the
//! only places the width can leave `d` are `fc1` (`d -> ff`) and the q/k/v
//! projections. Those projections are the width-change mechanism: each is a plain
//! `d_in x d_out` matrix, so a block can take a 64-wide embedding and work 32
//! wide internally without anything else changing. That is also the reason a
//! block can be dropped anywhere a `Linear(d, d)` was.
//!
//! ## When the numbers coming in are not `d` wide
//!
//! A 64-wide embedding feeding a 32-wide block is ordinary wiring in gras, not a
//! special case. Nothing breaks: q, k and v are just tables whose size reads
//! "how wide in x how wide out", and that size is the one place a width change is
//! allowed to happen. q and k must match each other, because their dot product
//! adds up over that width — but neither has to match the size of the stream they
//! arrived from.
//!
//! Toy version, `d_in = 4`, `d_out = 3`, one token row `x = [0.5 -1.0 2.0 0.25]`
//! and the query projection `W_q [4, 3]`. Columns are the three outputs, and the
//! token value of each row is written once because every column reuses it:
//!
//! ```text
//!          W_q          j=0     j=1     j=2
//!   i=0  (x= 0.5)     [ 1.0     0.0    -1.0 ]
//!   i=1  (x=-1.0)     [ 0.5     1.0     0.0 ]
//!   i=2  (x= 2.0)     [-1.0     0.5     1.0 ]
//!   i=3  (x= 0.25)    [ 0.0    -1.0     0.5 ]
//!   ---------------------------------------------
//!   q[j] = x0*W[0,j] + x1*W[1,j] + x2*W[2,j] + x3*W[3,j] + b[j]
//!
//!   q[0] = 0.50 - 0.50 - 2.00 + 0.000 = -2.000  + 0.10 = -1.900
//!   q[1] = 0.00 - 1.00 + 1.00 - 0.250 = -0.250  + 0.00 = -0.250
//!   q[2] = -0.50 + 0.00 + 2.00 + 0.125 =  1.625  - 0.50 =  1.125
//! ```
//!
//! Shapes: `x [B, T, 4] @ W_q [4, 3] + b_q [3] -> q [B, T, 3]` — the same
//! `Linear` that `fc1`/`fc2` already are. At the real sizes,
//! `[B, T, 64] -> [B, T, 32]`. Every token row is projected on its own, so T
//! multiplies the number of rows, never the arithmetic inside one row.
//!
//! Two ways to bridge 64 -> 32, and they do not cost the same:
//!
//! ```text
//!   route A: one adapter, then an all-32 attention
//!     Linear(64, 32)                       64*32 + 32 = 2080
//!     attn(32): 3*(32*32+32) + (32*32+32)          = 4224
//!                                                  ------
//!                                                  6304
//!
//!   route B: make W_q, W_k, W_v themselves 64 x 32
//!     q,k,v:  3*(64*32 + 32)                      = 6240
//!     out-projection (32 -> 32)                   = 1056
//!                                                  ------
//!                                                  7296
//! ```
//!
//! A is 992 cheaper because one adapter feeds all three roles, while B pays the
//! wide input three times. B is not a mistake though — grouped-query attention
//! deliberately makes `W_k`/`W_v` narrower than `W_q`. But for a plain width
//! mismatch the adapter is the cheaper and simpler answer, and it is the one gras
//! needs: `HiddenAttn` is `d -> d` internally, so the bridge is a `Linear` node in
//! front of it. A topology already says "64-wide embedding, 32-wide block"; the
//! only new work is counting the adapter in `param_estimate()` (`d_in*d + d`).
//!
//! The layer norm stays on the residual stream: normalise the 64 numbers you were
//! given, *then* project. Normalising the 32 projected numbers is a different
//! operation (it rescales mixes of coordinates, not the stream itself).
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_4_block
//! ```

use gras::flodl::nn::{LayerNorm, Linear, Module, MultiheadAttention, Parameter, RotaryEmbedding};
use gras::flodl::{Device, Tensor, TensorOptions, Variable};

const B: i64 = 2;
const T: i64 = 8;
const D: i64 = 16;
const HEADS: i64 = 2;
/// Feed-forward width inside the block — the usual 4x the model width.
const FF: i64 = 4 * D;
/// How many times we run the SAME block, to show repetition is free.
const PASSES: usize = 3;

// The cast for THIS file: B=2, T=8, D=16, heads=2 -> head_dim=8, FF=64.
// Bigger than rungs 1-3 so the ledger has room to differ between parts.
// Grids below are EXCERPTS: a row has 16 numbers, so a row shown as
// `[ 0.5 -1.2 0.3 ...]` is its first 3 columns, and `...` marks the cut.
// Rows are counted where it matters: `[B, T, 16]` means 2*8 = 16 rows total.

fn f32_cpu() -> TensorOptions {
    TensorOptions {
        dtype: gras::flodl::DType::Float32,
        device: Device::CPU,
    }
}

/// One pre-LayerNorm block. Every field is trained; `mask` is the only constant.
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
        let rope = RotaryEmbedding::new(D / HEADS, T)?;
        Ok(Self {
            ln1: LayerNorm::new(D)?,
            attn: MultiheadAttention::new(D, HEADS)?.rotary(rope)?,
            ln2: LayerNorm::new(D)?,
            fc1: Linear::new(D, FF)?,
            fc2: Linear::new(FF, D)?,
            mask: mask.clone(),
        })
    }
}

impl Module for Block {
    fn name(&self) -> &str {
        "attn_4_block"
    }

    fn forward(&self, x: &Variable) -> gras::flodl::tensor::Result<Variable> {
        // The residual is an ADD of the block's input with the block's output:
        // the block learns a correction and starts life as "do nothing".
        //
        //   x        [ 0.5 -1.2  0.3 ...]   (one row)
        //   a        [ 0.1  0.4 -0.2 ...]   <- only the attention correction
        //   x + a    [ 0.6 -0.8  0.1 ...]   <- add, not concat, so width is d
        let h = self.ln1.forward(x)?;
        // self-attention: one input becomes query, key and value (q = k = v).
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

fn numel(params: &[Parameter]) -> i64 {
    params.iter().map(|p| p.variable.numel()).sum()
}

/// Largest absolute difference between two same-shaped tensors — "did the
/// maths actually touch this tensor?".
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() -> gras::flodl::tensor::Result<()> {
    gras::flodl::manual_seed(7);

    let mask = Tensor::ones(&[T, T], f32_cpu())?.triu(1)?;
    let block = Block::new(&mask)?;
    let params = block.parameters();

    // The ledger, printed part by part: it is the number `param_estimate()` in
    // `src/graph/topology.rs` will have to predict before a net is built.
    //
    // For d=16, heads=2, ff=64, the arithmetic behind the printed rows is:
    //
    //   part       what it is               weights                count
    //   ln1        2 vectors of d           gamma + beta           2*16 = 32
    //   attn       see below                                       1088
    //   ln2        2 vectors of d                                  32
    //   fc1        d -> ff                 16*64 + 64            1088
    //   fc2        ff -> d                 64*16 + 16            1040
    //
    // Where attention's 1088 comes from (d = 16, so d*d = 256 and d = 16).
    // flodl keeps the three input projections as SEPARATE tensors, not one
    // packed 3d x d matrix — 3 weights + 3 biases + out-proj weight + bias:
    //
    //   W_q  [16, 16]  256     one matrix per role: query, key, value
    //   W_k  [16, 16]  256
    //   W_v  [16, 16]  256
    //   b_q  [16]       16     one bias per role
    //   b_k  [16]       16
    //   b_v  [16]       16
    //   W_o  [16, 16]  256     out-projection, back to d
    //   b_o  [16]       16
    //   ----------------------------------------------
    //   8 tensors     1088
    //
    //   (merged, the same bytes: one [3d, d] = [48, 16] matrix + a [48] bias,
    //    then q,k,v are rows 0..15, 16..31, 32..47 of its output.)
    //
    // That is why 1088 is not a magic number — it is 3d² + 3d + d² + d, and the
    // first term is what dominates as d grows. No position table appears here:
    // RoPE is arithmetic, so it contributes the 0 that the ledger prints below.
    //   ------------------------------------------------------------------
    //   ONE block                                            = 3280
    //
    // No row above is a position table (RoPE would be an extra T*d row block).
    // Repeating the block does not add rows — see the three passes below.
    println!("attn_4_block: d={D} heads={HEADS} ff={FF} T={T}\n");
    println!("  {:22} {:>10}  {:>6}", "part", "params", "tensors");
    let parts: [(&str, Vec<Parameter>); 5] = [
        ("ln1", block.ln1.parameters()),
        ("attn (in+out proj)", block.attn.parameters()),
        ("ln2", block.ln2.parameters()),
        ("fc1 (d -> ff)", block.fc1.parameters()),
        ("fc2 (ff -> d)", block.fc2.parameters()),
    ];
    for (name, p) in &parts {
        println!("  {:22} {:>10}  {:>6}", name, numel(p), p.len());
    }
    println!(
        "  {:22} {:>10}  {:>6}",
        "ONE block",
        numel(&params),
        params.len()
    );
    // No position table appears anywhere above: RoPE is arithmetic, not weights.
    println!("  position table: none — RoPE rotates query/key, so 0 params.");

    // --- property 1: shape in = shape out ------------------------------------
    // One pass, drawn as "did any number escape its slot?" — the grid is the
    // same [B, T, d] before and after, so the answer is no:
    //
    //   before   [ 2, 8, 16 ]
    //   after    [ 2, 8, 16 ]      <- identical, that is the point
    let x = Variable::new(Tensor::randn(&[B, T, D], f32_cpu())?, false);
    let y = block.forward(&x)?;
    assert_eq!(y.shape(), vec![B, T, D], "the block changed the shape");
    println!(
        "\n  shape: [{B}, {T}, {D}] -> {:?}                  ok",
        y.shape()
    );

    // --- property 2: repeating the block is weight-sharing -------------------
    // Same `block`, same weights, three passes. Nothing is cloned.
    let mut h = x.clone();
    let mut widths = Vec::new();
    let mut first_out = Vec::new();
    for pass in 0..PASSES {
        h = block.forward(&h)?;
        assert_eq!(h.shape(), vec![B, T, D]);
        widths.push(h.shape());
        if pass == 0 {
            first_out = h.data().to_f32_vec()?;
        }
    }
    let third_out = h.data().to_f32_vec()?;
    let moved = max_abs_diff(&first_out, &third_out);
    assert_eq!(widths.last(), Some(&vec![B, T, D]));
    assert!(moved > 1e-6, "pass 3 produced the same tensor as pass 1");

    println!(
        "  {PASSES} passes through the SAME block: width stays {:?}   ok",
        widths
    );
    println!(
        "  params after {PASSES} passes: {} (one block: {}) — repetition adds 0",
        numel(&params),
        numel(&block.parameters())
    );
    println!(
        "  pass 1 vs pass 3: max|delta| = {moved:.6} — the weights are reused, and they do work"
    );
    // NOTE (efficiency): reusing one weight set is the whole trick gras's `recur`
    // gene already gives you, and it is a real technique (ALBERT shares blocks,
    // and "weight tying" between embed and head does the same for parameters).
    // The trade is expressiveness per parameter, not compute: 3 passes still
    // cost 3x the FLOPs. Cheaper-but-same-depth, not free.
    //
    // NOTE (efficiency): this block is pre-norm (`ln` before the sublayer). Deep
    // post-norm stacks need LR warmup to train; pre-norm mostly does not, which
    // is why every modern LLM uses it. If a genome ever stacks many blocks, that
    // choice matters more than any hyperparameter here.

    // --- and the block is not "do nothing" ----------------------------------
    let passed_through = max_abs_diff(&x.data().to_f32_vec()?, &first_out);
    assert!(
        passed_through > 1e-6,
        "the block was the identity on this input"
    );
    println!(
        "  x vs one block:   max|delta| = {passed_through:.6} — it transforms, it is not the identity"
    );

    println!(
        "\nattn_4_block: d -> d, no position table, repeatable for free — rung 5 can wire it."
    );
    Ok(())
}
