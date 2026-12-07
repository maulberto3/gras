// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! **Forward: every token takes one look, and comes back changed.**
//!
//! Think of a room where each token holds three things: a question it wants to
//! ask (q), a sign saying what it offers (k), and a parcel it can hand over (v).
//! Every token walks past every other token, compares its question with their
//! signs, turns the matches into percentages, and walks away with a mix of the
//! parcels it liked best.
//!
//! That is the whole of attention. This file watches one pass happen and checks
//! the plumbing: the shapes survive, the parcels really move, and the mask really
//! blocks. The masking rules get their own rung (`attn_3_causal`); this one only
//! needs "some rows are not allowed to read the future" to be true.
//!
//! Two numbers to keep in your head, because they explain the grids below:
//!
//! * **one score is one dot product.** Not a single multiplication — the question
//!   and the sign have four numbers each, so four products get added up.
//! * **the percentages are per row.** Each token spends 100% of its attention
//!   across the tokens it may read. Columns have no such budget.
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_2_forward
//! ```

use gras::flodl::nn::MultiheadAttention;
use gras::flodl::{Device, Tensor, TensorOptions, Variable};

// One tiny, readable shape: two short sentences of four tokens, eight numbers
// per token, two heads (four numbers each).
const B: i64 = 2;
const T: i64 = 4;
const D: i64 = 8;
const HEADS: i64 = 2;

// The cast for this file: B = 2 sentences, T = 4 tokens, D = 8 numbers per
// token, heads = 2, head_dim = 4. Every 4x4 grid below is the whole matrix.

fn f32_cpu() -> TensorOptions {
    TensorOptions {
        dtype: gras::flodl::DType::Float32,
        device: Device::CPU,
    }
}

fn main() -> gras::flodl::tensor::Result<()> {
    let head_dim = D / HEADS;
    println!("attn_2_forward: B={B} T={T} D={D} heads={HEADS} head_dim={head_dim}");

    let attn = MultiheadAttention::new(D, HEADS)?;

    // --- the mask is just a guest list ---------------------------------------
    // `ones` then `triu(1)` keeps the 1s strictly ABOVE the diagonal. flodl reads
    // 1 as "blocked", so this says: a token may read itself and everything before
    // it, never anything after. Rows are the token looking; columns are the token
    // being looked at.
    //
    //            key 0  key 1  key 2  key 3
    //   query 0     .      1      1      1     may read: {0}
    //   query 1     .      .      1      1     may read: {0, 1}
    //   query 2     .      .      .      1     may read: {0, 1, 2}
    //   query 3     .      .      .      .     may read: {0, 1, 2, 3}
    let causal = Tensor::ones(&[T, T], f32_cpu())?.triu(1)?;

    // --- one pass, twice: with and without the guest list ---------------------
    let x = Variable::new(Tensor::randn(&[B, T, D], f32_cpu())?, false);
    let masked = attn.forward_ext(&x, &x, &x, Some(&causal))?;
    let open = attn.forward_ext(&x, &x, &x, None)?;

    assert_eq!(masked.shape(), vec![B, T, D]);
    assert_eq!(open.shape(), vec![B, T, D]);
    println!(
        "  {D} numbers in, {D} numbers out: {:?}                  ok",
        masked.shape()
    );

    // The mask has to actually bite: same weights, same input, different answer.
    let masked_sum = masked.data().sum()?.item()?;
    let open_sum = open.data().sum()?.item()?;
    assert!(
        (masked_sum - open_sum).abs() > 1e-9,
        "the mask changed nothing ({masked_sum} == {open_sum})"
    );
    println!("    sum(causal)={masked_sum:+.6}  sum(open)={open_sum:+.6}   the mask bites ok");

    // --- what one score actually is ------------------------------------------
    // Take cell (query 2, key 1) from one head. Four numbers on each side, four
    // products, one sum, one scale:
    //
    //                j=0     j=1     j=2     j=3
    //   q(2)       [ 0.50    0.30    0.20    0.10 ]   <- token 2 asking
    //   k(1)       [ 0.40    0.40    0.80   -0.80 ]   <- token 1 advertising
    //   ---------------------------------------------------
    //   product    [ 0.20    0.12    0.16   -0.08 ]   same coordinate, multiplied
    //   sum                                          0.40
    //   scale      0.40 / sqrt(4) = 0.40 / 2  =      0.20
    //
    // So the [T, T] score grid is simply every (asker, advertiser) pair filled in
    // with one number: how well do these two fit. Why divide by sqrt(head_dim):
    // with four products the sum grows with the width, and unsquashed scores make
    // the next step (softmax) pick one winner and ignore the rest.
    //
    // heads = 2 means two of these grids, side by side and independent. The cut
    // is just the eight numbers of a token split down the middle:
    //
    //            d0  d1  d2  d3 | d4  d5  d6  d7
    //   head 0   [==== 4 =====]  |
    //   head 1                   |  [==== 4 =====]
    //
    // So head 0 owns numbers 0-3 of every token and head 1 owns 4-7. Two heads
    // can learn two different notions of "who fits", and the merge at the end
    // glues both answers back into eight numbers.

    // --- what the percentages look like --------------------------------------
    // Raw scores for one head, then the mask, then the row-wise percentages:
    //
    //     raw scores              + mask            percentages over each ROW
    //   [ 0.9 -0.3  1.2  0.4 ]   [ .  #  #  # ]   [ 1.00 0.00 0.00 0.00 ]
    //   [-0.2  0.5  0.1  0.8 ]   [ .  .  #  # ]   [ 0.33 0.67 0.00 0.00 ]
    //   [ 0.3  0.2  0.6 -0.1 ]   [ .  .  .  # ]   [ 0.31 0.28 0.41 0.00 ]
    //   [ 0.2 -0.2  0.3  0.5 ]   [ .  .  .  . ]   [ 0.24 0.16 0.27 0.33 ]
    //
    // Read it as a budget, not a table of scores. Row 0 can only see itself, so it
    // spends everything there. Row 1 splits 100% between two tokens. Add a row and
    // you always get 1.00 — that is the rule.
    //
    // Add a COLUMN and you may get anything: column 0 is 1.00 + 0.33 + 0.31 +
    // 0.24 = 1.88. That is not a bug. A column answers "how much did everyone,
    // together, look at token 0", and several tokens are allowed to care a lot.
    //
    // `#` becomes -infinity before the percentages, and exp(-infinity) is exactly
    // zero, so a blocked token gets exactly no attention rather than "a little".
    // The future is absent, not merely ignored.
    //
    // NOTE (efficiency): generating text does not rebuild this grid. Token t+1
    // only adds one row, and rows 0..t stay identical, so a real implementation
    // keeps the past keys/values around ("KV cache") and pays one row instead of
    // a whole matrix. Training still wants the full grid, because all rows are
    // needed at once.

    // --- the shape trail ------------------------------------------------------
    //   x           [2, 4, 8]
    //   q, k, v     [2, 4, 8] each
    //   split heads [2, 2, 4, 4]      (batch, head, token, four numbers)
    //   scores      [2, 2, 4, 4]      one grid per batch element and head
    //   + mask      [4, 4] broadcast  same guest list for every grid
    //   percentages [2, 2, 4, 4]      each row adds to 1
    //   @ v, merge  [2, 4, 8]         back to the width we started with

    // --- the guard: heads must divide the width ------------------------------
    // A genome can pick a head count that does not split the width evenly. flodl
    // returns an `Err` rather than panicking, so a repair rule can act on it and
    // one bad gene does not abort a whole race.
    let bad_heads = MultiheadAttention::new(10, 3).map(|_| ()).unwrap_err();
    println!("  MultiheadAttention(10, 3) -> Err: {bad_heads}");

    println!("attn_2_forward: score is a dot product, rows are budgets, widths survive.");
    Ok(())
}
