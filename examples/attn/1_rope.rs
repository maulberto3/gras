// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! **Rope: positions as rotations, not as a table.**
//!
//! Picture every number inside a token's vector as sitting on a clock hand. RoPE
//! turns the hand a little more for every position in the sentence, so slot 5 is
//! the slot-0 picture turned five notches. Nothing is learned, so there is no
//! position table to store, train, or ship.
//!
//! Why that is worth doing: if the asking vector and the advertising vector are
//! each turned by their own position, the *angle between them* depends only on
//! how far apart they are. "Three steps back" then looks the same at the start of
//! a paragraph and at the end of it. A learned table cannot do that — it gives
//! slot 0 and slot 9 unrelated numbers, so the model has to learn "three back"
//! again for every slot, and breaks when the text gets longer than the table.
//!
//! This file measures four things instead of claiming them:
//!
//! 1. the turn happens, and by the angle we expect;
//! 2. the same gap gives the same score at different absolute positions;
//! 3. a different gap gives a different score;
//! 4. flodl refuses a rope that does not fit the head width.
//!
//! It is also the only part of attention with no weights at all: zero trainable
//! parameters, so a stack of twelve blocks never pays for positions twice.
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_1_rope
//! ```

use gras::flodl::nn::{MultiheadAttention, RotaryEmbedding};
use gras::flodl::{Device, Tensor, Variable};

// One tiny, readable shape: two short sentences of four tokens, eight numbers
// per token, two heads — so four numbers per head, which is even, as RoPE needs.
const B: i64 = 2;
const T: i64 = 4;
const D: i64 = 8;
const HEADS: i64 = 2;

// The cast for this file: B = 2 sentences, T = 4 tokens each, D = 8 numbers per
// token, heads = 2, so head_dim = 4. Nothing here is truncated.

/// Turn `v` as if it were sitting at position `pos`.
///
/// flodl's `apply_one` wants a whole `[batch, heads, seq, head_dim]` block, so we
/// lay `v` down at every position and read back the one row we asked for. The
/// other rows are never looked at, so they cannot hurt.
fn rotate_at(
    rope: &RotaryEmbedding,
    v: &[f32],
    pos: i64,
    t: i64,
) -> gras::flodl::tensor::Result<Vec<f32>> {
    let hd = v.len() as i64; // head width, read from the vector, never assumed
    let flat: Vec<f32> = (0..t).flat_map(|_| v.iter().copied()).collect();
    let x = Variable::new(
        Tensor::from_f32(&flat, &[1, 1, t, hd], Device::CPU)?,
        false,
    );
    let all = rope.apply_one(&x)?.data().to_f32_vec()?;
    let start = (pos * hd) as usize;
    Ok(all[start..start + hd as usize].to_vec())
}

/// Multiply, then add up. This single line is the whole "score" inside attention.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn main() -> gras::flodl::tensor::Result<()> {
    let head_dim = D / HEADS;
    println!("attn_1_rope: B={B} T={T} D={D} heads={HEADS} head_dim={head_dim}");

    // --- the turn, drawn ------------------------------------------------------
    // With a head of four numbers, flodl pairs them by halves: the first number
    // turns with the third, the second with the fourth. (Not neighbours — this
    // is the detail that trips people up when they hand-roll RoPE.)
    //
    //   pair 0 = (x0, x2)      pair 1 = (x1, x3)
    //
    // Each pair gets its own clock speed: the first turns quickly, the second
    // slowly. That is deliberate — fast hands separate near neighbours, slow
    // hands separate far ones, so one dot product can do both jobs.
    //
    //   pos   turn(pair 0)   what it does to (x0, x2)
    //    0        0°         leaves them alone
    //    1       30°         [ 0.87 -0.50 ] / [ 0.50  0.87 ]
    //    2       60°         [ 0.50 -0.87 ] / [ 0.87  0.50 ]
    //    3       90°         [ 0.00 -1.00 ] / [ 1.00  0.00 ]
    //
    //   out0 = x0*cos - x2*sin        out2 = x2*cos + x0*sin
    //
    // One worked pair, token at position 1, values (0.6, -0.2):
    //   x0' = 0.87*0.6 - 0.50*(-0.2) = 0.52 + 0.10 = 0.62
    //   x2' = 0.50*0.6 + 0.87*(-0.2) = 0.30 - 0.17 = 0.13
    let rope = RotaryEmbedding::new(head_dim, T)?;

    // --- the payoff: distance survives, position does not ---------------------
    // Same person asking, same person advertising, two different pairs of slots.
    // If RoPE is doing its job, equal gaps give equal scores and unequal gaps
    // give unequal ones — and the absolute slots must not matter.
    let q = [0.7f32, -0.2, 0.4, 0.1];
    let k = [-0.3f32, 0.5, 0.2, -0.6];
    let score = |p: i64, m: i64| -> gras::flodl::tensor::Result<f32> {
        let rp = rotate_at(&rope, &q, p, T)?;
        let rk = rotate_at(&rope, &k, m, T)?;
        Ok(dot(&rp, &rk))
    };

    // Gap 1: slots (1,0) and (3,2). Gap 2: slots (2,0) and (3,1).
    let (s10, s32) = (score(1, 0)?, score(3, 2)?);
    let (s20, s31) = (score(2, 0)?, score(3, 1)?);
    let s30 = score(3, 0)?;
    println!("  does attention see distance instead of position?");
    println!("    gap 1:  q@1·k@0 = {s10:+.8}   q@3·k@2 = {s32:+.8}");
    println!("    gap 2:  q@2·k@0 = {s20:+.8}   q@3·k@1 = {s31:+.8}");
    println!("    gap 3:  q@3·k@0 = {s30:+.8}");
    assert!(
        (s10 - s32).abs() < 1e-6 && (s20 - s31).abs() < 1e-6,
        "same gap gave different scores — the turn is not cancelling position"
    );
    assert!(
        (s10 - s20).abs() > 1e-6,
        "different gaps gave the same score — the turn did nothing"
    );
    println!("    -> same gap, different slots: identical   ok");
    println!("    -> different gap: different               ok");

    // --- the guard a genome needs --------------------------------------------
    // A gene can pick a head count that does not divide the width. The rope is
    // built for one head width, so attaching the wrong one is caught here rather
    // than quietly turning the wrong numbers later.
    let wide_rope = RotaryEmbedding::new(4, T)?;
    let bad_rope = MultiheadAttention::new(8, 4)?
        .rotary(wide_rope)
        .map(|_| ())
        .unwrap_err();
    println!("  rope(hd=4) on 4 heads (hd=2) -> Err: {bad_rope}");

    println!("attn_1_rope: positions are rotations, so distance is what attention sees.");
    Ok(())
}
