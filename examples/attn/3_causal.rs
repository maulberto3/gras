// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! Rung 1: **can the future sneak into the past?**
//!
//! A model that can peek ahead is cheating, so the mask has to do real work. But
//! "the answer changed once I added a mask" proves almost nothing — the answer
//! would change if you sneezed on it. So this file runs an honest test:
//!
//! 1. remember the answer for a fixed input;
//! 2. nudge the LAST token, and nothing else;
//! 3. ask, position by position, which answers moved.
//!
//! Under a causal mask the earlier positions must come back **exactly** the same,
//! down to the last bit, because the last token was never on their guest list.
//! Only the last answer may move. The right-hand column runs the same test with
//! the mask removed, and there everything moves — that is the leak we are hunting.
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_3_causal
//! ```
//!
//! Here is the guest list, T = 4. Each row is one token deciding what it may read,
//! each column is a token being read: `1` means "no entry", `.` means "come in":
//!
//! ```text
//!            key 0  key 1  key 2  key 3
//!   query 0     .      1      1      1
//!   query 1     .      .      1      1
//!   query 2     .      .      .      1
//!   query 3     .      .      .      .
//! ```
//!
//! The 1s sit strictly above the diagonal.
//!
//! There are four masks you will meet, and only one is used in this file. Same
//! grid, four rules:
//!
//! ```text
//!   CAUSAL (what this example uses)   SLIDING WINDOW (2 back)
//!        .  1  1  1                        .  1  1  1
//!        .  .  1  1                        .  .  1  1
//!        .  .  .  1                        .  .  .  1
//!        .  .  .  .                        1  .  .  .     <- forgets 0,1
//!
//!   PADDING (a PAD key at slot 1)     BIDIRECTIONAL (no mask = None)
//!        .  #  1  1                        0  0  0  0
//!        .  #  .  1                        0  0  0  0
//!        .  #  .  .                        0  0  0  0
//!        #  #  #  #     <- PAD query:     0  0  0  0
//!                          whole row dead
//! ```
//!
//! * **Causal** — only looks left. **This file uses this one**, and a next-token
//!   model has no other honest option.
//! * **Sliding window** — read only the last `w` tokens: cheaper, forgets far
//!   past on purpose. Still causal, just stricter.
//! * **Padding** — an all-`#` row would give `exp(-inf)` on every key, i.e. 0/0.
//!   Real code keeps one key open or skips those rows; a mask alone can't fix it.
//! * **Bidirectional** (`None`) — everyone reads everyone; that is what BERT-style
//!   encoders do and is exactly the cheat a language model must not have. It is
//!   the control column below.
//!
//! Poking position 3 is the last row of
//! the input; under this mask only output row 3 has it on its guest list:
//!
//! ```text
//!   output row:        0        1        2        3
//!   can see input 3?   no       no       no       yes
//!   causal result:    same     same     same    moves
//!   open result:      moves    moves    moves   moves
//! ```
//!
//! The control has no mask at all — every key is on every guest list:
//!
//! ```text
//!            key 0  key 1  key 2  key 3
//!   query 0     0      0      0      0
//!   query 1     0      0      0      0
//!   query 2     0      0      0      0
//!   query 3     0      0      0      0
//! ```
//!
//! So the printed table is really two delta grids, the thing the assertions
//! check:
//!
//! ```text
//!   causal  [ 0.000  0.000  0.000  0.562 ]   <- 0,0,0 then a move
//!   open    [ 0.366  0.332  0.534  0.562 ]   <- every cell moved
//! ```

use gras::flodl::nn::{MultiheadAttention, RotaryEmbedding};
use gras::flodl::{DType, Device, Tensor, TensorOptions, Variable};

// Same tiny, readable shape as rung 1: two short sequences, four tokens each,
// eight numbers per token, two heads.
const B: i64 = 2;
const T: i64 = 4;
const D: i64 = 8;
const HEADS: i64 = 2;

/// The one position we will change — everything before it must not notice.
const POKED: i64 = 3;

// The cast, IDENTICAL to rung 1 on purpose: B=2, T=4, D=8, heads=2, head_dim=4.
// You should not have to re-learn the shapes between files. Every 4x4 grid here
// is complete, no elisions.

fn f32_cpu() -> TensorOptions {
    TensorOptions {
        dtype: DType::Float32,
        device: Device::CPU,
    }
}

/// Run the block over a flat `[B, T, D]` buffer and give the output back flat.
///
/// The block is passed in, not built here, so both runs share ONE set of
/// weights — otherwise "the output changed" could just mean "different weights".
fn run(
    attn: &MultiheadAttention,
    flat: &[f32],
    mask: Option<&Tensor>,
) -> gras::flodl::tensor::Result<Vec<f32>> {
    let x = Variable::new(Tensor::from_f32(flat, &[B, T, D], Device::CPU)?, false);
    let out = attn.forward_ext(&x, &x, &x, mask)?;
    out.data().to_f32_vec()
}

/// Largest absolute difference at one position of batch 0.
///
/// This is a *bit* comparison: `0.0` means the two f32 vectors are equal
/// element for element, not merely similar.
fn delta_at(a: &[f32], b: &[f32], pos: i64) -> f32 {
    let base = (pos * D) as usize;
    (0..D as usize)
        .map(|d| (a[base + d] - b[base + d]).abs())
        .fold(0.0f32, f32::max)
}

fn main() -> gras::flodl::tensor::Result<()> {
    // Same weights on every run, so the printed table is a property of the code.
    gras::flodl::manual_seed(7);

    let head_dim = D / HEADS;
    let rope = RotaryEmbedding::new(head_dim, T)?;
    let attn = MultiheadAttention::new(D, HEADS)?.rotary(rope)?;
    // 1 strictly above the diagonal = "may not look here" (flodl's
    // MultiheadAttention convention is true/non-zero = masked).
    //
    //            key 0  key 1  key 2  key 3
    //   query 0     .      1      1      1
    //   query 1     .      .      1      1
    //   query 2     .      .      .      1
    //   query 3     .      .      .      .
    let causal = Tensor::ones(&[T, T], f32_cpu())?.triu(1)?;

    // --- the two inputs: identical except at position POKED of batch 0 --------
    // Picture of the input for batch 0, one symbol per token row (T = 4):
    //
    //   base:    [ t0   t1   t2   t3 ]
    //   poked:   [ t0   t1   t2   t3+1 ]     <- only the last row changes
    //
    // The question the table below answers: which output rows are allowed to
    // notice that "+1"?  Causal says rows 0,1,2 must be bit-identical, and row
    // 3 must move. Remove the mask and row 0 moves too — the failure mode.
    let base = Tensor::randn(&[B, T, D], f32_cpu())?.to_f32_vec()?;
    let mut poked = base.clone();
    for d in 0..D as usize {
        // Batch 0 starts at 0, so the offset of (row 0, position POKED) is just
        // POKED * D. Adding 1.0 is big enough to be unmistakable.
        poked[(POKED * D) as usize + d] += 1.0;
    }
    assert_ne!(base, poked, "the poke did not change the input");

    // --- run each input twice: once masked, once open ------------------------
    let masked_a = run(&attn, &base, Some(&causal))?;
    let masked_b = run(&attn, &poked, Some(&causal))?;
    let open_a = run(&attn, &base, None)?;
    let open_b = run(&attn, &poked, None)?;

    println!("attn_3_causal: changed only position {POKED} of batch 0, same weights\n");
    println!("  pos   causal max|delta|   open max|delta|   (bit difference per position)");

    let mut past_identical = true;
    for pos in 0..T {
        let m = delta_at(&masked_a, &masked_b, pos);
        let o = delta_at(&open_a, &open_b, pos);
        let note = if pos < POKED {
            // Before the poke: the future is invisible, so nothing may move.
            past_identical &= m == 0.0;
            if m == 0.0 { "  untouched" } else { "  LEAKED" }
        } else {
            "  expected to move"
        };
        println!("  {pos:3}   {m:14.8}   {o:14.8}{note}");
    }

    // --- the claim, asserted rather than asserted-in-prose -------------------
    assert!(
        past_identical,
        "a past position moved — the mask is not protecting the past"
    );
    assert!(
        delta_at(&masked_a, &masked_b, POKED) > 1e-6,
        "the poked position did not move — the block is ignoring its input"
    );
    assert!(
        delta_at(&open_a, &open_b, 0) > 1e-6,
        "without a mask position 0 did not move — this control is not working"
    );

    println!("\n  causal: positions 0..{POKED} unchanged, {POKED} moved        ok");
    println!("  open:   position 0 moved too — the mask is the only thing stopping it");
    // NOTE (efficiency): this file reruns the full T x T twice on purpose — that
    // is how you *prove* the property rather than assume it. Real generation is
    // cheaper: since rows 0..t never change when token t+1 arrives, you compute
    // one new row and keep the past K/V (a KV cache) — O(T*d) per step, not
    // O(T^2*d). The full matrix is only needed when training many positions at
    // once, which is what GPUs are good at.
    println!("attn_3_causal: the future cannot reach the past — rung 4 can add residuals.");
    Ok(())
}
