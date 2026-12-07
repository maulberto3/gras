//! Tests for both halves — the metric scorers and the differentiable losses.

use super::loss::*;
use super::metric::*;
use flodl::{Device, Tensor, Variable};


fn var(xs: &[f32], shape: &[i64]) -> Variable {
    Variable::new(Tensor::from_f32(xs, shape, Device::CPU).unwrap(), false)
}

/// Three rows, one target class each; row 2 puts its truth SECOND.
fn three_class_case() -> (Variable, Variable) {
    (
        var(
            &[
                3.0, 0.0, 0.0, // truth 0 — top-1
                0.0, 3.0, 0.5, // truth 1 — top-1
                0.0, 3.0, 1.0, // truth 2 — ranked 3rd, so top-2 hit, top-1 miss
            ],
            &[3, 3],
        ),
        var(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[3, 3]),
    )
}

#[test]
fn top_k_is_accuracy_at_one_and_inclusive_at_the_class_count() {
    let (pred, y) = three_class_case();
    let one = top_k_accuracy_score(&pred, &y, 1).unwrap();
    let acc = accuracy_score(&pred, &y).unwrap();
    assert!(
        (one - acc).abs() < 1e-6,
        "k=1 must BE accuracy: {one} vs {acc}"
    );
    assert!((one - 2.0 / 3.0).abs() < 1e-6, "k=1 = {one}");
    // Row 2's truth is second, so k=2 accepts every row.
    assert!((top_k_accuracy_score(&pred, &y, 2).unwrap() - 1.0).abs() < 1e-6);
    // k beyond the class count is clamped, not an error.
    assert!((top_k_accuracy_score(&pred, &y, 99).unwrap() - 1.0).abs() < 1e-6);
    // k=0 is meaningless and clamps up to k=1 rather than scoring 0 rows.
    assert!((top_k_accuracy_score(&pred, &y, 0).unwrap() - one).abs() < 1e-6);
}

fn binary_case(positive_scores: &[f32; 4]) -> (Variable, Variable) {
    // Class-1 scores: rows 0 and 1 are positive, rows 2 and 3 negative.
    let mut xs = Vec::new();
    for s in positive_scores {
        xs.push(1.0 - s);
        xs.push(*s);
    }
    (
        var(&xs, &[4, 2]),
        var(&[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0], &[4, 2]),
    )
}

#[test]
fn auroc_is_one_perfect_zero_reversed_half_tied() {
    let perfect = auroc_score(
        &binary_case(&[0.9, 0.8, 0.2, 0.1]).0,
        &binary_case(&[0.9, 0.8, 0.2, 0.1]).1,
    )
    .unwrap();
    assert!(
        (perfect - 1.0).abs() < 1e-6,
        "perfect separation = {perfect}"
    );
    let reversed = auroc_score(
        &binary_case(&[0.1, 0.2, 0.8, 0.9]).0,
        &binary_case(&[0.1, 0.2, 0.8, 0.9]).1,
    )
    .unwrap();
    assert!(reversed.abs() < 1e-6, "reversed separation = {reversed}");
    let tied = auroc_score(
        &binary_case(&[0.5, 0.5, 0.5, 0.5]).0,
        &binary_case(&[0.5, 0.5, 0.5, 0.5]).1,
    )
    .unwrap();
    assert!(
        (tied - 0.5).abs() < 1e-6,
        "all tied = {tied}, expected a coin flip"
    );
}

/// Integer targets (Int64), the shape the cache writes.
fn ids(xs: &[i64], shape: &[i64]) -> Variable {
    Variable::new(
        Tensor::from_i64(xs, shape, Device::CPU).unwrap(),
        false,
    )
}

/// Two positions, two characters, worked out by hand: position 0 is a coin
/// flip (`ln 2`), position 1 softly prefers the WRONG character (`ln(1+e)`),
/// and the loss is the mean of the two. Any softmax over time instead of
/// vocab lands on a different number, so this pins the axis — and the ids
/// version must agree with the one-hot version exactly.
#[test]
fn next_token_nll_matches_the_hand_computed_grid() {
    let pred = var(&[0.0, 0.0, 1.0, 0.0], &[1, 2, 2]);
    let target = ids(&[0, 1], &[1, 2]);
    let expected = (2.0f32.ln() + (1.0 + std::f32::consts::E).ln()) / 2.0;
    let got = next_token_nll(&pred, &target).unwrap();
    assert!(
        (got - expected).abs() < 1e-5,
        "hand-computed {expected}, got {got}"
    );
    // eli5: the ids shortcut must equal the textbook one-hot formula, so
    // the reference is recomputed right here instead of trusted.
    let onehot = var(&[1.0, 0.0, 0.0, 1.0], &[1, 2, 2]);
    let reference = pred
        .data()
        .log_softmax(-1)
        .unwrap()
        .mul(&onehot.data())
        .unwrap()
        .sum()
        .unwrap()
        .item()
        .unwrap() as f32
        / -2.0;
    assert!(
        (reference - expected).abs() < 1e-5,
        "one-hot reference = {reference}"
    );
}

/// Next-token accuracy counts POSITIONS, not rows: one hit in three misses.
#[test]
fn next_token_accuracy_counts_positions() {
    // [1, 3, 3]: position 0 is right, positions 1 and 2 are wrong.
    let pred = var(
        &[
            2.0, 0.0, 0.0, // argmax 0 — truth 0, hit
            0.0, 2.0, 0.0, // argmax 1 — truth 2, miss
            2.0, 0.0, 0.0, // argmax 0 — truth 2, miss
        ],
        &[1, 3, 3],
    );
    let target = ids(&[0, 2, 2], &[1, 3]);
    let acc = next_token_accuracy(&pred, &target).unwrap();
    assert!((acc - 1.0 / 3.0).abs() < 1e-6, "got {acc}");
    // The rank it refuses is the tabular one: a class axis in the wrong place
    // would still return a plausible number.
    let flat = var(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[3, 3]);
    assert!(next_token_accuracy(&flat, &target).is_err());
}

/// The tabular loss and this one are NOT interchangeable: this rank-2 input
/// is rejected loudly instead of being averaged over the wrong axis.
#[test]
fn next_token_loss_refuses_a_rank_the_engine_cannot_mean_over() {
    let pred = var(&[0.0, 0.0, 1.0, 0.0], &[2, 2]);
    let target = ids(&[0, 1], &[1, 2]);
    assert!(next_token_nll(&pred, &target).is_err());
}

/// A float target is the classic mix-up: it looks like `[batch, time]`, but
/// gather needs ids. Say so instead of surfacing a libtorch shape error.
#[test]
fn next_token_nll_refuses_float_targets() {
    let pred = var(&[0.0, 0.0, 1.0, 0.0], &[1, 2, 2]);
    let float_target = var(&[0.0, 1.0], &[1, 2]);
    assert!(next_token_nll(&pred, &float_target).is_err());
}

#[test]
fn auroc_on_one_class_says_the_exam_cannot_tell() {
    // Every target row positive: no negative pair exists, so 0.5 (never NaN).
    let pred = var(&[0.9, 0.8, 0.7, 0.6], &[4, 1]);
    let y = var(&[1.0, 1.0, 1.0, 1.0], &[4, 1]);
    let got = auroc_score(&pred, &y).unwrap();
    assert!((got - 0.5).abs() < 1e-6, "single-class AUROC = {got}");
    assert!(got.is_finite());
}
