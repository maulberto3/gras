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
    Variable::new(Tensor::from_i64(xs, shape, Device::CPU).unwrap(), false)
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

/// Mean gold probability, worked out by hand: position 0 is a coin flip over two
/// characters (`0.5`), position 1 gives its truth `e/(1+e) ≈ 0.7311`, so the
/// mean is `0.6156` — the same 1-of-2 hit count accuracy reports as `0.5`.
#[test]
fn next_token_mean_prob_reads_the_gold_probability_not_the_argmax() {
    let pred = var(&[0.0, 0.0, 0.0, 1.0], &[1, 2, 2]);
    let target = ids(&[0, 1], &[1, 2]);
    let expected = (0.5 + std::f32::consts::E / (1.0 + std::f32::consts::E)) / 2.0;
    let got = next_token_mean_prob(&pred, &target).unwrap();
    assert!(
        (got - expected).abs() < 1e-5,
        "expected {expected}, got {got}"
    );

    // Same hits, different confidence: both nets are 2-for-2 by argmax, but the
    // second one is near-certain on position 0 and must score higher.
    let sure = var(&[4.0, 0.0, 0.0, 1.0], &[1, 2, 2]);
    let sure_got = next_token_mean_prob(&sure, &target).unwrap();
    assert!(
        sure_got > got,
        "a sharper hit must score higher: {sure_got} <= {got}"
    );
    assert!(
        (next_token_accuracy(&pred, &target).unwrap()
            - next_token_accuracy(&sure, &target).unwrap())
        .abs()
            < 1e-6,
        "accuracy cannot see the confidence change this metric is for"
    );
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

/// The stratified weights are mean-ONE over the characters that appear, scale as
/// `1/frequency` for `alpha = 1`, and leave an unseen id at zero (it can never be
/// a target, so it must not silently become a weight).
#[test]
fn inverse_frequency_weights_are_mean_one_and_ignore_unseen_ids() {
    let w = inverse_frequency_weights(&[0, 1000, 250, 250], 1.0, 10.0);
    assert_eq!(w[0], 0.0, "an unseen id must carry no weight");
    let mean = (w[1] + w[2] + w[3]) / 3.0;
    assert!((mean - 1.0).abs() < 1e-5, "mean {mean}");
    // 4x rarer => 4x the weight under full inverse frequency.
    assert!((w[2] / w[1] - 4.0).abs() < 1e-4, "{} vs {}", w[2], w[1]);
    // `alpha = 0` is plain NLL: every present token weighs the same.
    let plain = inverse_frequency_weights(&[0, 1000, 250, 250], 0.0, 10.0);
    assert_eq!(&plain[1..], &[1.0, 1.0, 1.0]);
}

/// With uniform weights the stratified loss IS the plain NLL — the two share one
/// torso, so this pins that they cannot drift apart.
#[test]
fn weighted_nll_with_uniform_weights_equals_the_plain_loss() {
    let pred = var(&[0.0, 0.0, 1.0, 0.0], &[1, 2, 2]);
    let target = ids(&[0, 1], &[1, 2]);
    let plain = next_token_nll(&pred, &target).unwrap();
    let got = next_token_weighted_nll_loss(&pred, &target, &[1.0, 1.0])
        .unwrap()
        .data()
        .item()
        .unwrap() as f32;
    assert!((got - plain).abs() < 1e-5, "plain {plain}, weighted {got}");
}

/// Weighting is per GOLD token and normalised by the weight sum: 1 and 3 on two
/// positions of `ln 2` and `ln(1+e)` must be `(ln2 + 3 ln(1+e)) / 4`, not the
/// unweighted mean and not the weighted sum.
#[test]
fn weighted_nll_counts_each_gold_token_by_its_weight() {
    let pred = var(&[0.0, 0.0, 1.0, 0.0], &[1, 2, 2]);
    let target = ids(&[0, 1], &[1, 2]);
    let expected = (2.0f32.ln() + 3.0 * (1.0 + std::f32::consts::E).ln()) / 4.0;
    let got = next_token_weighted_nll_loss(&pred, &target, &[1.0, 3.0])
        .unwrap()
        .data()
        .item()
        .unwrap() as f32;
    assert!(
        (got - expected).abs() < 1e-5,
        "expected {expected}, got {got}"
    );
}

/// Position weights stay mean-ONE and move from flat at 0 to a linear ramp at
/// 1: the last position is `time` times the first, with intermediate blends
/// between them.
#[test]
fn position_weights_are_mean_one_and_blend_from_uniform_to_linear() {
    assert_eq!(position_weights(4, 0.0), vec![1.0; 4]);
    let ramp = position_weights(4, 1.0);
    assert!((ramp.iter().sum::<f32>() / 4.0 - 1.0).abs() < 1e-6);
    assert!((ramp[3] / ramp[0] - 4.0).abs() < 1e-5, "{ramp:?}");
    let half = position_weights(4, 0.5);
    assert!((half.iter().sum::<f32>() / 4.0 - 1.0).abs() < 1e-6);
    assert!(half[3] > half[0], "later positions weigh more: {half:?}");
    assert!(half[3] < ramp[3], "a blend stays below the full ramp");
    assert!(position_weights(0, 0.5).is_empty());
    assert_eq!(position_weights(3, f32::NAN), vec![1.0; 3]);
}

/// Position weighting with blend 0 is the plain NLL; a positive blend makes the
/// later (more contextual) position count more when its loss is larger.
#[test]
fn position_weighted_nll_is_plain_at_zero_and_weights_later_positions_more() {
    let pred = var(&[0.0, 0.0, 1.0, 0.0], &[1, 2, 2]);
    let target = ids(&[0, 1], &[1, 2]);
    let ln2 = 2.0f32.ln();
    let lne = (1.0 + std::f32::consts::E).ln();
    let plain = next_token_nll(&pred, &target).unwrap();
    let zero = next_token_position_nll_loss(&pred, &target, 0.0)
        .unwrap()
        .data()
        .item()
        .unwrap() as f32;
    assert!((zero - plain).abs() < 1e-5, "plain {plain}, zero {zero}");
    // T=2, blend 0.5: weights are 5/6 and 7/6 (mean 1).
    let expected = (5.0 / 6.0 * ln2 + 7.0 / 6.0 * lne) / 2.0;
    let got = next_token_position_nll_loss(&pred, &target, 0.5)
        .unwrap()
        .data()
        .item()
        .unwrap() as f32;
    assert!(
        got > plain,
        "later position has the larger loss: {got} vs {plain}"
    );
    assert!(
        (got - expected).abs() < 1e-5,
        "expected {expected}, got {got}"
    );
}

/// Token-frequency and position weights multiply per position and share one
/// normalisation, so rare-token balancing is not undone by context blending.
#[test]
fn weighted_nll_with_position_multiplies_both_weights() {
    let pred = var(&[0.0, 0.0, 1.0, 0.0], &[1, 2, 2]);
    let target = ids(&[0, 1], &[1, 2]);
    let ln2 = 2.0f32.ln();
    let lne = (1.0 + std::f32::consts::E).ln();
    let w0 = 1.0 * 5.0 / 6.0;
    let w1 = 3.0 * 7.0 / 6.0;
    let expected = (w0 * ln2 + w1 * lne) / (w0 + w1);
    let got = next_token_weighted_nll_loss_with_position(&pred, &target, &[1.0, 3.0], 0.5)
        .unwrap()
        .data()
        .item()
        .unwrap() as f32;
    assert!(
        (got - expected).abs() < 1e-5,
        "expected {expected}, got {got}"
    );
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
