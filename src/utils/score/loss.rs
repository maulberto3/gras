//! Losses — differentiable objectives (softmax cross-entropy, focal, next-token NLL).
//! Each one returns either a `Variable` (for backward) or the same number as `f32` (for ranking).

use flodl::Variable;
use flodl::tensor::Result;

/// Softmax cross-entropy against a **one-hot** target, computed as `−mean(one_hot ·
/// log_softmax(pred))` (lower = better).
pub fn cross_entropy_onehot(pred: &Variable, y: &Variable) -> Result<f32> {
    let n = y.data().shape()[0] as f32;
    if n == 0.0 {
        return Ok(0.0);
    }
    let ls = pred.data().log_softmax(1)?;
    let masked = ls.mul(&y.data())?;
    Ok(-masked.sum()?.item()? as f32 / n)
}

/// Label-smoothed CE loss (for backward): the one-hot target is softened
/// `1−ε` on the true class and `ε/n_classes` elsewhere. `ε = 0` = plain CE.
pub fn label_smoothing_cross_entropy_loss(
    pred: &Variable,
    y: &Variable,
    smoothing: f32,
) -> Result<Variable> {
    let n_classes = y.data().shape()[1] as f32;
    let scale = flodl::Tensor::from_f32(&[1.0 - smoothing], &[1], y.data().device())?;
    let off = flodl::Tensor::from_f32(&[smoothing / n_classes], &[1], y.data().device())?;
    let smoothed_y = y.data().mul(&scale)?.add(&off)?;
    cross_entropy_onehot_loss(pred, &Variable::new(smoothed_y, false))
}

/// Focal loss against a ONE-HOT target: `−(1−p_t)^γ·log p_t`, averaged over rows.
pub fn focal_loss_onehot(pred: &Variable, y: &Variable, gamma: f32) -> Result<Variable> {
    let log_p = pred.data().log_softmax(1)?;
    // One term per row: the true class's log-probability, then its probability.
    let log_pt = log_p.mul(&y.data())?.sum_dims(&[1], false)?;
    let pt = log_pt.exp()?;
    // (1 − p_t)^γ — the modulating factor.
    let weight = pt.neg()?.add_scalar(1.0)?.pow_scalar(gamma as f64)?;
    // mean over rows of −(1−p_t)^γ log p_t, matching the CE reduction.
    let per_row = weight.mul(&log_pt)?.neg()?;
    Ok(Variable::new(per_row.mean()?, false))
}

/// Softmax cross-entropy loss tensor (for backward).
pub fn cross_entropy_onehot_loss(pred: &Variable, y: &Variable) -> Result<Variable> {
    let ls = pred.data().log_softmax(1)?;
    let masked = ls.mul(&y.data())?;
    let neg = flodl::Tensor::from_f32(&[-1.0], &[1], masked.device())?;
    let n = flodl::Tensor::from_f32(&[y.data().shape()[0] as f32], &[1], y.data().device())?;
    Ok(Variable::new(masked.sum()?.mul(&neg)?.div(&n)?, false))
}

/// Per-token weights for a STRATIFIED (inverse-frequency) next-token loss.
///
/// eli5: a rare character is easy to ignore when 16% of the corpus is a space.
/// Weighting token `t` by `(mean / count_t)^alpha` makes every character pay
/// roughly the same total attention, so the model cannot win by always picking
/// the frequent ones. `alpha = 0` is plain NLL; `alpha = 0.5` is the usual
/// gentle correction; `alpha = 1` is full inverse frequency.
///
/// The returned weights are mean-ONE over the tokens that actually appear, so
/// the loss keeps the NLL's scale, and are capped at `cap` so a character seen
/// once cannot dominate a step. An unseen id gets weight 0.
pub fn inverse_frequency_weights(counts: &[u64], alpha: f32, cap: f32) -> Vec<f32> {
    let mut weights = vec![0.0f32; counts.len()];
    let present: Vec<usize> = (0..counts.len()).filter(|&i| counts[i] > 0).collect();
    if present.is_empty() || !alpha.is_finite() || alpha <= 0.0 {
        for &i in &present {
            weights[i] = 1.0;
        }
        return weights;
    }
    let total: u64 = present.iter().map(|&i| counts[i]).sum();
    let mean = total as f32 / present.len() as f32;
    let cap = if cap.is_finite() && cap > 0.0 {
        cap
    } else {
        f32::INFINITY
    };
    let mut raw: Vec<(usize, f32)> = present
        .iter()
        .map(|&i| {
            let ratio = mean / counts[i] as f32;
            (i, ratio.powf(alpha).min(cap))
        })
        .collect();
    // Renormalise to mean 1 over the present tokens: the weighted mean NLL then
    // stays on the same scale as the plain one, so two runs are comparable.
    let raw_mean = raw.iter().map(|&(_, w)| w).sum::<f32>() / raw.len() as f32;
    if raw_mean > 0.0 {
        for (_, w) in &mut raw {
            *w /= raw_mean;
        }
    }
    for (i, w) in raw {
        weights[i] = w;
    }
    weights
}

/// Per-position next-token NLL as a `[batch, time]` variable — the shared torso
/// of [`next_token_nll_loss`] and [`next_token_weighted_nll_loss`].
fn next_token_nll_rows(pred: &Variable, y: &Variable) -> Result<Variable> {
    let shape = pred.data().shape();
    if shape.len() != 3 {
        return Err(flodl::tensor::TensorError::new(&format!(
            "next_token_nll_loss expects [batch, time, vocab], got {shape:?}"
        )));
    }
    let y_shape = y.data().shape();
    if y_shape != [shape[0], shape[1]] || y.data().dtype() != flodl::DType::Int64 {
        return Err(flodl::tensor::TensorError::new(&format!(
            "next_token_nll_loss expects Int64 targets [batch, time] = {:?}, got {:?} {:?}",
            [shape[0], shape[1]],
            y.data().dtype(),
            y_shape
        )));
    }
    let total = pred.logsumexp(-1, false)?; // [batch, time]
    let index = y.data().reshape(&[shape[0], shape[1], 1])?;
    let picked = pred.gather(-1, &index)?.reshape(&[shape[0], shape[1]])?;
    total.sub(&picked)
}

/// Per-position weights for next-token NLL, mean ONE over the `time` positions.
///
/// `blend = 0.0` is uniform (every position weight `1.0`); `blend = 1.0` is the
/// full linear context ramp (`(i + 1) / mean(i + 1)`, so the last position has
/// `time` times the weight of the first); values between blend the two. This
/// leaves the loss scale unchanged, so it can be compared directly with plain NLL.
pub fn position_weights(time: usize, blend: f32) -> Vec<f32> {
    if time == 0 {
        return Vec::new();
    }
    let blend = if blend.is_finite() {
        blend.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let t = time as f32;
    let linear_mean = (t + 1.0) / 2.0;
    (0..time)
        .map(|i| {
            let linear = (i + 1) as f32 / linear_mean;
            (1.0 - blend) + blend * linear
        })
        .collect()
}

/// Shared weighted NLL: optional per-TOKEN weights (`weights[id]`) multiplied by
/// an optional per-POSITION blend, all divided by the total weight so the result
/// stays a weighted average NLL.
fn next_token_nll_weighted_impl(
    pred: &Variable,
    y: &Variable,
    token_weights: Option<&[f32]>,
    position_blend: f32,
) -> Result<Variable> {
    let shape = pred.data().shape();
    let rows = next_token_nll_rows(pred, y)?;
    if shape[0] * shape[1] == 0 {
        return Ok(Variable::new(
            flodl::Tensor::from_f32(&[0.0], &[1], pred.data().device())?,
            false,
        ));
    }
    let time = shape[1] as usize;
    let pos = position_weights(time, position_blend);
    let per_position: Vec<f32> = match token_weights {
        Some(weights) => {
            let ids = y.data().to_i64_vec()?;
            ids.iter()
                .enumerate()
                .map(|(i, &id)| {
                    weights.get(id as usize).copied().unwrap_or(0.0) * pos[i % time]
                })
                .collect()
        }
        None => {
            let mut all = Vec::with_capacity((shape[0] * shape[1]) as usize);
            for _ in 0..shape[0] {
                all.extend_from_slice(&pos);
            }
            all
        }
    };
    let w = flodl::Tensor::from_f32(&per_position, &[shape[0], shape[1]], pred.data().device())?;
    let weight_sum = w.sum()?.item()? as f32;
    // eli5: every weight this batch touched was zero — no weighted average
    // exists, so fall back to the plain mean rather than divide by zero.
    if weight_sum <= 0.0 {
        return rows.mean();
    }
    let denom = flodl::Tensor::from_f32(&[weight_sum], &[1], pred.data().device())?;
    rows.mul(&Variable::new(w, false))?
        .sum()?
        .div(&Variable::new(denom, false))
}

/// [`next_token_nll_loss`] with a per-TOKEN weight table (`weights[id]`): the
/// same rows, each multiplied by the weight of the character that actually came
/// next, then divided by the total weight — a weighted average, not a weighted
/// sum, so the number stays an NLL.
///
/// eli5: [`inverse_frequency_weights`] says how much each character should
/// count; this is the loss that actually counts it that way.
pub fn next_token_weighted_nll_loss(
    pred: &Variable,
    y: &Variable,
    weights: &[f32],
) -> Result<Variable> {
    next_token_nll_weighted_impl(pred, y, Some(weights), 0.0)
}

/// [`next_token_nll_loss`] weighted by WINDOW POSITION (`blend` from
/// [`position_weights`]): later positions, which have more left context, can
/// count more while earlier positions still contribute. `blend = 0` is the
/// plain equal-position NLL.
pub fn next_token_position_nll_loss(
    pred: &Variable,
    y: &Variable,
    blend: f32,
) -> Result<Variable> {
    next_token_nll_weighted_impl(pred, y, None, blend)
}

/// [`next_token_weighted_nll_loss`] with a per-POSITION context blend applied
/// at the same time: the two weights multiply per target position, then the
/// total is normalised by their sum.
pub fn next_token_weighted_nll_loss_with_position(
    pred: &Variable,
    y: &Variable,
    weights: &[f32],
    position_blend: f32,
) -> Result<Variable> {
    next_token_nll_weighted_impl(pred, y, Some(weights), position_blend)
}

/// Next-token negative log-likelihood for a `[batch, time, vocab]` prediction
/// and **integer** targets `[batch, time]` (for backward).
///
/// eli5: for each position, `log(sum(exp(all scores)))` minus `the score of the
/// character that actually came next` is exactly `−log p(correct)`. That is the
/// same number the softmax cross-entropy gives, but it never builds a
/// probability table and never needs a one-hot target — so the only big tensor
/// left is the prediction itself.
///
/// The tabular [`cross_entropy_onehot_loss`] cannot be reused here: it softmaxes
/// dim 1, which on this rank is **time**, so it would quietly optimise the wrong
/// axis and still return a plausible-looking number.
pub fn next_token_nll_loss(pred: &Variable, y: &Variable) -> Result<Variable> {
    let shape = pred.data().shape();
    // eli5: an empty batch has no average to take — hand back a zero, not NaN.
    if shape.len() == 3 && shape[0] * shape[1] == 0 {
        return Ok(Variable::new(
            flodl::Tensor::from_f32(&[0.0], &[1], pred.data().device())?,
            false,
        ));
    }
    // eli5: logsumexp is the "total evidence" over the whole vocabulary, done in
    // a way that cannot overflow; the gather picks the one score that mattered.
    next_token_nll_rows(pred, y)?.mean()
}

/// [`next_token_nll_loss`] as one `f32` — the ranking number the race reports.
///
/// eli5: the race must optimise the same quantity it prints, so the fitness
/// scorer calls this and the trainer passes `next_token_nll_loss` above.
pub fn next_token_nll(pred: &Variable, y: &Variable) -> Result<f32> {
    Ok(next_token_nll_loss(pred, y)?.data().item()? as f32)
}
