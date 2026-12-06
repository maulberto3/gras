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
    // eli5: an empty batch has no average to take — hand back a zero, not NaN.
    if shape[0] * shape[1] == 0 {
        return Ok(Variable::new(
            flodl::Tensor::from_f32(&[0.0], &[1], pred.data().device())?,
            false,
        ));
    }
    // eli5: logsumexp is the "total evidence" over the whole vocabulary, done in
    // a way that cannot overflow; the gather picks the one score that mattered.
    let total = pred.logsumexp(-1, false)?; // [batch, time]
    let index = y.data().reshape(&[shape[0], shape[1], 1])?; // gather wants the same rank
    let picked = pred.gather(-1, &index)?.reshape(&[shape[0], shape[1]])?;
    Ok(total.sub(&picked)?.mean()?)
}

/// [`next_token_nll_loss`] as one `f32` — the ranking number the race reports.
///
/// eli5: the race must optimise the same quantity it prints, so the fitness
/// scorer calls this and the trainer passes `next_token_nll_loss` above.
pub fn next_token_nll(pred: &Variable, y: &Variable) -> Result<f32> {
    Ok(next_token_nll_loss(pred, y)?.data().item()? as f32)
}
