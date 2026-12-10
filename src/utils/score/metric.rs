//! Metrics — scored values that describe a prediction (accuracy, AUROC, R², …).
//! Higher-is-better unless the doc says otherwise; the fitness layer picks the direction.

use flodl::Variable;
use flodl::tensor::Result;

/// `1 − SS_res/SS_tot` — fraction of target variance explained (higher = better; `1.0` = perfect).
pub fn r2_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let t = y.data().to_f32_vec()?;
    let p = pred.data().to_f32_vec()?;
    let n = t.len() as f32;
    if n == 0.0 {
        return Ok(0.0);
    }
    let mean_t = t.iter().sum::<f32>() / n;
    let ss_tot: f32 = t.iter().map(|&v| (v - mean_t).powi(2)).sum();
    let ss_res: f32 = t.iter().zip(&p).map(|(&a, &b)| (a - b).powi(2)).sum();
    if ss_tot.abs() < f32::EPSILON {
        return Ok(if ss_res.abs() < f32::EPSILON {
            1.0
        } else {
            0.0
        });
    }
    Ok(1.0 - ss_res / ss_tot)
}

/// Argmax class index per row, as plain `Vec<i64>`.
pub fn argmax_classes(pred: &Variable, y: &Variable) -> Result<(Vec<i64>, Vec<i64>)> {
    let pa = pred.data().argmax(1, false)?.to_i64_vec()?;
    let ta = y.data().argmax(1, false)?.to_i64_vec()?;
    Ok((pa, ta))
}

/// Fraction of rows whose argmax class matches the target (higher = better).
pub fn accuracy_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let (pa, ta) = argmax_classes(pred, y)?;
    let n = pa.len() as f32;
    if n == 0.0 {
        return Ok(0.0);
    }
    Ok(pa.iter().zip(&ta).filter(|(a, b)| a == b).count() as f32 / n)
}

/// Fraction of next-token positions whose argmax equals the target id.
///
/// eli5: `pred` is `[batch, time, vocab]` and `y` is the Int64 `[batch, time]`
/// of the tokens that actually came next. This is `accuracy_score` with the
/// class axis moved to the last dim: the sequence twin of a classification
/// metric, so a race can rank on "how often right" while the trainer still
/// minimizes the next-token NLL.
pub fn next_token_accuracy(pred: &Variable, y: &Variable) -> Result<f32> {
    let shape = pred.data().shape().to_vec();
    if shape.len() != 3 {
        return Err(flodl::tensor::TensorError::new(&format!(
            "next_token_accuracy expects [batch, time, vocab], got {shape:?}"
        )));
    }
    let y_shape = y.data().shape().to_vec();
    if y_shape != [shape[0], shape[1]] || y.data().dtype() != flodl::DType::Int64 {
        return Err(flodl::tensor::TensorError::new(&format!(
            "next_token_accuracy expects Int64 targets [batch, time] = {:?}, got {:?} {:?}",
            [shape[0], shape[1]],
            y.data().dtype(),
            y_shape
        )));
    }
    // eli5: an empty batch has no positions to be right about.
    if shape[0] * shape[1] == 0 {
        return Ok(0.0);
    }
    let picked = pred.data().argmax(-1, false)?.to_i64_vec()?;
    let target = y.data().to_i64_vec()?;
    let hits = picked.iter().zip(&target).filter(|(a, b)| a == b).count();
    Ok(hits as f32 / picked.len() as f32)
}

/// Mean probability the net puts on the token that actually came next.
///
/// eli5: `next_token_accuracy` is a coin flip per position — right or wrong —
/// so it can only land on `hits / positions` and ties everything that agrees on
/// the count. This scores the SAME positions with the probability the gold
/// token was given, so a net that is barely top-1 and one that is confidently
/// right stop looking identical. Range 0–1, higher = better, no lattice.
///
/// Note it is the ARITHMETIC mean of `p(gold)`, not `exp(-nll)`: the latter is
/// the geometric mean and always the smaller of the two (Jensen), so a run that
/// ranks on this will read slightly higher than `e^-loss` on the same batch.
pub fn next_token_mean_prob(pred: &Variable, y: &Variable) -> Result<f32> {
    let shape = pred.data().shape().to_vec();
    if shape.len() != 3 {
        return Err(flodl::tensor::TensorError::new(&format!(
            "next_token_mean_prob expects [batch, time, vocab], got {shape:?}"
        )));
    }
    let y_shape = y.data().shape().to_vec();
    if y_shape != [shape[0], shape[1]] || y.data().dtype() != flodl::DType::Int64 {
        return Err(flodl::tensor::TensorError::new(&format!(
            "next_token_mean_prob expects Int64 targets [batch, time] = {:?}, got {:?} {:?}",
            [shape[0], shape[1]],
            y.data().dtype(),
            y_shape
        )));
    }
    // eli5: an empty batch has no probability mass to average.
    if shape[0] * shape[1] == 0 {
        return Ok(0.0);
    }
    // eli5: log-softmax keeps the numbers stable for very confident or very
    // wrong logits; one exp brings the gold probability back, and the mean
    // over positions is the score.
    let log_p = pred.data().log_softmax(-1)?; // [batch, time, vocab]
    let index = y.data().reshape(&[shape[0], shape[1], 1])?; // gather wants the same rank
    let gold = log_p.gather(-1, &index)?.reshape(&[shape[0], shape[1]])?;
    Ok(gold.exp()?.mean()?.item()? as f32)
}

/// Macro F1 from argmax class vectors (per-class F1 averaged over classes).
pub fn f1_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let (pa, ta) = argmax_classes(pred, y)?;
    let classes = y.data().shape()[1] as usize;
    // eli5: average the F1 score of each class, where F1 = 2 * precision * recall / (precision + recall)
    Ok(f1_from_vecs(&pa, &ta, classes))
}

/// Macro F1 from precomputed argmax vectors.
pub fn f1_from_vecs(pa: &[i64], ta: &[i64], classes: usize) -> f32 {
    if classes == 0 || pa.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for c in 0..classes as i64 {
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        for (p, t) in pa.iter().zip(ta.iter()) {
            match (*p == c, *t == c) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_ += 1,
                (false, false) => {}
            }
        }
        let denom = (tp + fp + tp + fn_) as f32;
        if denom > 0.0 {
            sum += 2.0 * tp as f32 / denom;
        }
    }
    sum / classes as f32
}

/// Macro precision from argmax class vectors.
pub fn precision_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let (pa, ta) = argmax_classes(pred, y)?;
    let classes = y.data().shape()[1] as usize;
    // eli5: average the precision of each class, where precision = TP / (TP + FP)
    Ok(precision_from_vecs(&pa, &ta, classes))
}

/// Macro RECALL from argmax class vectors (higher = better).
pub fn recall_from_vecs(pa: &[i64], ta: &[i64], classes: usize) -> f32 {
    if classes == 0 || pa.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    let mut present = 0usize;
    for c in 0..classes as i64 {
        let (mut tp, mut fn_) = (0usize, 0usize);
        for (p, t) in pa.iter().zip(ta.iter()) {
            if *t == c {
                if *p == c {
                    tp += 1;
                } else {
                    fn_ += 1;
                }
            }
        }
        if tp + fn_ > 0 {
            sum += tp as f32 / (tp + fn_) as f32;
            present += 1;
        }
    }
    if present == 0 {
        0.0
    } else {
        sum / present as f32
    }
}

/// Macro recall (higher = better) — [`recall_from_vecs`] over argmax vectors.
pub fn recall_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let (pa, ta) = argmax_classes(pred, y)?;
    let classes = y.data().shape()[1] as usize;
    Ok(recall_from_vecs(&pa, &ta, classes))
}

/// BALANCED accuracy: the mean of per-class `(TP + TN) / n` over the classes the TARGET contains
/// (higher = better).
pub fn balanced_accuracy_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let (pa, ta) = argmax_classes(pred, y)?;
    let classes = y.data().shape()[1] as usize;
    if classes == 0 || pa.is_empty() {
        return Ok(0.0);
    }
    let n = pa.len() as f32;
    let mut sum = 0.0f32;
    let mut present = 0usize;
    for c in 0..classes as i64 {
        let mut present_in_target = false;
        let mut correct = 0usize;
        for (p, t) in pa.iter().zip(ta.iter()) {
            // Per-class accuracy counts EVERY row: right for this class (TP) plus
            // right for another one while the label is not this class (TN).
            if (*p == c) == (*t == c) {
                correct += 1;
            }
            if *t == c {
                present_in_target = true;
            }
        }
        if present_in_target {
            sum += correct as f32 / n;
            present += 1;
        }
    }
    Ok(if present == 0 {
        0.0
    } else {
        sum / present as f32
    })
}

/// TOP-K accuracy: the share of rows whose TARGET class is among the net's `k` highest-scoring
/// classes (higher = better).
pub fn top_k_accuracy_score(pred: &Variable, y: &Variable, k: usize) -> Result<f32> {
    let shape = pred.data().shape();
    let rows = shape[0] as usize;
    let classes = shape[1] as usize;
    if rows == 0 || classes == 0 {
        return Ok(0.0);
    }
    let k = k.clamp(1, classes);
    let (_, ta) = argmax_classes(pred, y)?;
    let p = pred.data().to_f32_vec()?;
    let mut hits = 0usize;
    for r in 0..rows {
        let truth = ta.get(r).copied().unwrap_or(-1);
        if truth < 0 || truth as usize >= classes {
            continue;
        }
        let row = &p[r * classes..(r + 1) * classes];
        let target = row[truth as usize];
        let strictly_better = row.iter().filter(|v| **v > target).count();
        if strictly_better < k {
            hits += 1;
        }
    }
    Ok(hits as f32 / rows as f32)
}

/// AUROC — area under the ROC curve for BINARY classification (higher = better; `0.5` = a coin
/// flip).
pub fn auroc_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let p_shape = pred.data().shape().to_vec();
    let t_shape = y.data().shape().to_vec();
    let rows = p_shape[0] as usize;
    if rows == 0 {
        return Ok(0.5);
    }
    let p_cols = *p_shape.get(1).unwrap_or(&1) as usize;
    let t_cols = *t_shape.get(1).unwrap_or(&1) as usize;
    let p = pred.data().to_f32_vec()?;
    let t = y.data().to_f32_vec()?;
    // Positive-class score per row: the class-1 column when there is one, else
    // only column. NaN sorts to the end under `total_cmp` — deterministic either way.
    let mut pairs: Vec<(f32, bool)> = (0..rows)
        .map(|r| {
            let score = if p_cols >= 2 {
                p[r * p_cols + 1]
            } else {
                p[r * p_cols]
            };
            let positive = if t_cols >= 2 {
                t[r * t_cols + 1] > 0.5
            } else {
                t[r * t_cols] > 0.5
            };
            (score, positive)
        })
        .collect();
    let n_pos = pairs.iter().filter(|(_, pos)| *pos).count();
    let n_neg = rows - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return Ok(0.5);
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Mann–Whitney U from average ranks: a block of equal scores shares its mean rank.
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0usize;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && pairs[j].0.total_cmp(&pairs[i].0).is_eq() {
            j += 1;
        }
        let rank = ((i + 1) as f64 + j as f64) / 2.0;
        for (_, positive) in &pairs[i..j] {
            if *positive {
                rank_sum_pos += rank;
            }
        }
        i = j;
    }
    let u = rank_sum_pos - (n_pos as f64 * (n_pos as f64 + 1.0)) / 2.0;
    Ok((u / (n_pos as f64 * n_neg as f64)) as f32)
}

/// MAPE — mean absolute percentage error (lower = better).
pub fn mape_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let t = y.data().to_f32_vec()?;
    let p = pred.data().to_f32_vec()?;
    let mut sum = 0.0f32;
    let mut n = 0usize;
    for (&a, &b) in t.iter().zip(&p) {
        if a.abs() > f32::EPSILON {
            sum += ((a - b) / a).abs();
            n += 1;
        }
    }
    Ok(if n == 0 { 0.0 } else { sum / n as f32 })
}

/// EXPLAINED variance — `1 − Var(target − pred) / Var(target)` (higher = better).
pub fn explained_variance_score(pred: &Variable, y: &Variable) -> Result<f32> {
    let t = y.data().to_f32_vec()?;
    let p = pred.data().to_f32_vec()?;
    let n = t.len() as f32;
    if n == 0.0 {
        return Ok(0.0);
    }
    let mean_t = t.iter().sum::<f32>() / n;
    let residual: Vec<f32> = t.iter().zip(&p).map(|(&a, &b)| a - b).collect();
    let mean_r = residual.iter().sum::<f32>() / n;
    let var_t: f32 = t.iter().map(|&v| (v - mean_t).powi(2)).sum::<f32>() / n;
    let var_r: f32 = residual.iter().map(|&v| (v - mean_r).powi(2)).sum::<f32>() / n;
    if var_t.abs() < f32::EPSILON {
        return Ok(if var_r.abs() < f32::EPSILON { 1.0 } else { 0.0 });
    }
    Ok(1.0 - var_r / var_t)
}

/// MSE score (lower = better) — `mse_loss(pred, y).item()`.
pub fn mse_loss_score(pred: &Variable, y: &Variable) -> Result<f32> {
    Ok(flodl::nn::loss::mse_loss(pred, y)?.item()? as f32)
}

/// L1/MAE score (lower = better) — `l1_loss(pred, y).item()`.
pub fn l1_loss_score(pred: &Variable, y: &Variable) -> Result<f32> {
    Ok(flodl::nn::loss::l1_loss(pred, y)?.item()? as f32)
}

/// RMSE score (lower = better) — `sqrt(mse_loss(pred, y).item())`.
pub fn rmse_score(pred: &Variable, y: &Variable) -> Result<f32> {
    Ok(mse_loss_score(pred, y)?.sqrt())
}

/// Macro precision from precomputed argmax vectors.
pub fn precision_from_vecs(pa: &[i64], ta: &[i64], classes: usize) -> f32 {
    if classes == 0 || pa.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for c in 0..classes as i64 {
        let mut tp = 0usize;
        let mut fp = 0usize;
        for (p, t) in pa.iter().zip(ta.iter()) {
            if *p == c {
                if *t == c {
                    tp += 1;
                } else {
                    fp += 1;
                }
            }
        }
        let denom = tp + fp;
        if denom > 0 {
            sum += tp as f32 / denom as f32;
        }
    }
    sum / classes as f32
}
