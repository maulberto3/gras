//! Weighted roulette draws shared by parent selection and the probabilistic cull arms.

/// One index drawn with probability proportional to each weight. Negative or NaN weights count
/// as zero. `None` only when `weights` is empty; when every weight is zero the draw is uniform.
pub(crate) fn weighted_index(weights: &[f32], rng: &mut fastrand::Rng) -> Option<usize> {
    if weights.is_empty() {
        return None;
    }
    let weight = |w: f32| if w.is_finite() { w.max(0.0) } else { 0.0 };
    let total: f32 = weights.iter().map(|&w| weight(w)).sum();
    if total <= 0.0 {
        return Some(rng.usize(0..weights.len()));
    }
    let mut roll = rng.f32() * total;
    for (i, &w) in weights.iter().enumerate() {
        roll -= weight(w);
        if roll <= 0.0 {
            return Some(i);
        }
    }
    Some(weights.len() - 1)
}

/// Each weight's share of the total, using the same sanitising as [`weighted_index`]: negative or
/// NaN weights count as zero, and a non-positive total falls back to a uniform draw.
pub(crate) fn weighted_probabilities(weights: &[f32]) -> Vec<f32> {
    if weights.is_empty() {
        return Vec::new();
    }
    let weight = |w: f32| if w.is_finite() { w.max(0.0) } else { 0.0 };
    let total: f32 = weights.iter().map(|&w| weight(w)).sum();
    if total <= 0.0 {
        return vec![1.0 / weights.len() as f32; weights.len()];
    }
    weights.iter().map(|&w| weight(w) / total).collect()
}
