//! Deterministic seed derivation — the one place child-seed math lives.

/// Deterministic child-seed derivation: multiply by golden ratio for spread.
pub fn derive_seed(base: u64, i: usize) -> u64 {
    base.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// xxh3 of a topology's canonical JSON — 16 hex chars, deterministic.
/// topology's identity everywhere it appears (net files, race snapshots).
pub fn topo_hash(topology_json: &str) -> String {
    format!(
        "{:016x}",
        xxhash_rust::xxh3::xxh3_64(topology_json.as_bytes())
    )
}

/// Standard deviation of the seeded initial draw — the ONE scale every initial weight uses.
///
/// The draw is a normal truncated at ±2σ, and this σ is VARIANCE-MATCHED to the uniform
/// `[-1/√fan_in, 1/√fan_in]` it replaced (a uniform on ±b has σ = b/√3). So only the SHAPE of
/// the starting distribution moved: values cluster near zero and the tails stop at 2σ instead
/// of a flat bound, while a net's initial activations keep the size they had.
pub fn init_std(fan_in: usize) -> f64 {
    let fan_in = fan_in.max(1) as f64;
    1.0 / (3.0 * fan_in).sqrt()
}

/// Where the initial normal is cut, in units of σ. Two sigma is the truncated-normal
/// convention (PyTorch's `trunc_normal_` default), and it keeps 95.4 % of the mass, so the
/// rejection loop below averages 1.05 draws per value.
const TRUNC_AT: f64 = 2.0;

/// One initial weight: `N(0, std)`, conditioned on `|z| ≤ 2σ`.
///
/// Box–Muller gives the normal, rejection gives the truncation. This is build-time only —
/// one pass per parameter when a net is compiled — so the loop costs nothing a run can see,
/// and it keeps the draw a pure function of the seeded stream (same seed, same weights).
pub fn trunc_normal(rng: &mut fastrand::Rng, std: f64) -> f64 {
    loop {
        // `u1` is never 0, so `ln` never reaches −∞.
        let u1 = rng.f64().max(f64::MIN_POSITIVE);
        let u2 = rng.f64();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        if z.abs() <= TRUNC_AT {
            return z * std;
        }
    }
}

/// The run-wide seed every net's INITIAL WEIGHTS are drawn from — the same for founders, children
/// and immigrants.
pub fn weight_seed(run_seed: u64) -> usize {
    derive_seed(run_seed, WEIGHT_INIT_ORDINAL) as usize
}

/// Ordinal the shared weight seed lives at: far above every `clock * 1024 + child_idx`
/// roll and every founder ordinal, so a structural seed can never collide
const WEIGHT_INIT_ORDINAL: usize = usize::MAX / 2;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_deterministic() {
        assert_eq!(derive_seed(42, 0), derive_seed(42, 0));
        assert_eq!(derive_seed(42, 7), derive_seed(42, 7));
    }

    /// The initial draw is a pure function of the seeded stream and never leaves ±2σ.
    /// The literal prefix is the cross-language contract: `load_gras_net.py` ports this
    /// same stream so a Python rebuild starts from the same weights.
    #[test]
    fn trunc_normals_are_seeded_and_cut_at_two_sigma() {
        let std = init_std(4);
        let mut rng = fastrand::Rng::with_seed(7);
        let first: Vec<f64> = (0..3).map(|_| trunc_normal(&mut rng, std)).collect();
        assert_eq!(
            first,
            vec![
                0.035_599_563_461_499_48,
                -0.233_184_565_484_894,
                0.302_979_418_760_791_7
            ]
        );
        assert!(first.iter().all(|v| v.abs() <= 2.0 * std), "{first:?}");
        let mut again = fastrand::Rng::with_seed(7);
        let repeat: Vec<f64> = (0..3).map(|_| trunc_normal(&mut again, std)).collect();
        assert_eq!(first, repeat, "same seed, same draw");
    }

    #[test]
    fn spreads_indices_apart() {
        assert_ne!(derive_seed(42, 0), derive_seed(42, 1));
        assert_ne!(derive_seed(42, 1), derive_seed(42, 2));
        // Different bases never collide at the same index.
        assert_ne!(derive_seed(41, 0), derive_seed(42, 0));
    }
}
