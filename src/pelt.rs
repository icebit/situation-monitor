//! PELT (Pruned Exact Linear Time) changepoint detection.
//!
//! Finds the segmentation of a sequence that minimizes
//!     sum(RSS_per_segment) + beta * num_changepoints
//! where RSS_per_segment is the residual sum of squares within each segment
//! around its mean. RSS is superadditive (two means fit at least as well as
//! one), which is the property that makes the pruning rule sound:
//!
//! Theorem (Killick 2012): if F(s) + cost(s..t) >= F(t), then for every
//! t' > t, candidate s is dominated by candidate t in F(t'). Therefore s
//! can be removed from the live candidate set forever.

/// Detect changepoints in `y` with penalty `beta`.
/// Returns sorted indices in 1..y.len(); each index marks the start of a new
/// segment (i.e. y[..idx] is the previous segment, y[idx..] starts the next).
pub fn detect_changepoints(y: &[f64], beta: f64) -> Vec<usize> {
    let n = y.len();
    if n < 4 {
        return Vec::new();
    }

    // Prefix sums for O(1) segment-cost queries.
    let mut sum_y = vec![0.0_f64; n + 1];
    let mut sum_y2 = vec![0.0_f64; n + 1];
    for i in 0..n {
        sum_y[i + 1] = sum_y[i] + y[i];
        sum_y2[i + 1] = sum_y2[i] + y[i] * y[i];
    }

    // RSS for segment y[s..t] (Rust slice notation, 0-indexed).
    // For length k = t - s, with sums sy and sy2,
    //     RSS = sum (y_i - mean)^2 = sy2 - sy^2 / k
    let rss = |s: usize, t: usize| -> f64 {
        debug_assert!(t > s);
        let k = (t - s) as f64;
        let sy = sum_y[t] - sum_y[s];
        let sy2 = sum_y2[t] - sum_y2[s];
        (sy2 - sy * sy / k).max(0.0)
    };

    // Minimum segment length keeps variance estimates well-defined.
    const MIN_LEN: usize = 2;

    // F[t] = optimal cost of segmenting y[0..t].
    // Base case F[0] = -beta so that the first real segment isn't double-charged.
    let mut f = vec![f64::INFINITY; n + 1];
    f[0] = -beta;
    let mut last_cp = vec![0_usize; n + 1];

    // Live set: candidate "last changepoint" positions still in contention.
    let mut live: Vec<usize> = vec![0];

    for t in 1..=n {
        let mut best = f64::INFINITY;
        let mut best_s = 0_usize;
        for &s in &live {
            if !f[s].is_finite() {
                continue;
            }
            if t - s < MIN_LEN {
                continue;
            }
            let c = f[s] + rss(s, t) + beta;
            if c < best {
                best = c;
                best_s = s;
            }
        }
        f[t] = best;
        last_cp[t] = best_s;

        if f[t].is_finite() {
            // Pruning: drop any s where f[s] + rss(s, t) >= f[t].
            // Such s can never beat t for any future endpoint by superadditivity.
            let f_t = f[t];
            live.retain(|&s| f[s].is_finite() && f[s] + rss(s, t) < f_t);
        }
        live.push(t);
    }

    // Backtrack changepoints from F[n] using last_cp.
    let mut cps = Vec::new();
    let mut t = n;
    while t > 0 {
        let s = last_cp[t];
        if s > 0 && s < n {
            cps.push(s);
        }
        if s >= t {
            break;
        }
        t = s;
    }
    cps.sort_unstable();
    cps.dedup();
    cps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_clear_step() {
        let mut y = vec![0.0; 30];
        y.extend(vec![5.0; 30]);
        let cps = detect_changepoints(&y, 1.0);
        assert!(!cps.is_empty(), "expected a changepoint, got none");
        let cp = cps[0];
        assert!(
            (28..=32).contains(&cp),
            "expected cp ~30, got {} (all cps: {:?})",
            cp,
            cps
        );
    }

    #[test]
    fn no_changepoint_in_uniform() {
        let y = vec![3.0_f64; 50];
        let cps = detect_changepoints(&y, 1.0);
        assert!(
            cps.is_empty(),
            "no changepoint expected in uniform data, got {:?}",
            cps
        );
    }

    #[test]
    fn detects_two_changepoints() {
        let mut y = vec![0.0_f64; 25];
        y.extend(vec![3.0_f64; 25]);
        y.extend(vec![0.0_f64; 25]);
        let cps = detect_changepoints(&y, 1.0);
        assert!(
            cps.len() >= 2,
            "expected >=2 changepoints, got {:?}",
            cps
        );
    }

    #[test]
    fn ignores_short_input() {
        assert!(detect_changepoints(&[], 1.0).is_empty());
        assert!(detect_changepoints(&[1.0, 2.0, 3.0], 1.0).is_empty());
    }

    #[test]
    fn high_penalty_suppresses_changepoints() {
        let mut y = vec![0.0_f64; 30];
        y.extend(vec![5.0_f64; 30]);
        // Penalty large enough to overwhelm any RSS savings.
        let cps = detect_changepoints(&y, 1e9);
        assert!(cps.is_empty(), "huge beta should produce no cps, got {:?}", cps);
    }
}
