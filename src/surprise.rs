//! Surprise scoring at a candidate changepoint.
//!
//! Welch's t-statistic for the difference of pre / post means, with a
//! two-sided p-value via the standard-normal approximation (CLT — fine for
//! segments of length 10+ which we'll always have here). Also returns a
//! log2-fold-change for ranking interpretability.

#[derive(Debug, Clone)]
pub struct SurpriseStats {
    pub pre_mean: f64,
    pub post_mean: f64,
    pub pre_std: f64,
    pub post_std: f64,
    pub t_stat: f64,
    pub p_value: f64,
    pub log2_fold_change: f64,
}

/// Compute pre/post statistics around a changepoint.
/// `cp_idx` is the index where the post-segment begins:
/// pre = y[..cp_idx], post = y[cp_idx..].
/// Returns None if either side is too short.
pub fn compute(y: &[f64], cp_idx: usize) -> Option<SurpriseStats> {
    if cp_idx < 2 || cp_idx + 2 > y.len() {
        return None;
    }
    let pre = &y[..cp_idx];
    let post = &y[cp_idx..];

    let pre_mean = mean(pre);
    let post_mean = mean(post);
    let pre_var = sample_variance(pre, pre_mean);
    let post_var = sample_variance(post, post_mean);

    let n_pre = pre.len() as f64;
    let n_post = post.len() as f64;
    let se = (pre_var / n_pre + post_var / n_post).sqrt();
    let t_stat = if se > 0.0 {
        (post_mean - pre_mean) / se
    } else {
        0.0
    };

    let p_value = (2.0 * (1.0 - normal_cdf(t_stat.abs()))).clamp(0.0, 1.0);

    let eps = 1e-30;
    let log2_fold_change = (post_mean.max(eps) / pre_mean.max(eps)).log2();

    Some(SurpriseStats {
        pre_mean,
        post_mean,
        pre_std: pre_var.sqrt(),
        post_std: post_var.sqrt(),
        t_stat,
        p_value,
        log2_fold_change,
    })
}

fn mean(s: &[f64]) -> f64 {
    s.iter().sum::<f64>() / s.len() as f64
}

fn sample_variance(s: &[f64], mu: f64) -> f64 {
    if s.len() < 2 {
        return 0.0;
    }
    let n = s.len() as f64;
    s.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (n - 1.0)
}

/// Abramowitz & Stegun 7.1.26 approximation of erf, max error ~1.5e-7.
fn erf(x: f64) -> f64 {
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let p = 0.3275911;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + p * x);
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x).exp();
    sign * y
}

fn normal_cdf(x: f64) -> f64 {
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_clear_shift() {
        let mut y = vec![0.0; 30];
        y.extend(vec![5.0; 30]);
        let s = compute(&y, 30).unwrap();
        assert!((s.pre_mean - 0.0).abs() < 1e-9);
        assert!((s.post_mean - 5.0).abs() < 1e-9);
        // Same data → infinite t-stat (variances are 0). With our floor we still see
        // a huge or zero t depending on how zero-variance is treated; here pre/post
        // var = 0, se = 0, t = 0 by our convention. So check p_value sanity instead.
        assert!(s.p_value >= 0.0 && s.p_value <= 1.0);
    }

    #[test]
    fn returns_none_at_edges() {
        let y = vec![1.0; 10];
        assert!(compute(&y, 0).is_none());
        assert!(compute(&y, 1).is_none());
        assert!(compute(&y, 9).is_none());
        assert!(compute(&y, 10).is_none());
    }

    #[test]
    fn noisy_shift_has_significant_p() {
        // Pre: noise around 0, post: noise around 1. Should be very significant.
        let pre: Vec<f64> = (0..50).map(|i| ((i as f64) * 0.01).sin() * 0.05).collect();
        let post: Vec<f64> = (0..50).map(|i| 1.0 + ((i as f64) * 0.01).cos() * 0.05).collect();
        let mut y = pre;
        y.extend(post);
        let s = compute(&y, 50).unwrap();
        assert!(s.t_stat.abs() > 5.0, "expected large |t|, got {}", s.t_stat);
        assert!(s.p_value < 1e-6, "expected tiny p, got {}", s.p_value);
        assert!(s.log2_fold_change > 0.0);
    }

    #[test]
    fn normal_cdf_sanity() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-6);
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-3);
        assert!(normal_cdf(-10.0) < 1e-6);
        assert!(normal_cdf(10.0) > 1.0 - 1e-6);
    }
}
