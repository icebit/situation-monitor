//! Benjamini-Hochberg FDR correction.
//!
//! Controls the expected false discovery rate (fraction of declared
//! discoveries that are false) at level `q`. Procedure:
//!
//!   1. Sort p-values ascending: p_(1) <= p_(2) <= ... <= p_(m).
//!   2. Find the largest k such that p_(k) <= (k / m) * q.
//!   3. Reject all hypotheses with p-value <= p_(k).
//!
//! Assumes positive correlation or independence between tests. For arbitrary
//! dependence use Benjamini-Yekutieli (multiply m by sum_{i=1..m} 1/i in step 2).

/// Returns a `Vec<bool>` aligned with `p_values`: `true` means rejected (significant) at FDR level `q`.
pub fn benjamini_hochberg(p_values: &[f64], q: f64) -> Vec<bool> {
    let n = p_values.len();
    if n == 0 {
        return Vec::new();
    }

    let mut indexed: Vec<(usize, f64)> = p_values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut k_max: Option<usize> = None;
    let m = n as f64;
    for (rank, &(_, p)) in indexed.iter().enumerate() {
        let threshold = ((rank + 1) as f64 / m) * q;
        if p <= threshold {
            k_max = Some(rank);
        }
    }

    let mut rejected = vec![false; n];
    if let Some(k) = k_max {
        for i in 0..=k {
            rejected[indexed[i].0] = true;
        }
    }
    rejected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input() {
        let r = benjamini_hochberg(&[], 0.1);
        assert!(r.is_empty());
    }

    #[test]
    fn all_significant_when_all_zero() {
        let p = vec![0.0; 10];
        let r = benjamini_hochberg(&p, 0.1);
        assert!(r.iter().all(|&x| x));
    }

    #[test]
    fn none_significant_when_all_one() {
        let p = vec![1.0; 10];
        let r = benjamini_hochberg(&p, 0.1);
        assert!(r.iter().all(|&x| !x));
    }

    #[test]
    fn matches_textbook_example() {
        // Classic worked example: 10 hypotheses, FDR 0.10.
        // BH finds the LARGEST k (1-indexed) with p_(k) <= (k/m) * q.
        //   rank 5: p=0.042 <= 5/10 * 0.10 = 0.050  ✓
        //   rank 6: p=0.060 <= 6/10 * 0.10 = 0.060  ✓
        //   rank 7: p=0.074 <= 7/10 * 0.10 = 0.070  ✗
        // So k=6: reject the 6 smallest p-values.
        let p = vec![
            0.001, 0.008, 0.039, 0.041, 0.042, 0.060, 0.074, 0.205, 0.212, 0.216,
        ];
        let r = benjamini_hochberg(&p, 0.10);
        let count = r.iter().filter(|&&x| x).count();
        assert_eq!(count, 6, "expected 6 rejections, got {}: {:?}", count, r);
        assert!(r[..6].iter().all(|&x| x));
        assert!(r[6..].iter().all(|&x| !x));
    }

    #[test]
    fn ordering_preserved_in_output() {
        // FDR rejection should be assigned to the original positions, not sorted positions.
        let p = vec![0.5, 0.001, 0.5, 0.001];
        let r = benjamini_hochberg(&p, 0.10);
        assert_eq!(r, vec![false, true, false, true]);
    }
}
