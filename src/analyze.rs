//! End-to-end analysis pipeline:
//!   series.csv -> PELT per term -> Welch-t at each changepoint -> stem-cluster
//!   to one representative per cluster -> Benjamini-Hochberg FDR correction.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::types::Finding;
use crate::{cluster, embed, fdr, pelt, surprise};

const SEMANTIC_SIMILARITY_THRESHOLD: f32 = 0.62;
const SEMANTIC_YEAR_WINDOW: u32 = 8;

pub fn run(dir: &str, fdr_q: f64) -> Result<()> {
    let series_path = Path::new(dir).join("series.csv");
    let out_path = Path::new(dir).join("findings.csv");

    eprintln!("loading {}", series_path.display());
    let by_term = load_series(&series_path)?;
    eprintln!("  {} terms", by_term.len());

    // Convert to a Vec for easy parallel iteration.
    let entries: Vec<(String, Vec<u32>, Vec<f64>)> = by_term
        .into_iter()
        .map(|(t, (y, s))| (t, y, s))
        .collect();

    eprintln!("running PELT + Welch's t per term...");
    let raw_findings: Vec<Finding> = entries
        .into_par_iter()
        .flat_map_iter(|(term, years, shares)| {
            let sigma2 = estimate_noise_variance(&shares);
            let n = shares.len();
            let beta = 2.0 * sigma2 * (n as f64).ln().max(1.0);

            let cps = pelt::detect_changepoints(&shares, beta);
            let mut findings: Vec<Finding> = Vec::new();
            for cp in cps {
                if cp >= years.len() {
                    continue;
                }
                if let Some(stats) = surprise::compute(&shares, cp) {
                    if stats.t_stat.abs() < 1.0 {
                        // negligible effect — skip before clustering / FDR.
                        continue;
                    }
                    findings.push(Finding {
                        term: term.clone(),
                        stem: cluster::stem(&term),
                        changepoint_year: years[cp],
                        pre_mean: stats.pre_mean,
                        post_mean: stats.post_mean,
                        log2_fold_change: stats.log2_fold_change,
                        t_stat: stats.t_stat,
                        p_value: stats.p_value,
                        significant: false,
                    });
                }
            }
            findings.into_iter()
        })
        .collect();
    eprintln!("  {} candidate findings before clustering", raw_findings.len());

    let cluster_findings = cluster_findings(&raw_findings)?;
    eprintln!("  {} cluster representatives", cluster_findings.len());

    // BH-FDR on cluster-level p-values.
    let p_values: Vec<f64> = cluster_findings.iter().map(|f| f.p_value).collect();
    let rejected = fdr::benjamini_hochberg(&p_values, fdr_q);

    let mut final_findings: Vec<Finding> = cluster_findings
        .into_iter()
        .zip(rejected.into_iter())
        .map(|(mut f, sig)| {
            f.significant = sig;
            f
        })
        .collect();

    // Sort by surprise (|t_stat|) descending so the report is interesting at the top.
    final_findings.sort_by(|a, b| {
        b.t_stat
            .abs()
            .partial_cmp(&a.t_stat.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let n_sig = final_findings.iter().filter(|f| f.significant).count();
    eprintln!("  {} significant after BH-FDR (q={})", n_sig, fdr_q);

    let mut wtr = csv::Writer::from_path(&out_path).context("opening findings.csv")?;
    wtr.write_record([
        "term",
        "stem",
        "changepoint_year",
        "pre_mean",
        "post_mean",
        "log2_fold_change",
        "t_stat",
        "p_value",
        "significant",
    ])?;
    for f in &final_findings {
        wtr.write_record([
            f.term.as_str(),
            f.stem.as_str(),
            &f.changepoint_year.to_string(),
            &format!("{:.6e}", f.pre_mean),
            &format!("{:.6e}", f.post_mean),
            &format!("{:.6}", f.log2_fold_change),
            &format!("{:.6}", f.t_stat),
            &format!("{:.6e}", f.p_value),
            &f.significant.to_string(),
        ])?;
    }
    wtr.flush()?;
    eprintln!("wrote {}", out_path.display());

    Ok(())
}

/// Choose one representative finding per cluster. Uses semantic clustering
/// (OpenAI embeddings + cosine similarity within a year window) when
/// `OPENAI_API_KEY` is set; otherwise falls back to the stem-based heuristic.
fn cluster_findings(raw: &[Finding]) -> Result<Vec<Finding>> {
    let groups = match std::env::var("OPENAI_API_KEY") {
        Ok(key) if !key.is_empty() => {
            let unique_terms: Vec<String> = raw
                .iter()
                .map(|f| f.term.clone())
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            eprintln!(
                "  embedding {} unique terms via OpenAI...",
                unique_terms.len()
            );
            match embed::embed_terms(&key, &unique_terms) {
                Ok(emb) => {
                    eprintln!(
                        "  semantic clustering (cosine > {}, year_window = {})",
                        SEMANTIC_SIMILARITY_THRESHOLD, SEMANTIC_YEAR_WINDOW
                    );
                    cluster::semantic_clusters(
                        raw,
                        &emb,
                        SEMANTIC_SIMILARITY_THRESHOLD,
                        SEMANTIC_YEAR_WINDOW,
                    )
                }
                Err(e) => {
                    eprintln!(
                        "  embeddings failed ({e:#}); falling back to stem clustering"
                    );
                    stem_groups(raw)
                }
            }
        }
        _ => {
            eprintln!("  no OPENAI_API_KEY; using stem clustering");
            stem_groups(raw)
        }
    };

    let mut reps: Vec<Finding> = Vec::with_capacity(groups.len());
    for grp in groups {
        let mut best: Option<usize> = None;
        for &i in &grp {
            best = Some(match best {
                Some(b) if raw[b].t_stat.abs() >= raw[i].t_stat.abs() => b,
                _ => i,
            });
        }
        if let Some(b) = best {
            reps.push(raw[b].clone());
        }
    }
    Ok(reps)
}

fn stem_groups(raw: &[Finding]) -> Vec<Vec<usize>> {
    let mut by_stem: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, f) in raw.iter().enumerate() {
        by_stem.entry(f.stem.clone()).or_default().push(i);
    }
    by_stem.into_values().collect()
}

fn load_series(path: &Path) -> Result<HashMap<String, (Vec<u32>, Vec<f64>)>> {
    let mut by_term: HashMap<String, (Vec<u32>, Vec<f64>)> = HashMap::new();
    let mut rdr = csv::Reader::from_path(path)?;
    for record in rdr.records() {
        let r = record?;
        let term = r.get(0).context("missing term")?.to_string();
        let year: u32 = r.get(1).context("missing year")?.parse()?;
        let share: f64 = r.get(2).context("missing share")?.parse()?;
        let entry = by_term.entry(term).or_insert_with(|| (Vec::new(), Vec::new()));
        entry.0.push(year);
        entry.1.push(share);
    }
    Ok(by_term)
}

/// Robust noise variance estimator from first differences:
/// for a stationary process, var(diff) = 2 * sigma^2.
fn estimate_noise_variance(y: &[f64]) -> f64 {
    if y.len() < 3 {
        return 1e-30;
    }
    let diffs: Vec<f64> = (1..y.len()).map(|i| y[i] - y[i - 1]).collect();
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let var = diffs
        .iter()
        .map(|d| (d - mean).powi(2))
        .sum::<f64>()
        / diffs.len() as f64;
    (var / 2.0).max(1e-30)
}

#[cfg(test)]
mod tests {
    use super::estimate_noise_variance;

    #[test]
    fn estimates_low_variance_for_constant() {
        let y = vec![1.0_f64; 50];
        let v = estimate_noise_variance(&y);
        assert!(v < 1e-20, "expected ~0 variance for constant series, got {}", v);
    }

    #[test]
    fn estimates_higher_variance_for_noisy() {
        let y: Vec<f64> = (0..50).map(|i| (i as f64 * 7.0).sin()).collect();
        let v = estimate_noise_variance(&y);
        assert!(v > 0.0);
    }
}
