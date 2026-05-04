//! Clustering of candidate findings before FDR.
//!
//! Two implementations:
//!
//! 1. `stem` — fast, offline, dependency-free heuristic. Strips common
//!    English suffixes (plural, -ing, -ed, etc.). Good enough for "model" /
//!    "models" / "modeled" but misses synonyms ("fridge" / "refrigerator")
//!    and morphological irregulars ("grief" / "griefs").
//!
//! 2. `semantic_clusters` — uses OpenAI embeddings. Each finding becomes a
//!    node; an edge is added between two findings when (a) their terms have
//!    cosine similarity above `sim_threshold`, AND (b) their changepoint
//!    years are within `year_window` of each other. Connected components
//!    (computed by union-find) are the clusters. The year-window prevents
//!    semantically related terms whose shifts happened decades apart from
//!    being merged into one finding (e.g. "global" rising in 1990 should
//!    not cluster with "globalization" rising in 2002).
//!
//! Both clusterers return a `Vec<Vec<usize>>` of finding-index groups; the
//! caller picks one representative per group (typically the largest |t|).

use std::collections::HashMap;

use crate::types::Finding;

/// Reduce a term to a stem string used as a cluster key.
pub fn stem(term: &str) -> String {
    let lower = term.to_lowercase();
    if lower.len() < 4 {
        return lower;
    }
    // Try longer suffixes first.
    let suffixes = [
        "ization", "ational", "ations", "iness", "ment",
        "ness", "less", "ful", "ies", "ied", "ing",
        "ed", "es", "ly", "ic", "s",
    ];
    for suffix in suffixes.iter() {
        if lower.ends_with(suffix) && lower.len() >= suffix.len() + 3 {
            // Don't strip "ies" without restoring "y" — but the resulting stem is
            // still a usable cluster key as long as it groups variants together.
            return lower[..lower.len() - suffix.len()].to_string();
        }
    }
    lower
}

/// Cluster a list of findings by semantic + temporal proximity.
///
/// `embeddings` should contain an entry for every term that appears in `findings`;
/// missing terms are skipped (they will form singleton clusters).
/// Returns groups of finding-indices.
pub fn semantic_clusters(
    findings: &[Finding],
    embeddings: &HashMap<String, Vec<f32>>,
    sim_threshold: f32,
    year_window: u32,
) -> Vec<Vec<usize>> {
    let n = findings.len();
    let mut parent: Vec<usize> = (0..n).collect();
    let mut rank: Vec<u8> = vec![0; n];

    // Pre-fetch embedding pointers and norms; for OpenAI embeddings these are
    // already L2-normalised so the norm is ~1, but recompute to be safe.
    let cached: Vec<Option<(&Vec<f32>, f32)>> = findings
        .iter()
        .map(|f| {
            embeddings.get(&f.term).map(|v| {
                let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                (v, if norm == 0.0 { 1.0 } else { norm })
            })
        })
        .collect();

    // Sort indices by changepoint year so a sliding window covers all
    // candidates within `year_window` years of each other.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| findings[i].changepoint_year);

    // Sliding window over the year-sorted order.
    let mut left = 0_usize;
    for right in 0..order.len() {
        let yr = findings[order[right]].changepoint_year;
        while findings[order[left]].changepoint_year + year_window < yr {
            left += 1;
        }
        let i = order[right];
        let (vi, ni) = match cached[i] {
            Some(x) => x,
            None => continue,
        };
        for &j_ord in &order[left..right] {
            let j = j_ord;
            let (vj, nj) = match cached[j] {
                Some(x) => x,
                None => continue,
            };
            if cosine_normalised(vi, vj, ni, nj) > sim_threshold {
                union(&mut parent, &mut rank, i, j);
            }
        }
    }

    // Bucket findings by their root parent.
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    groups.into_values().collect()
}

fn cosine_normalised(a: &[f32], b: &[f32], na: f32, nb: f32) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    dot / (na * nb)
}

fn find(parent: &mut [usize], x: usize) -> usize {
    let mut r = x;
    while parent[r] != r {
        r = parent[r];
    }
    // Path compression.
    let mut c = x;
    while parent[c] != r {
        let nxt = parent[c];
        parent[c] = r;
        c = nxt;
    }
    r
}

fn union(parent: &mut [usize], rank: &mut [u8], x: usize, y: usize) {
    let rx = find(parent, x);
    let ry = find(parent, y);
    if rx == ry {
        return;
    }
    use std::cmp::Ordering::*;
    match rank[rx].cmp(&rank[ry]) {
        Less => parent[rx] = ry,
        Greater => parent[ry] = rx,
        Equal => {
            parent[ry] = rx;
            rank[rx] = rank[rx].saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_short_terms() {
        assert_eq!(stem("a"), "a");
        assert_eq!(stem("an"), "an");
        assert_eq!(stem("the"), "the");
    }

    #[test]
    fn lowercases() {
        assert_eq!(stem("Diffusion"), stem("diffusion"));
        assert_eq!(stem("DIFFUSION"), stem("diffusion"));
    }

    #[test]
    fn merges_plural_into_singular() {
        // "models" -> stem same as "model"
        assert_eq!(stem("models"), stem("model"));
    }

    #[test]
    fn merges_ing_form() {
        // "diffusing" and "diffusion" don't share the same stem under simple
        // suffix-stripping ("diffus" vs "diffus"), but at minimum the -ing /
        // -ed forms cluster:
        assert_eq!(stem("diffusing"), stem("diffused"));
    }

    #[test]
    fn does_not_overstrip() {
        // "is" should not become "" by stripping "s".
        let s = stem("is");
        assert!(!s.is_empty());
    }

    fn fake_finding(term: &str, year: u32, t: f64) -> Finding {
        Finding {
            term: term.to_string(),
            stem: stem(term),
            changepoint_year: year,
            pre_mean: 0.0,
            post_mean: 0.0,
            log2_fold_change: 0.0,
            t_stat: t,
            p_value: 0.001,
            significant: false,
        }
    }

    #[test]
    fn semantic_clusters_merges_close_pairs() {
        let findings = vec![
            fake_finding("grief", 2010, 5.0),
            fake_finding("griefs", 2011, 4.0),
            fake_finding("ozempic", 2014, 8.0),
        ];
        // Synthetic 2-d embeddings: grief / griefs are close; ozempic far.
        let mut emb: HashMap<String, Vec<f32>> = HashMap::new();
        emb.insert("grief".to_string(), vec![1.0, 0.0]);
        emb.insert("griefs".to_string(), vec![0.99, 0.05]);
        emb.insert("ozempic".to_string(), vec![0.0, 1.0]);
        let groups = semantic_clusters(&findings, &emb, 0.85, 5);
        // grief / griefs together, ozempic alone.
        let sizes: Vec<usize> = {
            let mut v: Vec<usize> = groups.iter().map(|g| g.len()).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(sizes, vec![1, 2]);
    }

    #[test]
    fn semantic_clusters_respects_year_window() {
        let findings = vec![
            fake_finding("grief", 1950, 5.0),
            fake_finding("griefs", 2010, 4.0),
        ];
        let mut emb: HashMap<String, Vec<f32>> = HashMap::new();
        emb.insert("grief".to_string(), vec![1.0, 0.0]);
        emb.insert("griefs".to_string(), vec![1.0, 0.0]);
        // Identical embeddings but 60 years apart — should NOT merge.
        let groups = semantic_clusters(&findings, &emb, 0.85, 5);
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn semantic_clusters_singleton_when_no_embedding() {
        let findings = vec![fake_finding("grief", 2010, 5.0)];
        let emb: HashMap<String, Vec<f32>> = HashMap::new();
        let groups = semantic_clusters(&findings, &emb, 0.85, 5);
        // Missing embedding still produces a singleton group via union-find.
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].len(), 1);
    }
}
