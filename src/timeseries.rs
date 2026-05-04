//! Normalize raw (term, year, count) into corpus-share time series.
//!
//! Reads `raw_counts.csv` and `totals.csv` produced by `ingest`, divides each
//! count by the corpus-wide match-count for that year, fills missing years
//! with zero so each term has a regular grid (PELT needs a regular series),
//! drops any term whose maximum share never exceeds `min_share` (kills the
//! long tail of OCR typos and rare misspellings), and writes `series.csv`.

use anyhow::{Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub fn run(dir: &str, min_share: f64) -> Result<()> {
    let raw_path = Path::new(dir).join("raw_counts.csv");
    let totals_path = Path::new(dir).join("totals.csv");
    let out_path = Path::new(dir).join("series.csv");

    eprintln!("loading totals");
    let totals = read_totals(&totals_path).context("reading totals.csv")?;
    eprintln!("  {} year-totals", totals.len());

    eprintln!("loading raw counts");
    let mut series: HashMap<String, BTreeMap<u32, f64>> = HashMap::new();
    let mut rdr = csv::Reader::from_path(&raw_path).context("opening raw_counts.csv")?;
    let mut total_rows: usize = 0;
    for record in rdr.records() {
        let r = record.context("reading raw_counts row")?;
        total_rows += 1;
        if total_rows % 1_000_000 == 0 {
            eprintln!("  {}M rows loaded, {} terms", total_rows / 1_000_000, series.len());
        }
        let term = r
            .get(0)
            .context("missing term")?
            .to_string();
        let year: u32 = r.get(1).context("missing year")?.parse()?;
        let count: u64 = r.get(2).context("missing count")?.parse()?;
        let total = match totals.get(&year) {
            Some(t) if *t > 0 => *t,
            _ => continue,
        };
        let share = count as f64 / total as f64;
        series
            .entry(term)
            .or_default()
            .insert(year, share);
    }
    eprintln!("  loaded {} unique terms", series.len());

    let min_year = totals.keys().min().copied().unwrap_or(1900);
    let max_year = totals.keys().max().copied().unwrap_or(2019);
    eprintln!("year range: {}..={}", min_year, max_year);

    let before = series.len();
    series.retain(|_, ts| {
        let max = ts.values().copied().fold(0.0_f64, f64::max);
        max >= min_share
    });
    eprintln!(
        "filtered out {} low-mass terms; {} remain",
        before - series.len(),
        series.len()
    );

    eprintln!("writing {}", out_path.display());
    let mut wtr = csv::Writer::from_path(&out_path).context("opening series.csv")?;
    wtr.write_record(["term", "year", "share"])?;
    let mut terms: Vec<&String> = series.keys().collect();
    terms.sort();
    for term in terms {
        let ts = &series[term];
        for year in min_year..=max_year {
            let share = ts.get(&year).copied().unwrap_or(0.0);
            wtr.write_record([
                term.as_str(),
                &year.to_string(),
                &format!("{:.12e}", share),
            ])?;
        }
    }
    wtr.flush()?;
    eprintln!("wrote {}", out_path.display());

    Ok(())
}

fn read_totals(path: &Path) -> Result<HashMap<u32, u64>> {
    let mut totals = HashMap::new();
    let mut rdr = csv::Reader::from_path(path)?;
    for record in rdr.records() {
        let r = record?;
        let year: u32 = r.get(0).context("missing year")?.parse()?;
        let total: u64 = r.get(1).context("missing total")?.parse()?;
        totals.insert(year, total);
    }
    Ok(totals)
}
