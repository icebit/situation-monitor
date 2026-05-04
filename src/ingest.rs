//! Download + parse one Google Books Ngrams (English, v3 / 20200217) shard.
//!
//! URL pattern:
//!   http://storage.googleapis.com/books/ngrams/books/20200217/eng/1-{NN}-of-00024.gz
//! Plus the per-year totals at:
//!   http://storage.googleapis.com/books/ngrams/books/20200217/eng/totalcounts-1
//!
//! Each gzip line is `ngram\tyear\tmatch_count\tvolume_count`. We strip
//! POS-tagged variants (any token containing `_`) since the bare ngram already
//! sums across POS interpretations in the 2020 release. We also drop
//! non-alphabetic tokens (digits, punctuation), pre-1900 entries, and tokens
//! shorter than 2 characters.

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

const NGRAM_VERSION: &str = "20200217";
const SHARD_COUNT: u32 = 24;

pub fn run(shard: u32, min_year: u32, raw_dir: &str, out_dir: &str) -> Result<()> {
    if shard >= SHARD_COUNT {
        anyhow::bail!("shard must be in 0..{}", SHARD_COUNT);
    }
    std::fs::create_dir_all(raw_dir).context("creating raw dir")?;
    std::fs::create_dir_all(out_dir).context("creating out dir")?;

    let shard_url = format!(
        "http://storage.googleapis.com/books/ngrams/books/{}/eng/1-{:05}-of-{:05}.gz",
        NGRAM_VERSION, shard, SHARD_COUNT
    );
    let totals_url = format!(
        "http://storage.googleapis.com/books/ngrams/books/{}/eng/totalcounts-1",
        NGRAM_VERSION
    );

    let shard_path: PathBuf =
        Path::new(raw_dir).join(format!("1-{:05}-of-{:05}.gz", shard, SHARD_COUNT));
    let totals_path: PathBuf = Path::new(raw_dir).join("totalcounts-1");

    if !shard_path.exists() {
        download(&shard_url, &shard_path).context("downloading ngram shard")?;
    } else {
        eprintln!("shard already cached at {}", shard_path.display());
    }
    if !totals_path.exists() {
        download(&totals_url, &totals_path).context("downloading totalcounts")?;
    } else {
        eprintln!("totalcounts already cached at {}", totals_path.display());
    }

    eprintln!("parsing shard (this takes a while)...");
    let counts = parse_shard(&shard_path, min_year).context("parsing shard")?;
    eprintln!(
        "aggregated {} unique (term, year) pairs",
        counts.len()
    );

    let raw_csv = Path::new(out_dir).join("raw_counts.csv");
    write_counts_csv(&counts, &raw_csv).context("writing raw_counts.csv")?;
    eprintln!("wrote {}", raw_csv.display());

    let totals = parse_totalcounts(&totals_path, min_year).context("parsing totalcounts")?;
    eprintln!("parsed {} year-totals", totals.len());
    let totals_csv = Path::new(out_dir).join("totals.csv");
    write_totals_csv(&totals, &totals_csv).context("writing totals.csv")?;
    eprintln!("wrote {}", totals_csv.display());

    Ok(())
}

fn download(url: &str, path: &Path) -> Result<()> {
    eprintln!("downloading {}", url);
    let response = ureq::get(url).call().context("HTTP GET failed")?;
    let total_size: Option<u64> = response
        .header("Content-Length")
        .and_then(|s| s.parse().ok());

    let pb = match total_size {
        Some(n) => {
            let pb = indicatif::ProgressBar::new(n);
            pb.set_style(
                indicatif::ProgressStyle::with_template(
                    "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, eta {eta})",
                )
                .unwrap()
                .progress_chars("=>-"),
            );
            Some(pb)
        }
        None => None,
    };

    let tmp_path = path.with_extension("partial");
    let mut writer = std::fs::File::create(&tmp_path).context("creating temp file")?;
    let mut reader = response.into_reader();
    let mut buf = vec![0_u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf).context("reading body bytes")?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n]).context("writing body bytes")?;
        if let Some(pb) = &pb {
            pb.inc(n as u64);
        }
    }
    writer.flush()?;
    drop(writer);
    std::fs::rename(&tmp_path, path).context("renaming temp into place")?;
    if let Some(pb) = pb {
        pb.finish_and_clear();
    }
    Ok(())
}

fn parse_shard(path: &Path, min_year: u32) -> Result<HashMap<(String, u32), u64>> {
    let file = std::fs::File::open(path).context("opening shard")?;
    let gz = GzDecoder::new(file);
    let buf = BufReader::with_capacity(8 * 1024 * 1024, gz);
    let mut counts: HashMap<(String, u32), u64> = HashMap::with_capacity(1_000_000);
    let mut total_lines: usize = 0;
    let mut kept_terms: usize = 0;

    // Format (2020 release / v3): each line is
    //   ngram\tyear,match_count,volume_count\tyear,match_count,volume_count\t...
    // where ngram is often POS-tagged, e.g. "running_VERB". Most real words
    // appear ONLY in their tagged form, so we strip the trailing _TAG suffix
    // (if any) before deciding whether to keep the lemma.
    for line in buf.lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => continue,
        };
        total_lines += 1;
        if total_lines % 200_000 == 0 {
            eprintln!(
                "  parsed {} lines, kept {} terms, {} (term, year) cells",
                total_lines,
                kept_terms,
                counts.len()
            );
        }

        let mut parts = line.split('\t');
        let raw_ngram = match parts.next() {
            Some(s) => s,
            None => continue,
        };

        // Strip a trailing _TAG suffix (POS) if present. Tags are uppercase
        // letters only; multi-underscore forms (e.g. "do_VERB_n't") are rare
        // and we drop them by requiring the whole tail to be uppercase letters.
        let lemma = match raw_ngram.rfind('_') {
            Some(i) => {
                let tail = &raw_ngram[i + 1..];
                if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_uppercase()) {
                    &raw_ngram[..i]
                } else {
                    // Embedded underscore that isn't a clean POS tag — skip.
                    continue;
                }
            }
            None => raw_ngram,
        };

        if lemma.len() < 2 || lemma.len() > 30 {
            continue;
        }
        if !lemma.chars().all(|c| c.is_alphabetic()) {
            continue;
        }

        let term = lemma.to_lowercase();
        let mut term_added_a_cell = false;

        for entry in parts {
            let mut fields = entry.split(',');
            let year: u32 = match fields.next().and_then(|s| s.parse().ok()) {
                Some(y) => y,
                None => continue,
            };
            if year < min_year {
                continue;
            }
            let count: u64 = match fields.next().and_then(|s| s.parse().ok()) {
                Some(c) => c,
                None => continue,
            };
            *counts.entry((term.clone(), year)).or_insert(0) += count;
            term_added_a_cell = true;
        }
        if term_added_a_cell {
            kept_terms += 1;
        }
    }

    eprintln!(
        "parsed {} total lines, kept {} term-occurrences, {} unique (term, year) cells",
        total_lines, kept_terms, counts.len()
    );
    Ok(counts)
}

fn write_counts_csv(counts: &HashMap<(String, u32), u64>, path: &Path) -> Result<()> {
    let mut wtr = csv::Writer::from_path(path).context("opening counts csv")?;
    wtr.write_record(["term", "year", "count"])?;
    let mut entries: Vec<(&(String, u32), &u64)> = counts.iter().collect();
    // Sort by term then year so per-term blocks are contiguous.
    entries.sort_by(|a, b| a.0.cmp(b.0));
    for ((term, year), count) in entries {
        wtr.write_record([
            term.as_str(),
            &year.to_string(),
            &count.to_string(),
        ])?;
    }
    wtr.flush()?;
    Ok(())
}

fn parse_totalcounts(path: &Path, min_year: u32) -> Result<HashMap<u32, u64>> {
    let mut content = String::new();
    std::fs::File::open(path)?.read_to_string(&mut content)?;

    // The format is a single line of tab-separated entries (sometimes with
    // a trailing newline). Each entry is `year,match_count,page_count,volume_count`
    // (or just `year,match_count,...` — older releases had a different
    // intermediate field). We only need year + match_count.
    let mut totals: HashMap<u32, u64> = HashMap::new();
    for entry in content.split(|c: char| c == '\t' || c == '\n') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let mut fields = entry.split(',');
        let year: u32 = match fields.next().and_then(|s| s.parse().ok()) {
            Some(y) => y,
            None => continue,
        };
        if year < min_year {
            continue;
        }
        let count: u64 = match fields.next().and_then(|s| s.parse().ok()) {
            Some(c) => c,
            None => continue,
        };
        totals.insert(year, count);
    }
    Ok(totals)
}

fn write_totals_csv(totals: &HashMap<u32, u64>, path: &Path) -> Result<()> {
    let mut wtr = csv::Writer::from_path(path).context("opening totals csv")?;
    wtr.write_record(["year", "total"])?;
    let mut entries: Vec<(&u32, &u64)> = totals.iter().collect();
    entries.sort_by_key(|(y, _)| **y);
    for (year, total) in entries {
        wtr.write_record([year.to_string(), total.to_string()])?;
    }
    wtr.flush()?;
    Ok(())
}
