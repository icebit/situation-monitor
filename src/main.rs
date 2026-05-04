use anyhow::Result;
use clap::{Parser, Subcommand};

use monitor_situation::{analyze, ingest, narrate, timeseries};

#[derive(Parser)]
#[command(
    name = "monitor-situation",
    about = "Detect anomalous trends in Google Books Ngrams"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Download and parse one Ngrams shard (0..23) into raw_counts.csv + totals.csv.
    Ingest {
        #[arg(long, default_value_t = 0)]
        shard: u32,
        /// Drop pre-cutoff data. 1950 is a sensible default — Google Books
        /// coverage and OCR quality are both substantially shakier before
        /// the mid-20th century, which produces a band of false-positive
        /// "declines" of archaic words around 1900-1923.
        #[arg(long, default_value_t = 1950)]
        min_year: u32,
        #[arg(long, default_value = "data/raw")]
        raw_dir: String,
        #[arg(long, default_value = "data/processed")]
        out_dir: String,
    },
    /// Normalize raw counts to corpus-share series.
    Timeseries {
        #[arg(long, default_value = "data/processed")]
        dir: String,
        /// Drop terms whose max share never exceeds this threshold.
        #[arg(long, default_value_t = 1e-7)]
        min_share: f64,
    },
    /// PELT changepoints + Welch-t surprise + cluster + BH-FDR.
    Analyze {
        #[arg(long, default_value = "data/processed")]
        dir: String,
        /// Target false discovery rate.
        #[arg(long, default_value_t = 0.10)]
        fdr_q: f64,
    },
    /// Generate the narrative report via the OpenAI API.
    Narrate {
        #[arg(long, default_value = "data/processed")]
        dir: String,
        #[arg(long, default_value = "gpt-4o")]
        model: String,
        #[arg(long, default_value = "report.md")]
        out: String,
    },
    /// Run the full pipeline end-to-end (ingest + timeseries + analyze + narrate).
    Run {
        #[arg(long, default_value_t = 0)]
        shard: u32,
        #[arg(long, default_value = "gpt-4o")]
        model: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Ingest {
            shard,
            min_year,
            raw_dir,
            out_dir,
        } => ingest::run(shard, min_year, &raw_dir, &out_dir),
        Command::Timeseries { dir, min_share } => timeseries::run(&dir, min_share),
        Command::Analyze { dir, fdr_q } => analyze::run(&dir, fdr_q),
        Command::Narrate { dir, model, out } => narrate::run(&dir, &model, &out),
        Command::Run { shard, model } => {
            ingest::run(shard, 1950, "data/raw", "data/processed")?;
            timeseries::run("data/processed", 1e-7)?;
            analyze::run("data/processed", 0.10)?;
            narrate::run("data/processed", &model, "report.md")?;
            Ok(())
        }
    }
}
