//! Generate a narrative report from `findings.csv` using the OpenAI Chat
//! Completions API.
//!
//! Reads `OPENAI_API_KEY` from the environment. If absent, falls back to
//! writing a raw markdown table of findings (so the rest of the pipeline is
//! still useful offline).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

use crate::types::Finding;

const OPENAI_URL: &str = "https://api.openai.com/v1/chat/completions";
const MAX_FINDINGS_TO_NARRATE: usize = 80;

const SYSTEM_PROMPT: &str = "\
You analyze trends in Google Books Ngrams (English, 2020 release). \
You will receive a list of statistically-significant changepoints in single-word \
frequency over time. Group these into coherent narratives where related terms \
tell the same story, and explain what plausibly drove each shift.

Output format (markdown):

## Narratives

For each narrative use:
### N. Headline (year range, direction)
- Contributing terms: list `term` (year, log2-fold)
- Explanation: 1-2 sentences on the likely real-world cause.

End with a `## Outliers` section for findings that don't cluster cleanly.

Keep narratives crisp. If a term looks like an OCR artifact, archaic plural, \
or accidental sub-string of a longer phrase, dismiss it in Outliers rather than \
inventing a story.";

pub fn run(dir: &str, model: &str, out: &str) -> Result<()> {
    let findings_path = Path::new(dir).join("findings.csv");
    eprintln!("loading {}", findings_path.display());
    let findings = load_findings(&findings_path)?;
    let sig: Vec<&Finding> = findings
        .iter()
        .filter(|f| f.significant)
        .take(MAX_FINDINGS_TO_NARRATE)
        .collect();
    eprintln!(
        "  {} significant findings (capped at {})",
        sig.len(),
        MAX_FINDINGS_TO_NARRATE
    );

    let api_key = std::env::var("OPENAI_API_KEY").ok();

    let mut report = String::from("# Situation report\n\n");

    if let (Some(key), false) = (api_key.as_ref(), sig.is_empty()) {
        eprintln!("calling OpenAI API ({})", model);
        let user_prompt = build_user_prompt(&sig);
        match call_openai(key, model, &user_prompt) {
            Ok(text) => {
                report.push_str(&text);
            }
            Err(e) => {
                eprintln!("OpenAI call failed: {e:#}. Falling back to raw findings.");
                report.push_str(&format!(
                    "_(OpenAI call failed: {e}. Showing raw findings only.)_\n\n"
                ));
            }
        }
        report.push_str("\n\n---\n\n");
    } else if api_key.is_none() {
        report.push_str(
            "_(No `OPENAI_API_KEY` in env. Writing raw findings without narrative.)_\n\n",
        );
    } else {
        report.push_str("_(No significant findings.)_\n\n");
    }

    report.push_str("## Underlying findings\n\n");
    report.push_str("| term | year | log2 fold | t-stat | p-value |\n");
    report.push_str("|---|---|---|---|---|\n");
    for f in &sig {
        report.push_str(&format!(
            "| `{}` | {} | {:+.2} | {:+.2} | {:.2e} |\n",
            f.term, f.changepoint_year, f.log2_fold_change, f.t_stat, f.p_value
        ));
    }

    let mut file = std::fs::File::create(out).context("creating report file")?;
    file.write_all(report.as_bytes())?;
    eprintln!("wrote {}", out);
    Ok(())
}

fn load_findings(path: &Path) -> Result<Vec<Finding>> {
    let mut rdr = csv::Reader::from_path(path).context("opening findings.csv")?;
    let mut out = Vec::new();
    for record in rdr.records() {
        let r = record?;
        out.push(Finding {
            term: r.get(0).context("term")?.to_string(),
            stem: r.get(1).context("stem")?.to_string(),
            changepoint_year: r.get(2).context("year")?.parse()?,
            pre_mean: r.get(3).context("pre_mean")?.parse()?,
            post_mean: r.get(4).context("post_mean")?.parse()?,
            log2_fold_change: r.get(5).context("log2_fold_change")?.parse()?,
            t_stat: r.get(6).context("t_stat")?.parse()?,
            p_value: r.get(7).context("p_value")?.parse()?,
            significant: r.get(8).context("significant")?.parse()?,
        });
    }
    Ok(out)
}

fn build_user_prompt(findings: &[&Finding]) -> String {
    let mut p = String::from("## Findings\n\n");
    for f in findings {
        let dir = if f.log2_fold_change >= 0.0 { "up" } else { "down" };
        p.push_str(&format!(
            "- `{term}`: {dir} at {year}, log2-fold {fc:+.2} (pre={pre:.2e}, post={post:.2e}), |t|={t:.1}\n",
            term = f.term,
            dir = dir,
            year = f.changepoint_year,
            fc = f.log2_fold_change,
            pre = f.pre_mean,
            post = f.post_mean,
            t = f.t_stat.abs()
        ));
    }
    p
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

fn call_openai(api_key: &str, model: &str, user_prompt: &str) -> Result<String> {
    let req = ChatRequest {
        model,
        messages: vec![
            ChatMessage {
                role: "system",
                content: SYSTEM_PROMPT,
            },
            ChatMessage {
                role: "user",
                content: user_prompt,
            },
        ],
        max_completion_tokens: Some(4096),
    };
    let body = serde_json::to_value(&req).context("serializing OpenAI request")?;
    let resp = ureq::post(OPENAI_URL)
        .set("Authorization", &format!("Bearer {api_key}"))
        .set("Content-Type", "application/json")
        .send_json(body)
        .context("OpenAI HTTP request failed")?;
    let parsed: ChatResponse = resp.into_json().context("parsing OpenAI response")?;
    let text = parsed
        .choices
        .into_iter()
        .filter_map(|c| c.message.content)
        .collect::<Vec<_>>()
        .join("\n");
    if text.is_empty() {
        anyhow::bail!("OpenAI returned no content");
    }
    Ok(text)
}
