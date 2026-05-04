//! Batched OpenAI embeddings client for clustering candidate findings.
//!
//! Uses `text-embedding-3-small` (1536 dimensions, L2-normalised by default,
//! so cosine similarity reduces to dot product). Inputs are split into chunks
//! of `BATCH_SIZE` to stay under the per-request limit.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::HashMap;

const OPENAI_EMBED_URL: &str = "https://api.openai.com/v1/embeddings";
const EMBED_MODEL: &str = "text-embedding-3-small";
const BATCH_SIZE: usize = 1500; // safe under the 2048 input limit

/// Returns a map from term -> 1536-dim f32 embedding for every input term.
/// On failure returns the underlying ureq / serde / API error so the caller
/// can decide whether to fall back to non-semantic clustering.
pub fn embed_terms(api_key: &str, terms: &[String]) -> Result<HashMap<String, Vec<f32>>> {
    let mut result: HashMap<String, Vec<f32>> = HashMap::with_capacity(terms.len());
    let total_batches = terms.len().div_ceil(BATCH_SIZE);
    for (batch_idx, chunk) in terms.chunks(BATCH_SIZE).enumerate() {
        eprintln!(
            "  embedding batch {}/{} ({} terms)",
            batch_idx + 1,
            total_batches,
            chunk.len()
        );
        let body = serde_json::json!({
            "model": EMBED_MODEL,
            "input": chunk,
        });
        let resp = ureq::post(OPENAI_EMBED_URL)
            .set("Authorization", &format!("Bearer {api_key}"))
            .set("Content-Type", "application/json")
            .send_json(body)
            .context("OpenAI embeddings request failed")?;
        let parsed: EmbeddingResponse = resp
            .into_json()
            .context("parsing embeddings response")?;
        if parsed.data.len() != chunk.len() {
            anyhow::bail!(
                "expected {} embeddings, got {}",
                chunk.len(),
                parsed.data.len()
            );
        }
        // The API preserves input order in the `data` array.
        for (i, item) in parsed.data.into_iter().enumerate() {
            result.insert(chunk[i].clone(), item.embedding);
        }
    }
    Ok(result)
}

#[derive(Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingItem>,
}

#[derive(Deserialize)]
struct EmbeddingItem {
    embedding: Vec<f32>,
}
