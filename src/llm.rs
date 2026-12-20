//! Optional answer synthesis by a language model the user chooses, with every quote re-verified.
//!
//! Off by default. When used, only *sanitized* passages (tokens, never originals) leave the
//! machine, after `Vault::check_no_originals`, to the endpoint printed in the UI. The model is asked
//! for claims, each backed by verbatim quotes from numbered passages. We then re-locate every quote
//! in the corpus text: a claim is "grounded" only if it has at least one quote and every quote is
//! found word for word. That proves the quotes are real; it does not prove the claim follows from them.

use crate::rag::{self, Citation, Hit, Index};
use crate::vault::Vault;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Anthropic,
    Openai,
    Nvidia,
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub format: Format,
    pub url: String,
    pub key: String,
    pub model: String,
}

impl LlmConfig {
    /// NVIDIA_API_KEY selects NVIDIA's hosted model by default. Explicit format, URL, model and
    /// key settings use the LINKUP_SAFESEARCH_LLM_* variables instead.
    pub fn from_env() -> Option<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let get = |key: &str| lookup(key).filter(|value| !value.trim().is_empty());
        let format = match get("LINKUP_SAFESEARCH_LLM_FORMAT").as_deref() {
            Some("openai") => Format::Openai,
            Some("nvidia") => Format::Nvidia,
            Some("anthropic") => Format::Anthropic,
            None if get("NVIDIA_API_KEY").is_some() => Format::Nvidia,
            _ => Format::Anthropic,
        };
        let key = get("LINKUP_SAFESEARCH_LLM_KEY").or_else(|| match format {
            Format::Anthropic => get("ANTHROPIC_API_KEY"),
            Format::Openai => get("OPENAI_API_KEY"),
            Format::Nvidia => get("NVIDIA_API_KEY"),
        })?;
        let (default_url, default_model) = match format {
            Format::Anthropic => ("https://api.anthropic.com", "claude-sonnet-5-5"),
            Format::Openai => ("https://api.openai.com", "gpt-4o-mini"),
            Format::Nvidia => (
                "https://integrate.api.nvidia.com",
                "nvidia/nemotron-3.5-lightning-30b-a3b",
            ),
        };
        Some(Self {
            format,
            url: get("LINKUP_SAFESEARCH_LLM_URL")
                .unwrap_or_else(|| default_url.to_string())
                .trim_end_matches('/')
                .to_string(),
            key,
            model: get("LINKUP_SAFESEARCH_LLM_MODEL").unwrap_or_else(|| default_model.to_string()),
        })
    }

    pub fn endpoint(&self) -> String {
        match self.format {
            Format::Anthropic => format!("{}/v1/messages", self.url),
            Format::Openai | Format::Nvidia => format!("{}/v1/chat/completions", self.url),
        }
    }
}

const SYSTEM: &str = "You answer legal research questions using ONLY the numbered passages provided. \
Passages are pseudonymized: tokens such as [PERSON_1] stand for real values; keep them as they are. \
Reply with JSON only, no prose: {\"claims\":[{\"text\":\"one factual sentence\",\"quotes\":[{\"passage\":\"P1\",\"quote\":\"exact words copied from that passage\"}]}]}. \
Every claim needs at least one quote copied word for word from a passage. If the passages do not answer the question, return {\"claims\":[]}. \
Answer in the language of the question.";

async fn complete(cfg: &LlmConfig, user: &str) -> Result<String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(90))
        .build()?;
    let req = match cfg.format {
        Format::Anthropic => client
            .post(cfg.endpoint())
            .header("x-api-key", &cfg.key)
            .header("anthropic-version", "2023-06-01")
            .json(&json!({ "model": cfg.model, "max_tokens": 1500, "system": SYSTEM, "messages": [{ "role": "user", "content": user }] })),
        Format::Openai | Format::Nvidia => {
            let mut body = json!({
                "model": cfg.model,
                "max_tokens": 1500,
                "stream": false,
                "messages": [{ "role": "system", "content": SYSTEM }, { "role": "user", "content": user }],
            });
            if cfg.format == Format::Nvidia {
                body["reasoning_budget"] = json!(0);
            }
            client.post(cfg.endpoint()).bearer_auth(&cfg.key).json(&body)
        }
    };
    let resp = req
        .send()
        .await
        .with_context(|| format!("calling {}", cfg.endpoint()))?;
    let status = resp.status();
    let body: Value = resp.json().await.context("model reply was not JSON")?;
    if !status.is_success() {
        bail!(
            "model endpoint answered {status}: {}",
            body.to_string().chars().take(300).collect::<String>()
        );
    }
    let text = match cfg.format {
        Format::Anthropic => body["content"]
            .as_array()
            .and_then(|a| a.iter().find_map(|b| b["text"].as_str()))
            .map(str::to_string),
        Format::Openai | Format::Nvidia => body["choices"][0]["message"]["content"]
            .as_str()
            .map(str::to_string),
    };
    text.context("model reply had no text")
}

#[derive(Debug, Deserialize)]
struct RawQuote {
    passage: String,
    quote: String,
}
#[derive(Debug, Deserialize)]
struct RawClaim {
    text: String,
    #[serde(default)]
    quotes: Vec<RawQuote>,
}
#[derive(Debug, Deserialize)]
struct RawAnswer {
    claims: Vec<RawClaim>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Claim {
    pub text: String,
    pub citations: Vec<usize>,
    pub grounded: bool,
    pub problems: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Synthesis {
    pub kind: &'static str,
    pub endpoint: String,
    pub model: String,
    pub claims: Vec<Claim>,
    pub citations: Vec<Citation>,
    pub grounded: usize,
    pub note: &'static str,
}

/// First balanced-looking JSON object in a model reply (models like to wrap it in code fences).
fn json_slice(s: &str) -> Option<&str> {
    let a = s.find('{')?;
    let b = s.rfind('}')?;
    (b > a).then(|| &s[a..=b])
}

/// Check a model reply against the passages it was shown. Pure, so it is testable without a model.
pub fn verify_reply(
    index: &Index,
    passages: &[usize],
    reply: &str,
) -> Result<(Vec<Claim>, Vec<Citation>)> {
    let raw: RawAnswer =
        serde_json::from_str(json_slice(reply).context("no JSON object in the model reply")?)
            .context("the model reply is not the requested JSON")?;
    let mut citations: Vec<Citation> = Vec::new();
    let mut claims = Vec::new();
    for c in raw.claims {
        let mut ids = Vec::new();
        let mut problems = Vec::new();
        if c.quotes.is_empty() {
            problems.push("no quote supplied".to_string());
        }
        for q in &c.quotes {
            let Some(pos) = q
                .passage
                .trim()
                .trim_start_matches(['P', 'p'])
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=passages.len()).contains(n))
            else {
                problems.push(format!("unknown passage {:?}", q.passage));
                continue;
            };
            let chunk = passages[pos - 1];
            match rag::locate_quote(index.chunk_text(chunk), &q.quote) {
                None => problems.push(format!(
                    "quote not found in {}: {:?}",
                    q.passage,
                    q.quote.chars().take(80).collect::<String>()
                )),
                Some(rel) => {
                    let n = citations.len() + 1;
                    let Some(cit) =
                        rag::citation_for_span(index, n, chunk, rel).filter(|c| c.verified)
                    else {
                        problems.push(format!("span of {} did not verify", q.passage));
                        continue;
                    };
                    match citations.iter().find(|e| {
                        e.doc_id == cit.doc_id && e.start == cit.start && e.end == cit.end
                    }) {
                        Some(existing) => ids.push(existing.n),
                        None => {
                            ids.push(cit.n);
                            citations.push(cit);
                        }
                    }
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();
        claims.push(Claim {
            text: c.text,
            grounded: problems.is_empty() && !ids.is_empty(),
            citations: ids,
            problems,
        });
    }
    Ok((claims, citations))
}

pub async fn synthesize(
    index: &Index,
    vault: &Vault,
    query: &str,
    hits: &[Hit],
    cfg: &LlmConfig,
) -> Result<Synthesis> {
    let passages: Vec<usize> = hits.iter().take(5).map(|h| h.chunk).collect();
    if passages.is_empty() {
        bail!("nothing retrieved: nothing to send to the model");
    }
    let mut prompt = format!("Question: {query}\n\n");
    for (i, c) in passages.iter().enumerate() {
        prompt.push_str(&format!(
            "Passage P{}:\n{}\n\n",
            i + 1,
            index.chunk_text(*c)
        ));
    }
    // sanitized passages may contain tokens; they must never contain an original value
    vault.check_no_originals(&prompt)?;
    let reply = complete(cfg, &prompt).await?;
    let (claims, citations) = verify_reply(index, &passages, &reply)?;
    let grounded = claims.iter().filter(|c| c.grounded).count();
    Ok(Synthesis {
        kind: "llm",
        endpoint: cfg.endpoint(),
        model: cfg.model.clone(),
        claims,
        citations,
        grounded,
        note: "quotes are verified word for word against the corpus; whether a claim follows from its quotes is the model's judgement, not checked",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::{CorpusDoc, Embedder};
    use axum::{Json, Router, routing::post};

    #[test]
    fn nvidia_key_selects_the_tested_hosted_model() {
        let cfg =
            LlmConfig::from_lookup(|key| (key == "NVIDIA_API_KEY").then(|| "test-key".to_string()))
                .unwrap();
        assert_eq!(cfg.format, Format::Nvidia);
        assert_eq!(
            cfg.endpoint(),
            "https://integrate.api.nvidia.com/v1/chat/completions"
        );
        assert_eq!(cfg.model, "nvidia/nemotron-3.5-lightning-30b-a3b");
        assert!(LlmConfig::from_lookup(|_| None).is_none());
    }

    #[test]
    fn explicit_provider_overrides_nvidia_default() {
        let cfg = LlmConfig::from_lookup(|key| match key {
            "NVIDIA_API_KEY" => Some("nvidia-key".to_string()),
            "LINKUP_SAFESEARCH_LLM_FORMAT" => Some("anthropic".to_string()),
            "ANTHROPIC_API_KEY" => Some("anthropic-key".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(cfg.format, Format::Anthropic);
        assert_eq!(cfg.key, "anthropic-key");
    }

    async fn index() -> Index {
        let docs = vec![CorpusDoc {
            id: "D1".into(),
            source: "memo.md".into(),
            text: "La rupture brutale engage la responsabilité de son auteur.\nLe préavis doit tenir compte de la durée\nde la relation commerciale. Le juge apprécie souverainement. [PERSON_1] conteste.".into(),
        }];
        rag::quick_index(docs, Embedder::hashing()).await.unwrap()
    }

    #[tokio::test]
    async fn only_verbatim_quotes_make_a_claim_grounded() {
        let idx = index().await;
        let reply = r#"```json
        {"claims":[
          {"text":"Le préavis dépend de la durée de la relation.","quotes":[{"passage":"P1","quote":"Le préavis doit tenir compte de la durée de la relation commerciale"}]},
          {"text":"Le préavis est de 3 mois.","quotes":[{"passage":"P1","quote":"le préavis est de trois mois"}]},
          {"text":"Sans source.","quotes":[]},
          {"text":"Mauvais passage.","quotes":[{"passage":"P9","quote":"x"}]}
        ]}
        ```"#;
        let (claims, cits) = verify_reply(&idx, &[0], reply).unwrap();
        assert_eq!(claims.len(), 4);
        assert!(claims[0].grounded && claims[0].citations == vec![1]);
        assert!(!claims[1].grounded && claims[1].problems[0].contains("not found"));
        assert!(!claims[2].grounded && !claims[3].grounded);
        assert_eq!(cits.len(), 1);
        assert!(cits[0].verified);
        // the quote spans a line break in the source; the citation keeps the source's exact text
        assert!(cits[0].quote.contains("durée\nde la relation"));
    }

    #[tokio::test]
    async fn garbage_replies_are_errors_not_answers() {
        let idx = index().await;
        assert!(verify_reply(&idx, &[0], "I cannot help").is_err());
        assert!(verify_reply(&idx, &[0], "{\"nope\":1}").is_err());
    }

    #[tokio::test]
    async fn end_to_end_against_a_mock_endpoint_in_both_formats() {
        let idx = index().await;
        let hits = idx
            .search("préavis durée relation", 3, rag::Mode::Lexical)
            .await
            .unwrap();
        let claims = r#"{"claims":[{"text":"Le préavis tient compte de la durée.","quotes":[{"passage":"P1","quote":"Le préavis doit tenir compte de la durée"}]}]}"#;
        let app = Router::new()
            .route(
                "/v1/messages",
                post({
                    let c = claims.to_string();
                    move |Json(b): Json<Value>| {
                        let c = c.clone();
                        async move {
                            assert_eq!(b["model"], "m");
                            assert!(
                                b["messages"][0]["content"]
                                    .as_str()
                                    .unwrap()
                                    .contains("Passage P1")
                            );
                            Json(json!({ "content": [{ "type": "text", "text": c }] }))
                        }
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post({
                    let c = claims.to_string();
                    move |Json(b): Json<Value>| {
                        let c = c.clone();
                        async move {
                            assert_eq!(b["stream"], false);
                            if !b["reasoning_budget"].is_null() {
                                assert_eq!(b["reasoning_budget"], 0);
                            }
                            Json(json!({ "choices": [{ "message": { "content": c } }] }))
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let vault = Vault::new();
        for format in [Format::Anthropic, Format::Openai, Format::Nvidia] {
            let cfg = LlmConfig {
                format,
                url: url.clone(),
                key: "k".into(),
                model: "m".into(),
            };
            let s = synthesize(&idx, &vault, "préavis durée relation", &hits, &cfg)
                .await
                .unwrap();
            assert_eq!(s.grounded, 1, "{s:#?}");
            assert!(s.endpoint.starts_with(&url));
        }
    }

    #[tokio::test]
    async fn originals_never_reach_the_endpoint() {
        let idx = index().await;
        let hits = idx.search("conteste", 3, rag::Mode::Lexical).await.unwrap();
        let mut vault = Vault::new();
        vault.register("PERSON", "Jean Dupont");
        // a corpus passage that leaked an original must stop the call before any network access
        let docs = vec![CorpusDoc {
            id: "D9".into(),
            source: "leak.md".into(),
            text: "Jean Dupont conteste la rupture.".into(),
        }];
        let leaky = rag::quick_index(docs, Embedder::hashing()).await.unwrap();
        let lhits = leaky
            .search("conteste", 3, rag::Mode::Lexical)
            .await
            .unwrap();
        let cfg = LlmConfig {
            format: Format::Anthropic,
            url: "http://127.0.0.1:9".into(),
            key: "k".into(),
            model: "m".into(),
        };
        let err = synthesize(&leaky, &vault, "conteste", &lhits, &cfg)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("egress blocked"), "{err}");
        let _ = (idx, hits);
    }
}
