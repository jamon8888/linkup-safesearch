//! Citation extraction + verification against official sources through Linkup.
//!
//! Only *public legal references* leave the machine: the query is built from the citation
//! itself, never from document text, and every query passes the vault's egress guard.
//! A model answer is not trusted on its own: "verified" requires an official-domain URL.

use crate::linkup::{Client, Op};
use crate::vault::{Vault, check_no_tokens};
use anyhow::{Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::{Arc, LazyLock};
use tokio::sync::Semaphore;

/// Default endpoint, kept for display. The real base URL is configurable (`LINKUP_BASE_URL`).
pub const LINKUP_ENDPOINT: &str = "https://api.linkup.so/v1/search";

/// Domains a legal authority can legitimately be confirmed on.
pub const OFFICIAL_DOMAINS: &[&str] = &[
    "legifrance.gouv.fr",
    "courdecassation.fr",
    "conseil-etat.fr",
    "conseil-constitutionnel.fr",
    "eur-lex.europa.eu",
    "curia.europa.eu",
    "hudoc.echr.coe.int",
    "cnil.fr",
];

const CODES: &str = "civil|pénal|de commerce|du travail|de la consommation|de procédure civile|\
de procédure pénale|général des impôts|monétaire et financier|de la propriété intellectuelle|\
de la sécurité sociale|de l'urbanisme|de la construction et de l'habitation|rural|\
de justice administrative|des assurances|de l'environnement|de la santé publique";

static ARTICLE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)\bart(?:icle|\.)\s+(?:[LRD]\.?\s?)?\d+(?:-\d+)*(?:\s+(?:al\.|alinéa)\s*\d+)?\s+(?:du|de la|de l['’])\s*code\s+(?:{CODES})"
    ))
    .expect("article regex")
});
static CASELAW_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:Cass\.|Cour de cassation)[^\n]{0,100}?n°\s*\d{2}-\d{2}\.\d{3}")
        .expect("case law regex")
});
static EU_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:directive|règlement)\s*\((?:UE|CE|CEE)\)\s*(?:n°\s*)?\d{2,4}/\d{1,4}")
        .expect("eu regex")
});

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Citation {
    pub kind: String,
    pub text: String,
}

fn normalize(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Extract the distinct legal authorities cited in `text`.
pub fn extract(text: &str) -> Vec<Citation> {
    let mut found = BTreeSet::new();
    for (kind, re) in [
        ("article", &*ARTICLE_RE),
        ("case_law", &*CASELAW_RE),
        ("eu_act", &*EU_RE),
    ] {
        for m in re.find_iter(text) {
            found.insert(Citation {
                kind: kind.to_string(),
                text: normalize(m.as_str()),
            });
        }
    }
    found.into_iter().collect()
}

/// Shallow on purpose: Linkup recommends flat schemas for structured output.
pub fn schema_string() -> String {
    json!({
        "type": "object",
        "properties": {
            "exists": {"type": "boolean", "description": "True only if this exact authority exists."},
            "status": {"type": "string", "enum": ["in_force", "repealed", "modified", "unknown"]},
            "official_url": {"type": "string", "description": "URL of the authority on an official source, or empty."},
            "evidence": {"type": "string", "description": "One sentence justifying the answer."}
        },
        "required": ["exists", "status", "official_url", "evidence"]
    })
    .to_string()
}

pub fn build_query(c: &Citation) -> String {
    format!(
        "Verify this French or EU legal authority: \"{}\". Does exactly this authority exist? \
         What is its current legal status today (in force, repealed, modified)? \
         Give the URL of the official page.",
        c.text
    )
}

pub fn build_request(c: &Citation) -> Value {
    json!({
        "q": build_query(c),
        "depth": "standard",
        "outputType": "structured",
        "structuredOutputSchema": schema_string(),
        "includeDomains": OFFICIAL_DOMAINS,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Exists, and an official-domain URL backs it.
    Verified,
    /// The search says it exists but no official source confirms it: do not rely on it.
    Unverifiable,
    /// The search says it does not exist: possible hallucination.
    NotFound,
    /// The call failed (network, auth, quota).
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationReport {
    pub citation: Citation,
    pub verdict: Verdict,
    pub status: Option<String>,
    pub official_url: Option<String>,
    pub evidence: Option<String>,
}

pub fn host_is_official(url: &str) -> bool {
    let host = url
        .split("://")
        .nth(1)
        .unwrap_or(url)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    OFFICIAL_DOMAINS
        .iter()
        .any(|d| host == *d || host.ends_with(&format!(".{d}")))
}

/// Turn a Linkup structured answer into a verdict. Pure, so it is unit-tested without network.
pub fn judge(citation: &Citation, answer: &Value) -> CitationReport {
    // Without `includeSources` the response is the raw object; tolerate a `data` wrapper too.
    let obj = answer.get("data").unwrap_or(answer);
    let exists = obj.get("exists").and_then(Value::as_bool).unwrap_or(false);
    let str_field = |k: &str| {
        obj.get(k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    };
    let official_url = str_field("official_url");
    let verdict = match (exists, official_url.as_deref()) {
        (true, Some(url)) if host_is_official(url) => Verdict::Verified,
        (true, _) => Verdict::Unverifiable,
        (false, _) => Verdict::NotFound,
    };
    CitationReport {
        citation: citation.clone(),
        verdict,
        status: str_field("status"),
        official_url,
        evidence: str_field("evidence"),
    }
}

fn error_report(citation: &Citation, message: String) -> CitationReport {
    CitationReport {
        citation: citation.clone(),
        verdict: Verdict::Error,
        status: None,
        official_url: None,
        evidence: Some(message),
    }
}

/// Verify every citation, at most `concurrency` calls in flight. The egress guard runs first.
/// Calls go through the shared Linkup client (retries, throttle, budget guard).
pub async fn verify_all(
    citations: Vec<Citation>,
    client: &Client,
    vault: Option<&Vault>,
    concurrency: usize,
) -> Result<Vec<CitationReport>> {
    for c in &citations {
        let query = build_query(c);
        check_no_tokens(&query)?;
        if let Some(v) = vault {
            v.egress_check(&query)
                .with_context(|| format!("citation {:?}", c.text))?;
        }
    }
    let gate = Arc::new(Semaphore::new(concurrency.max(1)));
    let mut set = tokio::task::JoinSet::new();
    for (i, c) in citations.into_iter().enumerate() {
        let (client, gate) = (client.clone(), gate.clone());
        set.spawn(async move {
            let _permit = gate.acquire().await.expect("semaphore open");
            let report = match client
                .call(Op::Search, None, Some(&build_request(&c)))
                .await
            {
                Ok(call) => judge(&c, &call.body),
                Err(e) => error_report(&c, e.to_string()),
            };
            (i, report)
        });
    }
    let mut out = Vec::new();
    while let Some(joined) = set.join_next().await {
        out.push(joined?);
    }
    out.sort_by_key(|(i, _)| *i);
    Ok(out.into_iter().map(|(_, r)| r).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMO: &str = "Selon l'article L. 442-1 du code de commerce et l'Art. 1240 du Code civil, \
voir Cass. com., 12 mars 2020, n° 18-12.345 ainsi que le règlement (UE) 2016/679 et la \
directive (UE) 2019/1937. Cf. article 1240 du Code civil (déjà cité).";

    #[test]
    fn extracts_and_dedups_authorities() {
        let found = extract(MEMO);
        let texts: Vec<&str> = found.iter().map(|c| c.text.as_str()).collect();
        assert!(texts.contains(&"article L. 442-1 du code de commerce"));
        assert!(texts.contains(&"Art. 1240 du Code civil"));
        assert!(texts.iter().any(|t| t.contains("n° 18-12.345")));
        assert!(texts.contains(&"règlement (UE) 2016/679"));
        assert!(texts.contains(&"directive (UE) 2019/1937"));
        // "Art. 1240 du Code civil" and "article 1240 du Code civil" are different strings: kept apart.
        assert_eq!(found.len(), 6);
    }

    #[test]
    fn request_is_shallow_and_restricted_to_official_domains() {
        let c = Citation {
            kind: "article".into(),
            text: "article 1240 du Code civil".into(),
        };
        let req = build_request(&c);
        assert_eq!(req["outputType"], "structured");
        assert_eq!(req["depth"], "standard");
        assert!(req["structuredOutputSchema"].is_string());
        assert!(
            req["includeDomains"]
                .as_array()
                .unwrap()
                .iter()
                .any(|d| d == "legifrance.gouv.fr")
        );
        assert!(
            req["q"]
                .as_str()
                .unwrap()
                .contains("article 1240 du Code civil")
        );
    }

    #[test]
    fn verdict_requires_an_official_source() {
        let c = Citation {
            kind: "article".into(),
            text: "x".into(),
        };
        let ok = json!({"exists": true, "status": "in_force", "official_url": "https://www.legifrance.gouv.fr/codes/article_lc/1", "evidence": "e"});
        assert_eq!(judge(&c, &ok).verdict, Verdict::Verified);
        let blog = json!({"exists": true, "status": "in_force", "official_url": "https://blog-avocat.example/legifrance.gouv.fr", "evidence": "e"});
        assert_eq!(judge(&c, &blog).verdict, Verdict::Unverifiable);
        let none =
            json!({"exists": true, "status": "unknown", "official_url": "", "evidence": "e"});
        assert_eq!(judge(&c, &none).verdict, Verdict::Unverifiable);
        let fake =
            json!({"exists": false, "status": "unknown", "official_url": "", "evidence": "e"});
        assert_eq!(judge(&c, &fake).verdict, Verdict::NotFound);
        let wrapped = json!({"data": ok});
        assert_eq!(judge(&c, &wrapped).verdict, Verdict::Verified);
    }

    #[tokio::test]
    async fn egress_guard_stops_leaking_queries_before_any_network_call() {
        let mut vault = Vault::new();
        vault.register("PERSON", "Jean Dupont");
        let leaky = Citation {
            kind: "case_law".into(),
            text: "Cass. civ., Jean Dupont c/ X, n° 19-12.345".into(),
        };
        let client = Client::new("key", Some("http://127.0.0.1:9")).unwrap();
        let err = verify_all(vec![leaky], &client, Some(&vault), 2)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("citation"), "{err}");
    }

    #[tokio::test]
    async fn verification_end_to_end_against_the_mock() {
        let base = crate::mock_linkup::spawn().await.unwrap();
        let client = Client::new("k", Some(&base)).unwrap();
        let cites = vec![
            Citation {
                kind: "article".into(),
                text: "article 1240 du Code civil".into(),
            },
            Citation {
                kind: "case_law".into(),
                text: "Cass. com., 1 janvier 2020, n° 99-99.999".into(),
            },
        ];
        let reports = verify_all(cites, &client, None, 2).await.unwrap();
        // The mock puts the first requested domain in official_url: legifrance.gouv.fr is official.
        assert_eq!(reports[0].verdict, Verdict::Verified, "{:?}", reports[0]);
        assert_eq!(
            reports[1].verdict,
            Verdict::NotFound,
            "an invented docket number must not verify"
        );
        let bad = Client::new("invalid", Some(&base)).unwrap();
        let reports = verify_all(
            vec![Citation {
                kind: "article".into(),
                text: "article 1240 du Code civil".into(),
            }],
            &bad,
            None,
            1,
        )
        .await
        .unwrap();
        assert_eq!(reports[0].verdict, Verdict::Error);
        assert!(reports[0].evidence.as_deref().unwrap().contains("401"));
    }
}
