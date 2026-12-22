//! Pluggable ML detector feeding xberg's *external findings*.
//!
//! xberg's own GLiNER backend only loads ONNX models from its catalog. GLiNER2 models such as
//! `fastino/gliner2-privacy-filter-PII-multi` ship as safetensors, which xberg runs through its
//! Candle backend (`--features gliner2`): the detector below wraps it and hands the detections
//! back as findings, so redaction, tokens and the vault work exactly as for every other layer.
//!
//! Findings are passed as *text* (no offsets): xberg compiles each one into a literal matcher
//! and redacts every occurrence. A name the model spots once is hidden everywhere it appears,
//! and byte/char offset mismatches on accented text cannot happen.

use crate::cite;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use xberg::ExternalRedactionFinding;

/// What to do with a label the model detects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LabelMode {
    /// Replace with a vault token (reversible).
    Redact,
    /// Ask the model, count and show the value, but leave the text untouched.
    Observe,
    /// Do not ask the model for this label.
    Off,
}

pub struct LabelInfo {
    pub label: &'static str,
    pub group: &'static str,
    /// Token vocabulary: `[TOKEN_N]`. Several labels may share one token family.
    pub token: &'static str,
    pub description: &'static str,
    pub default: LabelMode,
}

const R: LabelMode = LabelMode::Redact;
const O: LabelMode = LabelMode::Observe;

/// The 42 labels `fastino/gliner2-privacy-filter-PII-multi` is trained on (model card, December 2026).
/// GLiNER2 takes labels at inference time, so every one of them is requested, none is dropped.
/// Defaults redact all of them except places and document/transaction dates: in a legal text
/// "tribunal de commerce de Paris" or "le 3 mars 2024" carry the reasoning. Each is one click away.
/// Note what is NOT in the list: organizations, companies, courts. This model does not detect them;
/// known parties (`--term ORG=...`) cover them.
pub const LABELS: &[LabelInfo] = &[
    LabelInfo {
        label: "person",
        group: "identity",
        token: "PERSON",
        description: "a natural person",
        default: R,
    },
    LabelInfo {
        label: "full_name",
        group: "identity",
        token: "PERSON",
        description: "first + last name",
        default: R,
    },
    LabelInfo {
        label: "first_name",
        group: "identity",
        token: "PERSON",
        description: "given name",
        default: R,
    },
    LabelInfo {
        label: "middle_name",
        group: "identity",
        token: "PERSON",
        description: "middle name",
        default: R,
    },
    LabelInfo {
        label: "last_name",
        group: "identity",
        token: "PERSON",
        description: "family name",
        default: R,
    },
    LabelInfo {
        label: "date_of_birth",
        group: "identity",
        token: "BIRTH_DATE",
        description: "birth date",
        default: R,
    },
    LabelInfo {
        label: "email",
        group: "contact",
        token: "EMAIL",
        description: "e-mail address",
        default: R,
    },
    LabelInfo {
        label: "phone_number",
        group: "contact",
        token: "PHONE",
        description: "phone number",
        default: R,
    },
    LabelInfo {
        label: "username",
        group: "contact",
        token: "USERNAME",
        description: "account handle",
        default: R,
    },
    LabelInfo {
        label: "address",
        group: "location",
        token: "ADDRESS",
        description: "postal address",
        default: R,
    },
    LabelInfo {
        label: "street_address",
        group: "location",
        token: "ADDRESS",
        description: "street + number",
        default: R,
    },
    LabelInfo {
        label: "city",
        group: "location",
        token: "CITY",
        description: "city or town",
        default: O,
    },
    LabelInfo {
        label: "state_or_region",
        group: "location",
        token: "REGION",
        description: "state, département, region",
        default: O,
    },
    LabelInfo {
        label: "postal_code",
        group: "location",
        token: "POSTAL_CODE",
        description: "postal / ZIP code",
        default: R,
    },
    LabelInfo {
        label: "country",
        group: "location",
        token: "COUNTRY",
        description: "country",
        default: O,
    },
    LabelInfo {
        label: "government_id",
        group: "official ids",
        token: "NATIONAL_ID",
        description: "government-issued id",
        default: R,
    },
    LabelInfo {
        label: "national_id_number",
        group: "official ids",
        token: "NATIONAL_ID",
        description: "national id number (NIR...)",
        default: R,
    },
    LabelInfo {
        label: "passport_number",
        group: "official ids",
        token: "PASSPORT",
        description: "passport number",
        default: R,
    },
    LabelInfo {
        label: "drivers_license_number",
        group: "official ids",
        token: "DRIVER_LICENSE",
        description: "driving licence number",
        default: R,
    },
    LabelInfo {
        label: "license_number",
        group: "official ids",
        token: "DRIVER_LICENSE",
        description: "licence number",
        default: R,
    },
    LabelInfo {
        label: "tax_id",
        group: "official ids",
        token: "TAX_ID",
        description: "tax identifier",
        default: R,
    },
    LabelInfo {
        label: "tax_number",
        group: "official ids",
        token: "TAX_ID",
        description: "tax number",
        default: R,
    },
    LabelInfo {
        label: "bank_account",
        group: "financial",
        token: "ACCOUNT",
        description: "bank account",
        default: R,
    },
    LabelInfo {
        label: "account_number",
        group: "financial",
        token: "ACCOUNT",
        description: "account number",
        default: R,
    },
    LabelInfo {
        label: "routing_number",
        group: "financial",
        token: "ROUTING",
        description: "routing / sort code",
        default: R,
    },
    LabelInfo {
        label: "iban",
        group: "financial",
        token: "IBAN",
        description: "IBAN",
        default: R,
    },
    LabelInfo {
        label: "payment_card",
        group: "financial",
        token: "CARD",
        description: "payment card",
        default: R,
    },
    LabelInfo {
        label: "card_number",
        group: "financial",
        token: "CARD",
        description: "card number",
        default: R,
    },
    LabelInfo {
        label: "card_expiry",
        group: "financial",
        token: "CARD_EXPIRY",
        description: "card expiry",
        default: R,
    },
    LabelInfo {
        label: "card_cvv",
        group: "financial",
        token: "CARD_CVV",
        description: "card security code",
        default: R,
    },
    LabelInfo {
        label: "account_id",
        group: "accounts & secrets",
        token: "ACCOUNT_ID",
        description: "account identifier",
        default: R,
    },
    LabelInfo {
        label: "sensitive_account_id",
        group: "accounts & secrets",
        token: "ACCOUNT_ID",
        description: "sensitive account id",
        default: R,
    },
    LabelInfo {
        label: "ip_address",
        group: "accounts & secrets",
        token: "IP_ADDRESS",
        description: "IP address",
        default: R,
    },
    LabelInfo {
        label: "password",
        group: "accounts & secrets",
        token: "SECRET",
        description: "password",
        default: R,
    },
    LabelInfo {
        label: "secret",
        group: "accounts & secrets",
        token: "SECRET",
        description: "secret value",
        default: R,
    },
    LabelInfo {
        label: "api_key",
        group: "accounts & secrets",
        token: "SECRET",
        description: "API key",
        default: R,
    },
    LabelInfo {
        label: "access_token",
        group: "accounts & secrets",
        token: "SECRET",
        description: "access token",
        default: R,
    },
    LabelInfo {
        label: "recovery_code",
        group: "accounts & secrets",
        token: "SECRET",
        description: "recovery code",
        default: R,
    },
    LabelInfo {
        label: "sensitive_date",
        group: "dates",
        token: "SENSITIVE_DATE",
        description: "date tied to a person (event, diagnosis...)",
        default: R,
    },
    LabelInfo {
        label: "document_date",
        group: "dates",
        token: "DOC_DATE",
        description: "date of the document",
        default: O,
    },
    LabelInfo {
        label: "expiration_date",
        group: "dates",
        token: "EXPIRY_DATE",
        description: "expiry date",
        default: R,
    },
    LabelInfo {
        label: "transaction_date",
        group: "dates",
        token: "TX_DATE",
        description: "transaction date",
        default: O,
    },
];

/// Per-label handling. Unknown labels (a model with other labels) are `Off`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelPolicy(pub BTreeMap<String, LabelMode>);

impl Default for LabelPolicy {
    fn default() -> Self {
        Self(
            LABELS
                .iter()
                .map(|l| (l.label.to_string(), l.default))
                .collect(),
        )
    }
}

impl LabelPolicy {
    pub fn all(mode: LabelMode) -> Self {
        Self(LABELS.iter().map(|l| (l.label.to_string(), mode)).collect())
    }

    pub fn mode(&self, label: &str) -> LabelMode {
        self.0
            .get(&label.trim().to_lowercase())
            .copied()
            .unwrap_or(LabelMode::Off)
    }

    /// Labels the model must be asked for.
    pub fn active(&self) -> Vec<&str> {
        self.0
            .iter()
            .filter(|(_, m)| **m != LabelMode::Off)
            .map(|(l, _)| l.as_str())
            .collect()
    }

    /// Parse `{label: "redact"|"observe"|"off"}`; labels not mentioned keep their default.
    pub fn from_json(v: &serde_json::Value) -> Result<Self, String> {
        let mut policy = Self::default();
        let Some(map) = v.as_object() else {
            return Ok(policy);
        };
        for (label, mode) in map {
            if !LABELS.iter().any(|l| l.label == label) {
                return Err(format!("unknown label {label:?}"));
            }
            let mode: LabelMode = serde_json::from_value(mode.clone())
                .map_err(|_| format!("label {label}: redact | observe | off"))?;
            policy.0.insert(label.clone(), mode);
        }
        Ok(policy)
    }
}

/// Largest text window handed to the model at once (characters).
/// xberg truncates each detect() call at GLINER_WINDOW_TOKENS = 512. ~4 chars/token in
/// Latin text, so 1800 chars ~= 450 tokens: safely under the limit, with ~1.5x fewer
/// inference calls than 1200 (Context7: GLiNER2 chunk_size ~384 words / CPU tuning).
#[cfg(feature = "gliner2")]
const WINDOW_CHARS: usize = 1800;
/// Anything shorter is noise ("M.", "Me") and would over-match as a literal.
const MIN_TEXT_CHARS: usize = 3;

/// Token label for a model label. Tokens are `[UPPER_SNAKE_N]`; name-like labels share PERSON so
/// "Jean", "Dupont" and "Jean Dupont" live in the same vocabulary as `--term PERSON=`.
pub fn token_label(model_label: &str) -> String {
    let key = model_label.trim().to_lowercase();
    if let Some(info) = LABELS.iter().find(|l| l.label == key) {
        return info.token.to_string();
    }
    key.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// What the filter did to the raw detections: the numbers behind "NER quality" in the UI.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct DetectionStats {
    pub candidates: usize,
    pub kept: usize,
    pub dropped_low_score: usize,
    pub dropped_too_short: usize,
    pub dropped_public_reference: usize,
    pub dropped_duplicate: usize,
    /// Asked-for labels set to Off, or labels the policy does not know.
    pub dropped_label_off: usize,
    /// Kept but left in the text (label mode `observe`).
    pub observed: usize,
    /// Per model label: what it produced and what survived the filters. No values: safe to store.
    pub by_label: BTreeMap<String, LabelStats>,
    /// Confidence histogram of the kept detections: ten buckets, [0.0-0.1) ... [0.9-1.0].
    pub score_histogram: [usize; 10],
    pub unscored: usize,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct LabelStats {
    pub candidates: usize,
    /// Survived the filters (redacted or observed, see `mode`).
    pub kept: usize,
    pub score_sum: f64,
    pub scored: usize,
    /// `redact`, `observe` or `off`, as configured for this run.
    pub mode: String,
}

/// A value the model found and the policy chose to leave in the text.
#[derive(Debug, Clone, PartialEq)]
pub struct Observed {
    pub label: String,
    pub text: String,
    pub score: Option<f32>,
}

/// Result of one detector run over a document.
#[derive(Debug, Clone, Default)]
pub struct Detection {
    pub findings: Vec<ExternalRedactionFinding>,
    pub observed: Vec<Observed>,
    pub stats: DetectionStats,
    /// Text windows sent to the model.
    pub windows: usize,
}

/// A raw detection before filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub label: String,
    pub text: String,
    pub score: Option<f32>,
}

pub enum Detector {
    /// A fixed list of detections: tests, and "bring your own detector" pipelines.
    Fixed(Vec<Candidate>),
    #[cfg(feature = "gliner2")]
    Gliner2(Box<Gliner2>),
}

#[cfg(feature = "gliner2")]
pub struct Gliner2 {
    backend: xberg::text::ner::candle::CandleBackend,
    /// Cache of finalized detections keyed by (content, min_score, active labels).
    /// Re-ingesting an unchanged document reuses the (expensive) model inference.
    cache: std::sync::Mutex<std::collections::HashMap<u64, Detection>>,
}

/// Max cached documents; older entries are evicted wholesale when full.
#[cfg(feature = "gliner2")]
const DETECT_CACHE_MAX: usize = 64;

impl Detector {
    pub fn name(&self) -> &'static str {
        match self {
            Detector::Fixed(_) => "fixed-list (TEST DOUBLE, not a model)",
            #[cfg(feature = "gliner2")]
            Detector::Gliner2(_) => "gliner2-candle",
        }
    }

    /// Load a GLiNER2 model directory (`model.safetensors`, `tokenizer.json`, `config.json`),
    /// optionally merging a LoRA adapter directory (`adapter_config.json`, `adapter_model.safetensors`).
    #[cfg(feature = "gliner2")]
    pub fn load_gliner2(model_dir: &Path, lora_dir: Option<&Path>) -> Result<Self> {
        for file in ["model.safetensors", "tokenizer.json"] {
            if !model_dir.join(file).is_file() {
                anyhow::bail!(
                    "{} not found in {} (see install.sh --with-gliner2)",
                    file,
                    model_dir.display()
                );
            }
        }
        let backend = xberg::text::ner::candle::CandleBackend::from_local(model_dir, lora_dir)
            .map_err(|e| anyhow::anyhow!("loading GLiNER2 model: {e}"))?;
        Ok(Detector::Gliner2(Box::new(Gliner2 {
            backend,
            cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        })))
    }

    #[cfg(not(feature = "gliner2"))]
    pub fn load_gliner2(_model_dir: &Path, _lora_dir: Option<&Path>) -> Result<Self> {
        anyhow::bail!(
            "this build has no GLiNER2 support: rebuild with `--features gliner2` (install.sh --with-gliner2)"
        )
    }

    /// A fixed list of detections from a JSON file `[{"label","text","score"}]`. A test double for
    /// the whole ML path (UI, stats, label policy) when no model can be loaded. Named as such.
    pub fn from_fixture(path: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Row {
            label: String,
            text: String,
            #[serde(default)]
            score: Option<f32>,
        }
        let rows: Vec<Row> = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        Ok(Detector::Fixed(
            rows.into_iter()
                .map(|r| Candidate {
                    label: r.label,
                    text: r.text,
                    score: r.score,
                })
                .collect(),
        ))
    }

    /// Detect on the *raw* document text; returns text-only external findings for the labels the
    /// policy redacts, and the values it only observes.
    pub async fn detect(
        &self,
        content: &str,
        min_score: f32,
        policy: &LabelPolicy,
    ) -> Result<Detection> {
        // Detection cache: an unchanged document with the same policy skips model inference.
        #[cfg(feature = "gliner2")]
        let cache_key: Option<u64> = if let Detector::Gliner2(g) = self {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            content.hash(&mut h);
            min_score.to_bits().hash(&mut h);
            for label in policy.active() {
                label.hash(&mut h);
            }
            let key = h.finish();
            if let Some(hit) = g.cache.lock().expect("detect cache").get(&key) {
                eprintln!(
                    "[TRACE] GLiNER2 cache HIT ({} chars), skipping inference",
                    content.chars().count()
                );
                return Ok(hit.clone());
            }
            Some(key)
        } else {
            None
        };

        let mut candidates = Vec::new();
        #[allow(unused_mut)]
        let mut windows_used = 1usize;
        match self {
            Detector::Fixed(list) => {
                candidates.extend(list.iter().filter(|c| content.contains(&c.text)).cloned());
            }
            #[cfg(feature = "gliner2")]
            Detector::Gliner2(g) => {
                use xberg::text::ner::NerBackend;
                let categories: Vec<xberg::EntityCategory> = policy
                    .active()
                    .into_iter()
                    .map(|l| xberg::EntityCategory::Custom(l.to_string()))
                    .collect();
                let parts = windows(content, WINDOW_CHARS);
                windows_used = parts.len();
                let detect_start = std::time::Instant::now();
                eprintln!(
                    "[TRACE] GLiNER2 detect: {} window(s), {} label(s), {} chars",
                    windows_used,
                    categories.len(),
                    content.chars().count()
                );
                for (wi, window) in parts.into_iter().enumerate() {
                    let win_start = std::time::Instant::now();
                    let entities = g
                        .backend
                        .detect(window, &categories)
                        .await
                        .map_err(|e| anyhow::anyhow!("GLiNER2 inference: {e}"))?;
                    eprintln!(
                        "[TRACE] GLiNER2 window {}/{}: {} entities in {:?} (total {:?})",
                        wi + 1,
                        windows_used,
                        entities.len(),
                        win_start.elapsed(),
                        detect_start.elapsed()
                    );
                    for e in entities {
                        let label = match e.category {
                            xberg::EntityCategory::Custom(label) => label,
                            other => format!("{other:?}"),
                        };
                        candidates.push(Candidate {
                            label,
                            text: e.text,
                            score: e.confidence,
                        });
                    }
                }
            }
        }
        let (findings, observed, stats) = finalize(candidates, content, min_score, policy);
        let detection = Detection {
            findings,
            observed,
            stats,
            windows: windows_used,
        };
        #[cfg(feature = "gliner2")]
        if let (Detector::Gliner2(g), Some(key)) = (self, cache_key) {
            let mut cache = g.cache.lock().expect("detect cache");
            if cache.len() >= DETECT_CACHE_MAX {
                cache.clear();
            }
            cache.insert(key, detection.clone());
            eprintln!(
                "[TRACE] GLiNER2 cache MISS: stored detection ({} entries)",
                cache.len()
            );
        }
        Ok(detection)
    }
}

/// Filter, normalize and dedupe detections into findings.
///
/// Dropped: low scores, tiny strings, and anything overlapping a *public legal reference*: a model
/// can flag a pourvoi number ("18-12.345") as an ID, and redacting it would break citation checks.
pub fn finalize(
    candidates: Vec<Candidate>,
    content: &str,
    min_score: f32,
    policy: &LabelPolicy,
) -> (Vec<ExternalRedactionFinding>, Vec<Observed>, DetectionStats) {
    let public_refs: Vec<String> = cite::extract(content).into_iter().map(|c| c.text).collect();
    let mut stats = DetectionStats {
        candidates: candidates.len(),
        ..Default::default()
    };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut observed = Vec::new();
    for c in candidates {
        let label = c.label.trim().to_lowercase();
        let mode = policy.mode(&label);
        let entry = stats.by_label.entry(label.clone()).or_default();
        entry.candidates += 1;
        entry.mode = match mode {
            LabelMode::Redact => "redact",
            LabelMode::Observe => "observe",
            LabelMode::Off => "off",
        }
        .into();
        if mode == LabelMode::Off {
            stats.dropped_label_off += 1;
            continue;
        }
        let text = c.text.trim().to_string();
        if text.chars().count() < MIN_TEXT_CHARS {
            stats.dropped_too_short += 1;
            continue;
        }
        if c.score.is_some_and(|s| s < min_score) {
            stats.dropped_low_score += 1;
            continue;
        }
        if public_refs
            .iter()
            .any(|r| r.contains(&text) || text.contains(r.as_str()))
        {
            stats.dropped_public_reference += 1;
            continue;
        }
        let token = token_label(&label);
        if !seen.insert((token.clone(), text.clone())) {
            stats.dropped_duplicate += 1;
            continue;
        }
        let entry = stats.by_label.get_mut(&label).expect("inserted above");
        entry.kept += 1;
        if let Some(sc) = c.score {
            entry.score_sum += f64::from(sc);
            entry.scored += 1;
        }
        match c.score {
            Some(s) => stats.score_histogram[((s.clamp(0.0, 1.0) * 10.0) as usize).min(9)] += 1,
            None => stats.unscored += 1,
        }
        if mode == LabelMode::Observe {
            observed.push(Observed {
                label,
                text,
                score: c.score,
            });
        } else {
            out.push(ExternalRedactionFinding {
                label: token,
                text: Some(text),
                start: None,
                end: None,
                score: c.score,
            });
        }
    }
    stats.kept = out.len();
    stats.observed = observed.len();
    (out, observed, stats)
}

/// Split `text` into windows of at most `max_chars` characters, on line boundaries where possible
/// (and on whitespace, then hard, for lines longer than the window). Nothing is dropped or reordered.
pub fn windows(text: &str, max_chars: usize) -> Vec<&str> {
    let max_chars = max_chars.max(1);
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let Some(limit) = rest.char_indices().nth(max_chars).map(|(i, _)| i) else {
            out.push(rest);
            break;
        };
        let head = &rest[..limit];
        // Newline and space are one byte, so `+ 1` is always a char boundary.
        let cut = head
            .rfind('\n')
            .or_else(|| head.rfind(' '))
            .map(|i| i + 1)
            .filter(|&i| i > 0)
            .unwrap_or(limit);
        out.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(label: &str, text: &str, score: Option<f32>) -> Candidate {
        Candidate {
            label: label.into(),
            text: text.into(),
            score,
        }
    }

    #[test]
    fn labels_become_token_vocabulary() {
        assert_eq!(token_label("first_name"), "PERSON");
        assert_eq!(token_label("phone_number"), "PHONE");
        assert_eq!(token_label("iban"), "IBAN");
        assert_eq!(token_label("sensitive account-id"), "SENSITIVE_ACCOUNT_ID");
    }

    #[test]
    fn finalize_filters_and_dedupes() {
        let content = "Jean Dupont habite 5 rue Cler. Cass. com., 12 mars 2020, n° 18-12.345";
        let (out, _observed, stats) = finalize(
            vec![
                cand("person", "Jean Dupont", Some(0.9)),
                cand("full_name", "Jean Dupont", Some(0.8)), // same label after normalisation: deduped
                cand("person", "Me", Some(0.99)),            // too short
                cand("person", "Paul", Some(0.2)),           // below threshold
                cand("national_id_number", "18-12.345", Some(0.95)), // public pourvoi number
                cand("street_address", "5 rue Cler", None),
            ],
            content,
            0.5,
            &LabelPolicy::all(LabelMode::Redact),
        );
        let got: Vec<(String, String)> = out
            .iter()
            .map(|f| (f.label.clone(), f.text.clone().unwrap()))
            .collect();
        assert_eq!(
            got,
            vec![
                ("PERSON".into(), "Jean Dupont".into()),
                ("ADDRESS".into(), "5 rue Cler".into())
            ]
        );
        assert!(out.iter().all(|f| f.start.is_none() && f.end.is_none()));
        assert_eq!(stats.candidates, 6);
        assert_eq!(
            (stats.kept, stats.dropped_duplicate, stats.dropped_too_short),
            (2, 1, 1)
        );
        assert_eq!(
            (stats.dropped_low_score, stats.dropped_public_reference),
            (1, 1)
        );
        assert_eq!(
            stats.score_histogram[9] + stats.unscored,
            2,
            "0.9 lands in the top bucket, None is counted apart"
        );
    }

    #[test]
    fn all_42_model_labels_are_known_and_have_valid_tokens() {
        assert_eq!(LABELS.len(), 42, "the model card lists 42 labels");
        let unique: HashSet<&str> = LABELS.iter().map(|l| l.label).collect();
        assert_eq!(unique.len(), 42, "no duplicate label");
        for l in LABELS {
            let t = token_label(l.label);
            assert_eq!(t, l.token);
            assert!(
                crate::vault::parse_token(&format!("[{t}_1]")).is_some(),
                "{t} must round-trip through the vault token regex"
            );
        }
        // every label of the card, in the card's own spelling
        for card_label in [
            "person",
            "full_name",
            "first_name",
            "middle_name",
            "last_name",
            "date_of_birth",
            "email",
            "phone_number",
            "address",
            "street_address",
            "city",
            "state_or_region",
            "postal_code",
            "country",
            "government_id",
            "national_id_number",
            "passport_number",
            "drivers_license_number",
            "license_number",
            "tax_id",
            "tax_number",
            "bank_account",
            "account_number",
            "routing_number",
            "iban",
            "payment_card",
            "card_number",
            "card_expiry",
            "card_cvv",
            "username",
            "ip_address",
            "account_id",
            "sensitive_account_id",
            "password",
            "secret",
            "api_key",
            "access_token",
            "recovery_code",
            "sensitive_date",
            "document_date",
            "expiration_date",
            "transaction_date",
        ] {
            assert!(unique.contains(card_label), "missing {card_label}");
        }
    }

    #[test]
    fn policy_decides_redact_observe_off_per_label() {
        let content = "Jean Dupont, 75002 Paris, France. Pwd hunter2xx.";
        let cands = vec![
            cand("full_name", "Jean Dupont", Some(0.9)),
            cand("city", "Paris", Some(0.8)),
            cand("country", "France", Some(0.7)),
            cand("postal_code", "75002", Some(0.9)),
            cand("password", "hunter2xx", Some(0.6)),
        ];
        // Explicit policy for this finalize() unit test: places observed, rest redacted.
        let mut policy = LabelPolicy::all(LabelMode::Redact);
        policy.0.insert("city".into(), LabelMode::Observe);
        policy.0.insert("country".into(), LabelMode::Observe);
        let (out, observed, stats) = finalize(cands.clone(), content, 0.5, &policy);
        let redacted: Vec<&str> = out.iter().map(|f| f.text.as_deref().unwrap()).collect();
        assert_eq!(redacted, vec!["Jean Dupont", "75002", "hunter2xx"]);
        assert_eq!(
            observed.iter().map(|o| o.text.as_str()).collect::<Vec<_>>(),
            vec!["Paris", "France"]
        );
        assert_eq!((stats.kept, stats.observed), (3, 2));
        assert_eq!(stats.by_label["city"].mode, "observe");
        assert_eq!(stats.by_label["password"].kept, 1);
        assert!((stats.by_label["full_name"].score_sum - 0.9).abs() < 1e-6);

        // "all redact": the city goes too; "country off": it is neither redacted nor observed
        let mut policy = LabelPolicy::all(LabelMode::Redact);
        policy.0.insert("country".into(), LabelMode::Off);
        let (out, observed, stats) = finalize(cands, content, 0.5, &policy);
        assert_eq!(out.len(), 4);
        assert!(observed.is_empty());
        assert_eq!(stats.dropped_label_off, 1);
        assert!(
            !policy.active().contains(&"country"),
            "an Off label is not even requested from the model"
        );
        assert!(policy.active().contains(&"city"));
    }

    #[test]
    fn policy_json_rejects_unknown_labels_and_modes() {
        let ok =
            LabelPolicy::from_json(&serde_json::json!({"city": "redact", "iban": "off"})).unwrap();
        assert_eq!(ok.mode("city"), LabelMode::Redact);
        assert_eq!(ok.mode("iban"), LabelMode::Off);
        assert_eq!(
            ok.mode("email"),
            LabelMode::Redact,
            "unmentioned labels keep their default"
        );
        assert!(LabelPolicy::from_json(&serde_json::json!({"organization": "redact"})).is_err());
        assert!(LabelPolicy::from_json(&serde_json::json!({"city": "maybe"})).is_err());
        assert_eq!(LabelPolicy::default().mode("not_a_label"), LabelMode::Off);
    }

    #[test]
    fn windows_cover_everything_in_order() {
        let text = "Zoé Müller écrit à Hélène.\nDeuxième ligne très longue avec des accents éèà "
            .repeat(40);
        let parts = windows(&text, 120);
        assert!(parts.len() > 5);
        assert_eq!(parts.concat(), text, "windows must tile the text exactly");
        assert!(
            parts.iter().all(|p| p.chars().count() <= 120),
            "{:?}",
            parts.iter().map(|p| p.chars().count()).max()
        );
        // A single unbroken run longer than the window is hard-split, not dropped.
        let blob = "é".repeat(500);
        assert_eq!(windows(&blob, 100).concat(), blob);
        assert!(windows("", 100).is_empty());
    }
}
