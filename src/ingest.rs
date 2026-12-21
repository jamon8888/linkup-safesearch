//! The ingestion pipeline: any document -> pseudonymized Markdown + analysis manifest.
//!
//! Order matters, and it is the point of the design:
//!
//! 1. **extract** the raw document (107 formats, MIME sniffing, quality score). The raw text
//!    exists only in memory, and xberg's on-disk cache is disabled so it never lands on disk.
//! 2. **redact** with TokenReplace (patterns + French patterns + GLiNER), capturing the
//!    rehydration map that `extract()` itself does not return.
//! 3. **adopt** the tokens into the dossier-level vault and persist the encrypted vault
//!    *before* any sanitized file is written.
//! 4. **analyze the pseudonymized text only**: language, keywords, extractive summary, chunking
//!    and (optionally) embeddings. Embeddings of raw text would encode the PII we just removed.

use crate::cite::{self, Citation};
use crate::detector::{Detection, DetectionStats, Detector};
use crate::legal;
use crate::vault::{DOC_CATEGORY, TOKEN_RE, Vault, parse_token};
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use xberg::keywords::{KeywordAlgorithm, KeywordConfig, NgramRange};
use xberg::text::redaction::redact_capturing_rehydration_map;
use xberg::{
    ChunkingConfig, ExtractInput, ExtractionConfig, LanguageDetectionConfig, SummarizationConfig,
    extract,
};

pub struct IngestOptions {
    pub inputs: Vec<PathBuf>,
    pub out_dir: PathBuf,
    pub vault_path: PathBuf,
    pub passphrase: String,
    pub ner_model: Option<String>,
    pub min_score: f32,
    pub chunk_chars: usize,
    /// Known parties / values to hide on top of the detectors.
    pub terms: Vec<legal::Term>,
    /// Optional ML detector (GLiNER2) whose findings join the redaction pass.
    pub detector: Option<Arc<Detector>>,
    /// Which detection layers run (each can be switched off to measure its contribution).
    pub layers: legal::Layers,
    /// Tesseract language codes for OCR (`fra`, `eng`...). Only used when built with `--features ocr`.
    pub ocr_languages: Vec<String>,
}

/// One step of the pipeline, for the "extraction process" panel.
#[derive(Debug, Clone, Serialize)]
pub struct Step {
    pub name: &'static str,
    pub ms: u128,
    pub detail: String,
}

/// What xberg reported about the extraction itself.
#[derive(Debug, Clone, Serialize)]
pub struct ExtractionInfo {
    /// `native`, `ocr`, `mixed`, or `unknown` when the extractor does not say.
    pub method: String,
    pub mime_type: String,
    pub pages: usize,
    pub tables: usize,
    pub images: usize,
    pub chars: usize,
    pub quality_score: Option<f64>,
    pub warnings: Vec<String>,
    pub ocr_built: bool,
}

/// What the ML detector did on one document.
#[derive(Debug, Clone, Serialize)]
pub struct DetectorReport {
    pub name: String,
    pub windows: usize,
    pub stats: DetectionStats,
    /// Values the model found and the label policy left in the text. Real values: never serialized
    /// into manifest.json (the UI gets them through its own view).
    #[serde(skip)]
    pub observed: Vec<crate::detector::Observed>,
}

/// One pseudonymized entity: which token, how often, and *which layer(s)* found it.
/// The original value is deliberately not serialized into manifest.json.
#[derive(Debug, Clone, Serialize)]
pub struct EntityInfo {
    pub token: String,
    pub category: String,
    /// Layers whose rules/finding match this value: `xberg-regex`, `french-pattern`,
    /// `known-party`, `ml`. Several layers agreeing = high confidence; `ml` alone = review queue.
    pub layers: Vec<&'static str>,
    pub occurrences: usize,
    pub max_score: Option<f32>,
    #[serde(skip)]
    pub original: String,
}

#[derive(Debug, Serialize)]
pub struct DocReport {
    pub id: String,
    pub mime_type: String,
    pub pages: usize,
    pub tables: usize,
    pub quality_score: Option<f64>,
    pub languages: Vec<String>,
    pub keywords: Vec<String>,
    pub summary: Option<String>,
    /// Pseudonymized values per category (tokens counted by occurrence in the output).
    pub pii: BTreeMap<String, usize>,
    pub chunks: usize,
    pub embedding_dim: Option<usize>,
    pub citations: Vec<Citation>,
    pub warnings: usize,
    pub extraction: Option<ExtractionInfo>,
    pub trace: Vec<Step>,
    pub detector: Option<DetectorReport>,
    pub entities: Vec<EntityInfo>,
    /// Entities per detection layer (an entity found by two layers counts for both).
    pub layer_counts: BTreeMap<&'static str, usize>,
    /// Display name of the source (never written to manifest.json: file names are PII).
    #[serde(skip)]
    pub source: String,
    /// The pseudonymized Markdown (also written to `<out>/<id>.md`; kept out of manifest.json).
    #[serde(skip)]
    pub sanitized: String,
}

#[derive(Debug, Serialize)]
pub struct Failure {
    pub id: String,
    pub error: String,
    /// Display name of the source (never written to manifest.json).
    #[serde(skip)]
    pub source: String,
}

#[derive(Debug, Default, Serialize)]
pub struct Manifest {
    pub documents: Vec<DocReport>,
    pub failures: Vec<Failure>,
}

/// Files to process, each with a stable *display name* (what goes into the vault as `[DOC_n]`).
/// Files given directly are named by file name; files found in a directory by their path relative
/// to that directory's parent. The location of the dossier on disk therefore never leaks, and
/// re-ingesting the same dossier from a different temp dir yields the same document ids.
/// Hidden files and the output directory are skipped.
pub fn collect_files(inputs: &[PathBuf], out_dir: &Path) -> Result<Vec<(PathBuf, String)>> {
    let out_abs = std::fs::canonicalize(out_dir).ok();
    let mut files: Vec<(PathBuf, String)> = Vec::new();
    for input in inputs {
        if input.is_dir() {
            let base = input.parent().map(Path::to_path_buf).unwrap_or_default();
            for entry in walkdir::WalkDir::new(input)
                .follow_links(false)
                .sort_by_file_name()
            {
                let entry = entry?;
                let path = entry.path();
                let hidden = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'));
                let inside_out = out_abs
                    .as_ref()
                    .is_some_and(|o| std::fs::canonicalize(path).is_ok_and(|p| p.starts_with(o)));
                if entry.file_type().is_file() && !hidden && !inside_out {
                    let display = path
                        .strip_prefix(&base)
                        .unwrap_or(path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    files.push((path.to_path_buf(), display));
                }
            }
        } else if input.is_file() {
            let display = input
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| input.display().to_string());
            files.push((input.clone(), display));
        } else {
            bail!("input {} does not exist", input.display());
        }
    }
    files.sort();
    files.dedup();
    Ok(files)
}

/// xberg reports ISO 639 codes of varying width; keywords want a 2-letter stopword language.
fn keyword_language(detected: &[String]) -> Option<String> {
    let first = detected.first()?.to_lowercase();
    let code = match first.as_str() {
        "fr" | "fra" | "fre" | "french" => "fr",
        "en" | "eng" | "english" => "en",
        "es" | "spa" | "spanish" => "es",
        "de" | "deu" | "ger" | "german" => "de",
        "it" | "ita" | "italian" => "it",
        "nl" | "nld" | "dut" | "dutch" => "nl",
        _ => return None,
    };
    Some(code.to_string())
}

fn raw_config(ocr_languages: &[String]) -> ExtractionConfig {
    // OCR is only attempted when the backend is compiled in; without it a scanned page yields no text
    // and the pipeline says so in its warnings instead of failing.
    #[cfg(feature = "ocr")]
    let ocr = Some(xberg::OcrConfig {
        enabled: true,
        backend: "tesseract".to_string(),
        language: if ocr_languages.is_empty() {
            vec!["eng".to_string()]
        } else {
            ocr_languages.to_vec()
        },
        ..Default::default()
    });
    #[cfg(not(feature = "ocr"))]
    let ocr = {
        let _ = ocr_languages;
        None
    };
    ExtractionConfig {
        ocr,
        // The cache would persist raw (un-redacted) extraction results on disk.
        use_cache: false,
        enable_quality_processing: true,
        language_detection: Some(LanguageDetectionConfig {
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn analysis_config(language: Option<String>, chunk_chars: usize) -> ExtractionConfig {
    #[cfg(feature = "embeddings")]
    let embedding = Some(xberg::EmbeddingConfig {
        model: xberg::EmbeddingModelType::Preset {
            name: "balanced".to_string(),
        },
        normalize: true,
        ..Default::default()
    });
    #[cfg(not(feature = "embeddings"))]
    let embedding = None;

    ExtractionConfig {
        use_cache: false,
        language_detection: Some(LanguageDetectionConfig {
            enabled: true,
            ..Default::default()
        }),
        keywords: Some(KeywordConfig {
            algorithm: KeywordAlgorithm::Yake,
            max_keywords: 10,
            min_score: 0.1,
            ngram_range: NgramRange { min: 1, max: 3 },
            language,
            ..Default::default()
        }),
        summarization: Some(SummarizationConfig {
            strategy: xberg::SummaryStrategy::Extractive,
            max_tokens: Some(120),
            llm: None,
        }),
        chunking: Some(ChunkingConfig {
            max_characters: chunk_chars,
            overlap: chunk_chars / 10,
            embedding,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Human-readable list of active layers.
pub fn enabled_layers(l: &legal::Layers, ml_loaded: bool) -> String {
    let mut v = Vec::new();
    if !l.xberg_regex.is_empty() {
        v.push(format!(
            "xberg-regex[{}]",
            l.xberg_regex.iter().cloned().collect::<Vec<_>>().join(",")
        ));
    }
    if l.french {
        v.push("french-pattern".into());
    }
    if l.parties {
        v.push("known-party".into());
    }
    if l.ml && ml_loaded {
        v.push("ml".into());
    }
    if v.is_empty() {
        "none".into()
    } else {
        v.join(" + ")
    }
}

/// Count pseudonym tokens per category in already-sanitized text.
pub fn pii_counts(sanitized: &str) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for m in TOKEN_RE.find_iter(sanitized) {
        if let Some((category, _)) = parse_token(m.as_str())
            && category != DOC_CATEGORY
        {
            *counts.entry(category).or_insert(0) += 1;
        }
    }
    counts
}

/// Drop keywords made only of token vocabulary ("person", "org", "phone fr"): YAKE sees the
/// `[PERSON_2]` placeholders as ordinary words. Real terms ("prestation de services") are kept.
pub fn drop_token_noise(keywords: Vec<String>, pii: &BTreeMap<String, usize>) -> Vec<String> {
    let noise: std::collections::HashSet<String> = pii
        .keys()
        .chain(std::iter::once(&DOC_CATEGORY.to_string()))
        .flat_map(|category| {
            category
                .split('_')
                .map(str::to_lowercase)
                .collect::<Vec<_>>()
        })
        .collect();
    keywords
        .into_iter()
        .filter(|k| {
            !k.split_whitespace()
                .all(|w| noise.contains(&w.to_lowercase()))
        })
        .collect()
}

/// Which layers match `original`? Attribution is by value, because xberg merges all layers into one
/// pass and only reports the final token. Case-insensitive, whitespace-collapsed comparison.
fn layers_for(
    category: &str,
    original: &str,
    opts: &IngestOptions,
    french: &[regex::Regex],
    ml: &BTreeMap<String, Option<f32>>,
) -> (Vec<&'static str>, Option<f32>) {
    let norm = |s: &str| {
        s.split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    };
    let value = norm(original);
    let mut layers = Vec::new();
    if opts.layers.parties && opts.terms.iter().any(|t| norm(&t.value) == value) {
        layers.push("known-party");
    }
    if opts.layers.french
        && french
            .iter()
            .any(|re| re.find(original).is_some_and(|m| m.as_str() == original))
    {
        layers.push("french-pattern");
    }
    let score = ml.get(&value).copied();
    if opts.layers.ml && ml.contains_key(&value) {
        layers.push("ml");
    }
    let builtin = opts
        .layers
        .xberg_regex
        .iter()
        .any(|l| legal::xberg_token_label(l) == category);
    if builtin {
        layers.push("xberg-regex");
    }
    (layers, score.flatten())
}

fn french_regexes() -> Vec<regex::Regex> {
    legal::french_patterns()
        .iter()
        .filter_map(|p| regex::Regex::new(&format!("(?i){}", p.pattern)).ok())
        .collect()
}

/// Sanitize one document. Returns the pseudonymized Markdown and its report.
async fn process(
    vault: &mut Vault,
    path: &Path,
    id: &str,
    opts: &IngestOptions,
) -> Result<(String, DocReport)> {
    let mut trace: Vec<Step> = Vec::new();

    // 1. extract
    let t = Instant::now();
    let extraction = extract(
        ExtractInput::from_uri(path.to_string_lossy().to_string()),
        &raw_config(&opts.ocr_languages),
    )
    .await;
    let mut doc = match extraction {
        Ok(out) if !out.results.is_empty() => {
            out.results.into_iter().next().expect("checked non-empty")
        }
        Ok(out) => {
            let reason = out
                .errors
                .first()
                .map(|e| format!("{} (code {})", e.error_type, e.code))
                .unwrap_or_else(|| "no result".into());
            bail!("extraction failed: {reason}");
        }
        Err(e) => {
            let msg = e
                .to_string()
                .replace(&path.to_string_lossy().to_string(), "<source>");
            let hint = if msg.contains("Unsupported format: image/") && !cfg!(feature = "ocr") {
                " (images need OCR: rebuild with --features ocr)"
            } else {
                ""
            };
            bail!("extraction failed: {msg}{hint}")
        }
    };
    let mime_type = doc.mime_type.to_string();
    let (pages, tables, quality_score) = (doc.counts.pages, doc.counts.tables, doc.quality_score);
    let detected = doc.detected_languages.clone().unwrap_or_default();
    let warnings: Vec<String> = doc
        .processing_warnings
        .iter()
        .map(|w| format!("{}: {}", w.source, w.message))
        .collect();
    let method = doc
        .extraction_method
        .map(|m| m.as_str().to_string())
        .unwrap_or_else(|| "unknown".into());
    let extraction_info = ExtractionInfo {
        method: method.clone(),
        mime_type: mime_type.clone(),
        pages,
        tables,
        images: doc.counts.images,
        chars: doc.content.chars().count(),
        quality_score,
        warnings,
        ocr_built: cfg!(feature = "ocr"),
    };
    trace.push(Step {
        name: "extract",
        ms: t.elapsed().as_millis(),
        detail: format!(
            "{} · {} · {} page(s), {} table(s), {} image(s) · {} chars",
            mime_type, method, pages, tables, extraction_info.images, extraction_info.chars
        ),
    });

    // 2a. ML detection (raw text stays in memory; only text-only findings reach xberg)
    let mut redaction = legal::redaction_config(
        opts.ner_model.as_deref(),
        opts.min_score,
        &opts.terms,
        &opts.layers,
    );
    let mut ml_scores: BTreeMap<String, Option<f32>> = BTreeMap::new();
    let mut detector_report = None;
    if opts.layers.ml
        && let Some(detector) = &opts.detector
    {
        let t = Instant::now();
        let Detection {
            findings,
            observed,
            stats,
            windows,
        } = detector
            .detect(&doc.content, opts.min_score, &opts.layers.labels)
            .await?;
        for f in &findings {
            if let Some(text) = &f.text {
                let key = text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase();
                let entry = ml_scores.entry(key).or_insert(f.score);
                *entry = match (*entry, f.score) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
            }
        }
        trace.push(Step {
            name: "detect",
            ms: t.elapsed().as_millis(),
            detail: format!(
                "{}: {} candidates -> {} kept over {} window(s)",
                detector.name(),
                stats.candidates,
                stats.kept,
                windows
            ),
        });
        redaction.findings = findings;
        detector_report = Some(DetectorReport {
            name: detector.name().to_string(),
            windows,
            stats,
            observed,
        });
    }

    // 2b. redact (capturing the map), 3. adopt into the dossier vault
    let t = Instant::now();
    let local_map = redact_capturing_rehydration_map(&mut doc, &redaction)
        .await
        .map_err(|e| anyhow::anyhow!("redaction failed: {e}"))?;
    let sanitized = vault.adopt(&local_map, &doc.content);
    // `doc` (raw tables, metadata, images, ...) is dropped here and never serialized:
    // xberg's redaction rewrites content/chunks/entities, not every auxiliary field.
    drop(doc);

    // Entities: one per dossier-level token present in this document.
    let french = french_regexes();
    let mut entities: Vec<EntityInfo> = Vec::new();
    let counts = pii_counts(&sanitized);
    let mut seen: HashSet<String> = HashSet::new();
    for m in TOKEN_RE.find_iter(&sanitized) {
        let token = m.as_str().to_string();
        let Some((category, _)) = parse_token(&token) else {
            continue;
        };
        if category == DOC_CATEGORY || !seen.insert(token.clone()) {
            continue;
        }
        let original = vault.find_original(&token).unwrap_or_default();
        let (layers, max_score) = layers_for(&category, &original, opts, &french, &ml_scores);
        let occurrences = sanitized.matches(&token).count();
        entities.push(EntityInfo {
            token,
            category,
            layers,
            occurrences,
            max_score,
            original,
        });
    }
    let mut layer_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for e in &entities {
        for l in &e.layers {
            *layer_counts.entry(l).or_default() += 1;
        }
        if e.layers.is_empty() {
            *layer_counts.entry("unattributed").or_default() += 1;
        }
    }
    trace.push(Step {
        name: "redact",
        ms: t.elapsed().as_millis(),
        detail: format!(
            "{} distinct entities, {} replacements, layers on: {}",
            entities.len(),
            counts.values().sum::<usize>(),
            enabled_layers(&opts.layers, opts.detector.is_some())
        ),
    });

    // 4. analyze the pseudonymized text only
    let t = Instant::now();
    let analysis_input = ExtractInput::from_bytes(
        sanitized.clone().into_bytes(),
        "text/markdown",
        Some(format!("{id}.md")),
    );
    let analysis = extract(
        analysis_input,
        &analysis_config(keyword_language(&detected), opts.chunk_chars),
    )
    .await
    .map_err(|e| anyhow::anyhow!("analysis failed: {e}"))?;
    let adoc = analysis
        .results
        .into_iter()
        .next()
        .context("analysis returned no document")?;
    let chunks = adoc.chunks.as_deref().unwrap_or(&[]);

    let pii = counts;
    let keywords = drop_token_noise(
        adoc.extracted_keywords
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .map(|k| k.text.clone())
            .collect(),
        &pii,
    );
    trace.push(Step {
        name: "analyze",
        ms: t.elapsed().as_millis(),
        detail: format!(
            "language, {} keyword(s), summary, {} chunk(s) — on pseudonymized text only",
            keywords.len(),
            chunks.len()
        ),
    });
    let report = DocReport {
        id: id.to_string(),
        mime_type: extraction_info.mime_type.clone(),
        pages,
        tables,
        quality_score,
        languages: adoc.detected_languages.clone().unwrap_or(detected),
        keywords,
        summary: adoc.summary.as_ref().map(|s| s.text.clone()),
        pii,
        chunks: chunks.len(),
        embedding_dim: chunks
            .iter()
            .find_map(|c| c.embedding.as_ref().map(Vec::len)),
        citations: cite::extract(&sanitized),
        warnings: extraction_info.warnings.len(),
        extraction: Some(extraction_info),
        trace,
        detector: detector_report,
        entities,
        layer_counts,
        source: String::new(),
        sanitized: sanitized.clone(),
    };
    Ok((sanitized, report))
}

/// Run the pipeline over `opts.inputs`; writes `<out>/doc-NNN.md`, `manifest.json` and the vault.
pub async fn run(opts: &IngestOptions) -> Result<Manifest> {
    let run_start = Instant::now();
    eprintln!("[TRACE] ingest::run: start");
    std::fs::create_dir_all(&opts.out_dir)?;
    let files = collect_files(&opts.inputs, &opts.out_dir)?;
    eprintln!(
        "[TRACE] ingest::run: {} files collected in {:?}",
        files.len(),
        run_start.elapsed()
    );
    if files.is_empty() {
        bail!("no input files found");
    }
    let mut vault = Vault::open(&opts.vault_path, &opts.passphrase)?;
    let mut manifest = Manifest::default();

    for (path, display) in files {
        eprintln!(
            "[TRACE] ingest::run: processing {:?} (elapsed {:?})",
            display,
            run_start.elapsed()
        );
        // File names are PII too (client names): they go through the vault like any other value.
        let doc_token = vault.register(DOC_CATEGORY, &display);
        let n = parse_token(&doc_token).map(|(_, n)| n).unwrap_or(0);
        let id = format!("doc-{n:03}");
        match process(&mut vault, &path, &id, opts).await {
            Ok((sanitized, mut report)) => {
                report.source = display.clone();
                // Invariant: no sanitized file exists whose tokens are missing from the on-disk vault.
                vault.save(&opts.vault_path, &opts.passphrase)?;
                std::fs::write(opts.out_dir.join(format!("{id}.md")), sanitized)?;
                manifest.documents.push(report);
            }
            Err(e) => {
                vault.save(&opts.vault_path, &opts.passphrase)?;
                manifest.failures.push(Failure {
                    id,
                    error: format!("{e:#}"),
                    source: display.clone(),
                });
            }
        }
    }
    std::fs::write(
        opts.out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_tokens_by_category_and_skips_doc_ids() {
        let counts =
            pii_counts("[PERSON_1] écrit à [EMAIL_1]; [PERSON_1] et [PERSON_2] ([DOC_3]).");
        assert_eq!(counts.get("PERSON"), Some(&3));
        assert_eq!(counts.get("EMAIL"), Some(&1));
        assert!(!counts.contains_key("DOC"));
    }

    #[test]
    fn keyword_noise_from_tokens_is_dropped_but_real_terms_stay() {
        let mut pii = BTreeMap::new();
        pii.insert("PERSON".to_string(), 2);
        pii.insert("PHONE_FR".to_string(), 1);
        let kept = drop_token_noise(
            vec![
                "person".into(),
                "phone fr".into(),
                "doc".into(),
                "prestation de services".into(),
                "personne morale".into(),
            ],
            &pii,
        );
        assert_eq!(
            kept,
            vec![
                "prestation de services".to_string(),
                "personne morale".to_string()
            ]
        );
    }

    #[test]
    fn language_codes_are_normalized() {
        assert_eq!(keyword_language(&["fra".into()]).as_deref(), Some("fr"));
        assert_eq!(keyword_language(&["en".into()]).as_deref(), Some("en"));
        assert_eq!(keyword_language(&["xx".into()]), None);
        assert_eq!(keyword_language(&[]), None);
    }
}
