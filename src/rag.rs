//! Search over the sanitized corpus, with answers whose citations can be checked.
//!
//! Everything here works on *already pseudonymized* text (`[PERSON_1]`), never on originals:
//! chunks, BM25 postings and embeddings only ever see tokens. A query typed with a real name is
//! pseudonymized first (see `Vault::pseudonymize`), so the vault stays the only place where
//! originals exist.
//!
//! Pipeline
//! 1. sentence splitter with exact byte offsets (abbreviation-aware: `Cass. com.`, `art. 1240`, `L. 442-1`);
//! 2. sentence-aligned chunks with one sentence of overlap; a chunk is an exact substring of its document;
//! 3. BM25 over accent-folded tokens + dense vectors from an [`Embedder`];
//! 4. hybrid ranking by reciprocal-rank fusion, each hit carrying both ranks (no hidden thresholds);
//! 5. an extractive answer: the best sentences, each cited by `(doc, start, end)` and verified
//!    to be an exact substring of the document at that span ([`verify_span`]).
//!
//! What a "citation" means here: the quoted span *is* the source text, byte for byte. Whether the
//! passage answers the question is the retriever's judgement and is shown with its ranks; it is not
//! a guarantee of relevance.

use crate::vault::TOKEN_RE;
use anyhow::{Context, Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
#[cfg(feature = "embeddings")]
use std::sync::Mutex;
use std::sync::{Arc, LazyLock};
use unicode_normalization::UnicodeNormalization;

// ------------------------------------------------------------------ corpus

/// One document of the corpus. `text` is sanitized (tokens, no originals).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusDoc {
    pub id: String,
    pub source: String,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub doc: usize,
    /// Byte span in the document text; `doc.text[start..end]` is exactly this chunk.
    pub start: usize,
    pub end: usize,
    /// Sentence spans (absolute byte offsets in the document).
    pub sentences: Vec<(usize, usize)>,
}

// ------------------------------------------------------------------ sentences & chunks

const ABBREVIATIONS: &[&str] = &[
    "art", "arts", "cass", "civ", "com", "crim", "soc", "ass", "plen", "ch", "mixte", "req",
    "cour", "cf", "cons", "const", "ex", "al", "ibid", "op", "cit", "n", "nos", "no", "p", "pp",
    "v", "vs", "m", "mm", "mme", "mmes", "mlle", "me", "mes", "dr", "pr", "st", "ste", "sas",
    "sarl", "sa", "etc", "env", "tel", "tél", "fig", "inc", "ltd", "co", "corp", "mr", "mrs", "ms",
    "sec", "para", "ss", "dec", "d", "l", "r", "c", "ed", "vol", "rg", "chap", "paragr",
];

fn is_abbreviation(word: &str) -> bool {
    let lower = word.to_lowercase();
    ABBREVIATIONS.contains(&lower.as_str())
        || (word.chars().count() == 1 && word.chars().all(char::is_alphabetic))
}

/// Last alphanumeric run in `s`.
fn trailing_word(s: &str) -> &str {
    let end = s.len();
    let start = s
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_alphanumeric())
        .last()
        .map(|(i, _)| i)
        .unwrap_or(end);
    &s[start..end]
}

/// Sentence spans (byte offsets, trimmed). No sentence is longer than `max_len` bytes (long ones are cut at whitespace).
pub fn sentences(text: &str, max_len: usize) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let push = |spans: &mut Vec<(usize, usize)>, a: usize, b: usize| {
        let slice = &text[a..b];
        let lead = slice.len() - slice.trim_start().len();
        let trimmed = slice.trim();
        if !trimmed.is_empty() {
            spans.push((a + lead, a + lead + trimmed.len()));
        }
    };
    for (i, c) in text.char_indices() {
        let after = i + c.len_utf8();
        match c {
            '.' | '!' | '?' | '…' => {
                let next_is_boundary =
                    after >= text.len() || text[after..].starts_with(char::is_whitespace);
                if !next_is_boundary {
                    continue;
                }
                if c == '.' && is_abbreviation(trailing_word(&text[start..i])) {
                    continue;
                }
                // a lowercase continuation means the "." was not a sentence end
                if text[after..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(char::is_lowercase)
                {
                    continue;
                }
                push(&mut spans, start, after);
                start = after;
            }
            '\n' => {
                let rest = &text[after..];
                let next_line = rest.trim_start_matches([' ', '\t', '\r']);
                let blank = next_line.starts_with('\n');
                let prev = text[start..i].trim_end();
                let prev_ends = prev.ends_with(['.', '!', '?', ':', ';']);
                let marker = next_line.starts_with(['#', '|', '-', '*', '>', '•'])
                    || next_line.chars().next().is_some_and(|d| d.is_ascii_digit())
                        && next_line
                            .trim_start_matches(|d: char| d.is_ascii_digit())
                            .starts_with(['.', ')']);
                // extractors flatten headings to a short unpunctuated line followed by a capitalised paragraph
                let seg = &text[start..i];
                let heading = !seg.contains('\n')
                    && seg.trim().chars().count() <= 100
                    && !prev_ends
                    && !prev.ends_with([',', '(', '-'])
                    && next_line
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_uppercase() || c.is_ascii_digit());
                if blank || prev_ends || marker || heading {
                    push(&mut spans, start, i);
                    start = after;
                }
            }
            _ => {}
        }
    }
    if start < bytes.len() {
        push(&mut spans, start, bytes.len());
    }
    // cut over-long sentences at whitespace so every chunk can honour its size budget
    let mut out = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        let mut cur = a;
        while b - cur > max_len {
            let mut cut = cur + max_len;
            while !text.is_char_boundary(cut) {
                cut -= 1;
            }
            let split = text[cur..cut]
                .rfind(char::is_whitespace)
                .map(|p| cur + p)
                .filter(|p| *p > cur)
                .unwrap_or(cut);
            out.push((cur, split));
            cur = split;
            while cur < b && text[cur..].starts_with(char::is_whitespace) {
                cur += text[cur..].chars().next().map_or(1, char::len_utf8);
            }
        }
        if cur < b {
            out.push((cur, b));
        }
    }
    out
}

/// Sentence-aligned chunks of about `max_chars`, one sentence of overlap between neighbours.
pub fn chunk_document(doc_index: usize, text: &str, max_chars: usize) -> Vec<Chunk> {
    let max_chars = max_chars.max(200);
    let sents = sentences(text, max_chars);
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut cur: Vec<(usize, usize)> = Vec::new();
    let flush = |cur: &mut Vec<(usize, usize)>, chunks: &mut Vec<Chunk>| {
        if let (Some(first), Some(last)) = (cur.first(), cur.last()) {
            chunks.push(Chunk {
                doc: doc_index,
                start: first.0,
                end: last.1,
                sentences: cur.clone(),
            });
        }
    };
    for s in sents {
        let size =
            |v: &[(usize, usize)]| v.last().map_or(0, |l| l.1) - v.first().map_or(0, |f| f.0);
        if !cur.is_empty() && size(&cur) + (s.1 - cur.last().unwrap().1) > max_chars {
            flush(&mut cur, &mut chunks);
            let keep = cur.last().copied().filter(|l| l.1 - l.0 <= max_chars / 3);
            cur.clear();
            if let Some(k) = keep {
                cur.push(k);
            }
        }
        cur.push(s);
    }
    // the last buffer is a new chunk only if it holds more than the overlap carried from the previous one
    let carried_only = chunks
        .last()
        .is_some_and(|c| cur.len() == 1 && c.sentences.last() == cur.first());
    if !carried_only {
        flush(&mut cur, &mut chunks);
    }
    chunks
}

// ------------------------------------------------------------------ tokens

static WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\[[A-Z][A-Z0-9_]*?_[0-9]+\]|[\p{L}\p{N}]+").expect("valid word regex")
});

const STOPWORDS: &[&str] = &[
    // fr
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou", "en", "au", "aux",
    "ce", "ces", "se", "sa", "son", "ses", "que", "qui", "quoi", "dans", "sur", "par", "pour",
    "est", "sont", "a", "il", "elle", "ne", "pas", "plus", "quel", "quelle", "quels", "quelles",
    "comment", "quand", "ou", "avec", "sans", "sous", "entre", "cette", "cet", // en
    "the", "an", "of", "and", "or", "in", "on", "at", "to", "for", "by", "with", "is", "are",
    "was", "were", "be", "it", "its", "this", "that", "these", "those", "what", "which", "who",
    "how", "when", "where", "does", "do", "did", "as", "from", "has", "have", "had", "not",
    // es
    "el", "los", "las", "un", "una", "unos", "unas", "del", "al", "y", "o", "es", "son", "con",
    "por", "para", "como", "cual", "cuales", "que", "se", "su", "sus", "lo",
];

/// Lowercase, strip combining marks (é -> e), NFC-stable.
pub fn fold(s: &str) -> String {
    // extractors turn ' into the typographic ’; queries and gold files use the plain one
    s.replace(['\u{2019}', '\u{2018}', '\u{00b4}', '\u{02bc}'], "'")
        .nfd()
        .filter(|c| !('\u{300}'..='\u{36f}').contains(c))
        .flat_map(char::to_lowercase)
        .collect()
}

/// Terms used for BM25: folded words, pseudonym tokens kept whole (`[PERSON_1]` -> `person_1`),
/// stop words dropped, plural `s` folded. Deliberately light: no language-specific stemmer.
pub fn terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for m in WORD_RE.find_iter(text) {
        let raw = m.as_str();
        if TOKEN_RE.is_match(raw) {
            out.push(raw.trim_matches(['[', ']']).to_lowercase());
            continue;
        }
        let mut t = fold(raw);
        if t.chars().count() == 1 && !t.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        if STOPWORDS.contains(&t.as_str()) {
            continue;
        }
        if t.chars().count() > 3 && t.ends_with('s') && !t.ends_with("ss") {
            t.pop();
        }
        out.push(t);
    }
    out
}

// ------------------------------------------------------------------ BM25

#[derive(Debug, Default)]
struct Bm25 {
    postings: HashMap<String, Vec<(u32, u32)>>,
    lens: Vec<u32>,
    avg: f32,
}

const K1: f32 = 1.2;
const B: f32 = 0.75;

impl Bm25 {
    fn build(chunk_terms: &[Vec<String>]) -> Self {
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut lens = Vec::with_capacity(chunk_terms.len());
        for (i, ts) in chunk_terms.iter().enumerate() {
            let mut tf: HashMap<&str, u32> = HashMap::new();
            for t in ts {
                *tf.entry(t.as_str()).or_default() += 1;
            }
            for (t, n) in tf {
                postings
                    .entry(t.to_string())
                    .or_default()
                    .push((i as u32, n));
            }
            lens.push(ts.len() as u32);
        }
        let avg = if lens.is_empty() {
            0.0
        } else {
            lens.iter().sum::<u32>() as f32 / lens.len() as f32
        };
        Self {
            postings,
            lens,
            avg,
        }
    }

    fn idf(&self, term: &str) -> f32 {
        let n = self.lens.len() as f32;
        let df = self.postings.get(term).map_or(0.0, |p| p.len() as f32);
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    /// Scores for every chunk containing at least one query term.
    fn scores(&self, query: &[String]) -> HashMap<u32, f32> {
        let mut acc: HashMap<u32, f32> = HashMap::new();
        let uniq: HashSet<&String> = query.iter().collect();
        for term in uniq {
            let Some(posts) = self.postings.get(term) else {
                continue;
            };
            let idf = self.idf(term);
            for &(chunk, tf) in posts {
                let len = self.lens[chunk as usize] as f32;
                let tf = tf as f32;
                let s = idf * tf * (K1 + 1.0) / (tf + K1 * (1.0 - B + B * len / self.avg.max(1.0)));
                *acc.entry(chunk).or_default() += s;
            }
        }
        acc
    }
}

// ------------------------------------------------------------------ embedders

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Query,
    Passage,
}

/// What a vector space can honestly claim, for the UI and the README.
#[derive(Debug, Clone, Serialize)]
pub struct EmbedderInfo {
    pub kind: &'static str,
    pub model: String,
    /// Stable hash of this embedder's configuration, used as the durable vector key.
    pub fingerprint: String,
    pub dims: usize,
    /// Trained on many languages: a French query can retrieve an English passage.
    pub multilingual: bool,
    /// Captures meaning beyond spelling.
    pub semantic: bool,
    pub note: String,
}

pub enum Embedder {
    /// Character n-gram feature hashing. Offline, instant, deterministic. Matches *spellings*
    /// (accents, plurals, word forms): it is neither semantic nor multilingual.
    Hashing { dim: usize },
    /// Hand-written concept lexicon: groups of equivalent phrases across languages, one dimension per group.
    /// A **test double** that proves the cross-lingual plumbing; it is not a model.
    Concepts { groups: Vec<Vec<String>> },
    /// A real sentence-embedding model run locally with Candle: multilingual-e5-base (XLM-Roberta).
    #[cfg(feature = "embeddings")]
    Candle { engine: Arc<CandleEngine> },
}

pub const DEFAULT_PRESET: &str = "multilingual";

/// Default local directory for the multilingual-e5-base weights.
#[cfg(feature = "embeddings")]
pub fn default_embed_model_dir() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os("LINKUP_SAFESEARCH_EMBED_MODEL_DIR") {
        return dir.into();
    }
    let home = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    home.join(".linkup-safesearch/models/multilingual-e5-base")
}

/// Lazy, thread-safe wrapper around the Candle XLM-Roberta model and its tokenizer.
#[cfg(feature = "embeddings")]
pub struct CandleEngine {
    dir: std::path::PathBuf,
    state: Mutex<Option<CandleModel>>,
    /// Fingerprint of a complete artifact set, cached once ready: `info()` runs
    /// on every status and search request and must not re-read the model files.
    /// Incomplete directories stay uncached so a download in progress cannot
    /// freeze a stale vector key.
    fingerprint: std::sync::OnceLock<String>,
}

#[cfg(feature = "embeddings")]
struct CandleModel {
    model: candle_transformers::models::xlm_roberta::XLMRobertaModel,
    tokenizer: tokenizers::Tokenizer,
    device: candle_core::Device,
    dims: usize,
    pad_token_id: i64,
}

#[cfg(feature = "embeddings")]
impl CandleEngine {
    pub fn new(dir: std::path::PathBuf) -> Self {
        Self {
            dir,
            state: Mutex::new(None),
            fingerprint: std::sync::OnceLock::new(),
        }
    }

    fn load(dir: &std::path::Path) -> Result<CandleModel> {
        let weights = dir.join("model.safetensors");
        let tokenizer_path = dir.join("tokenizer.json");
        let config_path = dir.join("config.json");
        for (path, hint) in [
            (
                &weights,
                "model.safetensors (intfloat/multilingual-e5-base, ~1.1 GB)",
            ),
            (&tokenizer_path, "tokenizer.json"),
            (&config_path, "config.json"),
        ] {
            if !path.exists() {
                bail!(
                    "embedding model file {} is missing. Put the intfloat/multilingual-e5-base files in {} (run ./install.sh, or set LINKUP_SAFESEARCH_EMBED_MODEL_DIR).",
                    hint,
                    dir.display()
                );
            }
        }
        let cfg_raw = std::fs::read_to_string(&config_path)
            .with_context(|| format!("read {}", config_path.display()))?;
        let cfg: candle_transformers::models::xlm_roberta::Config =
            serde_json::from_str(&cfg_raw).context("parse embedding model config.json")?;
        let device = candle_core::Device::Cpu;
        // SAFETY: the weights file is a local, read-only model checkpoint; it is memory-mapped
        // for the lifetime of the process and never modified in place.
        #[allow(unsafe_code)]
        let vb = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[weights.as_path()],
                candle_core::DType::F32,
                &device,
            )
        }
        .context("map embedding model weights")?;
        let model = candle_transformers::models::xlm_roberta::XLMRobertaModel::new(&cfg, vb)
            .context("load embedding model weights")?;
        let mut tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("load tokenizer.json: {e}"))?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: 512,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("configure tokenizer truncation: {e}"))?;
        let dims = cfg.hidden_size;
        Ok(CandleModel {
            model,
            tokenizer,
            device,
            dims,
            pad_token_id: cfg.pad_token_id as i64,
        })
    }

    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| anyhow::anyhow!("embedding model lock poisoned"))?;
        if guard.is_none() {
            *guard = Some(Self::load(&self.dir)?);
        }
        let loaded = guard.as_ref().expect("loaded above");
        let encodings: Vec<tokenizers::Encoding> = texts
            .iter()
            .map(|t| loaded.tokenizer.encode(t.as_str(), true))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let mut out = Vec::with_capacity(encodings.len());
        // Small sub-batches keep the attention matrices and activations modest on CPU.
        for batch in encodings.chunks(8) {
            let n = batch.len();
            let max_len = batch
                .iter()
                .map(|e| e.get_ids().len())
                .max()
                .unwrap_or(0)
                .max(1);
            let mut ids: Vec<i64> = Vec::with_capacity(n * max_len);
            let mut mask: Vec<i64> = Vec::with_capacity(n * max_len);
            let mut types: Vec<i64> = Vec::with_capacity(n * max_len);
            for enc in batch {
                let len = enc.get_ids().len();
                ids.extend(enc.get_ids().iter().map(|&x| x as i64));
                mask.extend(enc.get_attention_mask().iter().map(|&x| x as i64));
                types.extend(enc.get_type_ids().iter().map(|&x| x as i64));
                for _ in len..max_len {
                    ids.push(loaded.pad_token_id);
                    mask.push(0);
                    types.push(0);
                }
            }
            let ids = candle_core::Tensor::from_vec(ids, (n, max_len), &loaded.device)?;
            let mask = candle_core::Tensor::from_vec(mask, (n, max_len), &loaded.device)?;
            let types = candle_core::Tensor::from_vec(types, (n, max_len), &loaded.device)?;
            let hidden = loaded
                .model
                .forward(&ids, &mask, &types, None, None, None)?;
            let hidden = hidden.to_dtype(candle_core::DType::F32)?;
            if hidden.dims().last().copied() != Some(loaded.dims) {
                bail!(
                    "embedding model returned unexpected shape {:?} (expected hidden size {})",
                    hidden.dims(),
                    loaded.dims
                );
            }
            for (i, enc) in batch.iter().enumerate() {
                let len = enc.get_ids().len().max(1);
                let row = hidden.narrow(0, i, 1)?.narrow(1, 0, len)?.squeeze(0)?;
                let mean = (row.sum(0)? / (len as f64))?;
                out.push(l2(mean.to_vec1::<f32>()?));
            }
        }
        Ok(out)
    }
}

impl Embedder {
    pub fn hashing() -> Self {
        Embedder::Hashing { dim: 1024 }
    }

    pub fn concepts_from_json(raw: &str) -> Result<Self> {
        let groups: Vec<Vec<String>> = serde_json::from_str(raw)
            .context("concept lexicon: expected [[\"phrase\", ...], ...]")?;
        if groups.is_empty() {
            bail!("concept lexicon is empty");
        }
        Ok(Embedder::Concepts {
            groups: groups
                .into_iter()
                .map(|g| g.into_iter().map(|p| fold(&p)).collect())
                .collect(),
        })
    }

    /// `hash` | `concepts:<file>` | `multilingual` (multilingual-e5-base, Candle) | `path:<dir>`.
    pub fn from_spec(spec: &str) -> Result<Self> {
        match spec {
            "hash" | "hashing" | "none" => Ok(Self::hashing()),
            s if s.starts_with("concepts:") => {
                Self::concepts_from_json(&std::fs::read_to_string(&s["concepts:".len()..])?)
            }
            preset => Self::model(preset),
        }
    }

    #[cfg(feature = "embeddings")]
    fn model(preset: &str) -> Result<Self> {
        let dir = if let Some(path) = preset.strip_prefix("path:") {
            std::path::PathBuf::from(path)
        } else if matches!(
            preset,
            "multilingual" | "e5" | "multilingual-e5-base" | "multilingual-e5"
        ) {
            default_embed_model_dir()
        } else {
            bail!(
                "embedding model {preset:?} is not available: use `multilingual` (multilingual-e5-base through Candle), `path:<dir>`, or `hash`"
            );
        };
        Ok(Embedder::Candle {
            engine: Arc::new(CandleEngine::new(dir)),
        })
    }

    #[cfg(not(feature = "embeddings"))]
    fn model(preset: &str) -> Result<Self> {
        bail!(
            "embedding model {preset:?} needs a build with `--features embeddings` (install.sh, default); use `hash` for the offline fallback"
        )
    }

    /// Stable identity of the embedding configuration, used as the durable vector key.
    ///
    /// `info().model` is a display name: distinct concept lexicons and distinct local
    /// model artifact directories can share it. Fingerprinting the configuration
    /// prevents restoring vectors into a different coordinate system.
    pub fn fingerprint(&self) -> String {
        use sha2::{Digest, Sha256};
        match self {
            Embedder::Hashing { dim } => format!("hashing:{dim}"),
            Embedder::Concepts { groups } => {
                let mut h = Sha256::new();
                h.update(b"concepts\0");
                for group in groups {
                    h.update(b"group\0");
                    for phrase in group {
                        h.update(phrase.as_bytes());
                        h.update(b"\0");
                    }
                }
                format!("concepts:{:x}", h.finalize())
            }
            #[cfg(feature = "embeddings")]
            Embedder::Candle { engine } => {
                if let Some(cached) = engine.fingerprint.get() {
                    return cached.clone();
                }
                let Some(fingerprint) = candle_fingerprint(&engine.dir) else {
                    return "candle:incomplete".into();
                };
                let _ = engine.fingerprint.set(fingerprint.clone());
                fingerprint
            }
        }
    }

    pub fn info(&self) -> EmbedderInfo {
        let fingerprint = self.fingerprint();
        match self {
            Embedder::Hashing { dim } => EmbedderInfo {
                kind: "hashing",
                model: "char 3-5-gram feature hashing".into(),
                fingerprint,
                dims: *dim,
                multilingual: false,
                semantic: false,
                note: "offline fallback: matches spellings (accents, plurals), not meaning, and not across languages. Build with --features embeddings for a real model.".into(),
            },
            Embedder::Concepts { groups } => EmbedderInfo {
                kind: "concepts-test-double",
                model: format!("hand-written lexicon, {} concepts", groups.len()),
                fingerprint,
                dims: groups.len(),
                multilingual: true,
                semantic: true,
                note: "TEST DOUBLE: a hand-written multilingual lexicon used to exercise the pipeline. It is not a trained model and says nothing about retrieval quality.".into(),
            },
            #[cfg(feature = "embeddings")]
            Embedder::Candle { engine } => EmbedderInfo {
                kind: "candle",
                model: "multilingual-e5-base".into(),
                fingerprint,
                dims: 768,
                multilingual: true,
                semantic: true,
                note: format!(
                    "real multilingual-e5-base (XLM-Roberta, 768 d) run locally with Candle from {}.",
                    engine.dir.display()
                ),
            },
        }
    }

    /// L2-normalised vectors, one per text.
    pub async fn embed(
        &self,
        texts: &[String],
        #[allow(unused_variables)] role: Role,
    ) -> Result<Vec<Vec<f32>>> {
        match self {
            Embedder::Hashing { dim } => Ok(texts.iter().map(|t| hash_vector(t, *dim)).collect()),
            Embedder::Concepts { groups } => {
                Ok(texts.iter().map(|t| concept_vector(t, groups)).collect())
            }
            #[cfg(feature = "embeddings")]
            Embedder::Candle { engine } => {
                // multilingual-e5 is an asymmetric retriever: "query: " and "passage: " prefixes are
                // part of how it was trained (same convention as xberg's multilingual preset).
                let prefix = match role {
                    Role::Query => "query: ",
                    Role::Passage => "passage: ",
                };
                let inputs: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
                let engine = engine.clone();
                tokio::task::spawn_blocking(move || engine.embed_texts(&inputs))
                    .await
                    .map_err(|e| anyhow::anyhow!("embedding worker: {e}"))?
            }
        }
    }
}

/// Fingerprint of a complete local embedding artifact directory, or `None` while
/// any required artifact is missing or empty (for example during `install.sh`).
///
/// Small text artifacts are hashed by content; the ~1.1 GB weights file is
/// identified by canonical path, byte length and modification time so a complete
/// directory can be fingerprinted cheaply and cached for the lifetime of the process.
#[cfg(feature = "embeddings")]
fn candle_fingerprint(dir: &std::path::Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"candle\0");
    let canonical = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    h.update(canonical.to_string_lossy().as_bytes());
    h.update(b"\0");
    for name in ["config.json", "tokenizer.json", "model.safetensors"] {
        let path = dir.join(name);
        let meta = std::fs::metadata(&path).ok()?;
        if meta.len() == 0 {
            return None;
        }
        h.update(name.as_bytes());
        h.update(b":len=");
        h.update(meta.len().to_string().as_bytes());
        if let Ok(modified) = meta.modified() {
            h.update(b":mtime=");
            h.update(
                format!(
                    "{:?}",
                    modified
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                )
                .as_bytes(),
            );
        }
        if name != "model.safetensors" {
            let bytes = std::fs::read(&path).ok()?;
            if bytes.is_empty() {
                return None;
            }
            h.update(&bytes);
        }
        h.update(b"\0");
    }
    Some(format!("candle:{:x}", h.finalize()))
}

fn l2(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_vector(text: &str, dim: usize) -> Vec<f32> {
    let mut v = vec![0f32; dim];
    for w in WORD_RE.find_iter(&fold(text)) {
        let word = w.as_str();
        let padded = format!("<{word}>");
        let chars: Vec<char> = padded.chars().collect();
        let mut add = |gram: &str| {
            let h = fnv(gram);
            let sign = if (h >> 63) & 1 == 0 { 1.0 } else { -1.0 };
            v[(h % dim as u64) as usize] += sign;
        };
        add(&padded);
        for n in 3..=5 {
            for win in chars.windows(n) {
                add(&win.iter().collect::<String>());
            }
        }
    }
    l2(v)
}

fn concept_vector(text: &str, groups: &[Vec<String>]) -> Vec<f32> {
    let hay = fold(text);
    l2(groups
        .iter()
        .map(|g| {
            g.iter()
                .map(|p| hay.matches(p.as_str()).count())
                .sum::<usize>() as f32
        })
        .map(|c| (1.0 + c).ln())
        .collect())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// ------------------------------------------------------------------ index

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Hybrid,
    Lexical,
    Semantic,
}

pub struct Index {
    pub docs: Vec<CorpusDoc>,
    pub chunks: Vec<Chunk>,
    chunk_terms: Vec<Vec<String>>,
    bm25: Bm25,
    dense: Option<Vec<Vec<f32>>>,
    pub dense_error: Option<String>,
    embedder: Arc<Embedder>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hit {
    pub chunk: usize,
    pub doc_id: String,
    pub source: String,
    pub score: f32,
    pub lexical_rank: Option<usize>,
    pub lexical_score: Option<f32>,
    pub semantic_rank: Option<usize>,
    pub semantic_score: Option<f32>,
    pub matched_terms: Vec<String>,
}

const RRF_K: f32 = 60.0;
const POOL: usize = 50;

impl Index {
    fn chunk_id(&self, chunk_index: usize) -> String {
        let chunk = &self.chunks[chunk_index];
        let doc_id = &self.docs[chunk.doc].id;
        format!("{doc_id}:{}-{}", chunk.start, chunk.end)
    }

    pub fn chunk_text(&self, chunk: usize) -> &str {
        let c = &self.chunks[chunk];
        &self.docs[c.doc].text[c.start..c.end]
    }

    pub fn embedder_info(&self) -> EmbedderInfo {
        self.embedder.info()
    }

    pub fn has_dense(&self) -> bool {
        self.dense.is_some()
    }

    /// Return the dense passage vectors with stable chunk identities for durable storage.
    /// The caller supplies the model identifier because the index deliberately does not own
    /// the storage schema.
    pub fn dense_vectors(&self) -> Option<Vec<(String, String, Vec<f32>)>> {
        self.dense.as_ref().map(|vectors| {
            vectors
                .iter()
                .enumerate()
                .map(|(chunk_index, vector)| {
                    let chunk = &self.chunks[chunk_index];
                    let doc_id = self.docs[chunk.doc].id.clone();
                    (self.chunk_id(chunk_index), doc_id, vector.clone())
                })
                .collect()
        })
    }

    /// Chunk, tokenise and embed. `on_progress(done, total)` is called per embedding batch.
    /// An embedding failure does not fail the build: the index stays usable lexically and says why.
    pub async fn build(
        docs: Vec<CorpusDoc>,
        embedder: Arc<Embedder>,
        chunk_chars: usize,
        on_progress: impl Fn(usize, usize) + Send,
    ) -> Result<Self> {
        let mut chunks = Vec::new();
        for (i, d) in docs.iter().enumerate() {
            chunks.extend(chunk_document(i, &d.text, chunk_chars));
        }
        let texts: Vec<String> = chunks
            .iter()
            .map(|c| docs[c.doc].text[c.start..c.end].to_string())
            .collect();
        let chunk_terms: Vec<Vec<String>> = texts.iter().map(|t| terms(t)).collect();
        let bm25 = Bm25::build(&chunk_terms);

        let total = texts.len();
        on_progress(0, total);
        let mut dense: Vec<Vec<f32>> = Vec::with_capacity(total);
        let mut dense_error = None;
        for batch in texts.chunks(32) {
            match embedder.embed(batch, Role::Passage).await {
                Ok(v) => dense.extend(v),
                Err(e) => {
                    dense_error = Some(format!("{e:#}"));
                    break;
                }
            }
            on_progress(dense.len(), total);
        }
        let dense = (dense_error.is_none() && !dense.is_empty()).then_some(dense);
        Ok(Self {
            docs,
            chunks,
            chunk_terms,
            bm25,
            dense,
            dense_error,
            embedder,
        })
    }

    /// Rebuild the searchable index around passage vectors that were already persisted.
    ///
    /// Chunking and BM25 construction are deterministic and happen locally. This method never
    /// calls [`Embedder::embed`]; the supplied vectors are installed in chunk order after their
    /// stable identities and dimensions have been checked. The tuple contract does not carry a
    /// content hash, so content-hash validation belongs to the storage adapter that loads the
    /// tuples. Document identity and chunk identity are still validated against the supplied
    /// sanitized documents and the current chunking parameters.
    pub fn from_persisted_vectors(
        docs: Vec<CorpusDoc>,
        embedder: Arc<Embedder>,
        chunk_chars: usize,
        vectors: Vec<(String, Vec<f32>)>,
    ) -> Result<Self> {
        let mut doc_ids = HashSet::with_capacity(docs.len());
        for doc in &docs {
            if doc.id.is_empty() {
                bail!("cannot restore vectors for a document with an empty id");
            }
            if !doc_ids.insert(&doc.id) {
                bail!("cannot restore vectors: duplicate document id {:?}", doc.id);
            }
        }

        let mut chunks = Vec::new();
        for (i, doc) in docs.iter().enumerate() {
            chunks.extend(chunk_document(i, &doc.text, chunk_chars));
        }
        if vectors.len() != chunks.len() {
            bail!(
                "persisted vector coverage mismatch: got {} vectors for {} chunks",
                vectors.len(),
                chunks.len()
            );
        }

        let expected_dims = embedder.info().dims;
        let mut expected = HashMap::with_capacity(chunks.len());
        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let doc_id = &docs[chunk.doc].id;
            let chunk_id = format!("{doc_id}:{}-{}", chunk.start, chunk.end);
            if expected.insert(chunk_id.clone(), chunk_index).is_some() {
                bail!("cannot restore vectors: duplicate generated chunk id {chunk_id}");
            }
        }

        let mut dense = vec![Vec::new(); chunks.len()];
        let mut seen = HashSet::with_capacity(vectors.len());
        for (chunk_id, vector) in vectors {
            let Some(&chunk_index) = expected.get(&chunk_id) else {
                bail!("persisted vector references unknown chunk id {chunk_id:?}");
            };
            if !seen.insert(chunk_id.clone()) {
                bail!("persisted vectors contain duplicate chunk id {chunk_id:?}");
            }
            if vector.len() != expected_dims {
                bail!(
                    "persisted vector for chunk {chunk_id:?} has dimension {}, expected {expected_dims}",
                    vector.len()
                );
            }
            if vector.iter().any(|value| !value.is_finite()) {
                bail!("persisted vector for chunk {chunk_id:?} contains a non-finite value");
            }
            dense[chunk_index] = vector;
        }
        if seen.len() != expected.len() {
            let missing = expected
                .keys()
                .filter(|chunk_id| !seen.contains(*chunk_id))
                .take(3)
                .cloned()
                .collect::<Vec<_>>();
            bail!(
                "persisted vector coverage is incomplete: missing {} chunk(s), including {missing:?}",
                expected.len() - seen.len()
            );
        }

        let chunk_terms: Vec<Vec<String>> = chunks
            .iter()
            .map(|chunk| terms(&docs[chunk.doc].text[chunk.start..chunk.end]))
            .collect();
        let bm25 = Bm25::build(&chunk_terms);
        Ok(Self {
            docs,
            chunks,
            chunk_terms,
            bm25,
            dense: (!dense.is_empty()).then_some(dense),
            dense_error: None,
            embedder,
        })
    }

    fn sorted(scores: impl Iterator<Item = (usize, f32)>) -> Vec<(usize, f32)> {
        let mut v: Vec<(usize, f32)> = scores.collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    pub async fn search(&self, query: &str, k: usize, mode: Mode) -> Result<Vec<Hit>> {
        let q_terms = terms(query);
        let lexical = (mode != Mode::Semantic).then(|| {
            Self::sorted(
                self.bm25
                    .scores(&q_terms)
                    .into_iter()
                    .map(|(c, s)| (c as usize, s)),
            )
        });
        let semantic = match (mode, &self.dense) {
            (Mode::Lexical, _) => None,
            (_, Some(dense)) => {
                let qv = self
                    .embedder
                    .embed(&[query.to_string()], Role::Query)
                    .await?;
                let qv = &qv[0];
                Some(Self::sorted(
                    dense.iter().enumerate().map(|(i, v)| (i, dot(qv, v))),
                ))
            }
            (Mode::Semantic, None) => bail!(
                "semantic search is unavailable: {}",
                self.dense_error
                    .as_deref()
                    .unwrap_or("no embeddings were computed")
            ),
            (Mode::Hybrid, None) => None,
        };

        let mut fused: HashMap<usize, Hit> = HashMap::new();
        let new_hit = |chunk: usize| Hit {
            chunk,
            doc_id: self.docs[self.chunks[chunk].doc].id.clone(),
            source: self.docs[self.chunks[chunk].doc].source.clone(),
            score: 0.0,
            lexical_rank: None,
            lexical_score: None,
            semantic_rank: None,
            semantic_score: None,
            matched_terms: Vec::new(),
        };
        if let Some(lex) = &lexical {
            for (rank, (chunk, score)) in lex.iter().take(POOL).enumerate() {
                let h = fused.entry(*chunk).or_insert_with(|| new_hit(*chunk));
                h.lexical_rank = Some(rank + 1);
                h.lexical_score = Some(*score);
                h.score += 1.0 / (RRF_K + rank as f32 + 1.0);
            }
        }
        if let Some(sem) = &semantic {
            // a cosine of zero or less means the vectors share nothing: not a match, however few chunks there are
            for (rank, (chunk, score)) in
                sem.iter().filter(|(_, s)| *s > 0.0).take(POOL).enumerate()
            {
                let h = fused.entry(*chunk).or_insert_with(|| new_hit(*chunk));
                h.semantic_rank = Some(rank + 1);
                h.semantic_score = Some(*score);
                h.score += 1.0 / (RRF_K + rank as f32 + 1.0);
            }
        }
        let uniq: HashSet<&String> = q_terms.iter().collect();
        let mut hits: Vec<Hit> = fused.into_values().collect();
        for h in &mut hits {
            let present: HashSet<&String> = self.chunk_terms[h.chunk].iter().collect();
            let mut m: Vec<String> = uniq
                .iter()
                .filter(|t| present.contains(**t))
                .map(|t| (*t).clone())
                .collect();
            m.sort();
            h.matched_terms = m;
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.chunk.cmp(&b.chunk)));
        hits.truncate(k);
        Ok(hits)
    }
}

// ------------------------------------------------------------------ citations

/// A quote located in a document.
#[derive(Debug, Clone, Serialize)]
pub struct Citation {
    pub n: usize,
    pub doc_id: String,
    pub source: String,
    /// Character offsets (not bytes) in the sanitized document text.
    pub start: usize,
    pub end: usize,
    pub quote: String,
    /// The quote was re-read from the document at `[start, end)` and matched exactly.
    pub verified: bool,
}

pub fn char_offset(text: &str, byte: usize) -> usize {
    text[..byte].chars().count()
}

/// The citation check: the document, read again at the cited span, must equal the quote.
pub fn verify_span(doc_text: &str, start_byte: usize, end_byte: usize, quote: &str) -> bool {
    doc_text
        .get(start_byte..end_byte)
        .is_some_and(|s| s == quote)
}

fn make_citation(index: &Index, n: usize, doc: usize, span: (usize, usize)) -> Citation {
    let d = &index.docs[doc];
    let quote = d.text[span.0..span.1].to_string();
    Citation {
        n,
        doc_id: d.id.clone(),
        source: d.source.clone(),
        start: char_offset(&d.text, span.0),
        end: char_offset(&d.text, span.1),
        verified: verify_span(&d.text, span.0, span.1, &quote),
        quote,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AnswerSentence {
    pub text: String,
    pub citation: usize,
    /// Rank by lexical match / by dense similarity among the candidate sentences.
    pub lexical_rank: Option<usize>,
    pub semantic_rank: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Answer {
    pub kind: &'static str,
    pub sentences: Vec<AnswerSentence>,
    pub citations: Vec<Citation>,
    pub note: &'static str,
}

/// Extractive answer: the best sentences of the best chunks, in document order, each one cited.
/// Nothing is generated, so nothing can be invented: every word of the answer is a quote.
pub async fn extractive_answer(
    index: &Index,
    query: &str,
    hits: &[Hit],
    max_sentences: usize,
) -> Result<Answer> {
    struct Cand {
        doc: usize,
        span: (usize, usize),
        chunk: usize,
        lex: f32,
        sem: f32,
    }
    let q_terms = terms(query);
    let uniq: HashSet<&String> = q_terms.iter().collect();
    let mut cands: Vec<Cand> = Vec::new();
    let mut seen: HashSet<(usize, usize, usize)> = HashSet::new();
    for h in hits.iter().take(4) {
        let chunk = &index.chunks[h.chunk];
        for &span in &chunk.sentences {
            if !seen.insert((chunk.doc, span.0, span.1)) {
                continue;
            }
            let text = &index.docs[chunk.doc].text[span.0..span.1];
            // a heading (no closing punctuation) is context, never an answer
            if !text
                .trim_end()
                .ends_with(['.', '!', '?', ';', ':', '|', ')', '»', '"'])
            {
                continue;
            }
            let t = terms(text);
            let present: HashSet<&String> = t.iter().collect();
            // idf-weighted coverage of the query terms, lightly length-normalised
            let lex: f32 = uniq
                .iter()
                .filter(|q| present.contains(**q))
                .map(|q| index.bm25.idf(q))
                .sum::<f32>()
                / (1.0 + (t.len() as f32).sqrt() / 8.0);
            cands.push(Cand {
                doc: chunk.doc,
                span,
                chunk: h.chunk,
                lex,
                sem: 0.0,
            });
        }
    }
    if cands.is_empty() {
        return Ok(Answer {
            kind: "extractive",
            sentences: vec![],
            citations: vec![],
            note: "no passage retrieved",
        });
    }
    if index.has_dense() {
        let texts: Vec<String> = cands
            .iter()
            .map(|c| index.docs[c.doc].text[c.span.0..c.span.1].to_string())
            .collect();
        let qv = index
            .embedder
            .embed(&[query.to_string()], Role::Query)
            .await?;
        let sv = index.embedder.embed(&texts, Role::Passage).await?;
        for (c, v) in cands.iter_mut().zip(sv) {
            c.sem = dot(&qv[0], &v);
        }
    }
    let rank_of = |key: &dyn Fn(&Cand) -> f32| -> Vec<usize> {
        let mut order: Vec<usize> = (0..cands.len()).collect();
        order.sort_by(|a, b| key(&cands[*b]).total_cmp(&key(&cands[*a])).then(a.cmp(b)));
        let mut rank = vec![0; cands.len()];
        for (r, i) in order.into_iter().enumerate() {
            rank[i] = r + 1;
        }
        rank
    };
    let lex_rank = rank_of(&|c| c.lex);
    let sem_rank = index.has_dense().then(|| rank_of(&|c| c.sem));
    let fused = |i: usize| -> f32 {
        let l = if cands[i].lex > 0.0 {
            1.0 / (RRF_K + lex_rank[i] as f32)
        } else {
            0.0
        };
        let s = sem_rank
            .as_ref()
            .map_or(0.0, |r| 1.0 / (RRF_K + r[i] as f32));
        l + s
    };
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by(|a, b| fused(*b).total_cmp(&fused(*a)).then(a.cmp(b)));
    let mut picked: Vec<usize> = Vec::new();
    let mut per_chunk: HashMap<usize, usize> = HashMap::new();
    for i in order {
        if picked.len() >= max_sentences {
            break;
        }
        // a sentence qualifies by sharing a query term, or (with a model that captures meaning)
        // by being among the two closest sentences; a spelling-hash similarity alone never qualifies
        let semantic_ok =
            index.embedder.info().semantic && sem_rank.as_ref().is_some_and(|r| r[i] <= 2);
        if cands[i].lex <= 0.0 && !semantic_ok {
            continue;
        }
        let n = per_chunk.entry(cands[i].chunk).or_default();
        if *n >= 2 {
            continue;
        }
        *n += 1;
        picked.push(i);
    }
    picked.sort_by_key(|i| (cands[*i].doc, cands[*i].span.0));
    let mut sentences = Vec::new();
    let mut citations = Vec::new();
    for (k, i) in picked.into_iter().enumerate() {
        let c = make_citation(index, k + 1, cands[i].doc, cands[i].span);
        sentences.push(AnswerSentence {
            text: c.quote.clone(),
            citation: c.n,
            lexical_rank: (cands[i].lex > 0.0).then(|| lex_rank[i]),
            semantic_rank: sem_rank.as_ref().map(|r| r[i]),
        });
        citations.push(c);
    }
    Ok(Answer {
        kind: "extractive",
        sentences,
        citations,
        note: "every sentence is a verbatim quote of the corpus; selection is by ranking, not by understanding",
    })
}

/// Locate a model-proposed quote inside a passage: same words in the same order, whitespace-insensitive.
/// Returns the byte span in `passage` of the *original* text, so the citation can be re-verified.
pub fn locate_quote(passage: &str, quote: &str) -> Option<(usize, usize)> {
    let words: Vec<&str> = quote.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    let pattern = words
        .iter()
        .map(|w| regex::escape(w))
        .collect::<Vec<_>>()
        .join(r"\s+");
    let re = Regex::new(&pattern).ok()?;
    re.find(passage).map(|m| (m.start(), m.end()))
}

// ------------------------------------------------------------------ retrieval evaluation

/// One labelled query: the passage that should come back is the chunk of `source` containing `expect`.
#[derive(Debug, Clone, Deserialize)]
pub struct GoldQuery {
    pub q: String,
    #[serde(default)]
    pub lang: String,
    pub source: String,
    pub expect: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueryOutcome {
    pub q: String,
    pub lang: String,
    pub rank: Option<usize>,
    pub top_source: Option<String>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RetrievalEval {
    pub mode: Mode,
    pub queries: usize,
    pub evaluated: usize,
    pub hit_at_1: f32,
    pub hit_at_3: f32,
    pub mrr: f32,
    pub outcomes: Vec<QueryOutcome>,
}

/// hit@1 / hit@3 / MRR over `gold` (ranks looked at up to 10). A query whose expected passage is not
/// in the corpus is reported and left out of the averages, so a partial corpus cannot fake a score.
pub async fn evaluate(
    index: &Index,
    gold: &[GoldQuery],
    mode: Mode,
    pseudonymize: impl Fn(&str) -> String,
) -> Result<RetrievalEval> {
    let (mut h1, mut h3, mut rr, mut n) = (0f32, 0f32, 0f32, 0usize);
    let mut outcomes = Vec::new();
    for g in gold {
        let want = fold(&g.expect);
        let relevant: HashSet<usize> = (0..index.chunks.len())
            .filter(|&c| {
                index.docs[index.chunks[c].doc].source == g.source
                    && fold(index.chunk_text(c)).contains(&want)
            })
            .collect();
        if relevant.is_empty() {
            outcomes.push(QueryOutcome {
                q: g.q.clone(),
                lang: g.lang.clone(),
                rank: None,
                top_source: None,
                note: Some(format!("expected passage not in the corpus ({})", g.source)),
            });
            continue;
        }
        let hits = index.search(&pseudonymize(&g.q), 10, mode).await?;
        let rank = hits
            .iter()
            .position(|h| relevant.contains(&h.chunk))
            .map(|p| p + 1);
        n += 1;
        if let Some(r) = rank {
            rr += 1.0 / r as f32;
            h1 += (r == 1) as u8 as f32;
            h3 += (r <= 3) as u8 as f32;
        }
        outcomes.push(QueryOutcome {
            q: g.q.clone(),
            lang: g.lang.clone(),
            rank,
            top_source: hits.first().map(|h| h.source.clone()),
            note: None,
        });
    }
    let d = n.max(1) as f32;
    Ok(RetrievalEval {
        mode,
        queries: gold.len(),
        evaluated: n,
        hit_at_1: h1 / d,
        hit_at_3: h3 / d,
        mrr: rr / d,
        outcomes,
    })
}

/// Pseudonymize, chunk, index: convenience for tests and the CLI.
pub async fn quick_index(docs: Vec<CorpusDoc>, embedder: Embedder) -> Result<Index> {
    Index::build(docs, Arc::new(embedder), 800, |_, _| {}).await
}

/// Build a citation for an arbitrary span of one chunk's document (used by LLM answers).
pub fn citation_for_span(
    index: &Index,
    n: usize,
    chunk: usize,
    rel: (usize, usize),
) -> Option<Citation> {
    let c = index.chunks.get(chunk)?;
    let span = (c.start + rel.0, c.start + rel.1);
    if span.1 > c.end {
        return None;
    }
    Some(make_citation(index, n, c.doc, span))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "CONTRAT DE PRESTATION DE SERVICES\n\nEntre la société [ORG_1], représentée par Monsieur [PERSON_1]\n([EMAIL_1], tél. [PHONE_1]), et Madame [PERSON_2].\n\nLe contrat est soumis à l'article L. 442-1 du code de commerce et à l'article 1240 du Code civil.\nJean conteste la rupture brutale; voir Cass. com., 12 mars 2020, n° 18-12.345. Les données sont traitées avec soin.";

    fn spans(t: &str, max: usize) -> Vec<&str> {
        sentences(t, max)
            .into_iter()
            .map(|(a, b)| &t[a..b])
            .collect()
    }

    #[test]
    fn splitter_respects_legal_abbreviations() {
        let s = spans(SAMPLE, 800);
        assert!(
            s.iter().any(|x| x.contains(
                "article L. 442-1 du code de commerce et à l'article 1240 du Code civil."
            )),
            "{s:#?}"
        );
        assert!(
            s.iter()
                .any(|x| x.contains("Cass. com., 12 mars 2020, n° 18-12.345.")),
            "{s:#?}"
        );
        // wrapped line inside one sentence stays together
        assert!(
            s.iter().any(|x| x.contains("[PERSON_1]\n([EMAIL_1]")),
            "{s:#?}"
        );
        assert!(
            s.iter()
                .any(|x| x.contains("Les données sont traitées avec soin."))
        );
    }

    #[test]
    fn flattened_headings_become_their_own_segment_but_wrapped_lines_do_not() {
        let t = "Note: breach under the GDPR\nUnder Article 33 the controller notifies.\n\n  Who notifies whom\nThe processor tells the controller.\nLe contrat est signé par la société, représentée par Monsieur Dupont\n(jean@x.fr), le 3 mars.";
        let s = spans(t, 800);
        assert_eq!(s[0], "Note: breach under the GDPR", "{s:#?}");
        assert_eq!(s[1], "Under Article 33 the controller notifies.");
        assert_eq!(s[2], "Who notifies whom");
        assert!(
            s.iter().any(|x| x.contains("Monsieur Dupont\n(jean@x.fr)")),
            "{s:#?}"
        );
    }

    #[test]
    fn typographic_apostrophes_fold_to_ascii() {
        assert_eq!(fold("L’article d’Étienne"), "l'article d'etienne");
        assert_eq!(terms("l’article 1240"), terms("l'article 1240"));
    }

    #[test]
    fn spans_are_exact_substrings_and_in_order() {
        let sp = sentences(SAMPLE, 800);
        let mut last = 0;
        for (a, b) in sp {
            assert!(a >= last && b > a && SAMPLE.is_char_boundary(a) && SAMPLE.is_char_boundary(b));
            assert_eq!(SAMPLE[a..b], *SAMPLE[a..b].trim());
            last = b;
        }
    }

    #[test]
    fn long_sentences_are_cut_and_chunks_overlap_by_one_sentence() {
        let long = "mot ".repeat(400);
        for (a, b) in sentences(&long, 300) {
            assert!(b - a <= 300);
        }
        let text: String = (1..=30)
            .map(|i| {
                format!(
                    "Phrase numéro {i} du dossier, avec quelques mots de remplissage pour grossir. "
                )
            })
            .collect();
        let chunks = chunk_document(0, &text, 300);
        assert!(chunks.len() > 3);
        for w in chunks.windows(2) {
            assert_eq!(
                w[0].sentences.last(),
                w[1].sentences.first(),
                "one sentence of overlap"
            );
        }
        for c in &chunks {
            assert!(c.end - c.start <= 300 + 10);
        }
        // every sentence of the document is covered
        let covered: HashSet<(usize, usize)> = chunks
            .iter()
            .flat_map(|c| c.sentences.iter().copied())
            .collect();
        assert_eq!(covered.len(), sentences(&text, 300).len());
    }

    #[test]
    fn terms_fold_accents_plurals_and_keep_tokens_whole() {
        let t = terms("La rupture brutale des relations commerciales établies, [PERSON_1] Étienne");
        assert!(t.contains(&"rupture".to_string()) && t.contains(&"brutale".to_string()));
        assert!(t.contains(&"relation".to_string()) && t.contains(&"commerciale".to_string()));
        assert!(t.contains(&"etablie".to_string()), "{t:?}");
        assert!(t.contains(&"person_1".to_string()));
        assert!(t.contains(&"etienne".to_string()));
        assert!(!t.contains(&"la".to_string()) && !t.contains(&"des".to_string()));
    }

    fn corpus() -> Vec<CorpusDoc> {
        let d = |id: &str, source: &str, text: &str| CorpusDoc {
            id: id.into(),
            source: source.into(),
            text: text.into(),
        };
        vec![
            d(
                "D1",
                "memo_fr.md",
                "La rupture brutale de relations commerciales établies engage la responsabilité de son auteur selon l'article L. 442-1 du code de commerce. Le préavis doit tenir compte de la durée de la relation. Le délai est apprécié par le juge.",
            ),
            d(
                "D2",
                "note_en.md",
                "Under the GDPR a controller must report a personal data breach to the supervisory authority within 72 hours. The processor must notify the controller without undue delay. Fines can reach four percent of turnover.",
            ),
            d(
                "D3",
                "nota_es.md",
                "La ruptura brusca de una relación comercial establecida puede dar lugar a una indemnización. El preaviso debe ser razonable.",
            ),
            d(
                "D4",
                "contrat.md",
                "Entre [ORG_1], représentée par [PERSON_1], et [PERSON_2]. Le paiement s'effectue par virement sur l'IBAN [IBAN_1]. Le litige relève du tribunal de commerce de Paris.",
            ),
        ]
    }

    #[tokio::test]
    async fn lexical_search_finds_the_right_passage_with_accent_and_plural_folding() {
        let idx = quick_index(corpus(), Embedder::hashing()).await.unwrap();
        let hits = idx
            .search("ruptures brutales des relations etablies", 3, Mode::Lexical)
            .await
            .unwrap();
        assert_eq!(hits[0].doc_id, "D1");
        assert!(hits[0].matched_terms.contains(&"rupture".to_string()));
        assert!(
            hits[0].semantic_rank.is_none(),
            "lexical mode must not report dense ranks"
        );
        let hits = idx
            .search("[PERSON_2] IBAN", 3, Mode::Lexical)
            .await
            .unwrap();
        assert_eq!(hits[0].doc_id, "D4");
    }

    #[tokio::test]
    async fn hash_embedder_is_honest_it_does_not_cross_languages() {
        let idx = quick_index(corpus(), Embedder::hashing()).await.unwrap();
        assert!(!idx.embedder_info().multilingual && !idx.embedder_info().semantic);
        // English words with no spelling overlap with the French passage: semantic hashing cannot retrieve it
        let hits = idx
            .search(
                "abrupt termination of established commercial relationship",
                4,
                Mode::Semantic,
            )
            .await
            .unwrap();
        assert!(
            hits.iter().take(1).all(|h| h.doc_id != "D1")
                || hits[0].semantic_score.unwrap_or(0.0) < 0.35,
            "{hits:#?}"
        );
    }

    fn concepts() -> Embedder {
        Embedder::concepts_from_json(
            r#"[["rupture brutale","abrupt termination","ruptura brusca","sudden termination"],
                ["relation commerciale","commercial relationship","relacion comercial"],
                ["preavis","notice period","notice"],
                ["indemnisation","compensation","damages","indemnizacion"],
                ["donnees personnelles","personal data","datos personales"],
                ["violation","breach"],
                ["72 heures","72 hours"]]"#,
        )
        .unwrap()
    }

    #[test]
    fn embedder_fingerprint_distinguishes_same_dimension_different_configurations() {
        let a = Embedder::concepts_from_json(r#"[["contract"],["banana"]]"#).unwrap();
        let b = Embedder::concepts_from_json(r#"[["banana"],["contract"]]"#).unwrap();
        let same = Embedder::concepts_from_json(r#"[["contract"],["banana"]]"#).unwrap();
        assert_eq!(a.info().model, b.info().model);
        assert_eq!(a.info().dims, b.info().dims);
        assert_ne!(a.fingerprint(), b.fingerprint());
        assert_eq!(a.fingerprint(), same.fingerprint());
        assert_eq!(a.info().fingerprint, a.fingerprint());
        assert_ne!(Embedder::hashing().fingerprint(), a.fingerprint());
    }

    #[cfg(feature = "embeddings")]
    #[test]
    fn candle_fingerprint_is_cached_only_once_all_artifacts_are_complete() {
        let dir = tempfile::tempdir().unwrap();
        let engine = Arc::new(CandleEngine::new(dir.path().to_path_buf()));
        let embedder = Embedder::Candle {
            engine: engine.clone(),
        };

        let incomplete = embedder.fingerprint();
        assert!(incomplete.starts_with("candle:incomplete"), "{incomplete}");
        assert!(engine.fingerprint.get().is_none());

        std::fs::write(dir.path().join("config.json"), "{}").unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
        assert_eq!(embedder.fingerprint(), incomplete);
        assert!(engine.fingerprint.get().is_none());

        std::fs::write(dir.path().join("model.safetensors"), b"synthetic-weights").unwrap();
        let complete = embedder.fingerprint();
        assert!(complete.starts_with("candle:"));
        assert_ne!(complete, incomplete);
        assert_eq!(
            engine.fingerprint.get().map(String::as_str),
            Some(complete.as_str())
        );
    }

    #[tokio::test]
    async fn cross_lingual_plumbing_with_the_concept_test_double() {
        let idx = quick_index(corpus(), concepts()).await.unwrap();
        let info = idx.embedder_info();
        assert!(info.note.starts_with("TEST DOUBLE"));
        // English query, French and Spanish passages
        let hits = idx
            .search(
                "abrupt termination of a commercial relationship and the notice period",
                3,
                Mode::Semantic,
            )
            .await
            .unwrap();
        let ids: Vec<&str> = hits.iter().map(|h| h.doc_id.as_str()).collect();
        assert!(
            ids[..2].contains(&"D1") && ids[..2].contains(&"D3"),
            "{ids:?}"
        );
        // lexical alone finds nothing in French for this English query...
        let lex = idx
            .search(
                "abrupt termination commercial relationship",
                3,
                Mode::Lexical,
            )
            .await
            .unwrap();
        assert!(lex.iter().all(|h| h.doc_id != "D1"), "{lex:#?}");
        // ...hybrid keeps the dense hit and labels it as semantic-only
        let hy = idx
            .search(
                "abrupt termination commercial relationship",
                3,
                Mode::Hybrid,
            )
            .await
            .unwrap();
        let d1 = hy
            .iter()
            .find(|h| h.doc_id == "D1")
            .expect("hybrid recovers D1");
        assert!(d1.lexical_rank.is_none() && d1.semantic_rank.is_some());
    }

    #[tokio::test]
    async fn semantic_mode_without_embeddings_says_so() {
        struct Failing;
        let _ = Failing;
        let mut idx = quick_index(corpus(), Embedder::hashing()).await.unwrap();
        idx.dense = None;
        idx.dense_error = Some("model download refused".into());
        let err = idx
            .search("rupture", 3, Mode::Semantic)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("model download refused"));
        // hybrid degrades to lexical instead of failing
        assert!(
            !idx.search("rupture", 3, Mode::Hybrid)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn restores_chunks_bm25_and_dense_vectors_without_reembedding() {
        let original = quick_index(corpus(), Embedder::hashing()).await.unwrap();
        let persisted = original
            .dense_vectors()
            .unwrap()
            .into_iter()
            .map(|(chunk_id, _, values)| (chunk_id, values))
            .collect();

        let restored =
            Index::from_persisted_vectors(corpus(), Arc::new(Embedder::hashing()), 800, persisted)
                .unwrap();

        assert!(restored.has_dense());
        assert_eq!(restored.chunks.len(), original.chunks.len());
        assert_eq!(restored.chunk_terms, original.chunk_terms);
        let hits = restored
            .search("rupture brutale", 3, Mode::Semantic)
            .await
            .unwrap();
        assert_eq!(hits[0].doc_id, "D1");
        assert!(hits[0].semantic_rank.is_some());
    }

    #[test]
    fn persisted_vector_restore_rejects_incomplete_and_mismatched_data() {
        let docs = vec![CorpusDoc {
            id: "D1".into(),
            source: "memo.md".into(),
            text: "A sanitized sentence about a contract.".into(),
        }];
        let chunk = chunk_document(0, &docs[0].text, 800)[0].clone();
        let chunk_id = format!("D1:{}-{}", chunk.start, chunk.end);

        let err =
            Index::from_persisted_vectors(docs.clone(), Arc::new(Embedder::hashing()), 800, vec![])
                .err()
                .unwrap();
        assert!(err.to_string().contains("coverage mismatch"));

        let err = Index::from_persisted_vectors(
            docs.clone(),
            Arc::new(Embedder::hashing()),
            800,
            vec![("D1:0-999".into(), vec![0.0; 1024])],
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("unknown chunk id"));

        let err = Index::from_persisted_vectors(
            docs.clone(),
            Arc::new(Embedder::hashing()),
            800,
            vec![(chunk_id.clone(), vec![0.0; 1])],
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("expected 1024"));

        let two_docs = vec![
            docs[0].clone(),
            CorpusDoc {
                id: "D2".into(),
                source: "b.md".into(),
                text: "A second sanitized sentence about a contract.".into(),
            },
        ];
        let err = Index::from_persisted_vectors(
            two_docs,
            Arc::new(Embedder::hashing()),
            800,
            vec![
                (chunk_id.clone(), vec![0.0; 1024]),
                (chunk_id.clone(), vec![0.0; 1024]),
            ],
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("duplicate chunk id"));

        let err = Index::from_persisted_vectors(
            docs,
            Arc::new(Embedder::hashing()),
            800,
            vec![(chunk_id, vec![f32::NAN; 1024])],
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("non-finite value"));
    }

    #[test]
    fn persisted_vector_restore_rejects_duplicate_document_ids() {
        let docs = vec![
            CorpusDoc {
                id: "D1".into(),
                source: "a.md".into(),
                text: "First document.".into(),
            },
            CorpusDoc {
                id: "D1".into(),
                source: "b.md".into(),
                text: "Second document.".into(),
            },
        ];
        let err = Index::from_persisted_vectors(docs, Arc::new(Embedder::hashing()), 800, vec![])
            .err()
            .unwrap();
        assert!(err.to_string().contains("duplicate document id"));
    }

    #[tokio::test]
    async fn extractive_answer_cites_verbatim_spans_that_verify() {
        let idx = quick_index(corpus(), Embedder::hashing()).await.unwrap();
        let q = "délai de préavis rupture relation commerciale";
        let hits = idx.search(q, 4, Mode::Hybrid).await.unwrap();
        let ans = extractive_answer(&idx, q, &hits, 3).await.unwrap();
        assert!(!ans.sentences.is_empty());
        assert_eq!(ans.sentences.len(), ans.citations.len());
        for c in &ans.citations {
            assert!(c.verified);
            let doc = idx.docs.iter().find(|d| d.id == c.doc_id).unwrap();
            let slice: String = doc
                .text
                .chars()
                .skip(c.start)
                .take(c.end - c.start)
                .collect();
            assert_eq!(slice, c.quote, "char offsets must point at the quote");
        }
        assert!(ans.sentences.iter().any(|s| s.text.contains("préavis")));
        assert!(
            ans.citations.iter().all(|c| c.doc_id == "D1"),
            "{:#?}",
            ans.citations
        );
    }

    #[test]
    fn verify_span_rejects_tampered_quotes() {
        let t = "Le préavis est de 3 mois.";
        let a = t.find("préavis").unwrap();
        assert!(verify_span(t, a, a + "préavis".len(), "préavis"));
        assert!(!verify_span(t, a, a + "préavis".len(), "preavis"));
        assert!(!verify_span(t, a, 9999, "préavis"));
        assert!(!verify_span(t, a + 1, a + "préavis".len(), "préavis"));
    }

    #[test]
    fn quote_location_is_whitespace_insensitive_but_word_exact() {
        let p = "Entre la société,\n représentée par   Monsieur  Dupont.";
        let (a, b) = locate_quote(p, "représentée par Monsieur Dupont").unwrap();
        assert_eq!(&p[a..b], "représentée par   Monsieur  Dupont");
        assert!(locate_quote(p, "représentée par Madame Dupont").is_none());
        assert!(locate_quote(p, "").is_none());
    }

    #[test]
    fn concept_json_must_be_non_empty() {
        assert!(Embedder::concepts_from_json("[]").is_err());
        assert!(Embedder::concepts_from_json("nope").is_err());
        #[cfg(not(feature = "embeddings"))]
        assert!(Embedder::from_spec("multilingual").is_err());
    }
}
