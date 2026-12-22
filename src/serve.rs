//! `linkup-safesearch serve`: a local-only web demo.
//!
//! Threat model: a web page open in the same browser must not be able to drive this server.
//! - bound to 127.0.0.1 only;
//! - every request must carry the right `Host` (defeats DNS rebinding);
//! - every `/api` request must carry a per-run random token that only the served page knows
//!   (defeats cross-site requests: no CORS headers are sent, and custom headers force a preflight);
//! - a strict CSP (`connect-src 'self'`) means the page itself cannot phone home.
//!
//! The passphrase lives in server memory for the session and is never written anywhere.

use crate::corpus_store::{
    CorpusStore, SqliteCorpusStore, VectorRecord, sanitized_document_id, sanitized_source_token,
};
use crate::detector::Detector;
use crate::eval::{self, Gold};
use crate::experiment::{self, Progress, Spec};
use crate::ingest::{self, IngestOptions};
use crate::legal::{self, Layers, Term};
use crate::linkup::{self, Client, Op};
use crate::llm::{self, LlmConfig};
use crate::rag::{self, CorpusDoc, Embedder, Index, Mode};
use crate::vault::{self, Vault};
use crate::{cite, mock_linkup};
use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Multipart, Path, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path as FsPath, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const INDEX_HTML: &str = include_str!("../ui/index.html");
const MAX_UPLOAD_BYTES: usize = 120 * 1024 * 1024;

/// The synthetic dossier shipped inside the binary, so the demo works with zero files at hand.
const SAMPLE: [(&str, &[u8]); 7] = [
    (
        "Contrat_Dupont.txt",
        include_bytes!("../examples/dossier/Contrat_Dupont.txt"),
    ),
    (
        "assignation.html",
        include_bytes!("../examples/dossier/assignation.html"),
    ),
    (
        "note_interne.docx",
        include_bytes!("../examples/dossier/note_interne.docx"),
    ),
    (
        "paiements Curie.csv",
        include_bytes!("../examples/dossier/paiements Curie.csv"),
    ),
    // public-law notes in three languages (no personal data): they give the search something to cross
    (
        "memo_rupture_brutale.md",
        include_bytes!("../examples/dossier/memo_rupture_brutale.md"),
    ),
    (
        "gdpr_breach_note.md",
        include_bytes!("../examples/dossier/gdpr_breach_note.md"),
    ),
    (
        "nota_ruptura.txt",
        include_bytes!("../examples/dossier/nota_ruptura.txt"),
    ),
];
const SAMPLE_PARTIES: &str = include_str!("../examples/parties.txt");
const SAMPLE_GOLD: &str = include_str!("../examples/gold.json");
const RAG_GOLD: &str = include_str!("../examples/rag-gold.json");
/// Characters per search chunk (about a paragraph).
const RAG_CHUNK_CHARS: usize = 800;

pub struct ServeOptions {
    pub port: u16,
    pub vault_path: PathBuf,
    pub open: bool,
    pub detector: Option<Arc<Detector>>,
    pub linkup_key: Option<String>,
    pub chunk_chars: usize,
    pub min_score: f32,
    /// Unlock at start (from LINKUP_SAFESEARCH_PASSPHRASE); otherwise the page asks.
    pub passphrase: Option<String>,
    /// Override of the Linkup base URL (env `LINKUP_BASE_URL`); ignored with `mock_linkup`.
    pub linkup_base_url: Option<String>,
    /// Serve an offline mock of the Linkup API and point everything at it.
    pub mock_linkup: bool,
    pub ocr_languages: Vec<String>,
    /// Dense embedder for search; None = the offline hashing fallback.
    pub embedder: Option<Arc<Embedder>>,
    /// Optional model for synthesized answers (off unless the user picks it per query).
    pub llm: Option<LlmConfig>,
}

#[derive(Default)]
struct JobState {
    status: Mutex<String>,
    progress: Arc<Progress>,
    result: Mutex<Option<Value>>,
    error: Mutex<Option<String>>,
}

struct App {
    token: String,
    hosts: [String; 2],
    vault_path: PathBuf,
    passphrase: Mutex<Option<String>>,
    detector: Option<Arc<Detector>>,
    linkup_key: Option<String>,
    chunk_chars: usize,
    min_score: f32,
    /// One vault mutation at a time.
    busy: tokio::sync::Mutex<()>,
    linkup_base_url: Option<String>,
    mock_linkup: bool,
    ocr_languages: Vec<String>,
    jobs: Mutex<Vec<(String, Arc<JobState>)>>,
    embedder: Arc<Embedder>,
    llm: Option<LlmConfig>,
    corpus_store: Arc<dyn CorpusStore>,
    corpus: Mutex<Corpus>,
    index: tokio::sync::RwLock<Option<Built>>,
    startup_restore: StartupRestore,
}

/// Sanitized documents available to search (originals never live here).
#[derive(Default)]
struct Corpus {
    docs: Vec<CorpusDoc>,
    version: u64,
}

struct Built {
    index: Arc<Index>,
    version: u64,
    ms: u128,
}

struct StartupRestore {
    state: &'static str,
    restored: bool,
    vectors: usize,
    diagnostic: Option<String>,
}

type Shared = Arc<App>;

impl App {
    fn pass(&self) -> Option<String> {
        self.passphrase.lock().expect("passphrase lock").clone()
    }
    fn unlocked(&self) -> Result<String, ApiError> {
        self.pass().ok_or_else(|| {
            ApiError(
                StatusCode::CONFLICT,
                "vault is locked: enter your passphrase first".into(),
            )
        })
    }
}

#[derive(Debug)]
struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}
impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"))
    }
}
fn bad(msg: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, msg.into())
}
type ApiResult = Result<Json<Value>, ApiError>;

pub async fn serve(opts: ServeOptions) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", opts.port))
        .await
        .with_context(|| format!("binding 127.0.0.1:{}", opts.port))?;
    let port = listener.local_addr()?.port();
    let mut raw = [0u8; 24];
    getrandom::fill(&mut raw).map_err(|e| anyhow::anyhow!("no randomness available: {e}"))?;
    let token: String = raw.iter().map(|b| format!("{b:02x}")).collect();

    if let Some(parent) = opts
        .vault_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let initial = match &opts.passphrase {
        Some(p) => {
            vault::check_passphrase(p)?;
            Vault::open(&opts.vault_path, p)?; // fail fast on a wrong passphrase
            Some(p.clone())
        }
        None => None,
    };
    let corpus_store = Arc::new(SqliteCorpusStore::open(corpus_db_path(&opts.vault_path))?);
    let persisted_docs = corpus_store.load_documents()?;
    let embedder = opts
        .embedder
        .unwrap_or_else(|| Arc::new(Embedder::hashing()));
    let (restored, startup_restore) = restore_startup_index(
        corpus_store.as_ref(),
        &persisted_docs,
        embedder.clone(),
        RAG_CHUNK_CHARS,
    );
    let state: Shared = Arc::new(App {
        token,
        hosts: [format!("127.0.0.1:{port}"), format!("localhost:{port}")],
        vault_path: opts.vault_path,
        passphrase: Mutex::new(initial),
        detector: opts.detector,
        linkup_key: opts.linkup_key,
        chunk_chars: opts.chunk_chars,
        min_score: opts.min_score,
        busy: tokio::sync::Mutex::new(()),
        linkup_base_url: if opts.mock_linkup {
            Some(mock_linkup::spawn().await?)
        } else {
            opts.linkup_base_url
        },
        mock_linkup: opts.mock_linkup,
        ocr_languages: opts.ocr_languages,
        jobs: Mutex::new(Vec::new()),
        embedder,
        llm: opts.llm,
        corpus_store,
        corpus: Mutex::new(Corpus {
            docs: persisted_docs,
            version: 0,
        }),
        index: tokio::sync::RwLock::new(restored.map(|index| Built {
            index: Arc::new(index),
            version: 0,
            ms: 0,
        })),
        startup_restore,
    });

    let api = Router::new()
        .route("/status", get(status))
        .route("/unlock", post(unlock))
        .route("/lock", post(lock))
        .route("/ingest", post(ingest_upload))
        .route("/ingest-sample", post(ingest_sample))
        .route("/rehydrate", post(rehydrate))
        .route("/vault/find", post(vault_find))
        .route("/vault/forget", post(vault_forget))
        .route("/cite", post(cite_check))
        .route("/eval", post(eval_sample))
        .route("/ablation", post(ablation))
        .route("/linkup/call", post(linkup_call))
        .route("/experiment", post(experiment_start))
        .route("/index", post(index_start))
        .route("/corpus/clear", post(corpus_clear))
        .route("/search", post(search))
        .route("/ask", post(ask_combined))
        .route("/search/eval", post(search_eval))
        .route("/jobs/{id}", get(job_get))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES))
        .layer(middleware::from_fn_with_state(state.clone(), require_token));
    let router = Router::new()
        .route("/", get(index))
        .route("/app/assets/{name}", get(react_asset))
        .nest("/api", api)
        .layer(middleware::from_fn_with_state(state.clone(), require_host))
        .with_state(state.clone());

    let url = format!("http://127.0.0.1:{port}/");
    println!("linkup-safesearch demo  ->  {url}");
    println!(
        "local only (127.0.0.1); Linkup and model requests run only when you choose those actions. Ctrl-C to stop."
    );
    if state.mock_linkup {
        println!(
            "MOCK Linkup API at {} (synthetic answers; proves the harness, not Linkup)",
            state.linkup_base_url.as_deref().unwrap_or("")
        );
    }
    if opts.open {
        open_browser(&url);
    }
    axum::serve(listener, router).await?;
    Ok(())
}

/// Append `.sqlite` to the complete vault filename so distinct vault files never
/// share a corpus database. The resulting path is a private local database, not
/// corpus content: identifying document filenames still never enter the corpus.
fn corpus_db_path(vault_path: &FsPath) -> PathBuf {
    let mut filename = vault_path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_else(|| "vault.xpii".into());
    filename.push(".sqlite");
    let mut path = vault_path.to_path_buf();
    path.set_file_name(filename);
    path
}

fn restore_startup_index(
    store: &dyn CorpusStore,
    docs: &[CorpusDoc],
    embedder: Arc<Embedder>,
    chunk_chars: usize,
) -> (Option<Index>, StartupRestore) {
    let model = embedder.info().model;
    let model_id = embedder.fingerprint();
    let expected_dims = embedder.info().dims;
    let vectors = match store.load_vectors(&model_id) {
        Ok(vectors) => vectors,
        Err(error) => {
            let diagnostic = format!(
                "could not load persisted vectors for {model:?}: {error:#}; using SQLite FTS5"
            );
            eprintln!("[TRACE] startup index restore: {diagnostic}");
            return (
                None,
                StartupRestore {
                    state: "unavailable",
                    restored: false,
                    vectors: 0,
                    diagnostic: Some(diagnostic),
                },
            );
        }
    };

    if vectors.is_empty() {
        let diagnostic = if docs.is_empty() {
            "no persisted corpus documents or vectors".to_string()
        } else {
            format!(
                "no persisted vectors for embedder {model:?}; using SQLite FTS5 until Build index"
            )
        };
        eprintln!("[TRACE] startup index restore: {diagnostic}");
        return (
            None,
            StartupRestore {
                state: "absent",
                restored: false,
                vectors: 0,
                diagnostic: Some(diagnostic),
            },
        );
    }

    let invalid = vectors.iter().find(|vector| {
        vector.model_id != model_id
            || vector.dimensions != expected_dims
            || vector.values.len() != expected_dims
            || vector.values.iter().any(|value| !value.is_finite())
    });
    if let Some(vector) = invalid {
        let diagnostic = format!(
            "persisted vectors are stale or incompatible for embedder {model:?} (chunk {:?}); using SQLite FTS5 until Build index",
            vector.chunk_id
        );
        eprintln!("[TRACE] startup index restore: {diagnostic}");
        return (
            None,
            StartupRestore {
                state: "stale",
                restored: false,
                vectors: vectors.len(),
                diagnostic: Some(diagnostic),
            },
        );
    }

    let vector_count = vectors.len();
    let persisted = vectors
        .into_iter()
        .map(|vector| (vector.chunk_id, vector.values))
        .collect();
    match Index::from_persisted_vectors(docs.to_vec(), embedder, chunk_chars, persisted) {
        Ok(index) => {
            let diagnostic = format!(
                "restored {vector_count} persisted vectors for embedder {model:?} without inference"
            );
            eprintln!("[TRACE] startup index restore: {diagnostic}");
            (
                Some(index),
                StartupRestore {
                    state: "restored",
                    restored: true,
                    vectors: vector_count,
                    diagnostic: Some(diagnostic),
                },
            )
        }
        Err(error) => {
            let diagnostic = format!(
                "persisted vectors are stale for embedder {model:?}: {error:#}; using SQLite FTS5 until Build index"
            );
            eprintln!("[TRACE] startup index restore: {diagnostic}");
            (
                None,
                StartupRestore {
                    state: "stale",
                    restored: false,
                    vectors: vector_count,
                    diagnostic: Some(diagnostic),
                },
            )
        }
    }
}

fn open_browser(url: &str) {
    let candidates: &[(&str, &[&str])] = if cfg!(target_os = "macos") {
        &[("open", &[])]
    } else if cfg!(target_os = "windows") {
        &[("cmd", &["/C", "start", ""])]
    } else {
        &[("xdg-open", &[]), ("sensible-browser", &[])]
    };
    for (cmd, args) in candidates {
        if std::process::Command::new(cmd)
            .args(*args)
            .arg(url)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .is_ok()
        {
            return;
        }
    }
    eprintln!("could not open a browser automatically; open {url} yourself");
}

// ---------------------------------------------------------------- guards

async fn require_host(State(app): State<Shared>, req: Request, next: Next) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    if !app.hosts.iter().any(|allowed| allowed == host) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": "unexpected Host header"})),
        )
            .into_response();
    }
    let mut resp = next.run(req).await;
    let h = resp.headers_mut();
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(
            "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; \
             connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        ),
    );
    resp
}

async fn require_token(State(app): State<Shared>, req: Request, next: Next) -> Response {
    let ok = req
        .headers()
        .get("x-linkup-safesearch-token")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|t| t == app.token);
    if !ok {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": "missing or wrong X-Linkup-SafeSearch-Token"})),
        )
            .into_response();
    }
    next.run(req).await
}

// ---------------------------------------------------------------- handlers

/// Directory of the Vite build of the Astryx React UI. Resolved from the current
/// working directory (the demo is launched from the repo) and next to the binary.
fn react_dist() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let candidates = [
        std::env::current_dir()
            .ok()
            .map(|p| p.join("ui/react/dist")),
        // When running from a release package: binary sits in <root>/bin/, UI in <root>/ui/.
        exe.as_ref()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .map(|p| p.join("ui/react/dist")),
        exe.as_ref()
            .and_then(|p| p.parent())
            .map(|p| p.join("ui/react/dist")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|p| p.join("index.html").is_file())
}

fn content_type(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        _ => "application/octet-stream",
    }
}

/// Serve a built static asset from the React dist directory. Protected by the
/// same Host/token/CSP middleware as the rest of the demo.
async fn react_asset(Path(path): Path<String>) -> Response {
    let Some(dist) = react_dist() else {
        return StatusCode::NOT_FOUND.into_response();
    };
    // Reject traversal: only flat, canonical asset names from Vite.
    let name = std::path::Path::new(&path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let full = dist.join("assets").join(name);
    // Vite emits assets in `assets/`; the token is only injected into index.html.
    let bytes = match std::fs::read(&full) {
        Ok(b) => b,
        Err(_) => return StatusCode::NOT_FOUND.into_response(),
    };
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static(content_type(name)),
        )],
        bytes,
    )
        .into_response()
}

async fn index(State(app): State<Shared>) -> Html<String> {
    // If the Astryx React build is present, serve it with the per-run token injected.
    if let Some(dist) = react_dist()
        && let Ok(html) = std::fs::read_to_string(dist.join("index.html"))
    {
        let injected = format!(
            "<script>window.__TOKEN__={};</script>",
            serde_json::to_string(&app.token).unwrap_or_else(|_| "\"\"".into())
        );
        return Html(html.replace("<head>", &format!("<head>{injected}")));
    }
    // Fallback: the built-in vanilla UI (no npm build required).
    Html(
        INDEX_HTML
            .replace("__LINKUP_SAFESEARCH_TOKEN__", &app.token)
            .replace("__SAMPLE_PARTIES__", &js_escape(SAMPLE_PARTIES)),
    )
}

/// Escape for embedding inside a JS template literal in the page.
fn js_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('`', "\\`")
        .replace("${", "\\${")
        .replace("</", "<\\/")
}

async fn status(State(app): State<Shared>) -> Json<Value> {
    let entries = app
        .pass()
        .and_then(|p| Vault::open(&app.vault_path, &p).ok())
        .map(|v| v.len());
    let defaults = Layers::default();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "unlocked": app.pass().is_some(),
        "vault_exists": app.vault_path.exists(),
        "vault_entries": entries,
        "detector": app.detector.as_ref().map(|d| d.name()),
        "linkup_key_configured": app.linkup_key.is_some(),
        "mock_linkup": app.mock_linkup,
        "linkup_base_url": app.linkup_base_url.clone().unwrap_or_else(|| linkup::DEFAULT_BASE_URL.to_string()),
        "embedder": app.embedder.info(),
        "llm": app.llm.as_ref().map(|l| json!({ "endpoint": l.endpoint(), "model": l.model })),
        "index_restore": startup_restore_view(&app.startup_restore),
        "corpus": corpus_view(&app).await,
        "ocr_built": cfg!(feature = "ocr"),
        "ocr_languages": app.ocr_languages,
        "formats": ["pdf", "docx/doc", "xlsx/xls/csv", "pptx", "odt/ods", "html", "eml/msg", "txt/md/rtf", "images (OCR)", "zip/tar archives"],
        "layers": {
            "xberg_regex": legal::XBERG_REGEX_CATEGORIES.iter().map(|(l, d)| json!({"label": l, "description": d, "default": defaults.xberg_regex.contains(*l)})).collect::<Vec<_>>(),
            "ml_labels": crate::detector::LABELS.iter().map(|l| json!({"label": l.label, "group": l.group, "token": l.token, "description": l.description, "default": l.default})).collect::<Vec<_>>(),
            "french_patterns": legal::french_patterns().iter().map(|p| p.label.clone()).collect::<Vec<_>>(),
        },
    }))
}

fn startup_restore_view(restore: &StartupRestore) -> Value {
    json!({
        "state": restore.state,
        "restored": restore.restored,
        "vectors": restore.vectors,
        "diagnostic": restore.diagnostic,
    })
}

#[derive(Deserialize)]
struct UnlockBody {
    passphrase: String,
}

async fn unlock(State(app): State<Shared>, Json(body): Json<UnlockBody>) -> ApiResult {
    vault::check_passphrase(&body.passphrase).map_err(|e| bad(e.to_string()))?;
    let _guard = app.busy.lock().await;
    if app.vault_path.exists() {
        Vault::open(&app.vault_path, &body.passphrase).map_err(|_| {
            ApiError(
                StatusCode::UNAUTHORIZED,
                "wrong passphrase, or the vault file is damaged".into(),
            )
        })?;
    } else {
        Vault::new().save(&app.vault_path, &body.passphrase)?;
    }
    *app.passphrase.lock().expect("passphrase lock") = Some(body.passphrase);
    Ok(status(State(app.clone())).await)
}

async fn lock(State(app): State<Shared>) -> Json<Value> {
    *app.passphrase.lock().expect("passphrase lock") = None;
    status(State(app)).await
}

/// File name as a single safe path component.
fn safe_name(raw: &str, taken: &mut Vec<String>) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or("").trim();
    let mut name: String = base.chars().filter(|c| !c.is_control()).collect();
    if name.is_empty() || name == "." || name == ".." || name.starts_with('.') {
        name = format!("file-{}", taken.len() + 1);
    }
    let original = name.clone();
    let mut n = 2;
    while taken.contains(&name) {
        name = match original.rsplit_once('.') {
            Some((stem, ext)) => format!("{stem}-{n}.{ext}"),
            None => format!("{original}-{n}"),
        };
        n += 1;
    }
    taken.push(name.clone());
    name
}

/// Layers from the page: `{xberg_regex: [labels], french, parties, ml}`; absent = defaults.
fn parse_layers(raw: Option<&Value>) -> Result<Layers, ApiError> {
    let mut layers = Layers::default();
    let Some(v) = raw.filter(|v| v.is_object()) else {
        return Ok(layers);
    };
    if let Some(list) = v.get("xberg_regex").and_then(Value::as_array) {
        let mut set = BTreeSet::new();
        for item in list {
            let label = item.as_str().unwrap_or("");
            if !legal::XBERG_REGEX_CATEGORIES
                .iter()
                .any(|(l, _)| *l == label)
            {
                return Err(bad(format!("unknown xberg regex category {label:?}")));
            }
            set.insert(label.to_string());
        }
        layers.xberg_regex = set;
    }
    if let Some(labels) = v.get("labels") {
        layers.labels = crate::detector::LabelPolicy::from_json(labels).map_err(bad)?;
    }
    for (key, slot) in [
        ("french", &mut layers.french),
        ("parties", &mut layers.parties),
        ("ml", &mut layers.ml),
    ] {
        if let Some(b) = v.get(key).and_then(Value::as_bool) {
            *slot = b;
        }
    }
    Ok(layers)
}

fn entities_view(d: &ingest::DocReport) -> Value {
    json!(
        d.entities
            .iter()
            .map(|e| json!({
                "token": e.token, "category": e.category, "layers": e.layers,
                "occurrences": e.occurrences, "max_score": e.max_score, "original": e.original,
            }))
            .collect::<Vec<_>>()
    )
}

fn gold() -> Gold {
    serde_json::from_str(SAMPLE_GOLD).expect("examples/gold.json is valid")
}

async fn run_ingest(
    app: &App,
    files: Vec<(String, Vec<u8>)>,
    terms_text: &str,
    layers: Layers,
    with_eval: bool,
) -> ApiResult {
    let pass = app.unlocked()?;
    if files.is_empty() {
        return Err(bad("no file received"));
    }
    let terms = Term::parse_file(terms_text).map_err(|e| bad(e.to_string()))?;
    let _guard = app.busy.lock().await;

    let tmp = tempfile::tempdir().map_err(anyhow::Error::from)?;
    let dossier = tmp.path().join("dossier");
    std::fs::create_dir_all(&dossier).map_err(anyhow::Error::from)?;
    let mut taken = Vec::new();
    for (name, bytes) in files {
        std::fs::write(dossier.join(safe_name(&name, &mut taken)), bytes)
            .map_err(anyhow::Error::from)?;
    }

    let manifest = ingest::run(&IngestOptions {
        inputs: vec![dossier],
        out_dir: tmp.path().join("out"),
        vault_path: app.vault_path.clone(),
        passphrase: pass.clone(),
        ner_model: None,
        min_score: app.min_score,
        chunk_chars: app.chunk_chars,
        terms,
        detector: app.detector.clone(),
        layers: layers.clone(),
        ocr_languages: app.ocr_languages.clone(),
    })
    .await?;

    let strip = |s: &str| s.strip_prefix("dossier/").unwrap_or(s).to_string();
    add_to_corpus(
        app,
        manifest
            .documents
            .iter()
            .map(|d| (strip(&d.source), d.sanitized.clone()))
            .collect(),
    )?;
    let documents: Vec<Value> = manifest
        .documents
        .iter()
        .map(|d| {
            let mut report = serde_json::to_value(d).unwrap_or(Value::Null);
            report["entities"] = entities_view(d);
            if let Some(det) = &d.detector {
                report["detector"]["observed"] = json!(det
                    .observed
                    .iter()
                    .map(|o| json!({ "label": o.label, "text": o.text, "score": o.score }))
                    .collect::<Vec<_>>());
            }
            json!({ "id": d.id, "source": strip(&d.source), "sanitized": d.sanitized, "report": report })
        })
        .collect();
    let failures: Vec<Value> = manifest
        .failures
        .iter()
        .map(|f| json!({ "id": f.id, "source": strip(&f.source), "error": f.error }))
        .collect();
    let entries = Vault::open(&app.vault_path, &pass)
        .map(|v| v.len())
        .unwrap_or(0);
    let evaluation = with_eval.then(|| {
        let outs: Vec<&str> = manifest
            .documents
            .iter()
            .map(|d| d.sanitized.as_str())
            .collect();
        eval::evaluate(&gold(), &outs)
    });
    Ok(Json(json!({
        "documents": documents, "failures": failures, "vault_entries": entries,
        "layers_on": ingest::enabled_layers(&layers, app.detector.is_some()),
        "eval": evaluation,
    })))
}

async fn ingest_upload(State(app): State<Shared>, mut multipart: Multipart) -> ApiResult {
    let mut files = Vec::new();
    let mut terms = String::new();
    let mut layers_raw: Option<Value> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| bad(e.to_string()))?
    {
        let name = field.name().unwrap_or("").to_string();
        match (name.as_str(), field.file_name().map(str::to_string)) {
            ("terms", _) => terms = field.text().await.map_err(|e| bad(e.to_string()))?,
            ("layers", _) => {
                let text = field.text().await.map_err(|e| bad(e.to_string()))?;
                layers_raw = serde_json::from_str(&text).ok();
            }
            ("file", Some(file_name)) => {
                let bytes = field.bytes().await.map_err(|e| bad(e.to_string()))?;
                files.push((file_name, bytes.to_vec()));
            }
            _ => {}
        }
    }
    let layers = parse_layers(layers_raw.as_ref())?;
    run_ingest(&app, files, &terms, layers, false).await
}

#[derive(Deserialize)]
struct SampleBody {
    #[serde(default)]
    terms: Option<String>,
    #[serde(default)]
    layers: Option<Value>,
}

async fn ingest_sample(State(app): State<Shared>, Json(body): Json<SampleBody>) -> ApiResult {
    let files = SAMPLE
        .iter()
        .map(|(n, b)| (n.to_string(), b.to_vec()))
        .collect();
    let terms = body.terms.unwrap_or_else(|| SAMPLE_PARTIES.to_string());
    let layers = parse_layers(body.layers.as_ref())?;
    run_ingest(&app, files, &terms, layers, true).await
}

#[derive(Deserialize)]
struct TextBody {
    text: String,
}

async fn rehydrate(State(app): State<Shared>, Json(body): Json<TextBody>) -> ApiResult {
    let pass = app.unlocked()?;
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    let (_, stats) = vault.rehydrate(&body.text);
    Ok(Json(json!({
        "segments": vault.rehydrate_segments(&body.text),
        "restored": stats.restored,
        "unknown_tokens": stats.unknown_tokens,
    })))
}

#[derive(Deserialize)]
struct QueriesBody {
    queries: Vec<String>,
    #[serde(default)]
    confirm: bool,
}

fn matches_json(vault: &Vault, queries: &[String]) -> Vec<Value> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for q in queries.iter().filter(|q| !q.trim().is_empty()) {
        for m in vault.find(q) {
            if !seen.contains(&m.token) {
                seen.push(m.token.clone());
                out.push(
                    json!({ "token": m.token, "category": m.category, "original": m.original }),
                );
            }
        }
    }
    out
}

async fn vault_find(State(app): State<Shared>, Json(body): Json<QueriesBody>) -> ApiResult {
    let pass = app.unlocked()?;
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    Ok(Json(
        json!({ "matches": matches_json(&vault, &body.queries) }),
    ))
}

async fn vault_forget(State(app): State<Shared>, Json(body): Json<QueriesBody>) -> ApiResult {
    let pass = app.unlocked()?;
    let _guard = app.busy.lock().await;
    let mut vault = Vault::open_existing(&app.vault_path, &pass)?;
    let matches = matches_json(&vault, &body.queries);
    if !body.confirm || matches.is_empty() {
        return Ok(Json(json!({ "matches": matches, "erased": 0 })));
    }
    let erased: usize = body
        .queries
        .iter()
        .filter(|q| !q.trim().is_empty())
        .map(|q| vault.forget(q).len())
        .sum();
    vault.save(&app.vault_path, &pass)?;
    Ok(Json(json!({ "matches": matches, "erased": erased })))
}

#[derive(Deserialize)]
struct CiteBody {
    text: String,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    linkup_api_key: Option<String>,
}

impl App {
    /// Key from the page, else the one configured at start; with the mock, a placeholder.
    fn linkup_client(
        &self,
        from_page: Option<&str>,
        budget: Option<f64>,
    ) -> Result<Client, ApiError> {
        let key = from_page
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(String::from)
            .or_else(|| self.linkup_key.clone())
            .or_else(|| self.mock_linkup.then(|| "mock-key".to_string()))
            .ok_or_else(|| bad("no Linkup API key: paste one in the page or set LINKUP_API_KEY"))?;
        Ok(Client::new(&key, self.linkup_base_url.as_deref())?.with_budget(budget))
    }
}

fn linkup_error(e: linkup::LinkupError) -> ApiError {
    let status = match e.status {
        Some(s) if (400..600).contains(&s) => {
            StatusCode::from_u16(s).unwrap_or(StatusCode::BAD_GATEWAY)
        }
        _ => StatusCode::BAD_REQUEST,
    };
    ApiError(status, e.to_string())
}

async fn cite_check(State(app): State<Shared>, Json(body): Json<CiteBody>) -> ApiResult {
    let pass = app.unlocked()?;
    let citations = cite::extract(&body.text);
    if body.dry_run {
        let requests: Vec<Value> = citations
            .iter()
            .map(|c| json!({ "citation": c, "endpoint": cite::LINKUP_ENDPOINT, "request": cite::build_request(c) }))
            .collect();
        return Ok(Json(
            json!({ "citations": citations, "requests": requests }),
        ));
    }
    let client = app.linkup_client(body.linkup_api_key.as_deref(), None)?;
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    let reports = cite::verify_all(citations.clone(), &client, Some(&vault), 4)
        .await
        .map_err(|e| bad(format!("{e:#}")))?;
    Ok(Json(
        json!({ "citations": citations, "reports": reports, "mock": app.mock_linkup, "est_cost_usd": client.spent() }),
    ))
}

#[derive(Deserialize)]
struct CallBody {
    op: String,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    body: Option<Value>,
    /// Query-string parameters for list/filter endpoints. Arrays become
    /// repeated parameters, e.g. {"status":["pending","processing"]}.
    #[serde(default)]
    query: Option<Value>,
    #[serde(default)]
    linkup_api_key: Option<String>,
}

/// API explorer: any documented Linkup operation, nothing else. The body goes through the egress guard.
async fn linkup_call(State(app): State<Shared>, Json(req): Json<CallBody>) -> ApiResult {
    let pass = app.unlocked()?;
    let op = Op::parse(&req.op).ok_or_else(|| bad("op: search | fetch | research | research_get | research_list | tasks | task_get | tasks_list | extract | extract_get | extract_list | rewind_search | rewind_fetch | responses | credits"))?;
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    if let Some(b) = &req.body {
        linkup::guard_json(b, Some(&vault)).map_err(|e| bad(format!("{e:#}")))?;
    }
    if let Some(query) = &req.query {
        linkup::guard_json(query, Some(&vault)).map_err(|e| bad(format!("{e:#}")))?;
    }
    let query = if let Some(value) = req.query {
        let object = value
            .as_object()
            .ok_or_else(|| bad("query: a JSON object is required"))?;
        let mut pairs = Vec::new();
        for (key, value) in object {
            linkup::guard_text(key, Some(&vault)).map_err(|e| bad(format!("{e:#}")))?;
            let values: Vec<&Value> = match value {
                Value::Array(values) => values.iter().collect(),
                value => vec![value],
            };
            for value in values {
                let scalar = query_scalar(value)?;
                linkup::guard_text(&scalar, Some(&vault)).map_err(|e| bad(format!("{e:#}")))?;
                pairs.push((key.clone(), scalar));
            }
        }
        pairs
    } else {
        Vec::new()
    };
    let client = app.linkup_client(req.linkup_api_key.as_deref(), None)?;
    let call = client
        .call_with_query(op, req.id.as_deref(), req.body.as_ref(), &query)
        .await
        .map_err(linkup_error)?;
    Ok(Json(
        json!({ "status": call.status, "latency_ms": call.latency_ms, "attempts": call.attempts, "est_cost_usd": call.est_cost_usd, "body": call.body, "mock": app.mock_linkup }),
    ))
}

fn query_scalar(value: &Value) -> Result<String, ApiError> {
    match value {
        Value::String(value) => Ok(value.clone()),
        Value::Number(value) => Ok(value.to_string()),
        Value::Bool(value) => Ok(value.to_string()),
        _ => Err(bad(
            "query values must be strings, numbers, booleans, or arrays of them",
        )),
    }
}

#[derive(Deserialize)]
struct ExperimentBody {
    spec: Spec,
    #[serde(default)]
    linkup_api_key: Option<String>,
}

async fn experiment_start(State(app): State<Shared>, Json(req): Json<ExperimentBody>) -> ApiResult {
    let pass = app.unlocked()?;
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    for q in &req.spec.questions {
        linkup::guard_text(q, Some(&vault)).map_err(|e| bad(format!("question {q:?}: {e:#}")))?;
    }
    let client = app.linkup_client(req.linkup_api_key.as_deref(), req.spec.budget_usd)?;
    let id = format!("job-{:08x}", rand_u32());
    let job = Arc::new(JobState::default());
    *job.status.lock().expect("job status") = "running".into();
    {
        let mut jobs = app.jobs.lock().expect("jobs");
        jobs.push((id.clone(), job.clone()));
        if jobs.len() > 20 {
            jobs.remove(0);
        }
    }
    let mock = app.mock_linkup;
    let spec = req.spec;
    let poll = if mock {
        Duration::from_millis(60)
    } else {
        Duration::from_secs(6)
    };
    let progress = job.progress.clone();
    tokio::spawn(async move {
        match experiment::run(&client, &spec, poll, progress).await {
            Ok(report) => {
                let md = experiment::to_markdown(&report, mock);
                *job.result.lock().expect("job result") =
                    Some(json!({ "report": report, "markdown": md, "mock": mock }));
                *job.status.lock().expect("job status") = "done".into();
            }
            Err(e) => {
                *job.error.lock().expect("job error") = Some(format!("{e:#}"));
                *job.status.lock().expect("job status") = "failed".into();
            }
        }
    });
    Ok(Json(json!({ "id": id })))
}

fn rand_u32() -> u32 {
    let mut b = [0u8; 4];
    let _ = getrandom::fill(&mut b);
    u32::from_le_bytes(b)
}

async fn job_get(State(app): State<Shared>, Path(id): Path<String>) -> ApiResult {
    let job = app
        .jobs
        .lock()
        .expect("jobs")
        .iter()
        .find(|(i, _)| *i == id)
        .map(|(_, j)| j.clone())
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "unknown job".into()))?;
    let status = job.status.lock().expect("job status").clone();
    let log = job.progress.log.lock().expect("log").clone();
    Ok(Json(json!({
        "id": id, "status": status,
        "done": job.progress.done.load(Ordering::SeqCst), "total": job.progress.total.load(Ordering::SeqCst),
        "log": log,
        "result": job.result.lock().expect("job result").clone(),
        "error": job.error.lock().expect("job error").clone(),
    })))
}

/// Sample dossier + gold file with explicit layers and a throwaway vault.
async fn eval_once(
    app: &App,
    layers: Layers,
) -> Result<(eval::EvalReport, usize, usize), ApiError> {
    let tmp = tempfile::tempdir().map_err(anyhow::Error::from)?;
    let dossier = tmp.path().join("dossier");
    std::fs::create_dir_all(&dossier).map_err(anyhow::Error::from)?;
    for (name, bytes) in SAMPLE {
        std::fs::write(dossier.join(name), bytes).map_err(anyhow::Error::from)?;
    }
    let manifest = ingest::run(&IngestOptions {
        inputs: vec![dossier],
        out_dir: tmp.path().join("out"),
        vault_path: tmp.path().join("throwaway.xpii"),
        passphrase: "throwaway-ablation-passphrase".into(),
        ner_model: None,
        min_score: app.min_score,
        chunk_chars: app.chunk_chars,
        terms: Term::parse_file(SAMPLE_PARTIES)?,
        detector: app.detector.clone(),
        layers,
        ocr_languages: app.ocr_languages.clone(),
    })
    .await?;
    let outs: Vec<&str> = manifest
        .documents
        .iter()
        .map(|d| d.sanitized.as_str())
        .collect();
    let entities = manifest.documents.iter().map(|d| d.entities.len()).sum();
    Ok((
        eval::evaluate(&gold(), &outs),
        entities,
        manifest.failures.len(),
    ))
}

#[derive(Deserialize)]
struct EvalBody {
    #[serde(default)]
    layers: Option<Value>,
}

async fn eval_sample(State(app): State<Shared>, Json(body): Json<EvalBody>) -> ApiResult {
    app.unlocked()?;
    let layers = parse_layers(body.layers.as_ref())?;
    let _guard = app.busy.lock().await;
    let (report, entities, failures) = eval_once(&app, layers).await?;
    Ok(Json(
        json!({ "eval": report, "entities": entities, "failures": failures }),
    ))
}

/// Which layer is worth what? Re-run the sample with layers switched on/off and measure both errors.
async fn ablation(State(app): State<Shared>) -> ApiResult {
    app.unlocked()?;
    let _guard = app.busy.lock().await;
    let all = Layers::default();
    let regex_only = Layers {
        french: false,
        parties: false,
        ml: false,
        ..Layers::default()
    };
    let configs: Vec<(&str, Layers)> = vec![
        ("all layers", all.clone()),
        ("xberg regex only", regex_only.clone()),
        (
            "french patterns only",
            Layers {
                xberg_regex: Default::default(),
                french: true,
                parties: false,
                ml: false,
                ..Layers::default()
            },
        ),
        (
            "known parties only",
            Layers {
                xberg_regex: Default::default(),
                french: false,
                parties: true,
                ml: false,
                ..Layers::default()
            },
        ),
        (
            "regex + french (no names)",
            Layers {
                parties: false,
                ml: false,
                ..all.clone()
            },
        ),
        (
            "without xberg regex",
            Layers {
                xberg_regex: Default::default(),
                ..all.clone()
            },
        ),
        (
            "without french patterns",
            Layers {
                french: false,
                ..all.clone()
            },
        ),
        (
            "without known parties",
            Layers {
                parties: false,
                ..all.clone()
            },
        ),
        (
            "ML only",
            Layers {
                xberg_regex: Default::default(),
                french: false,
                parties: false,
                ml: true,
                ..Layers::default()
            },
        ),
        (
            "with SWIFT/BIC regex",
            Layers {
                xberg_regex: all
                    .xberg_regex
                    .iter()
                    .cloned()
                    .chain(["swift_bic".to_string()])
                    .collect(),
                ..all.clone()
            },
        ),
        ("no layer", Layers::none()),
    ];
    let ml_loaded = app.detector.is_some();
    let mut rows = Vec::new();
    for (name, layers) in configs {
        if layers.ml && !ml_loaded && name == "ML only" {
            rows.push(json!({ "name": name, "skipped": "no ML detector loaded (build with --features gliner2 and pass --ner-dir)" }));
            continue;
        }
        let (r, entities, failures) = eval_once(&app, layers.clone()).await?;
        rows.push(json!({
            "name": name, "layers_on": ingest::enabled_layers(&layers, ml_loaded),
            "pii_total": r.pii_total, "leaked": r.leaked, "recall": r.recall,
            "keep_total": r.keep_total, "lost": r.lost, "over_redaction": r.over_redaction,
            "entities": entities, "failures": failures,
        }));
    }
    Ok(Json(
        json!({ "rows": rows, "gold": { "pii": gold().pii.len(), "keep": gold().keep.len() }, "ml_loaded": ml_loaded }),
    ))
}

// ---------------------------------------------------------------- search / RAG

/// Add sanitized documents to durable storage and the in-memory search view.
///
/// The incoming file name is intentionally ignored for corpus identity and
/// storage. A stable identity derived from sanitized text makes retries
/// idempotent without persisting an identifying path or file name.
fn add_to_corpus(app: &App, docs: Vec<(String, String)>) -> Result<()> {
    let mut corpus = app.corpus.lock().expect("corpus");
    for (_source, text) in docs {
        if text.trim().is_empty() {
            continue;
        }
        let id = sanitized_document_id(&text);
        let document = CorpusDoc {
            source: sanitized_source_token(&id),
            id,
            text,
        };
        app.corpus_store.upsert_document(&document)?;
        if let Some(existing) = corpus.docs.iter_mut().find(|d| d.id == document.id) {
            if existing.text != document.text || existing.source != document.source {
                *existing = document;
                corpus.version += 1;
            }
        } else {
            corpus.docs.push(document);
            corpus.version += 1;
        }
    }
    Ok(())
}

async fn corpus_view(app: &App) -> Value {
    let (docs, version) = {
        let c = app.corpus.lock().expect("corpus");
        (
            c.docs
                .iter()
                .map(|d| json!({ "id": d.id, "source": d.source, "chars": d.text.chars().count() }))
                .collect::<Vec<_>>(),
            c.version,
        )
    };
    let built = app.index.read().await;
    json!({
        "docs": docs,
        "startup_restore": startup_restore_view(&app.startup_restore),
        "index": built.as_ref().map(|b| json!({
            "chunks": b.index.chunks.len(), "docs": b.index.docs.len(), "stale": b.version != version, "build_ms": b.ms,
            "dense": b.index.has_dense(), "dense_error": b.index.dense_error,
            "embedder": b.index.embedder_info(),
        })),
    })
}

async fn corpus_clear(State(app): State<Shared>) -> ApiResult {
    app.unlocked()?;
    let _guard = app.busy.lock().await;
    app.corpus_store.clear()?;
    {
        let mut c = app.corpus.lock().expect("corpus");
        c.docs.clear();
        c.version += 1;
    }
    *app.index.write().await = None;
    Ok(Json(json!({ "corpus": corpus_view(&app).await })))
}

/// Build (or rebuild) the search index as a job: chunks, BM25, embeddings.
async fn index_start(State(app): State<Shared>) -> ApiResult {
    app.unlocked()?;
    let (docs, version) = {
        let c = app.corpus.lock().expect("corpus");
        (c.docs.clone(), c.version)
    };
    if docs.is_empty() {
        return Err(bad(
            "the corpus is empty: ingest some documents first (Dossier tab)",
        ));
    }
    let id = format!("job-{:08x}", rand_u32());
    let job = Arc::new(JobState::default());
    *job.status.lock().expect("job status") = "running".into();
    {
        let mut jobs = app.jobs.lock().expect("jobs");
        jobs.push((id.clone(), job.clone()));
        if jobs.len() > 20 {
            jobs.remove(0);
        }
    }
    let progress = job.progress.clone();
    let task_app = app.clone();
    tokio::spawn(async move {
        // Serialize index construction with corpus mutations. The snapshot was taken before
        // this task was queued, so re-check the generation after acquiring the lock: a clear or
        // ingest that won the race makes this build obsolete and it must never be published.
        let _guard = task_app.busy.lock().await;
        let current_version = task_app.corpus.lock().expect("corpus").version;
        if current_version != version {
            let message = format!(
                "discarded stale index build: corpus changed from version {version} to {current_version}"
            );
            eprintln!("[TRACE] index build: {message}");
            *job.error.lock().expect("job error") = Some(message);
            *job.status.lock().expect("job status") = "stale".into();
            return;
        }
        let started = std::time::Instant::now();
        eprintln!("[TRACE] index build: start, {} docs", docs.len());
        let p = progress.clone();
        let built = Index::build(
            docs,
            task_app.embedder.clone(),
            RAG_CHUNK_CHARS,
            move |done, total| {
                p.total.store(total, Ordering::SeqCst);
                p.done.store(done, Ordering::SeqCst);
                eprintln!(
                    "[TRACE] index build progress: {}/{} chunks ({:?})",
                    done,
                    total,
                    started.elapsed()
                );
            },
        )
        .await;
        match built {
            Ok(index) => {
                let ms = started.elapsed().as_millis();
                eprintln!(
                    "[TRACE] index build: DONE, {} chunks, dense={}, in {:?}",
                    index.chunks.len(),
                    index.has_dense(),
                    started.elapsed()
                );
                if let Some(vectors) = index.dense_vectors() {
                    let model_id = task_app.embedder.fingerprint();
                    let records = vectors
                        .into_iter()
                        .map(|(chunk_id, doc_id, values)| VectorRecord {
                            chunk_id,
                            doc_id,
                            dimensions: values.len(),
                            model_id: model_id.clone(),
                            values,
                        })
                        .collect::<Vec<_>>();
                    if let Err(e) = task_app.corpus_store.put_vectors(&records) {
                        eprintln!("[TRACE] index build: durable vector persistence failed: {e:#}");
                        *job.error.lock().expect("job error") =
                            Some(format!("durable vector persistence failed: {e:#}"));
                        *job.status.lock().expect("job status") = "failed".into();
                        return;
                    }
                }
                let info = json!({
                    "chunks": index.chunks.len(), "dense": index.has_dense(), "dense_error": index.dense_error,
                    "embedder": index.embedder_info(), "ms": ms,
                });
                *task_app.index.write().await = Some(Built {
                    index: Arc::new(index),
                    version,
                    ms,
                });
                *job.result.lock().expect("job result") = Some(info);
                *job.status.lock().expect("job status") = "done".into();
            }
            Err(e) => {
                eprintln!(
                    "[TRACE] index build: FAILED in {:?}: {e:#}",
                    started.elapsed()
                );
                *job.error.lock().expect("job error") = Some(format!("{e:#}"));
                *job.status.lock().expect("job status") = "failed".into();
            }
        }
    });
    Ok(Json(json!({ "id": id })))
}

#[derive(Deserialize)]
struct SearchBody {
    query: String,
    #[serde(default = "default_k")]
    k: usize,
    #[serde(default = "default_mode")]
    mode: Mode,
    /// "extractive" (default), "llm" (opt-in, sends sanitized passages to the configured endpoint) or "none".
    #[serde(default)]
    answer: Option<String>,
    /// Show original values (from the vault) instead of tokens.
    #[serde(default)]
    reveal: bool,
}
fn default_k() -> usize {
    8
}
fn default_mode() -> Mode {
    Mode::Hybrid
}

fn shown(vault: &Vault, text: &str, reveal: bool) -> String {
    if reveal {
        vault.rehydrate(text).0
    } else {
        text.to_string()
    }
}

fn citation_view(vault: &Vault, c: &rag::Citation, reveal: bool) -> Value {
    json!({ "n": c.n, "doc_id": c.doc_id, "source": c.source, "start": c.start, "end": c.end, "verified": c.verified, "quote": shown(vault, &c.quote, reveal), "quote_sanitized": c.quote })
}

/// A chunk cut into segments so the page can highlight the cited sentences in their context.
fn segments_view(
    index: &Index,
    vault: &Vault,
    hit: &rag::Hit,
    cites: &[&rag::Citation],
    reveal: bool,
) -> Vec<Value> {
    let chunk = &index.chunks[hit.chunk];
    let doc = &index.docs[chunk.doc];
    let (cs, ce) = (
        rag::char_offset(&doc.text, chunk.start),
        rag::char_offset(&doc.text, chunk.end),
    );
    let chars: Vec<char> = doc.text.chars().collect();
    let mut marks: Vec<(usize, usize, usize)> = cites
        .iter()
        .filter(|c| c.doc_id == doc.id && c.start >= cs && c.end <= ce)
        .map(|c| (c.start, c.end, c.n))
        .collect();
    marks.sort_unstable();
    let mut out = Vec::new();
    let mut at = cs;
    let mut push = |a: usize, b: usize, cite: Option<usize>| {
        if b > a {
            let text: String = chars[a..b].iter().collect();
            out.push(json!({ "text": shown(vault, &text, reveal), "cite": cite }));
        }
    };
    for (a, b, n) in marks {
        if a < at {
            continue; // overlapping marks: the first one wins
        }
        push(at, a, None);
        push(a, b, Some(n));
        at = b;
    }
    push(at, ce, None);
    out
}

async fn built_index(app: &App) -> Result<(Arc<Index>, bool), ApiError> {
    let version = app.corpus.lock().expect("corpus").version;
    let guard = app.index.read().await;
    let b = guard.as_ref().ok_or_else(|| {
        ApiError(
            StatusCode::CONFLICT,
            "no search index yet: build it first (Search tab > Build index)".into(),
        )
    })?;
    Ok((b.index.clone(), b.version != version))
}

async fn search(State(app): State<Shared>, Json(body): Json<SearchBody>) -> ApiResult {
    let pass = app.unlocked()?;
    if body.query.trim().is_empty() {
        return Err(bad("empty query"));
    }
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    let pseudo = vault.pseudonymize(body.query.trim());
    let started = std::time::Instant::now();
    let (index, stale) = match built_index(&app).await {
        Ok(value) => value,
        Err(_error) if body.mode != Mode::Semantic => {
            return durable_lexical_search(&app, &vault, &body, &pseudo, started);
        }
        Err(error) => return Err(error),
    };
    let hits = index
        .search(&pseudo, body.k.clamp(1, 20), body.mode)
        .await
        .map_err(|e| bad(format!("{e:#}")))?;
    let search_ms = started.elapsed().as_millis();

    let wanted = body.answer.as_deref().unwrap_or("extractive");
    let mut answer = None;
    let mut llm_view = Value::Null;
    let mut llm_error = None;
    let mut cites: Vec<rag::Citation> = Vec::new();
    if wanted == "extractive" || wanted == "llm" {
        let a = rag::extractive_answer(&index, &pseudo, &hits, 3)
            .await
            .map_err(|e| bad(format!("{e:#}")))?;
        cites.extend(a.citations.iter().cloned());
        answer = Some(a);
    }
    if wanted == "llm" {
        match &app.llm {
            None => llm_error = Some("no model configured: set NVIDIA_API_KEY or LINKUP_SAFESEARCH_LLM_KEY (and optionally LINKUP_SAFESEARCH_LLM_FORMAT / LINKUP_SAFESEARCH_LLM_URL / LINKUP_SAFESEARCH_LLM_MODEL) before starting".to_string()),
            Some(cfg) => match llm::synthesize(&index, &vault, &pseudo, &hits, cfg).await {
                Ok(s) => {
                    // numbering continues after the extractive citations so both can be highlighted together
                    let offset = cites.len();
                    let mut s = s;
                    for c in &mut s.citations {
                        c.n += offset;
                    }
                    for claim in &mut s.claims {
                        claim.citations.iter_mut().for_each(|n| *n += offset);
                    }
                    cites.extend(s.citations.iter().cloned());
                    llm_view = json!({
                        "endpoint": s.endpoint, "model": s.model, "grounded": s.grounded, "note": s.note,
                        "claims": s.claims.iter().map(|c| json!({ "text": shown(&vault, &c.text, body.reveal), "citations": c.citations, "grounded": c.grounded, "problems": c.problems })).collect::<Vec<_>>(),
                        "citations": s.citations.iter().map(|c| citation_view(&vault, c, body.reveal)).collect::<Vec<_>>(),
                    });
                }
                Err(e) => llm_error = Some(format!("{e:#}")),
            },
        }
    }
    let cite_refs: Vec<&rag::Citation> = cites.iter().collect();
    let results: Vec<Value> = hits
        .iter()
        .map(|h| {
            json!({
                "doc_id": h.doc_id, "source": h.source, "score": h.score,
                "lexical_rank": h.lexical_rank, "lexical_score": h.lexical_score,
                "semantic_rank": h.semantic_rank, "semantic_score": h.semantic_score,
                "matched_terms": h.matched_terms,
                "segments": segments_view(&index, &vault, h, &cite_refs, body.reveal),
            })
        })
        .collect();
    let answer_view = answer.as_ref().map(|a| {
        json!({
            "kind": a.kind, "note": a.note,
            "sentences": a.sentences.iter().map(|s| json!({ "text": shown(&vault, &s.text, body.reveal), "citation": s.citation, "lexical_rank": s.lexical_rank, "semantic_rank": s.semantic_rank })).collect::<Vec<_>>(),
            "citations": a.citations.iter().map(|c| citation_view(&vault, c, body.reveal)).collect::<Vec<_>>(),
        })
    });
    Ok(Json(json!({
        "query": body.query, "query_pseudonymized": pseudo, "mode": body.mode, "stale": stale,
        "embedder": index.embedder_info(), "dense_error": index.dense_error, "search_ms": search_ms,
        "results": results, "answer": answer_view, "llm": llm_view, "llm_error": llm_error,
    })))
}

/// Search the durable FTS5 index when no in-memory index has been built yet.
/// This keeps lexical/hybrid search useful after a restart; semantic ranking,
/// extractive citations and LLM synthesis still require the full Build index path.
fn durable_lexical_search(
    app: &App,
    vault: &Vault,
    body: &SearchBody,
    pseudo: &str,
    started: std::time::Instant,
) -> ApiResult {
    let hits = app
        .corpus_store
        .lexical_search(pseudo, body.k.clamp(1, 20))?;
    let results = hits
        .iter()
        .enumerate()
        .map(|(rank, hit)| {
            json!({
                "doc_id": hit.doc_id,
                "source": hit.source_token,
                "score": -hit.score,
                "lexical_rank": rank + 1,
                "lexical_score": -hit.score,
                "semantic_rank": Value::Null,
                "semantic_score": Value::Null,
                "matched_terms": [],
                "segments": [{ "text": shown(vault, &hit.snippet, body.reveal), "cite": Value::Null }],
            })
        })
        .collect::<Vec<_>>();
    let llm_error = (body.answer.as_deref() == Some("llm")).then_some(
        "LLM synthesis requires Build index so citations can be checked against document spans"
            .to_string(),
    );
    Ok(Json(json!({
        "query": body.query,
        "query_pseudonymized": pseudo,
        "mode": "lexical",
        "backend": "sqlite_fts5",
        "stale": false,
        "embedder": app.embedder.info(),
        "dense_error": "durable FTS5 fallback: Build index for semantic ranking and extractive answers",
        "search_ms": started.elapsed().as_millis(),
        "results": results,
        "answer": Value::Null,
        "llm": Value::Null,
        "llm_error": llm_error,
    })))
}

#[derive(Deserialize)]
struct AskBody {
    query: String,
    #[serde(default = "default_k")]
    k: usize,
    #[serde(default = "default_mode")]
    mode: Mode,
    /// flash | fast | standard | deep
    #[serde(default = "default_depth")]
    depth: String,
    /// searchResults | sourcedAnswer | structured
    #[serde(default = "default_output_type")]
    output_type: String,
    #[serde(default)]
    official_only: bool,
    /// Append the public legal references found in the local dossier to the Linkup query.
    #[serde(default = "default_true")]
    ground_query: bool,
    /// Verify the local authorities through Linkup /search (official domains only).
    #[serde(default)]
    verify_authorities: bool,
    #[serde(default)]
    reveal: bool,
    #[serde(default)]
    max_results: Option<u32>,
    #[serde(default)]
    budget_usd: Option<f64>,
    /// Optional explicit public query for Linkup (checked by the egress guard).
    #[serde(default)]
    linkup_query: Option<String>,
    #[serde(default)]
    linkup_api_key: Option<String>,
}
fn default_depth() -> String {
    "standard".into()
}
fn default_output_type() -> String {
    "sourcedAnswer".into()
}
fn default_true() -> bool {
    true
}

/// Per-request budget guard for the coupled RAG + Linkup call (one search plus optional checks).
const ASK_DEFAULT_BUDGET_USD: f64 = 0.50;

/// Use the default only when the caller omits `budget_usd`; an explicit invalid
/// value is refused rather than silently replaced.
fn ask_budget(value: Option<f64>) -> Result<f64, ApiError> {
    match value {
        Some(b) if b.is_finite() && b > 0.0 => Ok(b),
        Some(_) => Err(bad("budget_usd must be a finite number greater than 0")),
        None => Ok(ASK_DEFAULT_BUDGET_USD),
    }
}

/// Replace vault tokens with spaces so a pseudonymized question can become a public query.
fn strip_vault_tokens(text: &str) -> String {
    let re = regex::Regex::new(r"\[[A-Z][A-Z0-9_]*?_\d+\]").expect("token regex");
    re.replace_all(text, " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Build the exact public query sent to Linkup: the clean question, optionally grounded with
/// the local dossier's public legal references. Never includes document passages or tokens.
fn build_linkup_query(base: &str, authorities: &[String], ground: bool) -> String {
    let base = base.trim();
    if !ground || authorities.is_empty() {
        return base.to_string();
    }
    let lower = base.to_lowercase();
    let extra: Vec<&str> = authorities
        .iter()
        .map(String::as_str)
        .filter(|a| !lower.contains(&a.to_lowercase()))
        .take(4)
        .collect();
    if extra.is_empty() {
        return base.to_string();
    }
    let suffix = format!("Autorités citées dans le dossier : {}.", extra.join(" ; "));
    if base.is_empty() {
        suffix
    } else {
        format!("{base}\n{suffix}")
    }
}

/// Collect the public legal references found in the local citations and top passages.
fn local_authorities(
    index: &Index,
    hits: &[rag::Hit],
    cites: &[rag::Citation],
) -> Vec<cite::Citation> {
    let mut text = cites
        .iter()
        .map(|c| c.quote.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for h in hits.iter().take(3) {
        text.push('\n');
        text.push_str(index.chunk_text(h.chunk));
    }
    let mut seen = BTreeSet::new();
    cite::extract(&text)
        .into_iter()
        .filter(|c| seen.insert(c.text.to_lowercase()))
        .take(6)
        .collect()
}

/// Compact view of the source objects returned by Linkup, whatever the output type.
fn linkup_sources(body: &Value) -> Vec<Value> {
    fn arrays(v: &Value) -> Vec<&Vec<Value>> {
        let mut out = Vec::new();
        for key in ["results", "sources"] {
            if let Some(a) = v.get(key).and_then(Value::as_array) {
                out.push(a);
            }
        }
        if let Some(o) = v.get("output").filter(|o| o.is_object()) {
            out.extend(arrays(o));
        }
        if let Some(d) = v.get("data").filter(|d| d.is_object()) {
            out.extend(arrays(d));
        }
        out
    }
    let mut seen = BTreeSet::new();
    let mut sources = Vec::new();
    for arr in arrays(body) {
        for item in arr {
            let (url, title, snippet) = match item {
                Value::String(s) => (s.clone(), String::new(), String::new()),
                Value::Object(o) => {
                    let text = |keys: &[&str]| {
                        keys.iter()
                            .find_map(|k| o.get(*k).and_then(Value::as_str))
                            .unwrap_or("")
                            .to_string()
                    };
                    (
                        text(&["url", "link"]),
                        text(&["name", "title", "source"]),
                        text(&["content", "snippet", "description", "excerpt"]),
                    )
                }
                _ => continue,
            };
            if url.is_empty() || !seen.insert(url.clone()) {
                continue;
            }
            sources.push(json!({ "url": url, "title": title, "snippet": snippet }));
        }
    }
    sources
}

/// One question, two cooperating engines: local RAG over the pseudonymized dossier plus a
/// live Linkup `/search`. Only the clean public query (optionally with the local authorities)
/// leaves the machine; the exact request is returned so the page can show it.
async fn ask_combined(State(app): State<Shared>, Json(body): Json<AskBody>) -> ApiResult {
    let pass = app.unlocked()?;
    if body.query.trim().is_empty() {
        return Err(bad("empty query"));
    }
    if !["flash", "fast", "standard", "deep"].contains(&body.depth.as_str()) {
        return Err(bad("depth: flash | fast | standard | deep"));
    }
    if !["searchResults", "sourcedAnswer", "structured"].contains(&body.output_type.as_str()) {
        return Err(bad(
            "outputType: searchResults | sourcedAnswer | structured",
        ));
    }
    let budget = ask_budget(body.budget_usd)?;
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    let (index, stale) = built_index(&app).await?;

    // 1. Local RAG: the question is pseudonymized before retrieval and synthesis.
    let pseudo = vault.pseudonymize(body.query.trim());
    let started = std::time::Instant::now();
    let hits = index
        .search(&pseudo, body.k.clamp(1, 20), body.mode)
        .await
        .map_err(|e| bad(format!("{e:#}")))?;
    let search_ms = started.elapsed().as_millis();
    let answer = rag::extractive_answer(&index, &pseudo, &hits, 4)
        .await
        .map_err(|e| bad(format!("{e:#}")))?;
    let cites = answer.citations.clone();
    let cite_refs: Vec<&rag::Citation> = cites.iter().collect();
    let results: Vec<Value> = hits
        .iter()
        .map(|h| {
            json!({
                "doc_id": h.doc_id, "source": h.source, "score": h.score,
                "lexical_rank": h.lexical_rank, "lexical_score": h.lexical_score,
                "semantic_rank": h.semantic_rank, "semantic_score": h.semantic_score,
                "matched_terms": h.matched_terms,
                "segments": segments_view(&index, &vault, h, &cite_refs, body.reveal),
            })
        })
        .collect();
    let answer_view = json!({
        "kind": answer.kind, "note": answer.note,
        "sentences": answer.sentences.iter().map(|s| json!({
            "text": shown(&vault, &s.text, body.reveal), "citation": s.citation,
            "lexical_rank": s.lexical_rank, "semantic_rank": s.semantic_rank,
        })).collect::<Vec<_>>(),
        "citations": answer.citations.iter().map(|c| citation_view(&vault, c, body.reveal)).collect::<Vec<_>>(),
    });
    let local = json!({
        "query_pseudonymized": pseudo, "embedder": index.embedder_info(),
        "dense_error": index.dense_error, "search_ms": search_ms,
        "answer": answer_view, "results": results,
    });

    let authorities = local_authorities(&index, &hits, &cites);
    let authority_text: Vec<String> = authorities.iter().map(|c| c.text.clone()).collect();

    // 2. Linkup: derive a public query, guard it, then call the real API.
    let explicit = body.linkup_query.as_deref().map(str::trim).unwrap_or("");
    let base = if explicit.is_empty() {
        strip_vault_tokens(&pseudo)
    } else {
        explicit.to_string()
    };
    let linkup_query = build_linkup_query(&base, &authority_text, body.ground_query);
    let linkup_view = if linkup_query.trim().is_empty() {
        json!({
            "ok": false, "skipped": true, "egress_blocked": true,
            "error": "the question only contains protected values: add a public legal question or an explicit Linkup query",
            "authorities": authority_text,
        })
    } else if let Err(e) = linkup::guard_text(&linkup_query, Some(&vault)) {
        json!({
            "ok": false, "skipped": true, "egress_blocked": true,
            "error": format!("egress guard refused the Linkup query: {e:#}"),
            "query": linkup_query, "authorities": authority_text,
        })
    } else {
        let mut sreq = linkup::search_request(&linkup_query, &body.depth, &body.output_type);
        if body.official_only {
            sreq.include_domains = cite::OFFICIAL_DOMAINS
                .iter()
                .map(|d| d.to_string())
                .collect();
        }
        if body.output_type == "structured" {
            sreq.structured_output_schema = Some(linkup::answer_schema());
            sreq.include_sources = Some(true);
        }
        sreq.max_results = body.max_results;
        if let Err(e) = sreq.validate() {
            return Err(bad(format!("Linkup request: {e}")));
        }
        let req_json = serde_json::to_value(&sreq).unwrap_or(Value::Null);
        if let Err(e) = linkup::guard_json(&req_json, Some(&vault)) {
            json!({
                "ok": false, "skipped": true, "egress_blocked": true,
                "error": format!("egress guard refused the Linkup request: {e:#}"),
                "query": linkup_query,
            })
        } else {
            let client = app.linkup_client(body.linkup_api_key.as_deref(), Some(budget))?;
            let sent = json!({
                "method": "POST",
                "endpoint": format!("{}/search", client.base_url()),
                "body": req_json,
            });
            match client.call(Op::Search, None, Some(&req_json)).await {
                Ok(call) => {
                    let mut verification = Value::Null;
                    let mut verification_error: Option<String> = None;
                    if body.verify_authorities && !authorities.is_empty() {
                        let to_check: Vec<cite::Citation> =
                            authorities.iter().take(6).cloned().collect();
                        match cite::verify_all(to_check, &client, Some(&vault), 4).await {
                            Ok(reports) => {
                                verification = serde_json::to_value(reports).unwrap_or(Value::Null);
                            }
                            Err(e) => verification_error = Some(format!("{e:#}")),
                        }
                    }
                    json!({
                        "ok": true, "skipped": false, "query": linkup_query, "sent": sent,
                        "answer": linkup::answer_text(&call.body),
                        "sources": linkup_sources(&call.body),
                        "raw": call.body, "status": call.status, "latency_ms": call.latency_ms,
                        "attempts": call.attempts, "est_cost_usd": call.est_cost_usd,
                        "total_est_cost_usd": client.spent(),
                        "verification": verification, "verification_error": verification_error,
                        "mock": app.mock_linkup,
                    })
                }
                Err(e) => json!({
                    "ok": false, "skipped": false, "query": linkup_query, "sent": sent,
                    "error": e.to_string(), "est_cost_usd": client.spent(), "mock": app.mock_linkup,
                }),
            }
        }
    };

    Ok(Json(json!({
        "query": body.query, "local": local, "linkup": linkup_view,
        "authorities": authority_text, "stale": stale, "budget_usd": budget,
    })))
}

/// Map gold-file document filenames to the opaque `[DOC_…]` sources of the
/// persisted corpus by matching each labelled expected passage. Filenames never
/// enter the corpus, so exact filename comparison would skip every query.
fn resolve_opaque_gold(index: &Index, gold: &[rag::GoldQuery]) -> Vec<rag::GoldQuery> {
    gold.iter()
        .map(|g| {
            if index.docs.iter().any(|d| d.source == g.source) {
                return g.clone();
            }
            let want = rag::fold(&g.expect);
            let matched = index
                .docs
                .iter()
                .find(|d| rag::fold(&d.text).contains(&want));
            match matched {
                Some(doc) => rag::GoldQuery {
                    source: doc.source.clone(),
                    ..g.clone()
                },
                None => g.clone(),
            }
        })
        .collect()
}

async fn search_eval(State(app): State<Shared>) -> ApiResult {
    let pass = app.unlocked()?;
    let vault = Vault::open_existing(&app.vault_path, &pass)?;
    let (index, stale) = built_index(&app).await?;
    let gold: Vec<rag::GoldQuery> =
        serde_json::from_str(RAG_GOLD).map_err(|e| bad(e.to_string()))?;
    let gold = resolve_opaque_gold(&index, &gold);
    let mut rows = Vec::new();
    for mode in [Mode::Hybrid, Mode::Lexical, Mode::Semantic] {
        if mode == Mode::Semantic && !index.has_dense() {
            continue;
        }
        rows.push(
            serde_json::to_value(
                rag::evaluate(&index, &gold, mode, |q| vault.pseudonymize(q))
                    .await
                    .map_err(|e| bad(format!("{e:#}")))?,
            )
            .unwrap_or(Value::Null),
        );
    }
    Ok(Json(
        json!({ "rows": rows, "stale": stale, "embedder": index.embedder_info(), "gold_queries": gold.len() }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_names_are_single_safe_components() {
        let mut taken = Vec::new();
        assert_eq!(safe_name("../../etc/passwd", &mut taken), "passwd");
        assert_eq!(
            safe_name("C:\\Users\\x\\contrat.pdf", &mut taken),
            "contrat.pdf"
        );
        assert_eq!(safe_name("contrat.pdf", &mut taken), "contrat-2.pdf");
        assert_eq!(safe_name("..", &mut taken), "file-4");
        assert_eq!(safe_name(".hidden", &mut taken), "file-5");
        assert_eq!(safe_name("", &mut taken), "file-6");
    }

    #[test]
    fn vault_tokens_never_enter_the_public_linkup_query() {
        assert_eq!(
            strip_vault_tokens("[PERSON_1] conteste l'article 1240 du Code civil"),
            "conteste l'article 1240 du Code civil"
        );
        assert_eq!(strip_vault_tokens("[PERSON_1] [IBAN_2]"), "");
        let auth = vec![
            "article 1240 du Code civil".to_string(),
            "article L. 442-1 du code de commerce".to_string(),
        ];
        let q = build_linkup_query("rupture brutale et article 1240 du Code civil", &auth, true);
        assert!(q.contains("article L. 442-1 du code de commerce"));
        assert_eq!(q.matches("article 1240").count(), 1, "already in question");
        assert_eq!(
            build_linkup_query("rupture brutale", &auth, false),
            "rupture brutale"
        );
    }

    #[test]
    fn js_escape_neutralises_template_literal_and_script_breaks() {
        let e = js_escape("a`b${c}</script>\\");
        assert!(!e.contains("</"));
        assert!(e.contains("\\`") && e.contains("\\${"));
    }

    fn test_doc(text: &str) -> CorpusDoc {
        let id = sanitized_document_id(text);
        CorpusDoc {
            source: sanitized_source_token(&id),
            id,
            text: text.to_string(),
        }
    }

    fn test_store(dir: &std::path::Path, doc: &CorpusDoc) -> Arc<dyn CorpusStore> {
        let store: Arc<dyn CorpusStore> =
            Arc::new(SqliteCorpusStore::open(dir.join("corpus.sqlite")).unwrap());
        store.upsert_document(doc).unwrap();
        store
    }

    fn test_app(store: Arc<dyn CorpusStore>, docs: Vec<CorpusDoc>) -> Shared {
        test_app_with_vault(store, docs, PathBuf::new())
    }

    fn test_app_with_vault(
        store: Arc<dyn CorpusStore>,
        docs: Vec<CorpusDoc>,
        vault_path: PathBuf,
    ) -> Shared {
        Arc::new(App {
            token: "test-token".into(),
            hosts: ["127.0.0.1:0".into(), "localhost:0".into()],
            vault_path,
            passphrase: Mutex::new(Some("synthetic-test-passphrase".into())),
            detector: None,
            linkup_key: None,
            chunk_chars: RAG_CHUNK_CHARS,
            min_score: 0.5,
            busy: tokio::sync::Mutex::new(()),
            linkup_base_url: None,
            mock_linkup: false,
            ocr_languages: Vec::new(),
            jobs: Mutex::new(Vec::new()),
            embedder: Arc::new(Embedder::hashing()),
            llm: None,
            corpus_store: store,
            corpus: Mutex::new(Corpus { docs, version: 0 }),
            index: tokio::sync::RwLock::new(None),
            startup_restore: StartupRestore {
                state: "absent",
                restored: false,
                vectors: 0,
                diagnostic: None,
            },
        })
    }

    fn ok<T>(result: Result<T, ApiError>) -> T {
        result.unwrap_or_else(|e| panic!("api error {}: {}", e.0, e.1))
    }

    fn persisted_records(index: &Index) -> Vec<VectorRecord> {
        let model_id = index.embedder_info().fingerprint;
        index
            .dense_vectors()
            .unwrap()
            .into_iter()
            .map(|(chunk_id, doc_id, values)| VectorRecord {
                chunk_id,
                doc_id,
                model_id: model_id.clone(),
                dimensions: values.len(),
                values,
            })
            .collect()
    }

    #[tokio::test]
    async fn startup_restore_rebuilds_chunks_and_dense_vectors_without_inference() {
        let dir = tempfile::tempdir().unwrap();
        let doc = test_doc("[PERSON_1] a signé un contrat de rupture brutale avec [PERSON_2].");
        let store = test_store(dir.path(), &doc);
        let embedder = Arc::new(Embedder::hashing());
        let built = Index::build(
            vec![doc.clone()],
            embedder.clone(),
            RAG_CHUNK_CHARS,
            |_, _| {},
        )
        .await
        .unwrap();
        let records = persisted_records(&built);
        assert!(!records.is_empty());
        store.put_vectors(&records).unwrap();
        let vector_count = records.len();

        let (restored, view) = restore_startup_index(
            store.as_ref(),
            std::slice::from_ref(&doc),
            embedder,
            RAG_CHUNK_CHARS,
        );
        assert_eq!(view.state, "restored");
        assert!(view.restored);
        assert_eq!(view.vectors, vector_count);
        let index = restored.unwrap();
        assert!(index.has_dense());
        assert_eq!(index.chunks.len(), built.chunks.len());
        assert_eq!(
            index.dense_vectors().unwrap(),
            built.dense_vectors().unwrap()
        );
        assert_eq!(vector_count, built.dense_vectors().unwrap().len());
    }

    #[tokio::test]
    async fn startup_restore_rejects_vectors_from_a_different_lexicon_with_the_same_display_name() {
        let dir = tempfile::tempdir().unwrap();
        let doc = test_doc("[PERSON_1] contract");
        let store = test_store(dir.path(), &doc);
        let first = Arc::new(Embedder::concepts_from_json(r#"[["contract"],["banana"]]"#).unwrap());
        let built = Index::build(vec![doc.clone()], first.clone(), RAG_CHUNK_CHARS, |_, _| {})
            .await
            .unwrap();
        let records = persisted_records(&built);
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].values, vec![1.0, 0.0]);
        store.put_vectors(&records).unwrap();

        let second =
            Arc::new(Embedder::concepts_from_json(r#"[["banana"],["contract"]]"#).unwrap());
        assert_eq!(first.info().model, second.info().model);
        assert_eq!(first.info().dims, second.info().dims);
        let (index, view) = restore_startup_index(
            store.as_ref(),
            std::slice::from_ref(&doc),
            second,
            RAG_CHUNK_CHARS,
        );
        assert!(index.is_none());
        assert_eq!(
            view.state, "absent",
            "different fingerprint selects no vectors"
        );
    }

    #[tokio::test]
    async fn startup_restore_marks_absent_stale_and_unavailable_vectors() {
        let dir = tempfile::tempdir().unwrap();
        let doc = test_doc("[PERSON_1] contrat initial");
        let store = test_store(dir.path(), &doc);
        let embedder = Arc::new(Embedder::hashing());
        let model_id = embedder.fingerprint();

        let (index, view) = restore_startup_index(
            store.as_ref(),
            std::slice::from_ref(&doc),
            embedder.clone(),
            RAG_CHUNK_CHARS,
        );
        assert!(index.is_none());
        assert_eq!(view.state, "absent");
        assert!(!view.restored);

        store
            .put_vectors(&[VectorRecord {
                chunk_id: "D1:0-10".into(),
                doc_id: doc.id.clone(),
                model_id: model_id.clone(),
                dimensions: 4,
                values: vec![0.1; 4],
            }])
            .unwrap();
        let (index, view) = restore_startup_index(
            store.as_ref(),
            std::slice::from_ref(&doc),
            embedder.clone(),
            RAG_CHUNK_CHARS,
        );
        assert!(index.is_none());
        assert_eq!(view.state, "stale");
        assert!(view.diagnostic.unwrap().contains("stale or incompatible"));

        store.clear().unwrap();
        store.upsert_document(&doc).unwrap();
        let dims = embedder.info().dims;
        store
            .put_vectors(&[VectorRecord {
                chunk_id: "D1:0-10".into(),
                doc_id: doc.id.clone(),
                model_id: model_id.clone(),
                dimensions: dims,
                values: vec![0.1; dims],
            }])
            .unwrap();
        store
            .upsert_document(&CorpusDoc {
                text: "[PERSON_1] contrat modifié".into(),
                ..doc.clone()
            })
            .unwrap();
        let (index, view) = restore_startup_index(
            store.as_ref(),
            std::slice::from_ref(&doc),
            embedder,
            RAG_CHUNK_CHARS,
        );
        assert!(index.is_none());
        assert_eq!(view.state, "unavailable");
        assert!(
            view.diagnostic
                .unwrap()
                .contains("stale vector content hash")
        );
    }

    #[tokio::test]
    async fn index_start_discards_a_build_after_corpus_clear_wins_the_race() {
        let dir = tempfile::tempdir().unwrap();
        let doc = test_doc("[PERSON_1] contrat de rupture brutale");
        let store = test_store(dir.path(), &doc);
        let app = test_app(store, vec![doc]);
        app.corpus.lock().expect("corpus").version = 1;

        let busy = app.busy.lock().await;
        let response = ok(index_start(State(app.clone())).await);
        let job_id = response.0["id"].as_str().unwrap().to_string();
        // Simulate corpus_clear winning `busy` while this build is queued: the snapshot
        // is stale and the build must neither publish an index nor rewrite durable vectors.
        app.corpus_store.clear().unwrap();
        {
            let mut c = app.corpus.lock().expect("corpus");
            c.docs.clear();
            c.version += 1;
        }
        *app.index.write().await = None;
        drop(busy);

        let mut settled = false;
        for _ in 0..500 {
            let job = ok(job_get(State(app.clone()), Path(job_id.clone())).await).0;
            let status = job["status"].as_str().unwrap();
            if status != "running" {
                assert_eq!(status, "stale");
                assert!(
                    job["error"]
                        .as_str()
                        .unwrap()
                        .contains("discarded stale index build")
                );
                settled = true;
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(settled, "index build did not settle");
        assert!(app.index.read().await.is_none());
        assert!(
            app.corpus_store
                .load_vectors(&app.embedder.fingerprint())
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn corpus_clear_removes_persisted_vectors_and_published_index() {
        let dir = tempfile::tempdir().unwrap();
        let doc = test_doc("[PERSON_1] contrat de rupture brutale");
        let store = test_store(dir.path(), &doc);
        let app = test_app(store, vec![doc]);
        app.corpus.lock().expect("corpus").version = 1;
        let before = app.corpus.lock().expect("corpus").version;

        let response = ok(corpus_clear(State(app.clone())).await).0;
        assert!(response["corpus"]["index"].is_null());
        assert_eq!(app.corpus.lock().expect("corpus").version, before + 1);
        assert!(app.corpus.lock().expect("corpus").docs.is_empty());
        assert!(app.index.read().await.is_none());
        assert!(app.corpus_store.load_documents().unwrap().is_empty());
        assert!(
            app.corpus_store
                .load_vectors(&app.embedder.fingerprint())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn corpus_db_path_retains_the_complete_vault_filename() {
        let a = corpus_db_path(FsPath::new("/dossiers/case.xpii"));
        let b = corpus_db_path(FsPath::new("/dossiers/case.vault"));
        assert_eq!(a, PathBuf::from("/dossiers/case.xpii.sqlite"));
        assert_eq!(b, PathBuf::from("/dossiers/case.vault.sqlite"));
        assert_ne!(a, b);
    }

    #[tokio::test]
    async fn opaque_gold_resolution_replaces_sample_filenames_with_corpus_tokens() {
        let docs = vec![
            test_doc("[PERSON_1] La responsabilité de l'auteur de la rupture est engagée."),
            test_doc("[PERSON_2] within 72 hours after having become aware of the breach"),
        ];
        let index = Index::build(
            docs.clone(),
            Arc::new(Embedder::hashing()),
            RAG_CHUNK_CHARS,
            |_, _| {},
        )
        .await
        .unwrap();
        let gold: Vec<rag::GoldQuery> = serde_json::from_str(RAG_GOLD).unwrap();
        let resolved = resolve_opaque_gold(&index, &gold);
        assert_eq!(resolved.len(), gold.len());
        assert_eq!(resolved[0].source, docs[0].source);
        assert_eq!(resolved[1].source, docs[1].source);
        assert_eq!(
            resolved[2].source, gold[2].source,
            "unmatched expectations keep their gold source for diagnostics"
        );
    }

    #[test]
    fn durable_lexical_search_applies_reveal_only_when_requested() {
        let dir = tempfile::tempdir().unwrap();
        let pass = "synthetic-test-passphrase";
        let vault_path = dir.path().join("case.xpii");
        let mut vault = Vault::new();
        let token = vault.register("PERSON", "Jean Dupont");
        vault.save(&vault_path, pass).unwrap();
        let vault = Vault::open_existing(&vault_path, pass).unwrap();

        let text = format!("{token} a signé le contrat de rupture brutale");
        let doc = test_doc(&text);
        let store = test_store(dir.path(), &doc);
        let app = test_app_with_vault(store, vec![doc], vault_path);

        let body = SearchBody {
            query: "contrat rupture".into(),
            k: 5,
            mode: Mode::Hybrid,
            answer: None,
            reveal: false,
        };
        let token_response = ok(durable_lexical_search(
            &app,
            &vault,
            &body,
            "contrat rupture",
            std::time::Instant::now(),
        ))
        .0;
        assert_eq!(token_response["backend"], "sqlite_fts5");
        assert_eq!(
            token_response["results"][0]["segments"][0]["text"],
            format!("{token} a signé le contrat de rupture brutale")
        );

        let revealed = ok(durable_lexical_search(
            &app,
            &vault,
            &SearchBody {
                reveal: true,
                ..body
            },
            "contrat rupture",
            std::time::Instant::now(),
        ))
        .0;
        assert_eq!(
            revealed["results"][0]["segments"][0]["text"],
            "Jean Dupont a signé le contrat de rupture brutale"
        );
    }

    fn ask_body(budget_usd: Option<f64>) -> AskBody {
        AskBody {
            query: "article 1240 du Code civil".into(),
            k: 6,
            mode: Mode::Hybrid,
            depth: "standard".into(),
            output_type: "sourcedAnswer".into(),
            official_only: false,
            ground_query: true,
            verify_authorities: false,
            reveal: false,
            max_results: None,
            budget_usd,
            linkup_query: None,
            linkup_api_key: None,
        }
    }

    #[test]
    fn ask_budget_rejects_explicit_invalid_values_and_defaults_when_absent() {
        assert_eq!(ask_budget(None).unwrap(), ASK_DEFAULT_BUDGET_USD);
        assert_eq!(ask_budget(Some(0.25)).unwrap(), 0.25);
        for invalid in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = ask_budget(Some(invalid)).unwrap_err();
            assert_eq!(error.0, StatusCode::BAD_REQUEST);
            assert!(error.1.contains("budget_usd"), "{}", error.1);
        }
    }

    #[tokio::test]
    async fn ask_rejects_explicit_invalid_budget_before_opening_the_vault() {
        let dir = tempfile::tempdir().unwrap();
        let doc = test_doc("[PERSON_1] contrat");
        let store = test_store(dir.path(), &doc);
        let app = test_app(store, vec![doc]);
        let error = ask_combined(axum::extract::State(app), Json(ask_body(Some(0.0))))
            .await
            .unwrap_err();
        assert_eq!(error.0, StatusCode::BAD_REQUEST);
        assert!(error.1.contains("budget_usd"), "{}", error.1);
    }
}
