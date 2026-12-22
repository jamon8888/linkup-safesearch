use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use linkup_safesearch::detector::Detector;
use linkup_safesearch::{cite, ingest, legal, linkup, serve, vault::Vault};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(
    name = "linkup-safesearch",
    version,
    about = "Local-first PII shield for legal dossiers (xberg + GLiNER)"
)]
struct Cli {
    /// Vault passphrase (>= 12 chars). Prefer the environment variable: flags show up in `ps`.
    #[arg(
        long,
        env = "LINKUP_SAFESEARCH_PASSPHRASE",
        hide_env_values = true,
        global = true
    )]
    passphrase: Option<String>,

    /// Encrypted vault holding token <-> original mappings.
    #[arg(long, default_value = "vault.xpii", global = true)]
    vault: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Args, Clone)]
struct DetectionArgs {
    /// Directory with the GLiNER2 PII model (tokenizer.json, config.json, model.safetensors).
    /// Needs a build with `--features gliner2`. Default: ~/.linkup-safesearch/models/gliner2-pii if present.
    #[arg(long, env = "LINKUP_SAFESEARCH_NER_DIR")]
    ner_dir: Option<PathBuf>,
    /// Optional LoRA adapter directory for the GLiNER2 model.
    #[arg(long, env = "LINKUP_SAFESEARCH_LORA_DIR")]
    lora_dir: Option<PathBuf>,
    /// xberg's deterministic regex categories, comma separated (`none` to switch the layer off).
    /// Available: email, phone, iban, credit_card, ip_address, date_of_birth, ssn, postal_code, swift_bic.
    #[arg(
        long,
        default_value = "email,phone,iban,credit_card,ip_address,date_of_birth"
    )]
    regex: String,
    /// Switch the French identifier patterns off (phones, NIR, SIRET, RG numbers, plates).
    #[arg(long)]
    no_french: bool,
    /// Switch the ML detector off even if a model is available.
    #[arg(long)]
    no_ml: bool,
    /// Per-label handling of the ML model's 42 labels: `--label city=redact`, `--label iban=off`.
    /// Modes: redact | observe (count and show, leave in the text) | off. Repeatable.
    /// Defaults redact everything except city, state_or_region, country, document_date, transaction_date.
    #[arg(long = "label", value_name = "LABEL=MODE")]
    labels: Vec<String>,
    /// Use a fixed list of detections instead of a model (JSON `[{label,text,score}]`). A TEST DOUBLE
    /// for exercising the ML code paths and UI without a model; the UI says so.
    #[arg(long, hide = true)]
    ner_fixture: Option<PathBuf>,
    /// Tesseract languages for OCR (build with `--features ocr`).
    #[arg(long, default_value = "fra,eng")]
    ocr_lang: String,
}

impl DetectionArgs {
    fn layers(&self) -> Result<legal::Layers> {
        let xberg_regex = match self.regex.trim() {
            "none" | "" => Default::default(),
            list => list
                .split(',')
                .map(|l| l.trim().to_string())
                .map(|l| {
                    if legal::XBERG_REGEX_CATEGORIES
                        .iter()
                        .any(|(known, _)| *known == l)
                    {
                        Ok(l)
                    } else {
                        bail!("--regex: unknown category {l:?}")
                    }
                })
                .collect::<Result<_>>()?,
        };
        let mut overrides = serde_json::Map::new();
        for item in &self.labels {
            let Some((label, mode)) = item.split_once('=') else {
                bail!("--label {item:?}: expected LABEL=MODE")
            };
            overrides.insert(
                label.trim().to_string(),
                serde_json::Value::String(mode.trim().to_string()),
            );
        }
        let labels = linkup_safesearch::detector::LabelPolicy::from_json(
            &serde_json::Value::Object(overrides),
        )
        .map_err(|e| anyhow::anyhow!("--label: {e}"))?;
        Ok(legal::Layers {
            xberg_regex,
            french: !self.no_french,
            parties: true,
            ml: !self.no_ml,
            labels,
        })
    }

    fn ocr_languages(&self) -> Vec<String> {
        self.ocr_lang
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// The ML detector, when a model directory is given or installed in the default location.
    fn detector(&self) -> Result<Option<Arc<Detector>>> {
        if self.no_ml {
            return Ok(None);
        }
        if let Some(fixture) = &self.ner_fixture {
            return Ok(Some(Arc::new(Detector::from_fixture(fixture)?)));
        }
        let default_dir = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".linkup-safesearch/models/gliner2-pii"));
        let dir = match (&self.ner_dir, default_dir) {
            (Some(d), _) => d.clone(),
            (None, Some(d)) if d.join("model.safetensors").exists() => d,
            _ => return Ok(None),
        };
        let detector = Detector::load_gliner2(&dir, self.lora_dir.as_deref())
            .with_context(|| format!("loading the GLiNER2 model from {}", dir.display()))?;
        Ok(Some(Arc::new(detector)))
    }
}

#[derive(Subcommand)]
enum Command {
    /// Local browser demo: upload files, see what was detected and by which layer, verify citations.
    Serve {
        #[arg(long, default_value_t = 7777)]
        port: u16,
        /// Do not open the browser.
        #[arg(long)]
        no_open: bool,
        /// Dev/test only: serve an offline MOCK of the Linkup API (synthetic answers).
        #[arg(long, hide = true)]
        mock_linkup: bool,
        /// Linkup base URL (default https://api.linkup.so/v1).
        #[arg(long, env = "LINKUP_BASE_URL")]
        linkup_base_url: Option<String>,
        #[arg(long, env = "LINKUP_API_KEY", hide_env_values = true)]
        linkup_api_key: Option<String>,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
        #[arg(long, default_value_t = 512)]
        chunk_chars: usize,
        /// Embedding model for search: `multilingual` (real multilingual-e5-base through Candle;
        /// needs `--features embeddings`), `path:<dir>` for a local model directory, `hash` for the
        /// offline spelling-only fallback, or (tests) `concepts:<file.json>`. Default: `multilingual`
        /// when built in, else `hash`.
        #[arg(long, env = "LINKUP_SAFESEARCH_EMBEDDER")]
        embedder: Option<String>,
        #[command(flatten)]
        detection: DetectionArgs,
    },
    /// Load the search embedding model and check, with real vectors, that a French question lands closer to
    /// an English passage that answers it than to an unrelated one. Warms the model cache.
    EmbedCheck {
        #[arg(long, env = "LINKUP_SAFESEARCH_EMBEDDER")]
        embedder: Option<String>,
    },
    /// Measure detection quality: run a dossier through the pipeline and compare with a gold file
    /// ({"pii": [...values that must vanish], "keep": [...terms that must survive]}).
    Eval {
        inputs: Vec<PathBuf>,
        #[arg(long)]
        gold: PathBuf,
        #[arg(long)]
        terms_file: Option<PathBuf>,
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
        #[command(flatten)]
        detection: DetectionArgs,
    },
    /// Extract, detect PII, pseudonymize, analyze. Writes <out>/doc-NNN.md + manifest.json.
    Ingest {
        /// Files or directories (any format xberg supports).
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        #[arg(long, default_value = "out")]
        out: PathBuf,
        /// GLiNER model alias (gliner_small-v2.5 | gliner_medium-v2.5 | gliner_large-v2.5). Needs --features gliner.
        #[arg(long)]
        ner_model: Option<String>,
        /// Minimum detector confidence.
        #[arg(long, default_value_t = 0.5)]
        min_score: f32,
        #[arg(long, default_value_t = 512)]
        chunk_chars: usize,
        /// Known value to hide, as LABEL=value (repeatable): --term PERSON="Jean Dupont"
        #[arg(long = "term")]
        terms: Vec<String>,
        /// File with one LABEL=value per line (# comments allowed). Keep it out of the dossier.
        #[arg(long)]
        terms_file: Option<PathBuf>,
        #[command(flatten)]
        detection: DetectionArgs,
    },
    /// Put the original values back into text containing tokens (e.g. a model's answer).
    Rehydrate {
        /// File to rehydrate, or - for stdin.
        file: String,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Fail if the text contains tokens the vault does not know.
        #[arg(long)]
        strict: bool,
    },
    /// Look a person/value/token up in the vault.
    Find { query: String },
    /// Right to erasure: remove every mapping matching any query (dry run unless --yes).
    /// A person is several vault entries (name, email, phone, IBAN...): pass every identifier,
    /// e.g. `forget "marie curie" marie.curie@labo.fr`, and check the dry run first.
    Forget {
        #[arg(required = true)]
        queries: Vec<String>,
        #[arg(long)]
        yes: bool,
    },
    /// Verify the legal citations of a (sanitized) file against official sources via Linkup.
    Cite {
        file: PathBuf,
        /// Print the requests that would be sent and exit.
        #[arg(long)]
        dry_run: bool,
        #[arg(long, default_value = "citations.json")]
        out: PathBuf,
        #[arg(long, default_value_t = 4)]
        concurrency: usize,
        #[arg(long, env = "LINKUP_API_KEY", hide_env_values = true)]
        linkup_api_key: Option<String>,
        #[arg(long, env = "LINKUP_BASE_URL")]
        linkup_base_url: Option<String>,
    },
}

fn default_vault(cli: &Cli) -> PathBuf {
    if cli.vault.as_os_str() != "vault.xpii" {
        return cli.vault.clone();
    }
    // `serve` keeps its vault out of the working directory by default.
    std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".linkup-safesearch/vault.xpii"))
        .unwrap_or_else(|| cli.vault.clone())
}

fn passphrase(cli: &Cli) -> Result<String> {
    cli.passphrase
        .clone()
        .context("set LINKUP_SAFESEARCH_PASSPHRASE (>= 12 characters)")
}

/// Document parsers (PDF, Office) recurse deeply on hostile or large files. Tokio's default worker
/// stack is 2 MiB; a PDF in a debug build overflowed it and aborted the whole server. 32 MiB costs
/// virtual address space only.
fn main() -> Result<()> {
    // Load a developer's cwd `.env`, then also the installer-managed `.env` next to
    // the release binary. `dotenvy` does not overwrite an already exported value,
    // so explicit environment variables keep precedence in both launch modes.
    let _ = dotenvy::dotenv();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let _ = dotenvy::from_path(dir.join(".env"));
    }
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(32 * 1024 * 1024)
        .build()?
        .block_on(run())
}

async fn run() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Command::Ingest {
            inputs,
            out,
            ner_model,
            min_score,
            chunk_chars,
            terms,
            terms_file,
            detection,
        } => {
            let pass = passphrase(&cli)?;
            linkup_safesearch::vault::check_passphrase(&pass)?;
            #[cfg(not(feature = "gliner"))]
            if ner_model.is_some() {
                bail!("--ner-model needs a build with `--features gliner`");
            }
            let mut parsed = terms
                .iter()
                .map(|t| legal::Term::parse(t))
                .collect::<Result<Vec<_>>>()?;
            if let Some(path) = terms_file {
                let content = std::fs::read_to_string(path)
                    .with_context(|| format!("reading {}", path.display()))?;
                parsed.extend(legal::Term::parse_file(&content)?);
            }
            let manifest = ingest::run(&ingest::IngestOptions {
                inputs: inputs.clone(),
                out_dir: out.clone(),
                vault_path: cli.vault.clone(),
                passphrase: pass,
                ner_model: ner_model.clone(),
                min_score: *min_score,
                chunk_chars: *chunk_chars,
                terms: parsed,
                detector: detection.detector()?,
                layers: detection.layers()?,
                ocr_languages: detection.ocr_languages(),
            })
            .await?;
            for d in &manifest.documents {
                let pii: usize = d.pii.values().sum();
                println!(
                    "{}  {:<28} {} pii, {} chunks, langs {:?}, {} citation(s)",
                    d.id,
                    d.mime_type,
                    pii,
                    d.chunks,
                    d.languages,
                    d.citations.len()
                );
                let method = d
                    .extraction
                    .as_ref()
                    .map(|e| e.method.as_str())
                    .unwrap_or("?");
                println!("      extraction: {method}; layers: {:?}", d.layer_counts);
            }
            for f in &manifest.failures {
                eprintln!("{}  FAILED: {}", f.id, f.error);
            }
            println!(
                "-> {}/ (manifest.json, doc-*.md), vault {}",
                out.display(),
                cli.vault.display()
            );
            if !manifest.failures.is_empty() {
                std::process::exit(2);
            }
        }
        Command::Serve {
            port,
            no_open,
            mock_linkup,
            linkup_base_url,
            linkup_api_key,
            min_score,
            chunk_chars,
            embedder,
            detection,
        } => {
            let detector = detection.detector()?;
            match &detector {
                Some(d) => println!("ML detector: {}", d.name()),
                None => println!("ML detector: none (deterministic layers + known parties only)"),
            }
            let embedder = match embedder.as_deref() {
                Some(spec) => linkup_safesearch::rag::Embedder::from_spec(spec)?,
                None if cfg!(feature = "embeddings") => {
                    linkup_safesearch::rag::Embedder::from_spec(
                        linkup_safesearch::rag::DEFAULT_PRESET,
                    )?
                }
                None => linkup_safesearch::rag::Embedder::hashing(),
            };
            let info = embedder.info();
            println!(
                "search embedder: {} ({}); multilingual: {}, semantic: {}",
                info.kind, info.model, info.multilingual, info.semantic
            );
            let llm = linkup_safesearch::llm::LlmConfig::from_env();
            if let Some(l) = &llm {
                println!(
                    "answer model available on request: {} ({}), only sanitized passages are sent, only when you pick it",
                    l.model,
                    l.endpoint()
                );
            }
            serve::serve(serve::ServeOptions {
                embedder: Some(Arc::new(embedder)),
                llm,
                port: *port,
                vault_path: default_vault(&cli),
                open: !*no_open,
                detector,
                linkup_key: linkup_api_key.clone(),
                chunk_chars: *chunk_chars,
                min_score: *min_score,
                passphrase: cli.passphrase.clone(),
                linkup_base_url: linkup_base_url.clone(),
                mock_linkup: *mock_linkup,
                ocr_languages: detection.ocr_languages(),
            })
            .await?;
        }
        Command::EmbedCheck { embedder } => {
            use linkup_safesearch::rag::{Embedder, Role};
            let spec = embedder
                .as_deref()
                .unwrap_or(if cfg!(feature = "embeddings") {
                    linkup_safesearch::rag::DEFAULT_PRESET
                } else {
                    "hash"
                });
            let e = Embedder::from_spec(spec)?;
            let info = e.info();
            println!(
                "embedder: {} ({}); declared multilingual: {}, semantic: {}",
                info.kind, info.model, info.multilingual, info.semantic
            );
            let started = std::time::Instant::now();
            let q = e.embed(&["Quel est le délai pour notifier une violation de données personnelles à l'autorité ?".to_string()], Role::Query).await?;
            let docs = [
                "A controller must notify a personal data breach to the supervisory authority within 72 hours after becoming aware of it.",
                "The recipe needs two eggs, a cup of flour and a pinch of salt; bake for twenty minutes.",
            ];
            let d = e.embed(&docs.map(String::from), Role::Passage).await?;
            let cos = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
            let (rel, unrel) = (cos(&q[0], &d[0]), cos(&q[0], &d[1]));
            println!(
                "dims {}; FR question vs EN answer: {rel:.3}; vs unrelated EN text: {unrel:.3}; {:?}",
                q[0].len(),
                started.elapsed()
            );
            if rel > unrel + 0.02 && info.multilingual {
                println!(
                    "PASS: the model ranks the English answer above the unrelated text for a French question."
                );
            } else if info.multilingual {
                bail!(
                    "FAIL: a multilingual model should rank the English answer above the unrelated text"
                );
            } else {
                println!(
                    "NOTE: this embedder is not multilingual; the cross-language check does not apply."
                );
            }
        }
        Command::Eval {
            inputs,
            gold,
            terms_file,
            min_score,
            detection,
        } => {
            let gold: linkup_safesearch::eval::Gold =
                serde_json::from_str(&std::fs::read_to_string(gold)?).context("gold file")?;
            let terms = match terms_file {
                Some(path) => legal::Term::parse_file(&std::fs::read_to_string(path)?)?,
                None => Vec::new(),
            };
            let tmp = tempfile::tempdir()?;
            let manifest = ingest::run(&ingest::IngestOptions {
                inputs: inputs.clone(),
                out_dir: tmp.path().join("out"),
                vault_path: tmp.path().join("throwaway.xpii"),
                passphrase: "throwaway-eval-passphrase".into(),
                ner_model: None,
                min_score: *min_score,
                chunk_chars: 512,
                terms,
                detector: detection.detector()?,
                layers: detection.layers()?,
                ocr_languages: detection.ocr_languages(),
            })
            .await?;
            let outs: Vec<&str> = manifest
                .documents
                .iter()
                .map(|d| d.sanitized.as_str())
                .collect();
            let r = linkup_safesearch::eval::evaluate(&gold, &outs);
            println!("{}", serde_json::to_string_pretty(&r)?);
            if !r.leaked.is_empty() {
                std::process::exit(4);
            }
        }
        Command::Rehydrate { file, out, strict } => {
            let vault = Vault::open_existing(&cli.vault, &passphrase(&cli)?)?;
            let mut text = String::new();
            if file == "-" {
                std::io::stdin().read_to_string(&mut text)?;
            } else {
                text = std::fs::read_to_string(file).with_context(|| format!("reading {file}"))?;
            }
            let (restored, stats) = vault.rehydrate(&text);
            eprintln!(
                "{} token(s) restored, {} unknown",
                stats.restored,
                stats.unknown_tokens.len()
            );
            if *strict && !stats.unknown_tokens.is_empty() {
                bail!("unknown tokens: {}", stats.unknown_tokens.join(", "));
            }
            match out {
                Some(path) => std::fs::write(path, restored)?,
                None => std::io::stdout().write_all(restored.as_bytes())?,
            }
        }
        Command::Find { query } => {
            let vault = Vault::open_existing(&cli.vault, &passphrase(&cli)?)?;
            let found = vault.find(query);
            if found.is_empty() {
                println!("no match");
            }
            for m in found {
                println!(
                    "{:<18} {:<14} {}",
                    m.token,
                    m.category.unwrap_or_default(),
                    m.original
                );
            }
        }
        Command::Forget { queries, yes } => {
            let pass = passphrase(&cli)?;
            let mut vault = Vault::open_existing(&cli.vault, &pass)?;
            let mut matches = Vec::new();
            for q in queries {
                for m in vault.find(q) {
                    if !matches
                        .iter()
                        .any(|seen: &xberg::text::redaction::SubjectMatch| seen.token == m.token)
                    {
                        matches.push(m);
                    }
                }
            }
            if matches.is_empty() {
                println!("no match");
                return Ok(());
            }
            for m in &matches {
                println!("{:<18} {}", m.token, m.original);
            }
            if !*yes {
                println!(
                    "dry run: {} mapping(s) would be erased; re-run with --yes",
                    matches.len()
                );
                return Ok(());
            }
            let removed: usize = queries.iter().map(|q| vault.forget(q).len()).sum();
            vault.save(&cli.vault, &pass)?;
            println!(
                "erased {removed} mapping(s); sanitized files keep their (now unresolvable) tokens"
            );
        }
        Command::Cite {
            file,
            dry_run,
            out,
            concurrency,
            linkup_api_key,
            linkup_base_url,
        } => {
            let text = std::fs::read_to_string(file)
                .with_context(|| format!("reading {}", file.display()))?;
            let citations = cite::extract(&text);
            if citations.is_empty() {
                println!("no legal citation found");
                return Ok(());
            }
            if *dry_run {
                for c in &citations {
                    println!("{}", serde_json::to_string_pretty(&cite::build_request(c))?);
                }
                println!(
                    "{} request(s) would be sent to {}",
                    citations.len(),
                    cite::LINKUP_ENDPOINT
                );
                return Ok(());
            }
            let key = linkup_api_key.clone().context("set LINKUP_API_KEY")?;
            // The egress guard is only as good as the vault it knows about; use it when available.
            let vault = match &cli.passphrase {
                Some(p) if cli.vault.exists() => Some(Vault::open_existing(&cli.vault, p)?),
                _ => None,
            };
            let client = linkup::Client::new(&key, linkup_base_url.as_deref())?;
            let reports =
                cite::verify_all(citations, &client, vault.as_ref(), *concurrency).await?;
            for r in &reports {
                println!(
                    "{:<13} {:<10} {}",
                    format!("{:?}", r.verdict),
                    r.status.as_deref().unwrap_or("-"),
                    r.citation.text
                );
                if r.verdict == cite::Verdict::Error {
                    println!(
                        "{:<24}{}",
                        "",
                        r.evidence.as_deref().unwrap_or("request failed")
                    );
                }
            }
            let ok = reports
                .iter()
                .filter(|r| r.verdict == cite::Verdict::Verified)
                .count();
            println!(
                "{ok}/{} verified; report -> {}",
                reports.len(),
                out.display()
            );
            if ok != reports.len() {
                std::process::exit(3);
            }
            std::fs::write(out, serde_json::to_string_pretty(&reports)?)?;
        }
    }
    Ok(())
}
