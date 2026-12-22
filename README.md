# Linkup SafeSearch

**Local-first PII shield for legal dossiers, with Linkup at the center of the research experience.**
Built on [xberg](https://github.com/xberg-io/xberg) (extraction + GLiNER2 NER + redaction).
One binary, a local browser demo, and a real Linkup integration: local RAG finds the exact,
re-read quotes in your pseudonymized dossier, then **only the clean public question** is sent to
Linkup's live `/search` — optionally grounded with the legal authorities extracted locally.
Optional NVIDIA synthesis receives sanitized passages only when you select it.

> **Linkup is the web half of the product, not an optional demo stub.** The default install builds
> the live API path (`LINKUP_API_KEY` from the ignored `.env`). The offline mock (`--mock-linkup`)
> is hidden and only for tests.

```
dossier/ (pdf, docx, html, csv, eml, xlsx, zip ...)
   │  1 extract        xberg: 100+ formats, MIME sniffing, quality score   (raw text stays in RAM)
   │  2 detect+redact  xberg patterns + French patterns + known parties + GLiNER (optional)
   │  3 vault          dossier-level tokens, AES-256-GCM + scrypt, saved BEFORE any file is written
   │  4 analyze        language · YAKE keywords · extractive summary · chunks · embeddings
   ▼                   — computed on the pseudonymized text only
out/doc-001.md …  +  manifest.json        ──►  safe to hand to an LLM / agent / search index
                                                     │
        rehydrate  ◄── model answer with [PERSON_2] tokens ◄┘
        cite       ──► Linkup /search (official domains only) ──► verified | unverifiable | not_found
        find / forget ──► vault lookups and right-to-erasure
```

## Architecture

```mermaid
flowchart TB
  UI["Browser: React UI (Astryx), 127.0.0.1 only"] -->|"/api + per-run token header"| API
  subgraph srv["linkup-safesearch server (axum, local only)"]
    API["/api · Host check · CSP connect-src self · budget + egress guards"]
    API --> ING["ingest: xberg extract (100+ formats) → detect + redact"]
    ING -->|"sanitized text only"| DB[("SQLite corpus<br/>vault.xpii.sqlite<br/>documents + FTS5 + chunk vectors")]
    ING -->|"originals"| VLT[("vault.xpii<br/>AES-256-GCM token map<br/>saved before any output")]
    DB -->|"startup restore or Build index"| IDX["search index: BM25 + dense e5-base<br/>hybrid RRF, extractive verbatim citations"]
    VLT -->|"pseudonymize queries, rehydrate display"| IDX
    IDX --> LC["Linkup client: egress guard, budget guard,<br/>official-domain filter, cost estimates"]
    IDX --> LLM["optional NVIDIA synthesis<br/>sanitized passages, quote-verified claims"]
  end
  LC -->|"clean public question + public authorities"| LINK["api.linkup.so/v1<br/>search · fetch · research · tasks<br/>extract · rewind · responses · credits"]
  LINK -->|"sources, verified citations"| IDX
```

The same flow without the diagram syntax, as a data path:

```text
dossier files ─► xberg extract ─► detect + redact ─► vault (encrypted, saved first)
                      │
                      ▼  sanitized text only
              SQLite corpus (documents + FTS5 + vectors)
                      │  restore / build
                      ▼
              BM25 + dense index ─► extractive answers, citations
                      │  pseudonymized question + public authorities
                      ▼
              Linkup client (guards) ─► api.linkup.so ─► sources ─► verified quotes
```

## Quick start (real browser demo)

```bash
# macOS or Windows: one interactive installer (Rust, models, API onboarding, build, launch)
python3 install.py            # macOS
py install.py                 # Windows PowerShell
python3 install.py --with-ocr # opt into Tesseract OCR when its native dependencies are available
python3 install.py --dry-run  # print the plan without changing anything
```

### Let an agent install it for you (Claude Code / Codex)

If you have [Claude Code](https://docs.anthropic.com/en/docs/claude-code) or
[OpenAI Codex](https://developers.openai.com/codex/) installed, paste this prompt into the agent
in an empty folder. It installs the whole app from GitHub (real release binary + Astryx React UI
+ models + API onboarding) without you doing anything else:

```text
Install Linkup SafeSearch on this machine from https://github.com/jamon8888/linkup-safesearch.
Do exactly this, in order, and report each step:

1. Detect the OS (macOS or Windows) and the CPU architecture (Intel x86_64 or Apple Silicon arm64).
2. Download the matching RELEASE package from the latest GitHub release
   (https://github.com/jamon8888/linkup-safesearch/releases/latest):
   - macOS Intel:      linkup-safesearch-macos-x86_64.tar.gz
   - macOS Silicon:    linkup-safesearch-macos-aarch64.tar.gz
   - Windows x64:      linkup-safesearch-windows-x86_64.zip
   Verify each archive contains bin/linkup-safesearch(.exe) and ui/react/dist/index.html.
   If no matching package exists, build from source with:
     cargo build --release --locked --features gliner2,embeddings
     cd ui/react && npm ci && npm run build
3. Extract it into a stable folder (e.g. ~/.local/linkup-safesearch on macOS,
   %LOCALAPPDATA%\LinkupSafeSearch on Windows). Make the binary executable.
4. Ask me (hidden input, never echoed) for LINKUP_API_KEY and NVIDIA_API_KEY (optional).
   Write them only to .env next to the binary, with owner-only permissions. Never print them.
5. Download the two local model caches into ~/.linkup-safesearch/models:
   - gliner2-privacy-filter-PII-multi (fastino), files:
     config.json, encoder_config/config.json, tokenizer.json, tokenizer_config.json, model.safetensors
   - intfloat/multilingual-e5-base, files:
     config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, model.safetensors
   Use resumable downloads; verify model.safetensors > 1 GB for both. If they already exist, skip.
6. Verify: run "linkup-safesearch --version" then "linkup-safesearch embed-check".
7. Start the demo: "linkup-safesearch serve --port 7777" (binds 127.0.0.1 only).
   Tell me the URL http://127.0.0.1:7777/ and that the passphrase is entered in the browser.

Constraints: never print API keys, passphrases, or raw dossier text. Do not use the offline
mock. If any step fails, explain precisely which one and why, and stop — do not guess.
```

The interactive installer (`install.py`) does the same thing with a keyboard TUI if you prefer
to drive it yourself.

`install.py` is the canonical cross-platform installer. In a real terminal it opens a
dependency-free keyboard TUI (`↑`/`↓`, `Enter`, `Esc`) for OCR and dependency choices,
then asks for the Linkup and optional NVIDIA keys with hidden input. It writes keys only
to the ignored owner-private `.env`, downloads the real GLiNER2 and `multilingual-e5-base`
caches resumably, builds the optimized release binary, and starts the local demo. Use
`--plain` for classic prompts or CI. The passphrase is requested by the browser and is
not stored by the installer. `install.sh` remains available as the legacy macOS/Linux
shell installer.

The default install is **real end to end**: the local PII detector is
`fastino/gliner2-privacy-filter-PII-multi` (Candle, ~1.2 GB in `~/.linkup-safesearch/models/gliner2-pii`),
search embeddings are `multilingual-e5-base` (XLM-Roberta run locally with Candle, ~1.1 GB in
`~/.linkup-safesearch/models/multilingual-e5-base`), and the
demo calls the live Linkup API using `LINKUP_API_KEY` from the ignored `.env` (or a key pasted in the page).
The CLI loads `.env` from the working directory on startup; keep that file private and outside Git.
`./install.sh --mock` and `serve --mock-linkup` are no longer part of the demo; the hidden `--mock-linkup`
flag remains only for offline tests. NVIDIA's hosted endpoints are [free for prototyping under its Developer
Program](https://docs.api.nvidia.com/nim/docs/run-anywhere); production use has different terms.

The page has six tabs:

- **Workspace**: the combined flow — local RAG over the pseudonymized dossier plus live Linkup `/search`.
  Ask one question; local hybrid retrieval returns verbatim, re-read citations and extracts public legal
  authorities; only the clean public query (optionally grounded with those authorities) is sent to Linkup.
  Choose depth (`flash`/`fast`/`standard`/`deep`), output (`sourcedAnswer`/`searchResults`/`structured`),
  official-domain restriction, budget guard, and optional authority verification. The exact outbound JSON is
  shown, every Linkup source can be opened with `/fetch`, and the egress guard runs before any call.
- **Dossier**: drop several files or a folder (pdf, docx/doc, xlsx/xls/csv, pptx, odt, html, eml, txt, zip...), list the
  known parties, switch detection layers on and off, run. For each document: what xberg extracted
  (MIME, native/ocr/mixed, pages, tables, quality, warnings), a timed pipeline trace, the pseudonymized
  text with every token coloured by the layer that found it, and the entity table (token, category,
  layers, occurrences, ML score, original value behind a blur). A quality panel sums entities per
  layer (with each layer's *unique* contribution), xberg regex hits per category, the ML detector's
  candidates / kept / dropped counts and confidence histogram, and ML-only entities flagged for review.
  On the sample dossier it also scores a gold file (PII leaked, public terms wrongly removed) and can
  run a **layer ablation** (11 configurations) to show what each layer is worth.
- **Search**: a RAG interface over the *pseudonymized* corpus (details below): hybrid keyword + multilingual-embedding
  retrieval, an extractive answer whose every sentence is a numbered, re-verified quote, the cited span highlighted in
  its passage, per-hit lexical/semantic ranks, optional LLM synthesis with verified quotes, a retrieval eval.
- **Vault**: find / erase a person, rehydrate a model answer (unknown tokens stay visible).
- **Citations**: extract legal citations, preview the exact requests, verify through Linkup.
- **Research lab**: questions x arms experiment over `/search` (flash/fast/standard/deep x
  searchResults/sourcedAnswer/structured) and `/research` (S/M/L/XL), with budget guard, official-domain
  filter, `/fetch` grounding check, `/tasks` batch vs concurrent comparison, markdown report; plus an
  API explorer for every documented operation (search, fetch, research, tasks, extract beta, Rewind, Responses, credits).

## Linkup: the live research backend

Everything about the public web research goes through one audited client (`src/linkup.rs`),
base URL `https://api.linkup.so/v1` (override with `LINKUP_BASE_URL`). The demo calls the
**real API by default**; Linkup receives only public legal references, never dossier text.

### The combined flow (Workspace tab)

1. **Local RAG first.** The question is pseudonymized through the vault (`Vault::pseudonymize`,
   longest match first), then hybrid BM25 + dense retrieval runs over sanitized chunks only.
   The extractive answer is made of verbatim, re-verified quotes, each with a citation number.
2. **Public authorities.** `cite::extract` pulls legal references (`article 1240 du Code civil`,
   `L. 442-1 du code de commerce`, …) from the *pseudonymized* passages. Those are public.
3. **Egress guard, then Linkup.** `build_linkup_query` strips every `[TOKEN]`, keeps the public
   question and appends the authorities (once each). `linkup::guard_text` + `guard_json` refuse
   the call if any vault original or token would leave. The exact outbound JSON is previewed in
   the UI before and after the call — **no passage text, no `[TOKEN]`, no original is sent**.
4. **Verification.** Sources come back with titles/snippets/URLs; each can be opened through the
   guarded `/fetch`. Optional `cite::verify_all` checks the local authorities with extra `/search`
   calls restricted to official domains. A grounded quote proves the quote exists — it does not
   prove a generated legal claim is correct.

### Endpoints exposed

The client covers all documented operations, each with request validation, a typed error envelope,
retry rules, and cost accounting:

| Operation | Method / path | Used for |
| --- | --- | --- |
| `search` | `POST /search` | depth `flash/fast/standard/deep` × output `searchResults/sourcedAnswer/structured` |
| `fetch` | `POST /fetch` | open a source and ground a citation; JS rendering, raw HTML/content, images and schema extraction |
| `research` | `POST /research`, `GET /research/{id}`, `GET /research` | S/M/L/XL long-form research |
| `tasks` | `POST /tasks`, `GET /tasks/{id}`, `GET /tasks` | batch vs concurrent comparison; search/fetch/research/extract task types |
| `extract` | `POST /extract`, `GET /extract/{id}`, `GET /extract` | closed beta (expect 403 unless enabled); completed result URLs can be read as NDJSON |
| `rewind` | `POST /rewind/search`, `POST /rewind/fetch` | beta historical search and page revisions with `asOf` |
| `responses` | `POST /responses` | Linkup's OpenAI Responses-compatible proxy |
| `credits` | `GET /credits/balance` | balance before/after a call |

The React UI keeps the key in page memory and sends it per request when entered. If it is left
empty, the server falls back to `LINKUP_API_KEY`; the release also loads an installer-managed
`.env` located next to the binary, even when the binary is launched from another directory.
The Research lab API explorer exposes the raw JSON for every operation, including advanced Search
and Fetch fields not needed by the combined legal workflow. List endpoints accept JSON query
parameters for pagination, filters and sorting; Extract's completed `resultUrl` can be downloaded
as newline-delimited JSON through the client.

### New in v0.2.10

- **List query parameters**: pagination, filters and sorting on `/research`, `/tasks`, `/extract`
  list endpoints, including repeated array parameters, forwarded from the API explorer.
- **Extract**: closed-beta `403` parity, completed `resultUrl` downloaded as newline-delimited JSON,
  and a body-read failure keeps the HTTP status it was given. The offline mock rejects Extract batch
  tasks before charging, matching the direct endpoint.
- **Rewind and Responses**: `POST /rewind/search` and `POST /rewind/fetch` with `asOf` revisions,
  and the OpenAI-compatible `POST /responses` proxy.
- **Cost control**: per-call estimates from the published price table, a budget guard that refuses
  before any network I/O, an invalid `budget_usd` rejected instead of silently defaulted, and URL
  parsing before cost reservation so a bad base URL is never counted as spent.
- **Wider egress guard**: object keys, numbers and booleans are checked alongside string leaves, on
  bodies and on query parameters alike.

### Guardrails and cost control

- **Official-domain restriction** (`include_domains`) defaults to `legifrance.gouv.fr`,
  `courdecassation.fr`, `conseil-etat.fr`, `conseil-constitutionnel.fr`, `eur-lex.europa.eu`,
  `curia.europa.eu`, `hudoc.echr.coe.int`, `cnil.fr`. A citation is verified only from a
  qualifying official-domain source (`cite::host_is_official`).
- **Budget guard**: every call is estimated from the published price table and refused before any
  network I/O once the per-run budget is spent (`Client::with_budget`, default guard on `/ask` is
  $0.50). Costs are *estimates*, not billing data — confirm with `/credits/balance`.
- **No egress elsewhere**: CSP `connect-src 'self'`, `127.0.0.1` bind only, Host check (anti-DNS-
  rebinding), per-run token header on every `/api` call. Raw dossier text never enters a cache,
  manifest, search index, embedding, log, trace or agent prompt.

## Backend map (technical and functional)

| Layer | Implementation | Feature flag | What it guarantees |
| --- | --- | --- | --- |
| **Extraction** | xberg (PDF, DOCX, XLSX, PPTX, ODT, HTML, EML, archives, 100+ formats) | `xberg` features in `Cargo.toml` | MIME/native/OCR/mixed, pages, tables, quality score; raw text stays in RAM |
| **OCR** | Tesseract + Leptonica via xberg | `ocr` | scanned PDFs/images (needs native Tesseract/CMake; off by default) |
| **Detection layers** | xberg deterministic regex, French identifier patterns, known parties, GLiNER2 | `gliner2` | per-entity layer attribution; ML-only entities flagged for review |
| **ML detector** | `fastino/gliner2-privacy-filter-PII-multi` via Candle, 42 labels | `gliner2` | names/ids nobody listed; results fed back as xberg external findings |
| **Embeddings / search** | `multilingual-e5-base` (XLM-Roberta, 768 d) via Candle, E5 `query: `/`passage: ` prefixes | `embeddings` | real dense vectors on CPU, 100+ languages, hybrid RRF with BM25 |
| **Durable corpus** | SQLite next to the vault: sanitized documents, FTS5 lexical index, little-endian `f32` chunk vectors keyed by embedder fingerprint | always | restart-safe corpus and vectors with content-hash, chunk-identity and dimension validation; FTS5 fallback when no index is built |
| **Vault / erasure** | AES-256-GCM + scrypt, tombstones, stable token numbers | always | encrypted token↔original map, saved before any output; erasure never reuses a token |
| **Citation** | regex extract + official-domain verification via Linkup | always | verified / unverifiable / not_found against qualifying sources |
| **Web research** | Linkup client (`/search`, `/fetch`, `/research`, `/tasks`, `/extract`, `/rewind`, `/responses`, `/credits`) | always | egress guard, budget guard, official-domain filter, typed validation |
| **Optional synthesis** | NVIDIA Nemotron (Anthropic/OpenAI formats also parsed) | env `NVIDIA_API_KEY` | quote verification, egress block; sanitized passages only |
| **HTTP demo** | axum, 6 tabs, per-run token, strict CSP | always | local-only browser UI; no cross-site or cross-origin egress |
| **UI** | Astryx React 19 design system (`@astryxdesign/core`, StyleX), built with Vite | npm build | accessible, themeable components for every tab |
| **Offline doubles** | mock Linkup + fixed detector fixture | test only | wiring tests, explicitly labelled — not a claim about live quality |

## CLI

```bash
export LINKUP_SAFESEARCH_PASSPHRASE='at-least-12-characters'      # never as a flag: it shows in `ps`

linkup-safesearch ingest examples/dossier --out out --terms-file examples/parties.txt
linkup-safesearch ingest dossier --regex email,iban --no-french --ner-dir ~/.linkup-safesearch/models/gliner2-pii
linkup-safesearch eval   examples/dossier --gold examples/gold.json --terms-file examples/parties.txt   # exit 4 on any leak
linkup-safesearch cite   out/doc-001.md --dry-run                   # see exactly what would leave the machine
linkup-safesearch cite out/doc-001.md            # verify the citations with LINKUP_API_KEY from .env
linkup-safesearch rehydrate answer.md --strict                      # put the real names back (fails on unknown tokens)
linkup-safesearch find dupont                                       # what does the vault know?
linkup-safesearch forget "marie curie" marie.curie@labo.fr          # dry run; add --yes to erase
linkup-safesearch serve                                             # the real browser demo
linkup-safesearch embed-check                                       # verify the real multilingual embedding model
```

## Detection layers

Every layer feeds one xberg redaction pass; the UI and `--regex/--no-french/--no-ml` switch them independently.

| Layer | What it is | Catches |
|---|---|---|
| xberg regex | xberg's deterministic built-ins, validated (IBAN checksum, Luhn) | email, phone, iban, credit_card, ip_address, date_of_birth (+ ssn, postal_code, swift_bic, off by default) |
| French patterns | regexes in `src/legal.rs` | spaced French phones, NIR, SIREN/SIRET, RG numbers, plates, birth dates |
| Known parties | `--term LABEL=value` | names/companies the lawyer already knows: exact, every occurrence |
| ML (default, 42 labels) | GLiNER2 PII (Candle, `--features gliner2`, on by default; `--features gliner` switches to GLiNER v2.5 ONNX) | names, addresses, ids nobody listed |

xberg reads an *empty* category set as "all defaults" (including SWIFT/BIC), so "regex layer off" is
implemented with a sentinel category; a unit test pins it.

Attribution in the UI is **by value** (xberg only reports the final token): an entity is credited to every layer whose
rule or finding matches that value.

## All 42 model labels

`fastino/gliner2-privacy-filter-PII-multi` is trained on 42 labels. All of them are wired (`src/detector.rs`, table `LABELS`):
person, full_name, first_name, middle_name, last_name, date_of_birth, email, phone_number, address, street_address, city,
state_or_region, postal_code, country, government_id, national_id_number, passport_number, drivers_license_number,
license_number, tax_id, tax_number, bank_account, account_number, routing_number, iban, payment_card, card_number,
card_expiry, card_cvv, username, ip_address, account_id, sensitive_account_id, password, secret, api_key, access_token,
recovery_code, sensitive_date, document_date, expiration_date, transaction_date.

Each label has a **mode**, set in the UI (Dossier > 3 > "Per-label handling", grouped, with bulk buttons) or on the CLI
(`--label city=redact`, repeatable): `redact` (token in the text), `observe` (counted and listed in the UI for this run, left in the
text, never written to the manifest) or `off`. Defaults redact everything except city, state_or_region, country, document_date and
transaction_date, which are `observe` because they are rarely identifying alone and redacting them destroys legal reasoning
("tribunal de commerce de Paris"). Tokens are grouped by family (all name labels -> `[PERSON_n]`, so one person stays one token).
The quality panel shows, per label, candidates / kept / mean score, which labels never fired, and the observed values.

**There is no organization, company or court label in this model.** Company names are covered only by known parties (step 2).

## Search (RAG) over the corpus

Every document you pseudonymize joins the corpus; "Build index" chunks, tokenises and embeds it. Only sanitized text is ever
indexed, so chunks, keyword postings and vectors contain tokens, never originals. A query typed with a real name is mapped to
tokens through the vault first (`Vault::pseudonymize`, longest match first, case-insensitive); "show original values" rehydrates
the display only.

- **Chunks**: sentence-aligned (~800 chars, one sentence of overlap), abbreviation-aware (`Cass. com.`, `art. 1240`, `L. 442-1`),
  extractor-flattened headings split off, every chunk an exact substring of its document with byte/char offsets.
- **Keyword**: BM25 (k1 1.2, b 0.75) on accent-folded, plural-folded terms; pseudonym tokens stay whole so `[PERSON_2]` is searchable.
- **Dense**: real `multilingual-e5-base` (XLM-Roberta, 768 d, 100+ languages) run locally with Candle from
  `~/.linkup-safesearch/models/multilingual-e5-base` (override with `LINKUP_SAFESEARCH_EMBED_MODEL_DIR` or `--embedder path:<dir>`),
  with the `query: ` / `passage: ` prefixes E5 needs. Built by default with `--features embeddings`; `install.sh` downloads the
  files. `linkup-safesearch embed-check` loads the model and checks with real vectors that a French question lands closer to an
  English answer than to unrelated text.
- **Without** the feature the index uses a spelling-only hashing embedder, and the page says so (it will not find an English
  passage for a French question). If the model fails to load, the index still builds keyword-only and shows the error.
- **Hybrid**: reciprocal-rank fusion (k 60) of the top 50 of each. Each hit shows its keyword rank, semantic rank and cosine; a hit
  with no keyword match is labelled "semantic-only". The only cut-off is cosine <= 0.
- **Answer**: *extractive*. The best sentences of the best chunks, in document order, each cited as `[n]` with
  `(document, char start, char end)`. The page re-reads the document at that span and shows `re-read ✓`; headings are never answers.
  Nothing is generated, so nothing can be invented; the selection is a ranking, not understanding.
- **Optional LLM synthesis** (chosen per query): with `NVIDIA_API_KEY`, the default is
  [`nvidia/nemotron-3.5-lightning-30b-a3b`](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3-5-lightning-30b-a3b-infer)
  at `https://integrate.api.nvidia.com/v1/chat/completions`. The client sends `stream: false` and
  `reasoning_budget: 0` so this endpoint returns JSON in the answer content. For a different provider,
  set `LINKUP_SAFESEARCH_LLM_FORMAT` (`nvidia`, `anthropic`, or `openai`), `LINKUP_SAFESEARCH_LLM_URL`,
  `LINKUP_SAFESEARCH_LLM_MODEL`, and `LINKUP_SAFESEARCH_LLM_KEY`. The top 5 sanitized passages
  are sent (egress guard: refused if any original value is in them; the UI shows the endpoint). The model must return claims with
  verbatim quotes; each quote is located word for word in the corpus. A claim is "grounded" only if it has quotes and all of them
  are found; the rest are shown as NOT grounded. This proves the quotes are real, **not** that the claim follows from them.
- **Authorities**: "Verify the authorities in these passages with Linkup" sends only the legal references found in the cited passages.
- **Retrieval check**: nine labelled queries (FR, EN, ES, cross-language, one with a real name) against the sample corpus
  (`examples/rag-gold.json`): hit@1 / hit@3 / MRR for hybrid, keyword and semantic.

### Persistent corpus storage

The local server keeps the sanitized corpus in a SQLite database next to the vault (`vault.xpii.sqlite` for the default
`vault.xpii`; the full vault filename is retained so distinct vaults never share a corpus). `CorpusStore` opens it at startup and reloads documents after a restart. SQLite FTS5 stores only
pseudonymized text; file names are replaced by opaque `[DOC_…]` source tokens, and repeated ingestion of the same
sanitized document is idempotent. The encrypted vault remains the only place where originals are stored.

**SQLite vector search.** The database also stores little-endian `f32` chunk vectors in
`corpus_chunk_vectors`, keyed by a stable embedder configuration fingerprint (not the display model
name), the dimension and a SHA-256 hash of the sanitized document text:

- **Durable key**: the fingerprint covers the concept lexicon contents and, for Candle, the local
  model artifact identity, so vectors from a different coordinate system are never accepted. It is
  cached once per process and only cached while the artifact set is complete.
- **Startup restore**: after **Build index**, a restart reloads matching vectors into the BM25 and
  dense index without re-running inference, so lexical, hybrid and semantic queries, extractive
  citations and optional LLM synthesis keep working across restarts.
- **Integrity on load**: document content hashes, chunk identities, dimensions and finiteness are
  verified per load, each distinct document validated once. Stale, incomplete or incompatible
  vectors are rejected and the Search tab falls back to the durable FTS5 index until **Build index**
  runs again; the status endpoint reports the restore state and diagnostic.
- **One build at a time**: corpus clearing and index building hold the same lock, and a build whose
  corpus generation changed while queued is discarded instead of publishing a stale index.
- **Rebuild-safe**: a build replaces the stored vectors for its model, so old chunk identities from
  a previous chunking never survive to break restoration.
- **Honest limits**: this is not an ANN index and does not use `sqlite-vec`; retrieval is the
  in-memory BM25/dense index over restored vectors, with FTS5 as the durable lexical fallback.

## Design decisions (each one fixes something that bites in practice)

| Decision | Why |
|---|---|
| Redact **then** chunk/embed/summarize | An embedding of raw text encodes the PII you removed. |
| `use_cache: false` | xberg's disk cache would persist raw, un-redacted extraction results. |
| Re-allocate tokens at **dossier** level | xberg numbers tokens per pass: two documents would each hold a different `[PERSON_1]`. |
| Vault saved **before** the sanitized file is written | Invariant: no output file exists whose tokens are missing from the on-disk vault. |
| File names go through the vault (`doc-001`) | `Contrat_Dupont.pdf` is PII. Error messages are scrubbed of paths too. |
| `forget` leaves **tombstones** | A forgotten token number must never be reassigned, or old files would rehydrate to the wrong person. |
| Known parties (`--term`) on top of GLiNER | The lawyer always knows the parties: 100% recall on the names that matter, whatever the model does. |
| BIC/SWIFT not redacted | The pattern matches any 8-letter capital word (`SERVICES`) and identifies a bank, not a person. |
| Public references are **not** redacted | The reasoning needs them and `cite` verifies them. |
| `cite` sends only the citation, behind an **egress guard** | The guard refuses any outbound text containing a vault token or an original value. |
| "verified" requires an **official-domain URL** | A model's "yes, it exists" is not evidence. No official source → `unverifiable`. |

## What was verified, and what was not

Verified in the build sandbox (`cargo test`: 100+ tests, `cargo clippy` clean; release build through
`install.sh`; the server driven in headless Chrome):

- extraction of txt, html, csv, docx, **xlsx** and **text PDF** (uploaded together through the page);
- French patterns, known parties, xberg regex layer, layer toggles, no original value in any output file or manifest;
- per-entity layer attribution, pipeline trace, gold evaluation (sample dossier: 17/17 planted values removed, 0/8 public
  terms lost with all layers; 13/17 without known parties; `SWIFT/BIC` on wrongly removes "SERVICES");
- lossless rehydration, encrypted vault, erasure with tombstones, citation extraction, egress guard (also on the API explorer
  and on experiment questions), host/token checks on the local server (no token or wrong Host: 403);
- the whole Linkup client (all endpoints, validation, error envelope, retry rules, budget guard, throttle), the
  experiment harness and the UI, **against the offline mock**;
- the SQLite corpus and vector persistence: idempotent upserts, restart reload, content-hash and
  dimension validation on load, stale-vector rejection, clear/build serialization, and the durable
  FTS5 lexical fallback with `reveal` applied to its snippets.

**Not verified:**

- **Live Linkup search.** The supplied key returned HTTP 200 from `/credits/balance` and a one-result
  `/search` call for a public GDPR reference on 20 December 2026; that result came from `eur-lex.europa.eu`.
  Citation verification and research have not been run against the live service. The client follows the public documentation
  (read December 2026) and is tested against a mock written from the same documentation, so a shared misreading
  would pass both. First real search: use `--budget` small, check `/credits/balance` before and after (the report shows the
  measured difference next to the estimate). Costs in reports are the published price table, not billing data.
  `/extract` is closed beta: expect 403 unless enabled. The mock's latencies, sources and answers say nothing about Linkup.
- **GLiNER / GLiNER2 inference.** The sandbox cannot download model weights or the ONNX runtime. The GLiNER2 (Candle) path builds with `--features gliner2` and its filtering is unit-tested; the ONNX path was
  type-checked only. Neither ever ran a model: until you run it, treat ML as unproven. The
  `fastino/gliner2-privacy-filter-PII-multi` card itself reports low precision on its benchmark and synthetic training
  data: use the layer ablation and gold file on **your** documents, and keep known parties as the safety net.
- **OCR.** Built behind `--features ocr` but not compiled here (the Tesseract/Leptonica source download is blocked).
  Without the feature a PNG fails with a clear message and a scanned PDF yields no text (the UI says so).
- **Embedding models.** `multilingual-e5-base` now runs locally through Candle (XLM-Roberta, 768 dimensions); `embed-check`
  has been run successfully on this Mac with a real vector (French question vs English answer: 0.857; unrelated text: 0.727).
  This is a smoke check, not a quality benchmark: corpus-specific retrieval quality still needs evaluation on your documents.
  The reranker xberg offers (`bge-reranker-v2-m3`) is not wired. The hand-written concept lexicon remains a clearly labelled
  TEST DOUBLE used only for offline pipeline tests.
- **LLM synthesis** is tested against a mock endpoint (Anthropic, OpenAI and NVIDIA formats, quote verification, egress block).
  A synthetic JSON prompt returned successfully from NVIDIA's live Nemotron endpoint on 20 December 2026;
  full dossier synthesis and legal answer quality have not been measured against that model.
- **The 42 labels on the real model.** The mapping, modes, filters, stats and UI are tested with a fixed-detection test double
  (`--ner-fixture examples/ner-fixture.json`, labelled in the UI); the model has never run here, so which labels it actually fires,
  and how well, is unknown until you run it on your documents (the per-label table is there for that).

## Known limits

- Variants of a name (`M. Dupont`, `Jean D.`) get their own tokens unless you list them as terms.
- `forget` erases what you name. A person is several vault entries (name, email, phone, IBAN);
  linked identifiers are not discovered for you, so always read the dry run.
- Tokens inside sanitized text are plain `[CATEGORY_N]`; a source document that already contains
  such a literal would be confused with a token.
- xberg may allocate a token for a match that overlaps a longer one and is then dropped (a stray
  `[PERSON_1]="Dupont"` in the vault). Harmless, but the numbering has gaps.
- The gold file is a small synthetic benchmark: it detects regressions and compares layers, it does not estimate accuracy on real dossiers.
- Language detection on tiny tables is noisy (a two-row xlsx was tagged `afr`).
- Address, street and company names are only caught by known parties or the ML layer; the ML model has no organization label.
- Search keeps the corpus in memory (rebuild after a restart), does exact-scan cosine (fine for a dossier, not for millions of chunks), and has no reranker.
- Sequential ingestion; fine for a dossier, not tuned for thousands of files.
