# Linkup SafeSearch development harness

## Mission

Build a local-first PII shield for legal dossiers. The intended order is extraction, detection and redaction, encrypted vault persistence, then analysis and search over sanitized text. Treat `README.md` as the product and CLI reference; `Cargo.toml` is the source of truth for feature flags.

## Start a task

1. Read the user request, `git status --short --branch`, and the relevant part of `README.md`. Preserve work already present in the tree.
2. Locate unfamiliar code through XERJ before opening source files. Use `~/.local/state/xerj/orca-sync-status.json` to find this workspace's `items[].prefix`; fall back to `xerj_status`. Call `xerj_map` once per session, then `xerj_search` with a plain query or `xerj_def` for an exact symbol. Request 3–5 passages and cite the returned `file:line`. Open source only when editing or when the passage is insufficient. Use `rg` for docs/config or when the index has no useful hit. The `org.xerj.orca-sync` watcher owns continuous indexing; do not start a second watcher. If the workspace is absent from XERJ, run `python3 ~/.local/bin/xerj_orca_sync.py` once and retry. Store durable findings under `orca.linkup-safesearch` (this node rejects `:` in namespaces). Keep `XERJ_DISABLE_FEEDBACK=true`.
3. State the smallest observable outcome and the files likely to change. For an ambiguous product or architecture decision, ask focused questions while continuing independent research. For a clear bug or small change, work directly.
4. Implement, run the checks that exercise the changed behavior, inspect the diff, and report the outcome and any unverified path.

RTK compresses shell output automatically. Run commands normally; use `rtk bypass <command>` only when the compressed result hides evidence needed for a decision.

## Project map

| Area | Source |
| --- | --- |
| CLI and feature wiring | `src/main.rs`, `Cargo.toml`, `install.sh` |
| Extraction, detection and redaction | `src/ingest.rs`, `src/detector.rs`, `src/legal.rs` |
| Encrypted token vault and erasure | `src/vault.rs` |
| Corpus search, grounding and optional synthesis | `src/rag.rs`, `src/llm.rs` |
| Legal citation and Linkup client | `src/cite.rs`, `src/linkup.rs` |
| Local HTTP demo and UI | `src/serve.rs`, `ui/index.html` |
| Offline Linkup double and evaluation | `src/mock_linkup.rs`, `src/eval.rs`, `src/experiment.rs` |
| End-to-end and sample data | `tests/e2e.rs`, `examples/` |

## Correctness boundaries

- Raw dossier text and identifying file names may enter extraction and the vault. Persist the encrypted vault before any sanitized output. Keep raw text out of caches, manifests, search indexes, embeddings, logs, traces and agent prompts.
- Run chunking, summarization and embedding only on sanitized text. Pseudonymize queries containing known originals before corpus search. Rehydration belongs at the local display or explicit output boundary.
- Keep dossier-level token identities stable. Erasure leaves tombstones; never reuse an erased token number. Test failures that occur between vault save and output creation.
- Preserve the egress guard on every outbound Linkup or optional LLM path. Send only the minimum public legal reference to Linkup. A citation is verified only with a qualifying official-domain source. A grounded quote proves the quote exists, not that a generated legal claim is correct.
- Use synthetic fixtures for tests and examples. Keep passphrases and API keys in environment variables or the ignored, owner-only `.env` loaded at startup; avoid command-line arguments, committed files and printed output. `LINKUP_SAFESEARCH_PASSPHRASE` is the CLI passphrase channel; `LINKUP_API_KEY` and `NVIDIA_API_KEY` enable their respective hosted services.
- Feature-gated GLiNER, OCR and embedding paths have distinct build and runtime requirements. Report which feature set was exercised. The offline mock and fixed detector fixtures establish wiring, not live model or Linkup quality.

## Skills and work tracking

The project skills live in `.agents/skills/`, shared by Codex and OpenCode. In Codex, invoke a skill as `$skill-id`; in OpenCode, use `@skill-id`. Load only the skill relevant to the task. Skills marked `disable-model-invocation` require an explicit user invocation. The installed set and pinned upstream revision are recorded in `.agents/UPSTREAM.md`.

- Unclear feature or design: ask focused questions and use `domain-modeling` as needed. When explicitly invoked, `grill-with-docs` settles decisions, `to-spec` captures them, `to-tickets` creates independently checkable slices, and `implement` or `implement-spec` executes the plan.
- Bug or performance regression: `diagnosing-bugs`. Test-first change requested: `tdd`. Module boundary or vocabulary change: `codebase-design` or `domain-modeling`.
- Review request: `code-review`. PR description request: `pr`, once a remote and PR exist. Use `research` for external API behavior or standards that require primary sources.
- Local tickets and specs live under `.scratch/`; see `docs/agents/issue-tracker.md`. Triage states are in `docs/agents/triage-labels.md`. Read `docs/agents/domain.md` when naming domain concepts or changing architecture.

## Verification

Choose checks by the changed surface, then record the exact commands and results:

| Change | Checks |
| --- | --- |
| Rust runtime, tests or Cargo feature wiring | `cargo fmt --all -- --check`; `cargo test --locked`; `cargo clippy --locked --all-targets -- -D warnings` |
| GLiNER2, embeddings or OCR | Build/test the specific feature on a machine with its dependencies; run the corresponding model or OCR check when behavior depends on it |
| Detection, redaction, vault or egress | Add a focused regression using synthetic PII; verify no original appears in sanitized output, manifest, log or outbound mock request |
| HTTP or UI | Exercise the changed route or browser flow against the offline mock; check local host/token protections when the route touches sensitive data |
| Agent instructions or skills only | Check Markdown paths, skill frontmatter, and that both agents discover the project skills; no Rust test run is required |

`./install.sh --dry-run` checks installer prerequisites without installing or launching. Avoid a live Linkup request unless the task specifically needs it; use a small budget and inspect what will be sent first.

## Review and handoff

Review changed code for the boundaries above, error paths, stable CLI behavior, tests that prove a user-visible property, and mismatches with `README.md`. Cite concrete file and line evidence for findings. Before finishing, inspect `git diff --check` and `git status --short`; summarize changed behavior, verification, and remaining limitations. Do not claim model quality, OCR, embeddings or live Linkup behavior from mock-only tests.
