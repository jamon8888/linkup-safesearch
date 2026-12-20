#!/usr/bin/env bash
# lexshield installer: builds from source, installs one binary, opens the browser demo.
#
#   ./install.sh                       build + install to ~/.local/bin + launch the demo
#   ./install.sh --with-gliner2        also build the GLiNER2 detector and download the model (~1.2 GB)
#   ./install.sh --with-embeddings     also build multilingual search embeddings (multilingual-e5-base through ONNX Runtime; ~1 GB download on first use)
#   ./install.sh --with-ocr            also build OCR (needs cmake + a C++ compiler; scanned PDFs/images)
#   ./install.sh --mock                launch the demo against an offline MOCK of the Linkup API
#   ./install.sh --yes                 never ask (installs Rust via rustup if missing)
#   ./install.sh --prefix DIR          install to DIR/bin (default ~/.local)
#   ./install.sh --no-launch           build and install only
#   ./install.sh --dry-run             check prerequisites and print the plan, change nothing
#
# Nothing is sent anywhere by the app itself. This script talks to the network only to fetch Rust
# (if you accept), crates, and (with --with-gliner2) the model files from huggingface.co.
set -euo pipefail

MIN_RUST="1.92"
PREFIX="${HOME}/.local"
YES=0 GLINER2=0 EMBED=0 OCR=0 LAUNCH=1 MOCK=0 DRY=0
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${LEXSHIELD_NER_DIR:-$HOME/.lexshield/models/gliner2-pii}"
MODEL_REPO="https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi/resolve/main"
MODEL_FILES=(config.json encoder_config/config.json tokenizer.json tokenizer_config.json model.safetensors)

say()  { printf '\033[1m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) [ $# -ge 2 ] || die "--prefix needs a directory"; PREFIX="$2"; shift ;;
    --yes|-y) YES=1 ;;
    --with-gliner2) GLINER2=1 ;;
    --with-embeddings) EMBED=1 ;;
    --with-ocr) OCR=1 ;;
    --mock) MOCK=1 ;;
    --no-launch) LAUNCH=0 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
  shift
done

# ---- platform -------------------------------------------------------------
case "$(uname -s)" in
  Linux|Darwin) ;;
  MINGW*|MSYS*|CYGWIN*) die "Windows: run this script inside WSL2 (Ubuntu), not in Git Bash." ;;
  *) die "unsupported OS: $(uname -s)" ;;
esac
[ -f "$SRC/Cargo.toml" ] || die "run install.sh from the lexshield source directory (no Cargo.toml in $SRC)"

# ---- prerequisites ----------------------------------------------------------
need() { command -v "$1" >/dev/null 2>&1; }
need cc || need gcc || need clang || die "no C compiler found. Debian/Ubuntu: sudo apt install build-essential   macOS: xcode-select --install"
need curl || die "curl is required"
if [ "$OCR" = 1 ]; then
  need cmake || die "--with-ocr needs cmake (sudo apt install cmake / brew install cmake)"
  need g++ || need clang++ || die "--with-ocr needs a C++ compiler"
fi

version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }
rust_version() { rustc --version 2>/dev/null | awk '{print $2}'; }

have_rust=0
if need cargo && need rustc; then
  RV="$(rust_version)"
  if version_ge "$RV" "$MIN_RUST"; then have_rust=1; say "Rust $RV (>= $MIN_RUST)"; else warn "Rust $RV is older than $MIN_RUST"; fi
fi

FEATURES=()
[ "$GLINER2" = 1 ] && FEATURES+=(gliner2)
[ "$EMBED" = 1 ] && FEATURES+=(embeddings)
[ "$OCR" = 1 ] && FEATURES+=(ocr)
FEATURE_ARG=()
if [ ${#FEATURES[@]} -gt 0 ]; then FEATURE_ARG=(--features "$(IFS=,; echo "${FEATURES[*]}")"); fi

if [ "$DRY" = 1 ]; then
  say "dry run: nothing will be changed"
  echo "  source:        $SRC"
  echo "  binary:        $PREFIX/bin/lexshield"
  echo "  rust ok:       $([ $have_rust = 1 ] && echo yes || echo 'no (rustup would be offered)')"
  echo "  features:      ${FEATURES[*]:-none (deterministic layers + known parties)}"
  [ "$GLINER2" = 1 ] && echo "  model files:   ${MODEL_FILES[*]} -> $MODEL_DIR"
  echo "  launch:        $([ $LAUNCH = 1 ] && echo yes || echo no)$([ $MOCK = 1 ] && echo ' (mock Linkup)')"
  exit 0
fi

# ---- Rust -------------------------------------------------------------------
if [ "$have_rust" = 0 ]; then
  if [ "$YES" = 0 ]; then
    printf 'Rust >= %s is required and was not found. Install it with rustup (minimal profile, user-local)? [y/N] ' "$MIN_RUST"
    read -r answer || answer=n
    case "$answer" in y|Y|yes) ;; *) die "install Rust >= $MIN_RUST (https://rustup.rs) and re-run" ;; esac
  fi
  say "installing Rust with rustup (minimal profile)"
  curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
  version_ge "$(rust_version)" "$MIN_RUST" || die "Rust $(rust_version) installed, need >= $MIN_RUST: run 'rustup update stable'"
fi

# ---- build ------------------------------------------------------------------
say "building (release${FEATURES:+, features: ${FEATURES[*]}}); the first build takes several minutes"
( cd "$SRC" && cargo build --release --locked "${FEATURE_ARG[@]}" )
BIN="$SRC/target/release/lexshield"
[ -x "$BIN" ] || die "build finished but $BIN is missing"

mkdir -p "$PREFIX/bin"
install -m 0755 "$BIN" "$PREFIX/bin/lexshield"
say "installed $PREFIX/bin/lexshield ($("$PREFIX/bin/lexshield" --version))"
case ":$PATH:" in *":$PREFIX/bin:"*) ;; *) warn "$PREFIX/bin is not on your PATH; add: export PATH=\"$PREFIX/bin:\$PATH\"" ;; esac

# ---- model ------------------------------------------------------------------
if [ "$GLINER2" = 1 ]; then
  say "downloading the GLiNER2 PII model to $MODEL_DIR (Apache-2.0, about 1.2 GB; resumable)"
  mkdir -p "$MODEL_DIR/encoder_config"
  for f in "${MODEL_FILES[@]}"; do
    if [ -s "$MODEL_DIR/$f" ] && [ "$f" != model.safetensors ]; then continue; fi
    curl -fL --retry 3 -C - -o "$MODEL_DIR/$f" "$MODEL_REPO/$f?download=true" \
      || die "download of $f failed ($MODEL_REPO/$f). Re-run to resume."
  done
  size=$(wc -c < "$MODEL_DIR/model.safetensors" | tr -d ' ')
  [ "$size" -gt 500000000 ] || die "model.safetensors is only $size bytes: the download is incomplete, re-run to resume"
  say "model ready ($((size / 1048576)) MiB). It needs roughly 1.5 GB of free RAM while running (F32 weights)."
fi

# ---- embeddings -------------------------------------------------------------
if [ "$EMBED" = 1 ]; then
  say "checking the multilingual embedding model (downloads it on first use, then runs it locally)"
  "$PREFIX/bin/lexshield" embed-check || warn "embed-check failed: the search tab will fall back to keyword-only and say why. Re-run 'lexshield embed-check' to see the error."
fi

# ---- launch -----------------------------------------------------------------
if [ "$LAUNCH" = 1 ]; then
  say "starting the demo (Ctrl-C to stop). The page asks for a vault passphrase (12+ characters)."
  ARGS=(serve)
  [ "$MOCK" = 1 ] && ARGS+=(--mock-linkup)
  exec "$PREFIX/bin/lexshield" "${ARGS[@]}"
fi
say "done. Start it with:  lexshield serve --open"
