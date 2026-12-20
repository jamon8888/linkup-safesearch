#!/usr/bin/env bash
# linkup-safesearch installer: builds from source, installs one binary, opens the real browser demo.
#
#   ./install.sh                       build with real GLiNER2 + embeddings, download models, launch demo
#   ./install.sh --with-ocr            also build OCR (needs cmake + a C++ compiler; scanned PDFs/images)
#   ./install.sh --yes                 never ask (installs Rust via rustup if missing)
#   ./install.sh --prefix DIR          install to DIR/bin (default ~/.local)
#   ./install.sh --no-launch           build, install and prepare models only
#   ./install.sh --dry-run             check prerequisites and print the plan, change nothing
#
# The demo uses the real Linkup API (LINKUP_API_KEY in the ignored .env file) and real local models.
# Nothing is sent anywhere by the app itself. This script talks to the network only to fetch Rust
# (if you accept), crates, the GLiNER2 model files and the embedding model cache.
set -euo pipefail

MIN_RUST="1.92"
PREFIX="${HOME}/.local"
YES=0 GLINER2=1 EMBED=1 OCR=0 LAUNCH=1 DRY=0
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${LINKUP_SAFESEARCH_NER_DIR:-$HOME/.linkup-safesearch/models/gliner2-pii}"
MODEL_REPO="https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi/resolve/main"
MODEL_FILES=(config.json encoder_config/config.json tokenizer.json tokenizer_config.json model.safetensors)
EMBED_DIR="${LINKUP_SAFESEARCH_EMBED_MODEL_DIR:-$HOME/.linkup-safesearch/models/multilingual-e5-base}"
EMBED_REPO="https://huggingface.co/intfloat/multilingual-e5-base/resolve/main"
EMBED_FILES=(config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors)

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
[ -f "$SRC/Cargo.toml" ] || die "run install.sh from the linkup-safesearch source directory (no Cargo.toml in $SRC)"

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
  echo "  binary:        $PREFIX/bin/linkup-safesearch"
  echo "  rust ok:       $([ $have_rust = 1 ] && echo yes || echo 'no (rustup would be offered)')"
  echo "  features:      ${FEATURES[*]}"
  [ "$GLINER2" = 1 ] && echo "  model files:   ${MODEL_FILES[*]} -> $MODEL_DIR"
  [ "$EMBED" = 1 ] && echo "  embed files:   ${EMBED_FILES[*]} -> $EMBED_DIR"
  echo "  linkup:        real API (LINKUP_API_KEY from the ignored .env)"
  echo "  launch:        $([ $LAUNCH = 1 ] && echo yes || echo no)"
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
TARGET_DIR="$( cd "$SRC" && cargo metadata --format-version 1 --no-deps 2>/dev/null | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p' )"
BIN="${TARGET_DIR:-$SRC/target}/release/linkup-safesearch"
[ -x "$BIN" ] || die "build finished but $BIN is missing"

mkdir -p "$PREFIX/bin"
install -m 0755 "$BIN" "$PREFIX/bin/linkup-safesearch"
say "installed $PREFIX/bin/linkup-safesearch ($("$PREFIX/bin/linkup-safesearch" --version))"
case ":$PATH:" in *":$PREFIX/bin:"*) ;; *) warn "$PREFIX/bin is not on your PATH; add: export PATH=\"$PREFIX/bin:\$PATH\"" ;; esac

# ---- model ------------------------------------------------------------------
if [ "$GLINER2" = 1 ]; then
  say "checking the GLiNER2 PII model in $MODEL_DIR (Apache-2.0, about 1.2 GB)"
  mkdir -p "$MODEL_DIR/encoder_config"
  size=0
  [ -f "$MODEL_DIR/model.safetensors" ] && size=$(wc -c < "$MODEL_DIR/model.safetensors" | tr -d ' ')
  if [ "$size" -lt 1000000000 ]; then
    say "downloading the missing model files (resumable)"
    for f in "${MODEL_FILES[@]}"; do
      if [ "$f" != model.safetensors ] && [ -s "$MODEL_DIR/$f" ]; then continue; fi
      curl -fL --retry 3 -C - -o "$MODEL_DIR/$f" "$MODEL_REPO/$f?download=true" \
        || die "download of $f failed ($MODEL_REPO/$f). Re-run to resume."
    done
    size=$(wc -c < "$MODEL_DIR/model.safetensors" | tr -d ' ')
  fi
  [ "$size" -gt 1000000000 ] || die "model.safetensors is only $size bytes: the download is incomplete, re-run to resume."
  say "model ready ($((size / 1048576)) MiB). It needs roughly 1.5 GB of free RAM while running (F32 weights)."
fi

# ---- embedding model --------------------------------------------------------
if [ "$EMBED" = 1 ]; then
  say "checking the multilingual-e5-base embedding model in $EMBED_DIR (Apache-2.0, about 1.1 GB)"
  mkdir -p "$EMBED_DIR"
  for f in "${EMBED_FILES[@]}"; do
    if [ "$f" = model.safetensors ]; then
      size=0
      [ -f "$EMBED_DIR/$f" ] && size=$(wc -c < "$EMBED_DIR/$f" | tr -d ' ')
      [ "$size" -gt 1000000000 ] && continue
      say "downloading model.safetensors (resumable)"
    elif [ -s "$EMBED_DIR/$f" ]; then
      continue
    fi
    curl -fL --retry 3 -C - -o "$EMBED_DIR/$f" "$EMBED_REPO/$f?download=true" \
      || die "download of $f failed ($EMBED_REPO/$f). Re-run to resume."
  done
  size=$(wc -c < "$EMBED_DIR/model.safetensors" | tr -d ' ')
  [ "$size" -gt 1000000000 ] || die "embedding model.safetensors is only $size bytes: the download is incomplete, re-run to resume."
  say "embedding model ready ($((size / 1048576)) MiB)."
fi

# ---- embeddings -------------------------------------------------------------
if [ "$EMBED" = 1 ]; then
  say "checking the multilingual embedding model (downloads it on first use, then runs it locally)"
  "$PREFIX/bin/linkup-safesearch" embed-check || warn "embed-check failed: the search tab will fall back to keyword-only and say why. Re-run 'linkup-safesearch embed-check' to see the error."
fi

# ---- launch -----------------------------------------------------------------
if [ "$LAUNCH" = 1 ]; then
  say "starting the demo (Ctrl-C to stop). The page asks for a vault passphrase (12+ characters)."
  [ -f "$SRC/.env" ] || warn "no .env in $SRC: set LINKUP_API_KEY there (or paste a key in the page) to use Linkup."
  cd "$SRC"
  exec "$PREFIX/bin/linkup-safesearch" serve
fi
say "done. Start it with:  cd $SRC && linkup-safesearch serve"
