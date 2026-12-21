# Linkup SafeSearch - Installation Guide

## Quick Start (One Command)

```bash
# Using the interactive installer (recommended)
bash /tmp/install_linkup.sh

# Or using the debug build directly
/Users/macbook/.cargo/target/debug/linkup-safesearch serve --port 7799 --no-open
```

## Manual Installation

```bash
# 1. Build
cargo build --release --locked --features gliner2,embeddings

# 2. Install binary
mkdir -p ~/.local/bin
cp target/release/linkup-safescreen ~/.local/bin/linkup-safescreen
chmod +x ~/.local/bin/linkup-safescreen

# 3. Create .env with your API keys
cat > .env <<EOF
LINKUP_API_KEY=your_linkup_key_here
NVIDIA_API_KEY=your_nvidia_key_here
EOF

# 4. Start the server
~/.local/bin/linkup-safescreen serve --port 7799
```

## Using the UI

Access the interface at `http://127.0.0.1:7799/`

### Available Tabs:
- **Workspace**: Combined RAG × Linkup flow
- **Dossier**: Upload files, detect PII, manage layers
- **Search**: Keyword and semantic search
- **Vault**: Create/manage encrypted vault
- **Citations**: Citation extraction and verification
- **Research lab**: Experimental features

### Key Features
- **GLiNER2 Candle**: PII detection with 42 labels
- **multilingual-e5-base Candle**: Embeddings 768 dimensions, 100+ languages
- **TUI Installer**: `install.py` with keyboard navigation (↑/↓, Entrée, Échap)
- **Optional OCR**: Tesseract + CMake support
- **Egress Guard**: Only public query sent to Linkup
- **Cross-platform**: macOS, Windows (via WSL), Linux

## GitHub Repository

- **Repository**: https://github.com/jamon8888/linkup-safesearch
- **Release**: v0.1.0 - Debug build for testing
- **Release URL**: https://github.com/jamon8888/linkup-safesearch/releases/tag/v0.1.0

## Development

- `install.py` : Interactive TUI installer
- `src/rag.rs` : Embeddings and search
- `src/serve.rs` : HTTP server and API
- `src/detector.rs` : GLiNER2 detection
- `src/linkup.rs` : Linkup API client
- `src/cite.rs` : Citation extraction and verification

## Build from Source

```bash
# Build release
cargo build --release --locked --features gliner2,embeddings

# Install binary
cp target/release/linkup-safescreen ~/.local/bin/linkup-safescreen

# Start server
~/.local/bin/linkup-safescreen serve --port 7799
```

## CI GitHub

The workflow `.github/workflows/ci-release.yml` compiles:
- macOS Apple Silicon and Intel
- Windows x64
- Publishes releases on tags `v*`
EOF