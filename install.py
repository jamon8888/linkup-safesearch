#!/usr/bin/env python3
"""Interactive, cross-platform Linkup SafeSearch installer.

The script deliberately uses only the Python standard library so the same
command works on macOS and Windows. It builds the real Candle/GLiNER2 demo,
downloads the two local model caches with resume support, and writes API keys
to the ignored .env file without ever echoing them.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
from typing import NoReturn
import urllib.error
import urllib.request
from pathlib import Path


MIN_RUST = (1, 92)
NER_REPO = (
    "https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi/resolve/main"
)
NER_FILES = (
    "config.json",
    "encoder_config/config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)
EMBED_REPO = "https://huggingface.co/intfloat/multilingual-e5-base/resolve/main"
EMBED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
)
NER_MIN_BYTES = 1_000_000_000
EMBED_MIN_BYTES = 1_000_000_000

ROOT = Path(__file__).resolve().parent
IS_WINDOWS = platform.system() == "Windows"
HOME = Path.home()
MODEL_ROOT = Path(
    os.environ.get(
        "LINKUP_SAFESEARCH_MODEL_ROOT",
        str(HOME / ".linkup-safesearch" / "models"),
    )
)
NER_DIR = Path(
    os.environ.get(
        "LINKUP_SAFESEARCH_NER_DIR", str(MODEL_ROOT / "gliner2-pii")
    )
)
EMBED_DIR = Path(
    os.environ.get(
        "LINKUP_SAFESEARCH_EMBED_MODEL_DIR",
        str(MODEL_ROOT / "multilingual-e5-base"),
    )
)
ENV_FILE = ROOT / ".env"


def say(message: str) -> None:
    print(f"\033[1m==>\033[0m {message}")


def warn(message: str) -> None:
    print(f"\033[33mwarning:\033[0m {message}", file=sys.stderr)


def fail(message: str) -> "NoReturn":
    print(f"\033[31merror:\033[0m {message}", file=sys.stderr)
    raise SystemExit(1)


class Tui:
    """Tiny dependency-free keyboard wizard for macOS and Windows terminals."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    @staticmethod
    def clear() -> None:
        if sys.stdout.isatty():
            print("\033[2J\033[H", end="")

    @staticmethod
    def _key() -> str:
        if IS_WINDOWS:
            import msvcrt

            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):
                return {
                    "H": "up",
                    "P": "down",
                    "K": "left",
                    "M": "right",
                }.get(msvcrt.getwch(), "")
            return {"\r": "enter", "\x1b": "escape"}.get(key, key)

        import termios
        import tty

        stream = sys.stdin
        previous = termios.tcgetattr(stream)
        try:
            tty.setraw(stream.fileno())
            key = stream.read(1)
            if key == "\x1b":
                sequence = stream.read(2)
                return {"[A": "up", "[B": "down", "[C": "right", "[D": "left"}.get(
                    sequence, "escape"
                )
            return {"\r": "enter", "\n": "enter", "\x1b": "escape"}.get(key, key)
        finally:
            termios.tcsetattr(stream, termios.TCSADRAIN, previous)

    def title(self, text: str) -> None:
        if not self.enabled:
            return
        self.clear()
        print("\033[1;36m╭──────────────────────────────────────────────╮")
        print(f"│ {text[:44]:<44} │")
        print("╰──────────────────────────────────────────────╯\033[0m")

    def note(self, text: str) -> None:
        if self.enabled:
            print(f"\n\033[2m{text}\033[0m")

    def select(self, text: str, options: list[str], default: int = 0) -> int:
        if not self.enabled:
            return default
        selected = default
        while True:
            self.title("Linkup SafeSearch · installation wizard")
            print(f"\n\033[1m{text}\033[0m\n")
            for index, option in enumerate(options):
                marker = "\033[1;32m❯\033[0m" if index == selected else " "
                print(f" {marker} {option}")
            print("\n\033[2m↑/↓ choisir · Entrée valider · Échap annuler\033[0m")
            key = self._key()
            if key == "up":
                selected = (selected - 1) % len(options)
            elif key == "down":
                selected = (selected + 1) % len(options)
            elif key == "enter":
                return selected
            elif key == "escape":
                raise KeyboardInterrupt

    def confirm(self, text: str, default: bool) -> bool:
        selected = 0 if default else 1
        return self.select(text, ["Oui", "Non"], selected) == 0


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def run(command: list[str], *, cwd: Path = ROOT, check: bool = True) -> None:
    say("$ " + " ".join(command))
    subprocess.run(command, cwd=cwd, check=check)


def ask_yes_no(prompt: str, default: bool) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    answer = input(f"{prompt} {suffix} ").strip().lower()
    if not answer:
        return default
    return answer in {"y", "yes", "o", "oui"}


def read_env() -> dict[str, str]:
    values: dict[str, str] = {}
    if not ENV_FILE.exists():
        return values
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def quote_env(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "")


def write_env(values: dict[str, str]) -> None:
    managed = {
        "LINKUP_API_KEY",
        "NVIDIA_API_KEY",
        "LINKUP_SAFESEARCH_NER_DIR",
        "LINKUP_SAFESEARCH_EMBED_MODEL_DIR",
    }
    lines = [
        "# Generated by install.py. This file is ignored and must stay private.",
        f"LINKUP_API_KEY={quote_env(values.get('LINKUP_API_KEY', ''))}",
        f"NVIDIA_API_KEY={quote_env(values.get('NVIDIA_API_KEY', ''))}",
        "",
        "# Local model overrides (normally not needed).",
        f"LINKUP_SAFESEARCH_NER_DIR={NER_DIR}",
        f"LINKUP_SAFESEARCH_EMBED_MODEL_DIR={EMBED_DIR}",
    ]
    for key, value in values.items():
        if key not in managed:
            lines.append(f"{key}={quote_env(value)}")
    lines.append("")
    ENV_FILE.write_text("\n".join(lines), encoding="utf-8")
    if not IS_WINDOWS:
        ENV_FILE.chmod(stat.S_IRUSR | stat.S_IWUSR)
    elif command_exists("icacls"):
        # Keep API keys readable only by the installing Windows account.
        username = os.environ.get("USERNAME")
        if username:
            subprocess.run(
                [
                    "icacls",
                    str(ENV_FILE),
                    "/inheritance:r",
                    "/grant:r",
                    f"{username}:F",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def secret_value(label: str, current: str, required: bool) -> str:
    if current:
        suffix = " [already configured; Enter keeps it]"
    else:
        suffix = " [optional]" if not required else " [required]"
    while True:
        value = getpass.getpass(f"{label}{suffix}: ")
        if value:
            return value
        if current:
            return current
        if not required:
            return ""
        warn(f"{label} is required for the live service.")


def onboard_keys(skip: bool) -> None:
    values = read_env()
    if skip:
        write_env(values)
        return
    print("\nAPI onboarding (input is hidden and never printed).")
    print("Linkup is required for live web research; NVIDIA is optional for LLM answers.")
    values["LINKUP_API_KEY"] = secret_value(
        "Linkup API key", values.get("LINKUP_API_KEY", ""), required=False
    )
    values["NVIDIA_API_KEY"] = secret_value(
        "NVIDIA API key", values.get("NVIDIA_API_KEY", ""), required=False
    )
    write_env(values)
    if values["LINKUP_API_KEY"]:
        say("Linkup key saved to the private .env file.")
    else:
        warn("No Linkup key saved; live Linkup calls will remain disabled.")
    if values["NVIDIA_API_KEY"]:
        say("NVIDIA key saved to the private .env file.")


def rust_version() -> tuple[int, int] | None:
    if not command_exists("rustc"):
        return None
    try:
        output = subprocess.check_output(
            ["rustc", "--version"], text=True, stderr=subprocess.DEVNULL
        )
        version = output.split()[1].split("-")[0].split(".")
        return int(version[0]), int(version[1])
    except (OSError, IndexError, ValueError):
        return None


def ensure_rust(auto_install: bool) -> None:
    version = rust_version()
    if version and version >= MIN_RUST:
        say(f"Rust {version[0]}.{version[1]} is ready.")
        return

    if IS_WINDOWS and command_exists("winget") and auto_install:
        say("Installing Rust through winget.")
        run(
            [
                "winget",
                "install",
                "--id",
                "Rustlang.Rustup",
                "--exact",
                "--accept-source-agreements",
                "--accept-package-agreements",
            ]
        )
        cargo = HOME / ".cargo" / "bin" / "cargo.exe"
        if cargo.exists():
            os.environ["PATH"] = str(cargo.parent) + os.pathsep + os.environ["PATH"]
    elif command_exists("curl") and auto_install and not IS_WINDOWS:
        say("Installing Rust through rustup.")
        run(
            [
                "sh",
                "-c",
                "curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs | "
                "sh -s -- -y --profile minimal --default-toolchain stable",
            ]
        )
        cargo = HOME / ".cargo" / "bin"
        if cargo.exists():
            os.environ["PATH"] = str(cargo) + os.pathsep + os.environ["PATH"]
    else:
        fail(
            "Rust >= 1.92 is missing. Install rustup from https://rustup.rs, "
            "restart the terminal, then rerun this script."
        )

    if not rust_version() or rust_version() < MIN_RUST:
        fail("Rust was installed, but this terminal cannot see the new toolchain yet.")


def ensure_compiler() -> None:
    if IS_WINDOWS:
        if not command_exists("cl") and not command_exists("clang"):
            fail(
                "A C/C++ compiler is required on Windows. Install Visual Studio "
                "Build Tools with the Desktop C++ workload, then rerun from a "
                "Developer PowerShell."
            )
    elif not any(command_exists(tool) for tool in ("cc", "clang", "gcc")):
        fail("No C compiler found. Install Xcode Command Line Tools, then rerun.")


def ensure_ocr_dependencies(enabled: bool, auto_install: bool) -> bool:
    if not enabled:
        return False
    tools_ok = command_exists("cmake") and (
        command_exists("tesseract") or command_exists("clang++") or command_exists("g++")
    )
    if IS_WINDOWS and not command_exists("tesseract") and command_exists("winget") and auto_install:
        say("Installing Tesseract OCR through winget.")
        run(
            [
                "winget",
                "install",
                "--id",
                "UB-Mannheim.TesseractOCR",
                "--exact",
                "--accept-source-agreements",
                "--accept-package-agreements",
            ],
            check=False,
        )
    elif not IS_WINDOWS and not command_exists("tesseract") and command_exists("brew") and auto_install:
        say("Installing Tesseract OCR through Homebrew.")
        run(["brew", "install", "tesseract", "leptonica"], check=False)
    if not command_exists("tesseract"):
        warn(
            "Tesseract was not found. OCR will be omitted; text documents and "
            "text PDFs still work. Install Tesseract and rerun with --with-ocr."
        )
        return False
    if not command_exists("cmake"):
        warn("CMake was not found; OCR will be omitted.")
        return False
    return tools_ok or command_exists("tesseract")


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    have = destination.stat().st_size if destination.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "linkup-safesearch-installer"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    try:
        response = urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as error:
        if have and error.code == 416:
            return
        raise
    append = have > 0 and response.status == 206
    if not append:
        have = 0
    mode = "ab" if append else "wb"
    started = time.monotonic()
    with destination.open(mode) as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            have += len(chunk)
            if time.monotonic() - started > 5:
                print(f"\r    {destination.name}: {have / 1048576:.0f} MiB", end="", flush=True)
                started = time.monotonic()
    print()


def model_files(directory: Path, repository: str, files: tuple[str, ...], minimum: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / "model.safetensors"
    if model.exists() and model.stat().st_size >= minimum:
        say(f"Model ready: {directory}")
        return
    say(f"Downloading model files to {directory} (resumable).")
    for filename in files:
        destination = directory / filename
        if filename != "model.safetensors" and destination.exists() and destination.stat().st_size:
            continue
        download(f"{repository}/{filename}?download=true", destination)
    if not model.exists() or model.stat().st_size < minimum:
        fail(f"Incomplete model download: {model}")
    say(f"Model ready: {model.stat().st_size / 1048576:.0f} MiB.")


def cargo_target_directory() -> Path:
    output = subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
        cwd=ROOT,
        text=True,
    )
    return Path(json.loads(output)["target_directory"])


def build_ui() -> None:
    """Build the Astryx React UI. Skipped gracefully when Node is unavailable."""
    ui_dir = ROOT / "ui" / "react"
    if not (ui_dir / "package.json").exists():
        return
    npm = "npm.cmd" if IS_WINDOWS else "npm"
    if not command_exists(npm):
        warn("Node/npm not found: the demo will use the built-in vanilla UI.")
        return
    say("Building the Astryx React UI (npm ci && npm run build).")
    subprocess.run([npm, "ci"], cwd=ui_dir, check=True)
    subprocess.run([npm, "run", "build"], cwd=ui_dir, check=True)
    if not (ui_dir / "dist" / "index.html").exists():
        fail("UI build did not produce ui/react/dist/index.html")


def build(ocr: bool) -> Path:
    features = ["gliner2", "embeddings"]
    if ocr:
        features.append("ocr")
    say("Building the optimized release binary. The first build can take several minutes.")
    run(["cargo", "build", "--release", "--locked", "--features", ",".join(features)])
    binary = cargo_target_directory() / "release" / (
        "linkup-safesearch.exe" if IS_WINDOWS else "linkup-safesearch"
    )
    if not binary.exists():
        fail(f"Build completed but binary was not found at {binary}")
    return binary


def install_binary(binary: Path) -> Path:
    if IS_WINDOWS:
        prefix = Path(
            os.environ.get(
                "LINKUP_SAFESEARCH_INSTALL_DIR",
                str(Path(os.environ.get("LOCALAPPDATA", HOME)) / "LinkupSafeSearch" / "bin"),
            )
        )
    else:
        prefix = Path(
            os.environ.get("LINKUP_SAFESEARCH_INSTALL_DIR", str(HOME / ".local" / "bin"))
        )
    prefix.mkdir(parents=True, exist_ok=True)
    destination = prefix / binary.name
    shutil.copy2(binary, destination)
    if not IS_WINDOWS:
        destination.chmod(destination.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    say(f"Installed {destination}")
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install Linkup SafeSearch with real local models on macOS or Windows."
    )
    parser.add_argument("--with-ocr", action="store_true", help="build OCR when Tesseract and CMake are available")
    parser.add_argument("--no-ocr", action="store_true", help="skip the OCR prompt")
    parser.add_argument("--no-launch", action="store_true", help="install but do not start the demo")
    parser.add_argument("--yes", action="store_true", help="accept dependency installation prompts")
    parser.add_argument("--skip-keys", action="store_true", help="keep existing .env keys and do not prompt")
    parser.add_argument("--plain", action="store_true", help="use simple prompts instead of the keyboard TUI")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without changing anything")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tui = Tui(
        enabled=(
            not args.plain
            and not args.yes
            and not args.dry_run
            and sys.stdin.isatty()
            and sys.stdout.isatty()
        )
    )
    if platform.system() not in {"Darwin", "Windows"}:
        fail("This single installer targets macOS and Windows. Use install.sh on Linux.")
    if not (ROOT / "Cargo.toml").exists():
        fail("Run this script from the Linkup SafeSearch repository.")

    ocr = args.with_ocr
    if not args.no_ocr and not args.with_ocr and not args.dry_run:
        ocr = tui.confirm(
            "Activer l'OCR pour les scans/images quand Tesseract est disponible ?",
            True,
        ) if tui.enabled else ask_yes_no(
            "Enable scanned-document OCR when dependencies are available?", True
        )
    if args.dry_run:
        ocr = args.with_ocr and not args.no_ocr
        print(f"platform: {platform.system()}")
        print(f"features: gliner2, embeddings{', ocr' if ocr else ''}")
        print(f"GLiNER2 model: {NER_DIR}")
        print(f"embedding model: {EMBED_DIR}")
        print(f"private env: {ENV_FILE}")
        print(f"launch: {'no' if args.no_launch else 'yes'}")
        return

    have_rust = rust_version() is not None and rust_version() >= MIN_RUST
    install_rust = args.yes or (
        not have_rust
        and (
            tui.confirm("Installer automatiquement Rust avec rustup ?", True)
            if tui.enabled
            else ask_yes_no("Install missing Rust automatically?", True)
        )
    )
    ensure_rust(auto_install=install_rust)
    ensure_compiler()
    install_ocr = args.yes or (
        tui.confirm("Installer automatiquement les dépendances OCR ?", True)
        if tui.enabled
        else ask_yes_no("Install missing OCR packages automatically?", True)
    )
    ocr = ensure_ocr_dependencies(ocr, auto_install=install_ocr) if ocr else False
    if tui.enabled:
        tui.title("Linkup SafeSearch · clés API")
        tui.note("Les saisies de clés sont masquées et ne sont jamais affichées.")
    onboard_keys(args.skip_keys)
    model_files(NER_DIR, NER_REPO, NER_FILES, NER_MIN_BYTES)
    model_files(EMBED_DIR, EMBED_REPO, EMBED_FILES, EMBED_MIN_BYTES)
    build_ui()
    binary = install_binary(build(ocr))

    print("\nInstallation complete.")
    print("The vault passphrase is requested by the browser and is not stored by this installer.")
    print(f"Models: {NER_DIR} and {EMBED_DIR}")
    print(f"OCR feature: {'enabled' if ocr else 'not enabled'}")
    if args.no_launch:
        print(f"Start later with: {binary} serve")
        return
    say("Starting the local demo. It binds to 127.0.0.1 only; press Ctrl-C to stop.")
    subprocess.run([str(binary), "serve"], cwd=ROOT, check=False)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInstallation cancelled.")
