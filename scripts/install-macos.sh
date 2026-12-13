#!/usr/bin/env bash
set -euo pipefail

# rumlx single-binary macOS (Apple Silicon) installer
# Installs ONLY the self-contained `rumlx` Mach-O binary (embedded Web UI + 3 metallibs).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
INSTALL_DIR="${INSTALL_DIR:-${HOME}/.local/bin}"
BIN_PATH="${REPO_ROOT}/target/release/rumlx"
FORCE_BUILD=0

usage() {
    cat <<'EOF'
Usage: scripts/install-macos.sh [OPTIONS]

Options:
  --dir <path>     Install directory (default: ~/.local/bin, or $INSTALL_DIR)
  --bin <path>     Path to a prebuilt `rumlx` binary (default: target/release/rumlx)
  --build          Force `cargo build --release` before installing
  -h, --help       Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            INSTALL_DIR="$2"
            shift 2
            ;;
        --bin)
            BIN_PATH="$2"
            shift 2
            ;;
        --build)
            FORCE_BUILD=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Error: rumlx requires macOS on Apple Silicon (detected: $(uname -s))." >&2
    exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "Error: rumlx requires Apple Silicon arm64 (detected: $(uname -m))." >&2
    exit 1
fi

if [[ "${FORCE_BUILD}" -eq 1 || ! -x "${BIN_PATH}" ]]; then
    echo "==> Building standalone release binary: target/release/rumlx"
    (cd "${REPO_ROOT}" && cargo build --release --bin rumlx)
fi

if [[ ! -x "${BIN_PATH}" ]]; then
    echo "Error: binary not found or not executable at ${BIN_PATH}" >&2
    exit 1
fi

mkdir -p "${INSTALL_DIR}"
TARGET_BIN="${INSTALL_DIR}/rumlx"

# Atomic replace so any running binary is not overwritten in place
TMP_BIN="${INSTALL_DIR}/.rumlx.tmp.$$"
cp -f "${BIN_PATH}" "${TMP_BIN}"
chmod 755 "${TMP_BIN}"
mv -f "${TMP_BIN}" "${TARGET_BIN}"

# Ad-hoc sign if codesign is available (avoids Gatekeeper/AMFI issues on copied Mach-O)
if command -v codesign >/dev/null 2>&1; then
    codesign --force --sign - "${TARGET_BIN}" >/dev/null 2>&1 || true
fi

echo "==> Installed standalone binary to ${TARGET_BIN}"
echo "==> Verifying single-binary Metal 4 NAX & embedded metallib integrity:"
PATH="/usr/bin:/bin" "${TARGET_BIN}" doctor

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo ""
        echo "Note: ${INSTALL_DIR} is not currently in your PATH. Add this to ~/.zshrc:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac

echo ""
echo "Quick start:"
echo "  ${TARGET_BIN} models --models-dir /Volumes/DFBBDISK/ai/local/models"
echo "  ${TARGET_BIN} serve --models-dir /Volumes/DFBBDISK/ai/local/models"
echo "  Open http://127.0.0.1:9000 in your browser."
