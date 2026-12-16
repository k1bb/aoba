#!/usr/bin/env bash
# Turnkey build script for Cloudflare Pages (Direct GitHub Integration) & local builds.
#
# Note on Cloudflare Pages Python auto-install (`pip install .`):
#   Cloudflare Pages Build System v3 runs `pip install .` whenever root `pyproject.toml` exists
#   (even when `SKIP_DEPENDENCY_INSTALL=true` is set). `pyproject.toml` routes PEP 517 metadata
#   generation through `scripts/_cf_pages_build_backend.py`, which detects `CF_PAGES=1` and emits
#   only `markdown-it-py` + `mdurl` (~110 KB) instead of the 2.7 GB GPU ESM stack (PyTorch/CUDA),
#   while preserving 100% of full dependencies for normal local / cluster `pip install .`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_INPUT=1

DEPS_DIR="$REPO_ROOT/.build_deps"
mkdir -p "$DEPS_DIR/py"
export PYTHONPATH="$DEPS_DIR/py:${PYTHONPATH:-}"

# 1. Ensure Python markdown-it-py (~100 KB pure-Python) is available
if ! python3 -c "import markdown_it" >/dev/null 2>&1; then
  echo "[cloudflare-build] Installing lightweight markdown-it-py into .build_deps/py..."
  python3 -m pip install --quiet --no-deps --upgrade --target "$DEPS_DIR/py" "mdurl>=0.1,<1.0" "markdown-it-py>=3.0,<4.0"
fi

# 2. Ensure Node KaTeX is available (only run npm install if no local KaTeX is already discoverable)
if ! python3 -c "import sys; sys.path.insert(0, 'scripts'); import build_textbook_site as b; b.find_katex_dir(b.find_node_binary())" >/dev/null 2>&1; then
  echo "[cloudflare-build] Installing katex into .build_deps/node_modules..."
  npm install --no-audit --no-fund --silent --prefix "$DEPS_DIR" "katex@^0.16.11"
fi

python3 scripts/build_textbook_site.py --out-dir site
