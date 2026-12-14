#!/usr/bin/env bash
# Turnkey build script for Cloudflare Pages (Direct GitHub Integration) & local builds.
# Cloudflare Pages Dashboard settings:
#   - Build command          : bash scripts/cloudflare_build_textbook.sh
#   - Build output directory : site
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DEPS_DIR="$REPO_ROOT/.build_deps"
mkdir -p "$DEPS_DIR"

# 1. Ensure Python markdown-it-py is available (without pulling heavy PyTorch/model deps)
if ! python3 -c "import markdown_it" >/dev/null 2>&1; then
  echo "[cloudflare-build] Installing markdown-it-py into .build_deps/py..."
  python3 -m pip install --quiet --target "$DEPS_DIR/py" "markdown-it-py>=3.0"
  export PYTHONPATH="$DEPS_DIR/py:${PYTHONPATH:-}"
fi

# 2. Ensure Node KaTeX is available (only run npm install if no local KaTeX is already discoverable)
if ! python3 -c "import sys; sys.path.insert(0, 'scripts'); import build_textbook_site as b; b.find_katex_dir(b.find_node_binary())" >/dev/null 2>&1; then
  echo "[cloudflare-build] Installing katex into .build_deps/node_modules..."
  npm install --no-audit --no-fund --silent --prefix "$DEPS_DIR" "katex@^0.16.11"
fi

python3 scripts/build_textbook_site.py --out-dir site
