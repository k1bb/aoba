#!/usr/bin/env bash
# Turnkey build script for Cloudflare Pages (Direct GitHub Integration) & local builds.
#
# Cloudflare Pages Dashboard settings (Workers & Pages -> Project -> Settings -> Build):
#   - Build command            : bash scripts/cloudflare_build_textbook.sh
#   - Build output directory   : site
#   - Variables and Secrets    : SKIP_DEPENDENCY_INSTALL = true
#     (CRITICAL: Setting SKIP_DEPENDENCY_INSTALL=true prevents Cloudflare Pages' pre-build
#      detector from running `pip install .` on root `pyproject.toml`, skipping ~2.5 GB of
#      PyTorch / CUDA / SciPy / xarray / Matplotlib downloads that the textbook site never uses!)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "${CF_PAGES:-}" == "1" && -z "${SKIP_DEPENDENCY_INSTALL:-}" ]]; then
  echo "[cloudflare-build] NOTE: To skip automatic 'pip install .' (PyTorch/CUDA) before this script,"
  echo "[cloudflare-build] set Build environment variable SKIP_DEPENDENCY_INSTALL=true in Cloudflare Pages Settings."
fi

export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_INPUT=1

DEPS_DIR="$REPO_ROOT/.build_deps"
mkdir -p "$DEPS_DIR/py"
export PYTHONPATH="$DEPS_DIR/py:${PYTHONPATH:-}"

# 1. Ensure Python markdown-it-py (~100 KB pure-Python) is available without pulling model deps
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
