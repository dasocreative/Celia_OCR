#!/usr/bin/env bash
# One-time setup for the GLM-OCR MLX test bench on Apple Silicon.
# Creates a local venv and installs dependencies.
set -euo pipefail

cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Warning: this is built for Apple Silicon (arm64 macOS). Continuing anyway."
fi

# Find a Python 3.10+ interpreter (the default `python3` may be too old, e.g.
# macOS ships 3.9). mlx-vlm and gradio need 3.10+.
# Prefer 3.12/3.11: Python 3.13 + this gradio/anyio/MLX stack hits a fatal
# "PyThreadState_Get ... GIL ... NULL" crash while serving requests, so 3.13
# is tried last only as a fallback.
PY=""
for cand in python3.12 python3.11 python3.10 python3 python3.13; do
  if command -v "$cand" >/dev/null 2>&1 && \
     "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$cand"
    break
  fi
done
if [[ -z "$PY" ]]; then
  echo "Error: no Python 3.10+ found. Install one (e.g. 'brew install python@3.12')." >&2
  exit 1
fi
echo "==> Using $($PY --version) ($(command -v "$PY"))"

echo "==> Creating virtual environment (.venv)"
"$PY" -m venv .venv
source .venv/bin/activate

echo "==> Upgrading pip"
pip install --upgrade pip

echo "==> Installing requirements (mlx-vlm from git + gradio + PDF support)"
pip install -r requirements.txt

echo ""
echo "Done. To launch the UI:"
echo "    source .venv/bin/activate && python app.py"
echo ""
echo "First launch downloads the model weights (~2 GB for bf16) from Hugging Face."
