#!/usr/bin/env bash
# Launch the Celia OCR multi-engine UI (Qwen3-VL + PaddleOCR + GLM-OCR).
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  echo "No .venv found. Run ./setup.sh first."
  exit 1
fi

source .venv/bin/activate

# Qwen2.5-VL-7B is the default accuracy engine (best, faithful Arabic — no added
# tashkīl). Qwen3-VL-4B was tried and reverted: it over-adds Arabic diacritics
# and ignores the prompt. Override with e.g.
#   QWEN_VL_MODEL=mlx-community/Qwen2.5-VL-3B-Instruct-4bit ./run.sh  (lighter/faster)
export QWEN_VL_MODEL="${QWEN_VL_MODEL:-mlx-community/Qwen2.5-VL-7B-Instruct-4bit}"

# GLM-OCR (tables/formulas) defaults to 8bit. Override with -bf16 (max accuracy)
# or -4bit (fastest/lightest).
export GLM_OCR_MODEL="${GLM_OCR_MODEL:-mlx-community/GLM-OCR-8bit}"

echo "Qwen-VL model: $QWEN_VL_MODEL"
echo "GLM-OCR model: $GLM_OCR_MODEL"

python app.py
