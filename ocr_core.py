"""
ocr_core.py — MLX GLM-OCR engine wrapper for Apple Silicon (M-series).

Loads GLM-OCR (0.9B VLM) through mlx-vlm and exposes simple functions for the
four task modes the model supports: text, table, formula, and structured JSON
extraction. PDFs are rasterized page-by-page with PyMuPDF (no poppler needed).

Default model: mlx-community/GLM-OCR-bf16 (full precision).
Swap MODEL_ID for -8bit / -6bit / -5bit / -4bit to trade accuracy for speed/RAM.
"""

from __future__ import annotations

import json
import os
import tempfile
from functools import lru_cache
from typing import Callable

from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_ID = os.environ.get("GLM_OCR_MODEL", "mlx-community/GLM-OCR-bf16")

# Task prompts recognized by GLM-OCR's document-parsing mode.
TASK_PROMPTS = {
    "Text": "Text Recognition:",
    "Table": "Table Recognition:",
    "Formula": "Formula Recognition:",
}

# Prefix the model expects for structured (JSON-schema) extraction.
_JSON_INSTRUCTION = "请按下列JSON格式输出图中信息:\n"


# ---------------------------------------------------------------------------
# Model loading (lazy + cached so the UI starts instantly)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load():
    """Load the GLM-OCR model + processor once and cache for the process."""
    from mlx_vlm import load  # imported lazily so importing this file is cheap

    print(f"[ocr_core] Loading {MODEL_ID} (first run downloads weights)...")
    model, processor = load(MODEL_ID)
    print("[ocr_core] Model ready.")
    return model, processor


def warmup() -> None:
    """Force model load + Metal shader compile ahead of first real request."""
    _load()


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------
def _run(image_path: str, prompt: str, max_tokens: int = 2048) -> str:
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = _load()
    formatted = apply_chat_template(processor, model.config, prompt, num_images=1)
    result = generate(
        model,
        processor,
        formatted,
        image=[image_path],
        max_tokens=max_tokens,
        temperature=0.0,
        verbose=False,
    )
    # mlx-vlm returns an object with .text on newer versions, a str on older.
    return getattr(result, "text", result)


def run_task(image_path: str, task: str = "Text", max_tokens: int = 2048) -> str:
    """Run one of the document-parsing tasks: Text | Table | Formula."""
    if task not in TASK_PROMPTS:
        raise ValueError(f"Unknown task {task!r}. Use one of {list(TASK_PROMPTS)}.")
    return _run(image_path, TASK_PROMPTS[task], max_tokens)


def run_json_extraction(image_path: str, schema: dict, max_tokens: int = 1024) -> dict:
    """Structured extraction. Returns parsed dict (raw text under _raw on failure)."""
    prompt = _JSON_INSTRUCTION + json.dumps(schema, indent=4, ensure_ascii=False)
    raw = _run(image_path, prompt, max_tokens)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"_raw": raw, "_error": "Model output was not valid JSON."}


# ---------------------------------------------------------------------------
# PDF support — rasterize each page to a temp PNG, then OCR it
# ---------------------------------------------------------------------------
def pdf_to_images(pdf_path: str, dpi: int = 150) -> list[str]:
    """
    Render every PDF page to a temp PNG and return the file paths.

    150 DPI keeps an A4 page near ~1240x1754 — enough for OCR while keeping
    memory and latency low on 16 GB unified-memory Macs. (Higher DPI mainly
    helps tiny print, but bloats memory and, for the GLM VLM, the image-token
    count and therefore the decode time.) Override `dpi` for fine print.
    """
    import fitz  # PyMuPDF

    out_paths: list[str] = []
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    tmpdir = tempfile.mkdtemp(prefix="glmocr_pdf_")
    for i, page in enumerate(doc):
        pix = page.get_pixmap(matrix=matrix)
        p = os.path.join(tmpdir, f"page_{i + 1:03d}.png")
        pix.save(p)
        out_paths.append(p)
    doc.close()
    return out_paths


def ocr_file(
    path: str,
    task: str = "Text",
    max_tokens: int = 2048,
    progress: Callable[[int, int], None] | None = None,
) -> str:
    """
    OCR an image or a PDF. For PDFs, every page is processed and concatenated
    with page separators. `progress(done, total)` is called if provided.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        pages = pdf_to_images(path)
        chunks: list[str] = []
        total = len(pages)
        for idx, page_path in enumerate(pages, start=1):
            chunks.append(f"\n\n===== Page {idx}/{total} =====\n")
            chunks.append(run_task(page_path, task, max_tokens))
            if progress:
                progress(idx, total)
        return "".join(chunks).strip()

    # Single image — normalize to RGB PNG so odd formats don't trip the loader.
    img = Image.open(path).convert("RGB")
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(tmp.name)
    if progress:
        progress(1, 1)
    return run_task(tmp.name, task, max_tokens)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ocr_core.py <image_or_pdf> [Text|Table|Formula]")
        raise SystemExit(1)
    target = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "Text"
    print(ocr_file(target, mode))
