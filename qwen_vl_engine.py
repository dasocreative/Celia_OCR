"""
qwen_vl_engine.py — Qwen2.5-VL OCR engine (MLX / Apple Silicon Metal GPU).

The accuracy engine for Celia OCR, aimed at *accurate Arabic* (and mixed
Arabic/French) recognition. Unlike the PaddleOCR PP-OCRv5 pipeline (a CNN
detect+recognize with no language model, hence weak on cursive Arabic), this is
a vision-language model: it reads the page with linguistic context, so it
handles connected letters, RTL, and mixed scripts far better.

Why Qwen-VL and not PaddleOCR-VL: PaddlePaddle has no Apple GPU backend
(CPU-only on macOS), so its 0.9B VLM is slow here. Qwen-VL runs through mlx-vlm
on the Metal GPU — the same fast path GLM-OCR uses.

Default: Qwen2.5-VL-7B-Instruct-4bit. We tried the newer Qwen3-VL-4B, but that
quant compulsively ADDS Arabic diacritics (tashkīl) that aren't in the source
and ignores prompts telling it not to — and being 4B it's less faithful for
plain transcription. 2.5-VL-7B transcribes Arabic exactly (no added tashkīl),
verified head-to-head. Override with QWEN_VL_MODEL, e.g.:
  - mlx-community/Qwen2.5-VL-3B-Instruct-4bit   (lighter/faster, slightly less accurate)
  - mlx-community/Qwen3-VL-8B-Instruct-4bit     (newer; may still over-add tashkīl)
"""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from typing import Callable

from PIL import Image

MODEL_ID = os.environ.get("QWEN_VL_MODEL", "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")

# Faithful-transcription instruction. The explicit "do not add diacritics" line
# matters: VLMs tend to "helpfully" add Arabic tashkīl/harakāt that isn't in the
# image. Verified that 2.5-VL-7B honors this and outputs clean, exact Arabic.
_OCR_PROMPT = (
    "Transcribe the text in this image exactly as written, preserving the "
    "original reading order, line breaks, and language/script (Arabic "
    "right-to-left text and any French/Latin text). Output ONLY the raw text. "
    "Do NOT add Arabic diacritics (tashkīl/harakāt) that are not visibly present. "
    "Do not translate, correct, summarize, or add any commentary."
)


@lru_cache(maxsize=1)
def _load():
    """Load + cache the Qwen2.5-VL model and processor (lazy import)."""
    from mlx_vlm import load

    print(f"[qwen_vl] Loading {MODEL_ID} (first run downloads weights)...")
    model, processor = load(MODEL_ID)
    print("[qwen_vl] Model ready.")
    return model, processor


def _run(image_path: str, max_tokens: int = 2048) -> str:
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = _load()
    formatted = apply_chat_template(processor, model.config, _OCR_PROMPT, num_images=1)
    result = generate(
        model,
        processor,
        formatted,
        image=[image_path],
        max_tokens=max_tokens,
        temperature=0.0,
        verbose=False,
    )
    return getattr(result, "text", result)


def ocr_file(
    path: str,
    max_tokens: int = 2048,
    progress: Callable[[int, int], None] | None = None,
) -> str:
    """OCR an image or PDF with Qwen2.5-VL. PDFs are processed page by page."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        import ocr_core  # reuse the shared PyMuPDF rasterizer

        pages = ocr_core.pdf_to_images(path)
        chunks: list[str] = []
        total = len(pages)
        for idx, page_path in enumerate(pages, start=1):
            chunks.append(f"\n\n===== Page {idx}/{total} =====\n")
            chunks.append(_run(page_path, max_tokens))
            if progress:
                progress(idx, total)
        return "".join(chunks).strip()

    img = Image.open(path).convert("RGB")
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(tmp.name)
    if progress:
        progress(1, 1)
    return _run(tmp.name, max_tokens)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python qwen_vl_engine.py <image_or_pdf> [max_tokens]")
        raise SystemExit(1)
    target = sys.argv[1]
    mt = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    print(ocr_file(target, mt))
