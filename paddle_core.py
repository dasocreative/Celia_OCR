"""
paddle_core.py — PaddleOCR engine wrapper.

Much faster than GLM-OCR for standard text extraction (CNN pipeline, not
autoregressive). Dedicated language models for Arabic, English, French, etc.
Runs CPU-only on Apple Silicon (PaddlePaddle has no Metal backend), but the
pipeline is lightweight enough that CPU is still far faster than GLM-OCR on GPU.

Supported languages (display name → PaddleOCR lang code):
    Arabic, English, French, Chinese
"""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from typing import Callable

from PIL import Image

LANGUAGES = {
    "Arabic":  "arabic",
    "English": "en",
    "French":  "french",
    "Chinese": "ch",
}


@lru_cache(maxsize=4)
def _load(lang_code: str):
    from paddleocr import PaddleOCR

    print(f"[paddle_core] Loading PaddleOCR lang={lang_code} …")
    ocr = PaddleOCR(
        use_angle_cls=True,   # auto-rotate skewed lines
        lang=lang_code,
        use_gpu=False,        # PaddlePaddle has no Metal backend
        show_log=False,
    )
    print(f"[paddle_core] PaddleOCR ({lang_code}) ready.")
    return ocr


def run_ocr(image_path: str, lang: str = "Arabic") -> str:
    """Run PaddleOCR on a single image. `lang` is a display name from LANGUAGES."""
    lang_code = LANGUAGES.get(lang, "arabic")
    ocr = _load(lang_code)
    result = ocr.ocr(image_path, cls=True)
    if not result or result == [None]:
        return "(no text detected)"
    lines: list[str] = []
    for page in result:
        if page:
            for line in page:
                text, _confidence = line[1]
                lines.append(text)
    return "\n".join(lines)


def ocr_file(
    path: str,
    lang: str = "Arabic",
    progress: Callable[[int, int], None] | None = None,
) -> str:
    """OCR an image or a multi-page PDF. Reuses GLM-OCR's PDF rasterizer."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        from ocr_core import pdf_to_images  # share the PyMuPDF rasterizer

        pages = pdf_to_images(path)
        chunks: list[str] = []
        total = len(pages)
        for idx, page_path in enumerate(pages, start=1):
            chunks.append(f"\n\n===== Page {idx}/{total} =====\n")
            chunks.append(run_ocr(page_path, lang))
            if progress:
                progress(idx, total)
        return "".join(chunks).strip()

    # Single image — normalise to RGB PNG
    img = Image.open(path).convert("RGB")
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(tmp.name)
    if progress:
        progress(1, 1)
    return run_ocr(tmp.name, lang)
