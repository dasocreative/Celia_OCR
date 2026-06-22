"""
paddle_engine.py — PaddleOCR (PP-OCRv5) engine for Celia OCR.

A second OCR backend alongside the MLX GLM-OCR engine in `ocr_core.py`.

Why this exists: GLM-OCR is a Chinese/English-centric VLM that is weak on
Arabic and slow (autoregressive, ~30 s/page). PaddleOCR PP-OCRv5 ships a
dedicated Arabic recognition model, runs a fast CNN detect+recognize pipeline
on CPU (sub-second per page), and is fully local. Use it for Arabic/Latin
plain-text recognition; keep GLM-OCR for tables/formulas/structured JSON.

Models download lazily on first use per language and are cached afterwards.
"""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from typing import Callable

from PIL import Image

# UI label -> PaddleOCR language code (all available under PP-OCRv5).
PADDLE_LANGS: dict[str, str] = {
    "Arabic": "ar",
    "English": "en",
    "French": "fr",
    "Latin (multi)": "latin",
    "Chinese": "ch",
}

# PP-OCRv5 is required: it's the only version with an Arabic recognition model
# (arabic_PP-OCRv5_mobile_rec, which also covers English/Latin letters — useful
# for mixed Arabic/French pages). PP-OCRv6 is CJK + Latin-script only.
OCR_VERSION = "PP-OCRv5"

# Cap the longest side fed to the *detector*. This is the memory + speed knob.
#
# Two things had to be balanced here on a 16 GB M-series Mac:
#  1. The default (server) detector is required — the lighter
#     "PP-OCRv5_mobile_det" detector produces boxes that make the Arabic
#     recognizer return BLANKS (verified: server det -> 0.95 score & exact text,
#     mobile det -> '   '). So we keep the accurate server detector.
#  2. The server detector's memory scales steeply with input size, and
#     PaddleOCR's detection default is limit_type="min" (only upscales, never
#     shrinks). Feeding a full-res scan in uncapped pushed RSS past 15 GB and
#     swap-killed the request. Forcing limit_type="max" downscales large scans
#     first; the cap below bounds peak memory.
#
# 960 is the sweet spot: correct Arabic, ~5 s/page, ~7 GB peak (completes on
# 16 GB). Lower it (e.g. 736 -> ~4 GB) if memory is tight and you can accept a
# small accuracy hit; raise it for tiny/dense print at higher memory cost.
DET_LIMIT_SIDE_LEN = 960


@lru_cache(maxsize=len(PADDLE_LANGS))
def _load(lang_code: str):
    """Build and cache a PaddleOCR pipeline for one language (lazy import)."""
    import os

    from paddleocr import PaddleOCR  # heavy import kept out of module load

    # Keep the accurate default (server) detector — do NOT override it with the
    # mobile detector, which blanks Arabic recognition. Disable the optional
    # preprocessing sub-models (orientation / unwarping / textline-orientation):
    # extra downloads + latency, not needed for clean pages. Re-enable
    # use_textline_orientation for rotated scans.
    return PaddleOCR(
        lang=lang_code,
        ocr_version=OCR_VERSION,
        text_det_limit_type="max",
        text_det_limit_side_len=DET_LIMIT_SIDE_LEN,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        cpu_threads=min(8, os.cpu_count() or 4),
        enable_mkldnn=True,
    )


def _ocr_image(image_path: str, lang_code: str) -> str:
    """Recognize one image, returning detected lines top-to-bottom."""
    ocr = _load(lang_code)
    result = ocr.predict(image_path)

    lines: list[str] = []
    for res in result:
        texts = list(res["rec_texts"])
        polys = res.get("rec_polys")
        # Order lines by vertical position so multi-line output reads naturally.
        if polys is not None and len(polys) == len(texts):
            try:
                order = sorted(
                    range(len(texts)),
                    key=lambda i: min(float(pt[1]) for pt in polys[i]),
                )
                texts = [texts[i] for i in order]
            except Exception:
                pass  # fall back to PaddleOCR's native order
        lines.extend(t for t in texts if t.strip())
    return "\n".join(lines)


def ocr_file(
    path: str,
    lang: str = "Arabic",
    progress: Callable[[int, int], None] | None = None,
) -> str:
    """
    OCR an image or PDF with PaddleOCR. For PDFs, every page is processed and
    concatenated with page separators. `progress(done, total)` is called if given.
    """
    lang_code = PADDLE_LANGS.get(lang, "ar")
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        import ocr_core  # reuse the shared PyMuPDF rasterizer

        pages = ocr_core.pdf_to_images(path)
        chunks: list[str] = []
        total = len(pages)
        for idx, page_path in enumerate(pages, start=1):
            chunks.append(f"\n\n===== Page {idx}/{total} =====\n")
            chunks.append(_ocr_image(page_path, lang_code))
            if progress:
                progress(idx, total)
        return "".join(chunks).strip()

    # Single image — normalize to RGB PNG so odd formats don't trip the loader.
    img = Image.open(path).convert("RGB")
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    img.save(tmp.name)
    if progress:
        progress(1, 1)
    return _ocr_image(tmp.name, lang_code)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python paddle_engine.py <image_or_pdf> [Arabic|English|French|...]")
        raise SystemExit(1)
    target = sys.argv[1]
    language = sys.argv[2] if len(sys.argv) > 2 else "Arabic"
    print(ocr_file(target, language))
