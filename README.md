<div align="center">

# 🪶 Celia OCR

### Local multi-engine OCR bench for Apple Silicon

*Drag in an image or PDF, pick an engine, get back markdown, tables, formulas, or structured JSON — fully offline, no cloud, no API keys.*

<br/>

[![Platform](https://img.shields.io/badge/platform-Apple%20Silicon-black?logo=apple&logoColor=white)](https://support.apple.com/en-us/116943)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MLX](https://img.shields.io/badge/MLX-Metal%20GPU-ff6f00)](https://github.com/ml-explore/mlx)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-f97316?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![PaddleOCR](https://img.shields.io/badge/PaddleOCR-PP--OCRv5-0062ff)](https://github.com/PaddlePaddle/PaddleOCR)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

A minimal, **fully-local** OCR test bench for the Mac (Apple Silicon / M-series).
Built to evaluate Arabic + Latin document OCR before committing to the full SaaS
build described in [`glm-ocr-saas-roadmap.html`](glm-ocr-saas-roadmap.html).

## ✨ Features

- **Three selectable engines** — pick the best tool per request (see table below).
- **Document parsing** — text / table / formula recognition across all engines.
- **Structured extraction (JSON)** — schema-guided field extraction (GLM-OCR) with
  ready-made presets (invoice, ID card, generic) or a custom JSON schema.
- **Image & multi-page PDF input** — rasterized in-process via PyMuPDF (no poppler).
- **100% offline** — models download once from Hugging Face, then run locally on the Metal GPU / CPU.

## 🧠 Engines

| Engine | Backend | Best for | Notes |
| ------ | ------- | -------- | ----- |
| **Qwen2.5-VL** *(default)* | MLX · Metal GPU | Best Arabic accuracy | Faithful — does not over-add tashkīl |
| **PaddleOCR** (PP-OCRv5) | CPU | Fastest; decent Arabic/Latin | Per-language models download lazily |
| **GLM-OCR** | MLX · Metal GPU | Tables, formulas, structured JSON | Schema-guided field extraction |

Pick the engine per request in the UI. The first request to a VLM engine is slow
(model load + Metal shader compile); every request after that is fast.

## 📋 Requirements

- Apple Silicon Mac (M-series)
- macOS 14 (Sonoma) or later
- Python 3.11 or 3.12 *(3.13 is avoided — the gradio/anyio/MLX stack hits a GIL crash on it)*
- A few GB free disk for model weights (downloaded lazily on first use)

## 🚀 Quick start

```bash
cd "Celia OCR"
chmod +x setup.sh run.sh
./setup.sh          # creates .venv and installs everything
./run.sh            # launches the UI at http://localhost:7860
```

The **first** request to a VLM engine downloads its weights and compiles Metal
shaders, so it's slow. Everything after that is fast.

### Choosing models

```bash
# Lighter/faster Qwen-VL:
QWEN_VL_MODEL=mlx-community/Qwen2.5-VL-3B-Instruct-4bit ./run.sh

# GLM-OCR precision (8bit default; bf16 = max accuracy, 4bit = fastest):
GLM_OCR_MODEL=mlx-community/GLM-OCR-bf16 ./run.sh
```

### Command-line use (no UI)

```bash
source .venv/bin/activate
python ocr_core.py path/to/document.png Text     # or: Table | Formula
```

## 📁 Project layout

| File                | Purpose                                                          |
| ------------------- | ---------------------------------------------------------------- |
| `app.py`            | Gradio multi-engine UI (parsing + JSON extraction tabs).         |
| `qwen_vl_engine.py` | Qwen2.5-VL engine (default; best Arabic).                        |
| `paddle_engine.py`  | PaddleOCR PP-OCRv5 engine (fast CPU, per-language).              |
| `paddle_core.py`    | PaddleOCR loader/helpers.                                        |
| `ocr_core.py`       | GLM-OCR loader + OCR/JSON functions, PDF rasterization.          |
| `requirements.txt`  | Dependencies (mlx-vlm from git, paddleocr, gradio 6, PyMuPDF).   |
| `setup.sh`          | One-time venv + install.                                         |
| `run.sh`            | Launch the UI with sensible model defaults.                      |
| `glm-ocr-saas-roadmap.html` | Reference roadmap for the productionized SaaS build.    |

## 🗺️ Where this goes next

When local results look good, the path toward the roadmap is to replace the
in-process model load with the **OpenAI-compatible mlx-vlm server**
(`mlx_vlm.server --trust-remote-code`) and point a FastAPI gateway at it — the
seam between "local test bench" and "Phase 1 OCR service." For layout-aware
Markdown + region JSON, add the official **GLM-OCR SDK** (`zai-org/GLM-OCR`,
runs PP-DocLayout-V3 before OCR) in a separate environment.

## 🔗 Sources

- [Celia Labs](https://celialabs.ai)
- [GLM-OCR (zai-org, Hugging Face)](https://huggingface.co/zai-org/GLM-OCR)
- [mlx-vlm](https://github.com/Blaizzy/mlx-vlm)
- [Qwen2.5-VL (mlx-community)](https://huggingface.co/mlx-community)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">
<sub>Built with ❤️ for Apple Silicon · <a href="https://celialabs.ai">Celia Labs</a></sub>
</div>
