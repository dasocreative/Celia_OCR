"""
app.py — Gradio test UI for MLX GLM-OCR on Apple Silicon.

Drag in an image or PDF, pick a task, get structured markdown/JSON back.
Run:  python app.py   (then open http://localhost:7860)
"""

from __future__ import annotations

import json

import gradio as gr

import ocr_core
import paddle_engine
import qwen_vl_engine

# Engine labels for the document-parsing tab.
ENGINE_GLM = "GLM-OCR (VLM · tables/formulas)"
ENGINE_PADDLE = "PaddleOCR (fast · Arabic/Latin)"
ENGINE_QWEN = "Qwen2.5-VL (VLM · best Arabic)"

# A couple of ready-made schemas for the structured-extraction tab.
PRESET_SCHEMAS = {
    "Invoice": {
        "invoice_number": "",
        "date": "",
        "vendor": "",
        "items": [],
        "subtotal": "",
        "tax": "",
        "total": "",
    },
    "ID card": {
        "id_number": "",
        "last_name": "",
        "first_name": "",
        "date_of_birth": "",
        "address": {"street": "", "city": "", "state": "", "zip_code": ""},
        "dates": {"issue_date": "", "expiration_date": ""},
        "sex": "",
    },
    "Generic document": {"title": "", "author": "", "date": "", "content": ""},
}


def _do_parse(file_obj, engine, task, paddle_lang, max_tokens, progress=gr.Progress()):
    if file_obj is None:
        return "Upload an image or PDF first."

    def _cb(done, total):
        progress(done / total, desc=f"Page {done}/{total}")

    progress(0, desc="Loading model / running OCR...")
    try:
        if engine == ENGINE_PADDLE:
            return paddle_engine.ocr_file(
                file_obj.name, lang=paddle_lang, progress=_cb
            )
        if engine == ENGINE_QWEN:
            return qwen_vl_engine.ocr_file(
                file_obj.name, max_tokens=int(max_tokens), progress=_cb
            )
        return ocr_core.ocr_file(
            file_obj.name, task=task, max_tokens=int(max_tokens), progress=_cb
        )
    except Exception as e:  # surface errors in the UI instead of the console
        return f"Error: {e}"


def _on_engine_change(engine):
    """Show the controls relevant to the selected engine."""
    is_paddle = engine == ENGINE_PADDLE
    is_glm = engine == ENGINE_GLM
    # Both VLM engines (GLM, Qwen) use max-tokens; only GLM has the task radio;
    # only PaddleOCR has the language dropdown.
    return (
        gr.update(visible=is_paddle),        # paddle language dropdown
        gr.update(visible=is_glm),           # GLM task radio
        gr.update(visible=not is_paddle),    # max-tokens slider (GLM + Qwen)
    )


def _do_extract(file_obj, preset, custom_schema, max_tokens):
    if file_obj is None:
        return {"error": "Upload an image or PDF first."}

    schema_text = (custom_schema or "").strip()
    if schema_text:
        try:
            schema = json.loads(schema_text)
        except json.JSONDecodeError as e:
            return {"error": f"Custom schema is not valid JSON: {e}"}
    else:
        schema = PRESET_SCHEMAS[preset]

    path = file_obj.name
    if path.lower().endswith(".pdf"):
        # Structured extraction runs on a single page — use page 1.
        path = ocr_core.pdf_to_images(path)[0]

    try:
        return ocr_core.run_json_extraction(path, schema, int(max_tokens))
    except Exception as e:
        return {"error": str(e)}


with gr.Blocks(title="Celia OCR · Qwen-VL + PaddleOCR (Apple Silicon)") as demo:
    gr.Markdown(
        "# Celia OCR — local test bench\n"
        f"**Qwen2.5-VL** (`{qwen_vl_engine.MODEL_ID}`, Metal GPU) — best Arabic "
        "accuracy (VLM, default) · "
        "**PaddleOCR** (PP-OCRv5, CPU) — fastest, decent Arabic · "
        f"**GLM-OCR** (`{ocr_core.MODEL_ID}`, Metal GPU) — tables/formulas & "
        "structured JSON. Pick the engine per request. The first request to a "
        "VLM engine is slow (model load + shader compile); later ones are fast."
    )

    with gr.Tab("Document parsing"):
        with gr.Row():
            with gr.Column():
                f_in = gr.File(
                    label="Image or PDF",
                    file_types=["image", ".pdf"],
                )
                engine = gr.Radio(
                    choices=[ENGINE_QWEN, ENGINE_PADDLE, ENGINE_GLM],
                    value=ENGINE_QWEN,
                    label="Engine",
                    info="Qwen2.5-VL: best Arabic accuracy (VLM, default). "
                    "PaddleOCR: fastest, decent Arabic. GLM-OCR: tables/formulas.",
                )
                # Shown only for PaddleOCR.
                paddle_lang = gr.Dropdown(
                    choices=list(paddle_engine.PADDLE_LANGS.keys()),
                    value="Arabic",
                    label="Language",
                    visible=False,
                )
                # Shown only for GLM-OCR.
                task = gr.Radio(
                    choices=list(ocr_core.TASK_PROMPTS.keys()),
                    value="Text",
                    label="Task",
                    visible=False,
                )
                # Shown for the VLM engines (Qwen + GLM); default engine is Qwen.
                mt = gr.Slider(
                    256, 4096, value=1024, step=256,
                    label="Max tokens (higher = slower; raise for long/dense pages)",
                    visible=True,
                )
                go = gr.Button("Run OCR", variant="primary")
            with gr.Column():
                # gradio 6.x removed the show_copy_button arg (copy is built in).
                out = gr.Textbox(label="Result (markdown)", lines=24)
        engine.change(_on_engine_change, engine, [paddle_lang, task, mt])
        go.click(_do_parse, [f_in, engine, task, paddle_lang, mt], out)

    with gr.Tab("Structured extraction (JSON)"):
        gr.Markdown(
            "Uses **GLM-OCR** (schema-guided extraction). PaddleOCR does plain "
            "text recognition only, so it isn't offered here."
        )
        with gr.Row():
            with gr.Column():
                f_in2 = gr.File(label="Image or PDF", file_types=["image", ".pdf"])
                preset = gr.Dropdown(
                    choices=list(PRESET_SCHEMAS.keys()),
                    value="Invoice",
                    label="Preset schema",
                )
                custom = gr.Code(
                    label="Custom JSON schema (optional — overrides preset)",
                    language="json",
                )
                mt2 = gr.Slider(256, 2048, value=1024, step=128, label="Max tokens")
                go2 = gr.Button("Extract fields", variant="primary")
            with gr.Column():
                out2 = gr.JSON(label="Extracted fields")
        go2.click(_do_extract, [f_in2, preset, custom, mt2], out2)

    gr.Markdown(
        "---\nTip: switch precision by setting `GLM_OCR_MODEL` "
        "(e.g. `mlx-community/GLM-OCR-8bit`) before launching."
    )


if __name__ == "__main__":
    # NOTE: the model is loaded lazily on the first request (inside Gradio's
    # worker thread). Warming it up on the main thread here does NOT work —
    # MLX's GPU stream is thread-bound, so a main-thread-loaded model raises
    # "There is no Stream(gpu, 1) in current thread" when used by a worker.
    # So the first OCR click pays the one-time load (~6 s cached; longer on a
    # cold cache while weights download). Every later request is fast.
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
