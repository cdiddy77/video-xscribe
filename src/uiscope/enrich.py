"""Stage 4 - enrich.

Turns pixels into greppable text so the primary artifact can be markdown.
A 2h session yields a few hundred keyframes; at ~1.5k tokens each they will
never fit in one context. OCR plus a short structured caption per frame does
fit, and the agent only opens the actual PNG when it needs spatial layout.

Both passes are optional and independently cached per frame.

  OCR   pytesseract if installed. Field labels, column headers and menu items
        are most of the schema and they survive as plain text.
  VLM   any OpenAI-compatible /v1/chat/completions endpoint - point it at the
        local vLLM server and captioning is effectively free.
"""
from __future__ import annotations

import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

# Longest edge the frame is downscaled to before being sent. This is a real
# quality knob, not a formality: a dense enterprise UI at 3138x2108 halved to
# 1568 loses the small field labels and column headers that are most of the
# schema. Models doing native dynamic resolution (the Qwen-VL family) read the
# full frame happily - the cost is visual tokens, roughly (w*h)/784 of them.
MAX_EDGE = 1568
JPEG_QUALITY = 92

PROMPT = """You are reverse-engineering an application from a screen recording.
Describe ONLY what is visible in this screenshot.

Return strict JSON, no markdown fences, with these keys:
  "kind": one of list_view, detail_form, modal, dropdown_open, nav, chart,
          error, login, settings, other
  "title": the screen or dialog title as shown, or ""
  "summary": one or two sentences on what this screen does
  "entities": business objects named on screen (e.g. Invoice, Patient, Claim)
  "fields": array of {"label": str, "value_kind": one of text/number/date/
            currency/enum/boolean/id/reference/unknown, "required": bool|null}
  "enum_values": visible option lists, e.g. status choices in an open dropdown
  "actions": buttons or controls, by their visible label
  "relations": phrases suggesting links between objects, e.g. "Claim belongs to
               Patient", inferred only from visible layout or labels
"""


def _b64_jpeg(path: Path, max_edge: int = MAX_EDGE) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode()


def ocr_image(path: Path) -> str:
    import pytesseract
    return pytesseract.image_to_string(Image.open(path)).strip()


def caption_image(path: Path, base_url: str, model: str, context: str = "",
                  timeout: float = 120.0, max_tokens: int = 2048,
                  max_edge: int = MAX_EDGE) -> dict:
    import urllib.request

    user = [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{_b64_jpeg(path, max_edge)}"}},
        {"type": "text", "text": PROMPT + (
            f"\n\nWhat the narrator was saying around this moment (context "
            f"only, describe the image):\n{context[:1200]}" if context else "")},
    ]
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0.1,
    }).encode()
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("UISCOPE_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())

    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content")
    if not text or not text.strip():
        # A reasoning model returns content=None when it spends the whole token
        # budget on its thinking trace, so the answer never gets emitted. That
        # is a configuration problem, not a bad frame - say which, because the
        # caller only records the message.
        finish = choice.get("finish_reason")
        if finish == "length":
            raise RuntimeError(
                f"{model} hit max_tokens ({max_tokens}) before answering. If it is "
                f"a reasoning model, the thinking trace consumed the budget: raise "
                f"--vlm-max-tokens or serve a non-reasoning vision model.")
        raise RuntimeError(f"{model} returned an empty caption (finish_reason={finish})")

    return _parse_caption(text.strip(), choice.get("finish_reason"), max_tokens)


def _parse_caption(text: str, finish_reason: str | None = None,
                   max_tokens: int = 2048) -> dict:
    """Turn the model's reply into a caption dict.

    Truncation is treated as a failure rather than a caption. A JSON object cut
    off mid-field cannot be parsed, and the unparsed fallback would otherwise
    cache the fragment as a successful caption that no later run ever retries -
    silently losing the field list on exactly the dense screens worth having.
    """
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    if finish_reason == "length":
        raise RuntimeError(
            f"caption truncated at max_tokens ({max_tokens}) and did not parse. "
            f"Dense screens need a larger budget: raise --vlm-max-tokens.")
    # Not truncated, just not JSON - keep the prose, it is still worth having.
    return {"kind": "other", "summary": text[:600], "_unparsed": True}


def run(workdir: str, do_ocr: bool = True, vlm_base_url: str | None = None,
        vlm_model: str = "qwen3-vl", workers: int = 4, force: bool = False,
        vlm_max_tokens: int = 2048, vlm_timeout: float = 600.0,
        vlm_max_edge: int = MAX_EDGE, verbose: bool = True) -> None:
    from . import srtparse

    work = Path(workdir)
    doc = json.loads((work / "keyframes.json").read_text())
    kfs = [k for k in doc["keyframes"] if k.get("image")]
    edir = work / "enrich"
    edir.mkdir(parents=True, exist_ok=True)

    cues_path = work / "cues.json"
    cues = json.loads(cues_path.read_text()) if cues_path.exists() else []

    if do_ocr:
        try:
            import pytesseract  # noqa: F401
        except ImportError:
            print("[enrich] pytesseract not installed - skipping OCR "
                  "(pip install pytesseract, plus the tesseract binary)")
            do_ocr = False

    def one(kf):
        dest = edir / f"{kf['id']}.json"
        rec = {}
        if dest.exists() and not force:
            try:
                rec = json.loads(dest.read_text())
            except (json.JSONDecodeError, OSError):
                # A cache entry truncated by an interrupted run must not abort
                # the whole pass: ThreadPoolExecutor.map re-raises on the first
                # failure and every remaining frame goes unprocessed. Redo it.
                rec = {}
        img = work / kf["image"]
        changed = False
        if do_ocr and "ocr" not in rec:
            try:
                rec["ocr"] = ocr_image(img)
            except Exception as exc:
                rec["ocr_error"] = str(exc)
            changed = True
        if vlm_base_url and "caption" not in rec:
            ctx = srtparse.window_text(cues, kf["t"]) if cues else ""
            try:
                rec["caption"] = caption_image(img, vlm_base_url, vlm_model, ctx,
                                               timeout=vlm_timeout,
                                               max_tokens=vlm_max_tokens,
                                               max_edge=vlm_max_edge)
            except Exception as exc:
                rec["caption_error"] = str(exc)
            changed = True
        if changed:
            dest.write_text(json.dumps(rec, indent=2))
        return rec

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(one, kfs)):
            if verbose and (i + 1) % 25 == 0:
                print(f"[enrich]   {i + 1}/{len(kfs)}", flush=True)

    if verbose:
        print(f"[enrich] done: {len(kfs)} frames "
              f"(ocr={'on' if do_ocr else 'off'}, vlm={'on' if vlm_base_url else 'off'})")
