"""Stage 5 - enrich.

Turns pixels into greppable text so the primary artifact can be markdown.
A long video yields hundreds of keyframes; at ~1.5k tokens each they will
never fit in one context. OCR plus a short structured caption per frame does
fit, and the agent only opens the actual PNG when it needs spatial layout.

Both passes are optional and independently cached per frame.

  OCR   tesseract, via pytesseract. Slide text, code, labels and headings
        survive as plain text.
  VLM   any OpenAI-compatible /v1/chat/completions endpoint. What it is asked
        for depends on the profile - see `profiles.py`.
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import profiles

# Longest edge the frame is downscaled to before being sent. This is a real
# quality knob, not a formality: a dense 4K screen halved to 1568 loses the
# small labels and column headers that are most of what is worth reading. Models doing native dynamic resolution (the Qwen-VL family) read the
# full frame happily - the cost is visual tokens, roughly (w*h)/784 of them.
MAX_EDGE = 1568
JPEG_QUALITY = 92

PROMPT = profiles.get("ui").caption_prompt   # kept for callers of the old name


def _b64_jpeg(path: Path, max_edge: int = MAX_EDGE) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode()


def ocr_image(path: Path, lang: str = "eng") -> str:
    import pytesseract
    return pytesseract.image_to_string(Image.open(path), lang=lang).strip()


def caption_image(path: Path, base_url: str, model: str, context: str = "",
                  timeout: float = 120.0, max_tokens: int = 2048,
                  max_edge: int = MAX_EDGE, prompt: str | None = None,
                  context_label: str = "What was being said") -> dict:
    import urllib.request

    prompt = prompt or profiles.get(None).caption_prompt

    user = [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{_b64_jpeg(path, max_edge)}"}},
        {"type": "text", "text": prompt + (
            f"\n\n{context_label} around this moment (context only, describe "
            f"the image):\n{context[:1200]}" if context else "")},
    ]
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0.1,
    }).encode()
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("XSCRIBE_API_KEY")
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
        vlm_max_edge: int = MAX_EDGE, ocr_lang: str = "eng",
        ocr_workers: int | None = None, profile: str | None = None,
        prompt_file: str | None = None, verbose: bool = True) -> None:
    from . import srtparse

    work = Path(workdir)
    doc = json.loads((work / "keyframes.json").read_text())
    prof = profiles.get(profile or doc.get("config", {}).get("profile"))
    prompt = Path(prompt_file).read_text() if prompt_file else prof.caption_prompt
    kfs = [k for k in doc["keyframes"] if k.get("image")]
    edir = work / "enrich"
    edir.mkdir(parents=True, exist_ok=True)

    cues_path = work / "cues.json"
    cues = json.loads(cues_path.read_text()) if cues_path.exists() else []

    if do_ocr and shutil.which("tesseract") is None:
        # OCR is half of what this tool is for, so a missing binary is an
        # error rather than a quietly thinner bundle.
        raise SystemExit(
            "tesseract not found on PATH. Install it (apt-get install "
            "tesseract-ocr / brew install tesseract), or pass --no-ocr.")
    if do_ocr:
        # Tesseract threads each page across four cores by default, which
        # fights the pool below. One thread per page and a page per core is
        # several times faster over a few hundred frames.
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    if ocr_workers is None:
        ocr_workers = max(1, min(16, (os.cpu_count() or 4) - 1))

    def one(kf, ocr: bool, vlm: bool):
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
            # `select` renumbers frames on every run, so f0012 may now be a
            # different moment than the one this record describes. Records
            # written before the timestamp was stored are taken on trust.
            if rec.get("t", kf["t"]) != kf["t"]:
                rec = {}
        img = work / kf["image"]
        changed = False
        if ocr and "ocr" not in rec:
            rec.pop("ocr_error", None)
            try:
                rec["ocr"] = ocr_image(img, ocr_lang)
            except Exception as exc:
                rec["ocr_error"] = str(exc)
            changed = True
        if vlm and "caption" not in rec:
            rec.pop("caption_error", None)
            ctx = srtparse.window_text(cues, kf["t"]) if cues else ""
            try:
                rec["caption"] = caption_image(img, vlm_base_url, vlm_model, ctx,
                                               timeout=vlm_timeout,
                                               max_tokens=vlm_max_tokens,
                                               max_edge=vlm_max_edge,
                                               prompt=prompt,
                                               context_label=prof.context_label)
            except Exception as exc:
                rec["caption_error"] = str(exc)
            changed = True
        if changed:
            rec["t"] = kf["t"]
            dest.write_text(json.dumps(rec, indent=2))
        return rec

    # Two passes with separate pools: OCR is bound by local cores, captioning
    # by whatever the endpoint can batch, and the right width for one is wrong
    # for the other.
    failed: dict[str, list[str]] = {"ocr": [], "caption": []}
    for label, on, width in (("ocr", do_ocr, ocr_workers),
                             ("caption", bool(vlm_base_url), workers)):
        if not on:
            continue
        with ThreadPoolExecutor(max_workers=max(1, width)) as pool:
            job = lambda kf, _l=label: one(kf, _l == "ocr", _l == "caption")  # noqa: E731
            for i, rec in enumerate(pool.map(job, kfs)):
                if f"{label}_error" in rec:
                    failed[label].append(rec[f"{label}_error"])
                if verbose and (i + 1) % 100 == 0:
                    print(f"[enrich]   {label} {i + 1}/{len(kfs)}", flush=True)

    if verbose:
        print(f"[enrich] done: {len(kfs)} frames "
              f"(ocr={'on' if do_ocr else 'off'}, vlm={'on' if vlm_base_url else 'off'})")
        for label, errs in failed.items():
            if errs:
                print(f"[enrich] WARNING: {label} failed on {len(errs)}/{len(kfs)} "
                      f"frames - re-run enrich to retry. First error: {errs[0]}")
