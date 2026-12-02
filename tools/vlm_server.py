#!/usr/bin/env python
"""A minimal OpenAI-compatible vision endpoint backed by transformers.

`xscribe enrich` speaks to any `/v1/chat/completions` that accepts an image in
the message content. This serves one locally so that captioning does not depend
on an external service existing.

    python tools/vlm_server.py --model Qwen/Qwen2.5-VL-7B-Instruct --port 8001
    xscribe -w work enrich --vlm-base-url http://localhost:8001/v1 \
                           --vlm-model Qwen/Qwen2.5-VL-7B-Instruct

Only the two routes `enrich` uses are implemented, and only the request fields
it sends. This is deliberately not a general OpenAI server.

Requests are dynamically batched. Decode on this class of hardware is bound by
memory bandwidth rather than compute - every generated token re-reads the whole
weight tensor - so running eight sequences through one forward pass costs
roughly what one costs, and throughput scales almost linearly with batch size.
Serialising instead made a 900-token caption take ~58s; batching is what makes
a few hundred frames practical. Run `enrich --workers 8` to keep the batch fed.

Needs its own environment (torch, transformers, accelerate, fastapi, uvicorn),
which is intentionally not a dependency of xscribe itself.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import io
import queue
import re
import threading
import time
import uuid

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

DATA_URI = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.*)$", re.S)

STATE: dict = {}
REQUESTS: "queue.Queue[Job]" = queue.Queue()


def _decode_image(url: str) -> Image.Image:
    m = DATA_URI.match(url)
    if not m:
        raise HTTPException(400, "only base64 data: image URLs are supported")
    try:
        raw = base64.b64decode(m.group(1))
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(400, f"bad base64 image: {exc}") from exc
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except OSError as exc:
        raise HTTPException(400, f"undecodable image: {exc}") from exc


def _parse_message(messages: list) -> tuple[list[Image.Image], str]:
    """Pull the images and the concatenated text out of the last user turn."""
    user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    if user is None:
        raise HTTPException(400, "no user message")
    content = user.get("content")
    if isinstance(content, str):
        return [], content
    images, texts = [], []
    for part in content or []:
        kind = part.get("type")
        if kind == "image_url":
            images.append(_decode_image((part.get("image_url") or {}).get("url", "")))
        elif kind == "text":
            texts.append(part.get("text", ""))
    return images, "\n".join(t for t in texts if t)


class Job:
    """One in-flight request, waiting on the batch worker."""

    __slots__ = ("images", "text", "max_tokens", "temperature", "done",
                 "result", "error")

    def __init__(self, images, text, max_tokens, temperature):
        self.images = images
        self.text = text
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.done = threading.Event()
        self.result: tuple[str, int, int] | None = None
        self.error: Exception | None = None


def _run_batch(jobs: list[Job]) -> None:
    processor, model = STATE["processor"], STATE["model"]
    convs = []
    for job in jobs:
        content = [{"type": "image", "image": im} for im in job.images]
        content.append({"type": "text", "text": job.text})
        convs.append([{"role": "user", "content": content}])

    # Left padding: generation continues from the last position, so right
    # padding would have short prompts resume after their own pad tokens.
    inputs = processor.apply_chat_template(
        convs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", padding=True,
    ).to(model.device)

    prompt_len = int(inputs["input_ids"].shape[1])
    temperature = max(j.temperature for j in jobs)
    kwargs = {"max_new_tokens": max(j.max_tokens for j in jobs)}
    # temperature 0 means greedy; sampling at 0 is an error, not a synonym
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=temperature)
    else:
        kwargs.update(do_sample=False)

    with torch.inference_mode():
        out = model.generate(**inputs, **kwargs)

    for i, job in enumerate(jobs):
        new = out[i][prompt_len:]
        text = processor.decode(new, skip_special_tokens=True).strip()
        job.result = (text, prompt_len, int(new.shape[0]))


def _worker(batch_size: int, wait: float) -> None:
    """Drain the queue into batches, forever."""
    while True:
        jobs = [REQUESTS.get()]
        deadline = time.monotonic() + wait
        while len(jobs) < batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                jobs.append(REQUESTS.get(timeout=remaining))
            except queue.Empty:
                break
        try:
            _run_batch(jobs)
        except Exception as exc:  # one bad batch must not kill the worker
            for job in jobs:
                job.error = exc
        finally:
            for job in jobs:
                job.done.set()


def _submit(images, text, max_tokens, temperature) -> tuple[str, int, int]:
    job = Job(images, text, max_tokens, temperature)
    REQUESTS.put(job)
    job.done.wait()
    if job.error is not None:
        raise HTTPException(500, f"generation failed: {job.error}")
    return job.result


def build_app(model_id: str) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"object": "list",
                "data": [{"id": model_id, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        images, text = _parse_message(body.get("messages") or [])
        max_tokens = int(body.get("max_tokens") or 900)
        temperature = float(body.get("temperature") or 0.0)
        t0 = time.time()
        content, ptok, ctok = _submit(images, text, max_tokens, temperature)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(t0),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "length" if ctok >= max_tokens else "stop",
            }],
            "usage": {"prompt_tokens": ptok, "completion_tokens": ctok,
                      "total_tokens": ptok + ctok},
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-pixels", type=int, default=2048 * 28 * 28,
                    help="cap on image pixels; bounds the visual token count")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="max requests per forward pass (default 8)")
    ap.add_argument("--batch-wait", type=float, default=2.0,
                    help="seconds to wait for a batch to fill (default 2.0)")
    a = ap.parse_args()

    print(f"[vlm] loading {a.model} ...", flush=True)
    processor = AutoProcessor.from_pretrained(a.model, max_pixels=a.max_pixels)
    processor.tokenizer.padding_side = "left"
    STATE["processor"] = processor
    STATE["model"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda",
    ).eval()

    threading.Thread(target=_worker, args=(a.batch_size, a.batch_wait),
                     daemon=True).start()

    free, total = torch.cuda.mem_get_info()
    print(f"[vlm] ready on http://{a.host}:{a.port}/v1  batch<={a.batch_size}  "
          f"(gpu free {free / 1e9:.1f} GB of {total / 1e9:.1f} GB)", flush=True)
    uvicorn.run(build_app(a.model), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
