"""uiscope - build an agent-readable artifact from a UI screen recording.

Five stages, each resumable and independently cached:

    scan      one cheap low-res decode pass -> frame cache + hash timeline
    select    merge transcript / pixel-change / periodic triggers -> keyframes
    capture   pull full-res PNGs (optionally with cursor trails)
    enrich    OCR + VLM captions
    assemble  emit index.md + manifest.json bundle

Re-tune `select` as often as you like; it never re-decodes the video.
"""
from __future__ import annotations

import argparse

from . import assemble, capture, enrich, scan, select


def _add_select_args(p):
    p.add_argument("--srt", help="transcript (SRT). Omit to use pixel triggers only")
    p.add_argument("--deixis-min-score", type=int)
    p.add_argument("--change-threshold", type=int,
                   help=f"hamming delta counting as a change (default {select.DEFAULTS['change_threshold']})")
    p.add_argument("--period", type=float, help="periodic floor in seconds")
    p.add_argument("--min-gap", type=float, help="temporal dedup window in seconds")
    p.add_argument("--dup-threshold", type=int, help="hamming below this = duplicate")
    p.add_argument("--max-frames", type=int, help="cap keyframes, best-scoring kept")


def _select_kwargs(a):
    return {k: getattr(a, k, None) for k in
            ("deixis_min_score", "change_threshold", "period", "min_gap",
             "dup_threshold", "max_frames")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="uiscope", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-w", "--work", default="work", help="working directory (default: work)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="decode pass -> frame cache + hashes")
    p.add_argument("video")
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--scan-width", type=int, default=160)
    p.add_argument("--scan-height", type=int, default=90)

    p = sub.add_parser("select", help="choose keyframes")
    _add_select_args(p)

    p = sub.add_parser("capture", help="extract full-res PNGs")
    p.add_argument("--cursor-trail", action="store_true",
                   help="composite a heuristic cursor motion trail (slower)")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("enrich", help="OCR and/or VLM captions")
    p.add_argument("--no-ocr", action="store_true")
    p.add_argument("--vlm-base-url",
                   help="OpenAI-compatible base, e.g. http://localhost:8001/v1. "
                        "See tools/vlm_server.py to run one locally")
    p.add_argument("--vlm-model", default="qwen3-vl")
    p.add_argument("--vlm-max-tokens", type=int, default=2048,
                   help="caption token budget. A dense screen's field and enum "
                        "lists are long; too small a budget truncates the JSON "
                        "and the caption is discarded (default 2048)")
    p.add_argument("--vlm-max-edge", type=int, default=enrich.MAX_EDGE,
                   help=f"downscale frames to this longest edge before sending. "
                        f"Raise it for dense UIs - small labels do not survive "
                        f"downscaling (default {enrich.MAX_EDGE})")
    p.add_argument("--vlm-timeout", type=float, default=600.0,
                   help="per-request timeout in seconds. A batching server holds "
                        "a request until its batch fills, so this has to cover "
                        "the whole batch, not one caption (default 600)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("assemble", help="emit the bundle")
    p.add_argument("-o", "--out", default="bundle")
    p.add_argument("--title", default="UI session")

    p = sub.add_parser("all", help="run every stage")
    p.add_argument("video")
    p.add_argument("-o", "--out", default="bundle")
    p.add_argument("--title", default="UI session")
    p.add_argument("--fps", type=float, default=4.0)
    p.add_argument("--scan-width", type=int, default=160)
    p.add_argument("--scan-height", type=int, default=90)
    p.add_argument("--cursor-trail", action="store_true")
    p.add_argument("--no-ocr", action="store_true")
    p.add_argument("--vlm-base-url")
    p.add_argument("--vlm-model", default="qwen3-vl")
    p.add_argument("--vlm-max-tokens", type=int, default=2048)
    p.add_argument("--vlm-max-edge", type=int, default=enrich.MAX_EDGE)
    p.add_argument("--vlm-timeout", type=float, default=600.0)
    p.add_argument("--workers", type=int, default=4)
    _add_select_args(p)

    a = ap.parse_args(argv)

    if a.cmd == "scan":
        scan.run(a.video, a.work, a.fps, a.scan_width, a.scan_height)
    elif a.cmd == "select":
        select.run(a.work, a.srt, **_select_kwargs(a))
    elif a.cmd == "capture":
        capture.run(a.work, cursor_trail=a.cursor_trail, force=a.force)
    elif a.cmd == "enrich":
        enrich.run(a.work, do_ocr=not a.no_ocr, vlm_base_url=a.vlm_base_url,
                   vlm_model=a.vlm_model, workers=a.workers, force=a.force,
                   vlm_max_tokens=a.vlm_max_tokens, vlm_timeout=a.vlm_timeout,
                   vlm_max_edge=a.vlm_max_edge)
    elif a.cmd == "assemble":
        assemble.run(a.work, a.out, a.title)
    elif a.cmd == "all":
        scan.run(a.video, a.work, a.fps, a.scan_width, a.scan_height)
        select.run(a.work, a.srt, **_select_kwargs(a))
        capture.run(a.work, cursor_trail=a.cursor_trail)
        enrich.run(a.work, do_ocr=not a.no_ocr, vlm_base_url=a.vlm_base_url,
                   vlm_model=a.vlm_model, workers=a.workers,
                   vlm_max_tokens=a.vlm_max_tokens, vlm_timeout=a.vlm_timeout,
                   vlm_max_edge=a.vlm_max_edge)
        assemble.run(a.work, a.out, a.title)
    return 0
