"""xscribe - turn a video into something an agent can read.

    xscribe run talk.mp4

transcribes the speech, samples the picture once a second, keeps the frames
that differ, OCRs them, and writes a bundle to talk.xscribe/ - a markdown
index of what was said with what was on screen, plus the frames themselves.

Six stages, each cached and independently re-runnable:

    scan        one cheap low-res decode pass -> frame cache + change timeline
    transcribe  speech -> timed transcript (skipped if you pass --srt)
    select      interval + pixel-change + transcript triggers -> keyframes
    capture     pull full-resolution frames
    enrich      OCR, and optionally vision-model captions
    assemble    emit index.md + manifest.json + frames/ + ocr/

Re-tune `select` as often as you like; it never re-decodes the video.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import (__version__, assemble, capture, enrich, profiles, scan, select,
               transcribe)


def _scan_args(p):
    g = p.add_argument_group("scan")
    g.add_argument("--fps", type=float, default=4.0,
                   help="frames per second examined for changes (default 4)")
    g.add_argument("--scan-width", type=int,
                   help="scan resolution width (default 160, or 320 above 1080p)")
    g.add_argument("--scan-height", type=int,
                   help="scan resolution height (default: from the aspect ratio)")


def _transcribe_args(p):
    g = p.add_argument_group("transcribe")
    g.add_argument("--asr-model", default="small",
                   help="whisper model: tiny, base, small, medium, large-v3, "
                        "or a path (default small)")
    g.add_argument("--language", help="spoken language code, e.g. en (default: detect)")
    g.add_argument("--asr-device", default="auto", help="auto, cpu or cuda")


def _select_args(p):
    g = p.add_argument_group("select")
    g.add_argument("--srt", help="use this transcript instead of transcribing")
    g.add_argument("--interval", "--period", dest="period", type=float,
                   help=f"sample the picture every N seconds "
                        f"(default {select.DEFAULTS['period']:g})")
    g.add_argument("--keep-all", action="store_true", default=None,
                   help="keep every sampled frame, even ones identical to the last")
    g.add_argument("--max-frames", type=int, help="cap keyframes, best-scoring kept")
    g.add_argument("--change-threshold", type=int,
                   help=f"hash delta counting as a change "
                        f"(default {select.DEFAULTS['change_threshold']})")
    g.add_argument("--deixis-min-score", type=int,
                   help="transcript cue score needed to trigger a capture")
    g.add_argument("--min-gap", type=float, help="temporal dedup window in seconds")
    g.add_argument("--dup-threshold", type=int, help="hash distance below this = duplicate")


def _select_kwargs(a):
    return {k: getattr(a, k, None) for k in
            ("deixis_min_score", "change_threshold", "period", "min_gap",
             "dup_threshold", "max_frames", "keep_all", "profile")}


def _capture_args(p):
    g = p.add_argument_group("capture")
    g.add_argument("--image-format", choices=("png", "jpg"), default="png",
                   help="png is lossless; jpg is several times smaller (default png)")
    g.add_argument("--cursor-trail", action="store_true",
                   help="draw a heuristic cursor motion trail on each frame (slower)")


def _enrich_args(p):
    g = p.add_argument_group("enrich")
    g.add_argument("--no-ocr", action="store_true")
    g.add_argument("--ocr-lang", default="eng",
                   help="tesseract language(s), e.g. eng+deu (default eng)")
    g.add_argument("--ocr-workers", type=int, help="parallel OCR jobs (default: cores - 1)")
    g.add_argument("--vlm-base-url",
                   help="OpenAI-compatible base URL for captions, e.g. "
                        "http://localhost:8001/v1. Omit for OCR only. "
                        "See tools/vlm_server.py to run one locally")
    g.add_argument("--vlm-model", default="qwen3-vl")
    g.add_argument("--vlm-prompt-file", help="replace the profile's caption prompt")
    g.add_argument("--vlm-max-tokens", type=int, default=2048,
                   help="caption token budget; a truncated caption is discarded "
                        "(default 2048)")
    g.add_argument("--vlm-max-edge", type=int, default=enrich.MAX_EDGE,
                   help=f"downscale frames to this longest edge before sending "
                        f"(default {enrich.MAX_EDGE})")
    g.add_argument("--vlm-timeout", type=float, default=600.0,
                   help="per-request timeout in seconds; must cover a whole "
                        "batch on a batching server (default 600)")
    g.add_argument("--workers", type=int, default=4,
                   help="parallel caption requests and frame grabs (default 4)")


def _enrich_kwargs(a, **extra):
    return dict(do_ocr=not a.no_ocr, vlm_base_url=a.vlm_base_url,
                vlm_model=a.vlm_model, workers=a.workers,
                vlm_max_tokens=a.vlm_max_tokens, vlm_timeout=a.vlm_timeout,
                vlm_max_edge=a.vlm_max_edge, ocr_lang=a.ocr_lang,
                ocr_workers=a.ocr_workers, profile=a.profile,
                prompt_file=a.vlm_prompt_file, **extra)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="xscribe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"xscribe {__version__}")
    ap.add_argument("-w", "--work",
                    help="working directory for caches (default: OUT/.work for "
                         "`run`, ./work for single stages)")
    ap.add_argument("--profile", choices=sorted(profiles.PROFILES),
                    help="what kind of video this is: 'general' (default) or "
                         "'ui' for reconstructing an application from a demo")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", aliases=["all"], help="run every stage on a video")
    p.add_argument("video")
    p.add_argument("-o", "--out", help="bundle directory (default: <video name>.xscribe)")
    p.add_argument("--title", help="heading for index.md (default: the file name)")
    p.add_argument("--no-transcribe", action="store_true",
                   help="do not transcribe speech; frames and OCR only")
    p.add_argument("--force", action="store_true",
                   help="ignore every cache and redo all stages")
    # Also accepted after `run`, where people look for it. SUPPRESS keeps an
    # unset copy here from overwriting the global one.
    p.add_argument("--profile", choices=sorted(profiles.PROFILES),
                   default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    for add in (_scan_args, _transcribe_args, _select_args, _capture_args, _enrich_args):
        add(p)

    p = sub.add_parser("scan", help="decode pass -> frame cache + change timeline")
    p.add_argument("video")
    p.add_argument("--force", action="store_true")
    _scan_args(p)

    p = sub.add_parser("transcribe", help="speech -> transcript.srt")
    p.add_argument("video", nargs="?", help="default: the video that was scanned")
    p.add_argument("--force", action="store_true")
    _transcribe_args(p)

    p = sub.add_parser("select", help="choose keyframes")
    _select_args(p)

    p = sub.add_parser("capture", help="extract full-resolution frames")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")
    _capture_args(p)

    p = sub.add_parser("enrich", help="OCR and/or VLM captions")
    p.add_argument("--force", action="store_true")
    _enrich_args(p)

    p = sub.add_parser("assemble", help="emit the bundle")
    p.add_argument("-o", "--out", default="bundle")
    p.add_argument("--title", help="heading for index.md (default: the file name)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    if a.cmd in ("run", "all"):
        out = Path(a.out) if a.out else Path(Path(a.video).stem + ".xscribe")
        work = a.work or str(out / ".work")
        if a.srt and not Path(a.srt).is_file():
            raise SystemExit(f"no such transcript: {a.srt}")
        scan.run(a.video, work, a.fps, a.scan_width, a.scan_height, force=a.force)
        if a.srt or a.no_transcribe:
            # an earlier run's transcript must not leak into this one
            (Path(work) / "transcript.srt").unlink(missing_ok=True)
        else:
            transcribe.run(work, a.video, model=a.asr_model, language=a.language,
                           device=a.asr_device, force=a.force)
        select.run(work, a.srt, **_select_kwargs(a))
        capture.run(work, cursor_trail=a.cursor_trail, force=a.force,
                    image_format=a.image_format, workers=a.workers)
        enrich.run(work, **_enrich_kwargs(a, force=a.force))
        assemble.run(work, str(out), a.title, profile=a.profile)
        print(f"\nDone. Point an agent at {out}/ and have it read README_FOR_AGENT.md.")
        return 0

    work = a.work or "work"
    if a.cmd == "scan":
        scan.run(a.video, work, a.fps, a.scan_width, a.scan_height, force=a.force)
    elif a.cmd == "transcribe":
        transcribe.run(work, a.video, model=a.asr_model, language=a.language,
                       device=a.asr_device, force=a.force)
    elif a.cmd == "select":
        select.run(work, a.srt, **_select_kwargs(a))
    elif a.cmd == "capture":
        capture.run(work, cursor_trail=a.cursor_trail, force=a.force,
                    image_format=a.image_format, workers=a.workers)
    elif a.cmd == "enrich":
        enrich.run(work, **_enrich_kwargs(a, force=a.force))
    elif a.cmd == "assemble":
        assemble.run(work, a.out, a.title, profile=a.profile)
    return 0
