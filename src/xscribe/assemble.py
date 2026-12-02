"""Stage 6 - assemble.

Emits the bundle a reader - usually an agent - actually works from:

  index.md    the spine - transcript in chronological order with keyframes
              woven in at their timestamps, each carrying its caption and OCR
              excerpt inline, plus a relative path to the image.
  manifest.json  the same data structured, for programmatic slicing.
  frames/     full-resolution frames, opened only when layout matters.
  ocr/        full OCR text per frame, greppable.
  transcript.srt  the transcript by itself.

The design is progressive disclosure: grep the markdown first, open images
second.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from . import profiles, srtparse
from .profiles import agent_readme  # noqa: F401  (re-exported)

OCR_EXCERPT = 700

# Caption keys with their own place in the layout; everything else a profile
# (or a custom prompt) returns is listed generically underneath.
_CAPTION_HEAD_KEYS = {"kind", "title", "summary", "_unparsed"}


def _caption_lines(cap: dict) -> list[str]:
    out = []
    for key, val in cap.items():
        if key in _CAPTION_HEAD_KEYS or val in (None, "", [], {}):
            continue
        label = key.replace("_", " ")
        if key == "fields" and isinstance(val, list):
            fs = []
            for f in val:
                if isinstance(f, dict):
                    req = " *" if f.get("required") else ""
                    fs.append(f"{f.get('label', '?')} ({f.get('value_kind', 'unknown')}){req}")
                else:
                    fs.append(str(f))
            text = "; ".join(fs)
        elif isinstance(val, list) and all(isinstance(v, (str, int, float)) for v in val):
            text = "; ".join(str(v) for v in val)
        elif isinstance(val, (list, dict)):
            text = json.dumps(val, ensure_ascii=False)
        else:
            text = str(val)
        out.append(f"- **{label}:** {text}")
    return out


def _fmt_ts(t: float) -> str:
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def run(workdir: str, outdir: str, title: str | None = None,
        profile: str | None = None, verbose: bool = True) -> Path:
    work, out = Path(workdir), Path(outdir)
    doc = json.loads((work / "keyframes.json").read_text())
    kfs = [k for k in doc["keyframes"] if k.get("image")]
    meta = json.loads((work / "scan.json").read_text())
    cues_path = work / "cues.json"
    cues = json.loads(cues_path.read_text()) if cues_path.exists() else []
    profile = profile or doc.get("config", {}).get("profile")
    source = Path(meta["video"]).name
    title = title or Path(source).stem

    # Rebuilt from scratch: frame ids are reassigned by every `select`, so a
    # frames/ or ocr/ left over from an earlier assemble would mix two
    # numberings in one bundle.
    for sub in ("frames", "ocr"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
        (out / sub).mkdir(parents=True)

    records = []
    prev_ocr, prev_id = None, None
    for kf in kfs:
        rec = dict(kf)
        epath = work / "enrich" / f"{kf['id']}.json"
        enr = json.loads(epath.read_text()) if epath.exists() else {}
        if enr.get("t", kf["t"]) != kf["t"]:
            enr = {}        # describes a frame from an earlier selection
        rec["caption"] = enr.get("caption")
        ocr = enr.get("ocr", "")
        image = f"frames/{Path(kf['image']).name}"
        _link(work / kf["image"], out / image)
        if ocr:
            (out / "ocr" / f"{kf['id']}.txt").write_text(ocr)
            rec["ocr_file"] = f"ocr/{kf['id']}.txt"
        flat = " ".join(ocr.split())
        rec["ocr_excerpt"] = flat[:OCR_EXCERPT]
        # Consecutive frames often differ in a way OCR cannot see (a cursor, a
        # highlight, a speaker's face). Saying so once keeps index.md readable.
        rec["ocr_same_as"] = prev_id if flat and flat == prev_ocr else None
        if flat != prev_ocr:
            prev_ocr, prev_id = flat, kf["id"]
        rec["image"] = image
        records.append(rec)

    has_transcript = bool(cues)
    # Written from the cues index.md was built from, so the two always agree
    # whether the transcript came from `transcribe` or from --srt.
    if has_transcript:
        srtparse.write_srt(cues, out / "transcript.srt")
    elif (out / "transcript.srt").exists():
        (out / "transcript.srt").unlink()

    # --- index.md: chronological merge of cues and frames ---
    events = [{"t": c["start"], "kind": "cue", "data": c} for c in cues]
    events += [{"t": r["t"], "kind": "frame", "data": r} for r in records]
    events.sort(key=lambda e: (e["t"], 0 if e["kind"] == "cue" else 1))

    L: list[str] = [
        f"# {title}",
        "",
        f"Source: `{source}` - {meta['duration'] / 60:.1f} min, "
        f"{meta['video_width']}x{meta['video_height']}. "
        f"{len(records)} keyframes, {len(cues)} transcript cues. "
        f"See `README_FOR_AGENT.md` first.",
        "",
        "---",
        "",
    ]
    for ev in events:
        d = ev["data"]
        if ev["kind"] == "cue":
            L.append(f"`{_fmt_ts(d['start'])}` {d['text']}")
            L.append("")
            continue
        cap = d.get("caption") or {}
        L.append(f"### [{d['timecode']}] {d['id']}"
                 + (f" - {cap['title']}" if cap.get("title") else ""))
        bits = [f"triggers: {', '.join(d['triggers'])}"]
        if cap.get("kind"):
            bits.append(f"kind: {cap['kind']}")
        if d.get("also_at"):
            more = len(d["also_at"]) - 6
            bits.append("also seen at " + ", ".join(_fmt_ts(x) for x in d["also_at"][:6])
                        + (f" (+{more} more, to {_fmt_ts(d['also_at'][-1])})" if more > 0 else ""))
        L.append("*" + " | ".join(bits) + "*")
        L.append("")
        if cap.get("summary"):
            L.append(str(cap["summary"]))
            L.append("")
        L += _caption_lines(cap)
        L.append(f"- **image:** `{d['image']}`"
                 + (f" | **ocr:** `{d['ocr_file']}`" if d.get("ocr_file") else ""))
        if d.get("ocr_same_as"):
            L.append(f"- **ocr:** same text as {d['ocr_same_as']}")
        elif d.get("ocr_excerpt"):
            L.append(f"- **ocr:** {d['ocr_excerpt']}")
        L.append("")

    has_captions = any(r.get("caption") for r in records)
    (out / "index.md").write_text("\n".join(L))
    (out / "README_FOR_AGENT.md").write_text(
        agent_readme(has_captions, profile, has_transcript))
    (out / "manifest.json").write_text(json.dumps({
        "title": title,
        # the file name only: a bundle gets handed around, and the absolute
        # path of wherever it was built is nobody else's business
        "source": source,
        "duration": meta["duration"],
        "resolution": [meta["video_width"], meta["video_height"]],
        "profile": profiles.get(profile).name,
        "has_transcript": has_transcript,
        "select_config": doc.get("config", {}),
        "keyframes": records,
    }, indent=2))

    if verbose:
        size = sum(p.stat().st_size for p in out.rglob("*")
                   if p.is_file() and ".work" not in p.relative_to(out).parts)
        print(f"[assemble] bundle at {out} - {len(records)} frames, "
              f"index.md {len((out / 'index.md').read_text()) / 1000:.0f}k chars, "
              f"{size / 1e6:.0f} MB total")
    return out
