"""Stage 5 - assemble.

Emits the bundle an agent actually reads:

  index.md    the spine - transcript in chronological order with keyframes
              woven in at their timestamps, each carrying its caption, field
              list and OCR excerpt inline, plus a relative path to the PNG.
  manifest.json  the same data structured, for programmatic slicing
              ("every dropdown_open frame").
  frames/     full-resolution PNGs, opened only when layout matters.
  ocr/        full OCR text per frame, greppable.

The design is progressive disclosure: grep the markdown for candidate field
names first, open images second.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

OCR_EXCERPT = 700

_AGENT_HEAD = """# UI session bundle

Reverse-engineering material from a screen recording of an application, with
the presenter's narration.

## What is here

- `index.md` - primary artifact. Narration in chronological order with
  screenshots interleaved at their timestamps. Start here.
- `manifest.json` - the same keyframes as structured records{manifest_use}.
- `frames/*.png` - full-resolution screenshots. Read these when you need spatial
  layout: nesting, grouping, which panel a control belongs to.
- `ocr/*.txt` - raw OCR per frame. Grep here for candidate field and column
  names before opening any image.

## Suggested approach for schema reconstruction
"""

_AGENT_STEPS_CAPTIONED = """
1. Grep `ocr/` for repeated capitalised labels - these are usually field and
   column names. Repetition across screens implies a shared entity.
2. Filter `manifest.json` for `kind == "list_view"` - column sets are close to
   table projections. `kind == "detail_form"` gives the fuller attribute list.
3. Filter for `kind == "dropdown_open"` and read `caption.enum_values` - these
   are literal enum domains and are hard to recover any other way.
4. Read `caption.relations` and the surrounding narration for cardinality. The
   presenter usually states relationships out loud even when the UI hides them.
5. Only then open PNGs, for the screens where nesting or grouping is ambiguous.
"""

# Without a vision model there is no `caption` object at all, so the filters
# above would send you looking for keys that are not there. OCR and the
# narration carry the same information in a less structured form.
_AGENT_STEPS_OCR_ONLY = """
**This bundle has no captions** - it was built without a vision model, so every
frame's `caption` is `null`. Ignore any advice about `caption.kind`,
`caption.enum_values` or `caption.relations`; those keys do not exist here.
Work from OCR, the narration and the images instead.

1. Grep `ocr/` for repeated capitalised labels - these are usually field and
   column names. Repetition across screens implies a shared entity.
2. Frames whose `triggers` include `change` were captured because the screen
   changed. Open dropdowns and dialogs are concentrated here, and their option
   lists appear verbatim in the corresponding `ocr/*.txt`.
3. For enum domains, read the OCR of `change` frames around the moment the
   narrator says "status", "type" or "dropdown" in `index.md`. The option list
   is usually a run of short lines with no surrounding punctuation.
4. Read the narration in `index.md` for relationships and cardinality. The
   presenter usually states these out loud even when the UI hides them.
5. Open PNGs for anything the OCR leaves ambiguous - grouping and nesting in
   particular survive poorly in flat text.

Re-running `enrich` with `--vlm-base-url` and then `assemble` adds the caption
structure without repeating any decode or capture work.
"""

_AGENT_CAVEATS = """
## Caveats

- {generated} are machine-generated and contain errors. The screenshot is
  ground truth; when they disagree, open the image.
- `triggers` on each frame says why it was captured. `deixis` means the narrator
  was pointing at something, and those frames tend to be the highest signal.
- Cursor trails, when present, are drawn in orange and are heuristic. Treat the
  endpoint marker as approximate.
"""


def agent_readme(has_captions: bool) -> str:
    """The bundle's own instructions, matched to what it actually contains."""
    return (
        _AGENT_HEAD.format(manifest_use=(
            ". Use for filtering, e.g. every frame whose `caption.kind` is "
            "`dropdown_open` (those reveal enums)" if has_captions else
            " (no `caption` field - see below)"))
        + (_AGENT_STEPS_CAPTIONED if has_captions else _AGENT_STEPS_OCR_ONLY)
        + _AGENT_CAVEATS.format(
            generated="Captions and OCR" if has_captions else "OCR results")
    )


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


def run(workdir: str, outdir: str, title: str = "UI session", verbose: bool = True) -> Path:
    work, out = Path(workdir), Path(outdir)
    doc = json.loads((work / "keyframes.json").read_text())
    kfs = [k for k in doc["keyframes"] if k.get("image")]
    meta = json.loads((work / "scan.json").read_text())
    cues_path = work / "cues.json"
    cues = json.loads(cues_path.read_text()) if cues_path.exists() else []

    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "ocr").mkdir(parents=True, exist_ok=True)

    records = []
    for kf in kfs:
        rec = dict(kf)
        epath = work / "enrich" / f"{kf['id']}.json"
        enr = json.loads(epath.read_text()) if epath.exists() else {}
        rec["caption"] = enr.get("caption")
        ocr = enr.get("ocr", "")
        _link(work / kf["image"], out / "frames" / f"{kf['id']}.png")
        if ocr:
            (out / "ocr" / f"{kf['id']}.txt").write_text(ocr)
            rec["ocr_file"] = f"ocr/{kf['id']}.txt"
        rec["ocr_excerpt"] = " ".join(ocr.split())[:OCR_EXCERPT]
        rec["image"] = f"frames/{kf['id']}.png"
        records.append(rec)

    # --- index.md: chronological merge of cues and frames ---
    events = [{"t": c["start"], "kind": "cue", "data": c} for c in cues]
    events += [{"t": r["t"], "kind": "frame", "data": r} for r in records]
    events.sort(key=lambda e: (e["t"], 0 if e["kind"] == "cue" else 1))

    L: list[str] = [
        f"# {title}",
        "",
        f"Source: `{Path(meta['video']).name}` - {meta['duration'] / 60:.1f} min, "
        f"{meta['video_width']}x{meta['video_height']}. "
        f"{len(records)} keyframes. See `README_FOR_AGENT.md` first.",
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
            bits.append("also seen at " + ", ".join(_fmt_ts(x) for x in d["also_at"][:6]))
        L.append("*" + " | ".join(bits) + "*")
        L.append("")
        if cap.get("summary"):
            L.append(cap["summary"])
            L.append("")
        if cap.get("entities"):
            L.append(f"- **entities:** {', '.join(map(str, cap['entities']))}")
        if cap.get("fields"):
            fs = []
            for f in cap["fields"]:
                if isinstance(f, dict):
                    req = " *" if f.get("required") else ""
                    fs.append(f"{f.get('label', '?')} ({f.get('value_kind', 'unknown')}){req}")
                else:
                    fs.append(str(f))
            L.append(f"- **fields:** {'; '.join(fs)}")
        if cap.get("enum_values"):
            L.append(f"- **enum values:** {json.dumps(cap['enum_values'], ensure_ascii=False)}")
        if cap.get("actions"):
            L.append(f"- **actions:** {', '.join(map(str, cap['actions']))}")
        if cap.get("relations"):
            L.append(f"- **relations:** {'; '.join(map(str, cap['relations']))}")
        L.append(f"- **image:** `{d['image']}`"
                 + (f" | **ocr:** `{d['ocr_file']}`" if d.get("ocr_file") else ""))
        if d.get("ocr_excerpt"):
            L.append(f"- **ocr:** {d['ocr_excerpt']}")
        L.append("")

    has_captions = any(r.get("caption") for r in records)
    (out / "index.md").write_text("\n".join(L))
    (out / "README_FOR_AGENT.md").write_text(agent_readme(has_captions))
    (out / "manifest.json").write_text(json.dumps({
        "source": meta["video"],
        "duration": meta["duration"],
        "resolution": [meta["video_width"], meta["video_height"]],
        "select_config": doc.get("config", {}),
        "keyframes": records,
    }, indent=2))

    if verbose:
        size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
        print(f"[assemble] bundle at {out} - {len(records)} frames, "
              f"index.md {len((out / 'index.md').read_text()) / 1000:.0f}k chars, "
              f"{size / 1e6:.0f} MB total")
    return out
