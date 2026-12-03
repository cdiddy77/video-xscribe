"""Profiles: what kind of video this is, and so what to look for in it.

Everything that changes with the *subject* of the recording lives here - the
caption prompt, whether data-model vocabulary counts as a transcript trigger,
and the instructions the bundle gives its reader. The pipeline itself is the
same for every profile.

  general  any video with speech and on-screen text: talks, lectures, meetings,
           tutorials, screen shares. The default.
  ui       a walkthrough of a software application, where the goal is to
           reconstruct the system - screens, entities, fields, enums, relations.
"""
from __future__ import annotations

from dataclasses import dataclass

_GENERAL_PROMPT = """Describe ONLY what is visible in this frame from a video.

Return strict JSON, no markdown fences, with these keys:
  "kind": one of slide, document, code, terminal, webpage, app_ui, chart,
          diagram, table, whiteboard, camera, other
  "title": the heading, slide title or window title as shown, or ""
  "summary": one or two sentences on what the frame shows
  "key_text": the most important visible text, verbatim, as an array of short
              strings (headings, bullet points, labels, commands, figures)
  "topics": subjects, names, products or concepts shown
  "details": what plain OCR would lose - how a table or chart is structured,
             what a diagram connects, what is highlighted or selected. "" if
             there is nothing to add
"""

_UI_PROMPT = """You are reverse-engineering an application from a screen recording.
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

_WHAT_IS_HERE = """
## What is here

- `index.md` - primary artifact. The transcript in chronological order with
  frames interleaved at their timestamps{caption_note}. Start here.
- `manifest.json` - the same frames as structured records{manifest_use}.
- `frames/` - full-resolution frames. Open these when layout matters or the
  OCR is doubtful.
- `ocr/*.txt` - raw OCR per frame. Grep here before opening any image.
- `transcript.srt` - the transcript on its own, when there is one.
"""

_GENERAL_HEAD = """# Video bundle

A text-and-image stand-in for a video: what was said, and what was on screen
while it was being said.
""" + _WHAT_IS_HERE + """
## Suggested approach

1. Read `index.md` top to bottom for the narrative. Speech carries the
   argument; the frames carry what the speaker was showing at that moment.
2. To find where something appears, grep `ocr/` and `index.md` - on-screen text
   (slide titles, code, commands, names, figures) is usually spelled more
   reliably there than in the transcript, which mishears proper nouns.
3. Use the timestamps to line the two up: a frame's heading gives its time, and
   the transcript lines around it are what was being said.
4. Open a frame when the OCR is garbled, or when structure matters - tables,
   charts, diagrams and code indentation survive poorly as flat text.
"""

_UI_HEAD = """# UI session bundle

Reverse-engineering material from a screen recording of an application, with
the presenter's narration.
""" + _WHAT_IS_HERE + """
## Suggested approach for schema reconstruction
"""

_UI_STEPS_CAPTIONED = """
1. Grep `ocr/` for repeated capitalised labels - these are usually field and
   column names. Repetition across screens implies a shared entity.
2. Filter `manifest.json` for `kind == "list_view"` - column sets are close to
   table projections. `kind == "detail_form"` gives the fuller attribute list.
3. Filter for `kind == "dropdown_open"` and read `caption.enum_values` - these
   are literal enum domains and are hard to recover any other way.
4. Read `caption.relations` and the surrounding narration for cardinality. The
   presenter usually states relationships out loud even when the UI hides them.
5. Only then open images, for the screens where nesting or grouping is ambiguous.
"""

# Without a vision model there is no `caption` object at all, so the filters
# above would send you looking for keys that are not there. OCR and the
# narration carry the same information in a less structured form.
_UI_STEPS_OCR_ONLY = """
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
5. Open images for anything the OCR leaves ambiguous - grouping and nesting in
   particular survive poorly in flat text.
"""

_NO_CAPTIONS = """
**This bundle has no captions** - it was built without a vision model, so every
frame's `caption` is `null` and no `caption.*` key exists. Work from the OCR,
the transcript and the images instead. Re-running `enrich` with
`--vlm-base-url` and then `assemble` adds captions without repeating any decode
or capture work.
"""

_NO_TRANSCRIPT = """
**This bundle has no transcript** - the video had no audio track, or
transcription was turned off. `index.md` holds frames only.
"""

_ANSWERING = """
## Answering from this bundle

- Cite a timestamp (`00:14:32`) and a frame id (`f0123`) for each claim, so it
  can be checked against the video.
- Keep three things apart: what was said, what was shown, and what you
  inferred from them.{names}{captions}
- Before stating an exact value, name or number, or anything only one frame
  supports, open that frame.
- No new frame over a stretch of time means the picture did not visibly
  change, not that nothing happened. A very small change - one character
  typed, a cursor moving - can be folded into the frame before it.
- If the bundle cannot answer the question - the text is unreadable, the
  moment was not captured{no_speech} - say so rather than filling the gap.
"""

_CAVEATS = """
## Caveats

- {generated} are machine-generated and contain errors. The frame is ground
  truth; when they disagree, open the image.
- A frame stands for a stretch of time, not an instant. Sampled moments that
  looked the same as an earlier frame were folded into it and are listed under
  `also seen at` rather than repeated.
- `triggers` on each frame says why it was captured: `periodic` is the regular
  sampling interval, `change` means the picture changed, and `deixis` means the
  speaker was pointing at something ("as you can see here"). The last two tend
  to be the highest signal.
- Cursor trails, when present, are drawn in orange and are heuristic. Treat the
  endpoint marker as approximate.
"""


@dataclass(frozen=True)
class Profile:
    name: str
    caption_prompt: str
    schema_vocab: bool      # does data-model vocabulary count as a trigger?
    context_label: str      # how the transcript is introduced to the VLM


PROFILES = {
    "general": Profile("general", _GENERAL_PROMPT, False, "What was being said"),
    "ui": Profile("ui", _UI_PROMPT, True, "What the narrator was saying"),
}
DEFAULT = "general"


def get(name: str | None) -> Profile:
    try:
        return PROFILES[name or DEFAULT]
    except KeyError:
        raise SystemExit(f"unknown profile {name!r} - choose from {', '.join(PROFILES)}")


def agent_readme(has_captions: bool, profile: str | None = None,
                 has_transcript: bool = True) -> str:
    """The bundle's own instructions, matched to what it actually contains."""
    p = get(profile)
    generated = ["OCR results"]
    if has_captions:
        generated.insert(0, "Captions")
    if has_transcript:
        generated.append("the transcript")
    if len(generated) > 1:
        generated = ", ".join(generated[:-1]) + " and " + generated[-1]
    else:
        generated = generated[0]

    if p.name == "ui":
        manifest_use = (". Use for filtering, e.g. every frame whose `caption.kind` "
                        "is `dropdown_open` (those reveal enums)" if has_captions
                        else " (no `caption` field - see below)")
        body = _UI_HEAD + (_UI_STEPS_CAPTIONED if has_captions else _UI_STEPS_OCR_ONLY)
    else:
        manifest_use = (". Use for filtering, e.g. every frame whose `caption.kind` "
                        "is `code` or `slide`" if has_captions
                        else " (no `caption` field - see below)")
        body = _GENERAL_HEAD
    body = body.format(
        manifest_use=manifest_use,
        caption_note=(", each with a caption and an OCR excerpt" if has_captions
                      else ", each with an OCR excerpt"))
    answering = _ANSWERING.format(
        names=("\n- Speech recognition mishears names, product terms and numbers. "
               "Where one\n  matters, confirm it against text on screen."
               if has_transcript else ""),
        captions=("\n- Captions are an index for finding frames, not a record of "
                  "what they show.\n  Do not report a caption's claim without "
                  "opening the frame." if has_captions else ""),
        no_speech="" if has_transcript else ", there is no speech to go on")
    return (body
            + ("" if has_captions else _NO_CAPTIONS)
            + ("" if has_transcript else _NO_TRANSCRIPT)
            + answering
            + _CAVEATS.format(generated=generated))
