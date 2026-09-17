# uiscope

Turns a screen recording of a software demo plus its SRT transcript into a
bundle that Claude Code (or any agent) can reason over to reconstruct the
system — screens, entities, fields, enums, relationships.

Claude Code cannot ingest video. This produces the text-and-image artifact that
stands in for it.

## Install

```bash
uv sync                  # runtime deps + dev tooling
uv sync --extra ocr      # add pytesseract — most of the schema signal lives in OCR
```

Two things `uv` cannot install for you:

```bash
sudo apt-get install ffmpeg tesseract-ocr    # or: brew install ffmpeg tesseract
```

ffmpeg and ffprobe must be on PATH. Tesseract is only needed with the `ocr`
extra; without it `enrich` skips OCR and says so.

## Use

```bash
uv run uiscope -w work all demo.mp4 --srt demo.srt -o bundle \
    --cursor-trail \
    --vlm-base-url http://10.0.0.34:8000/v1 --vlm-model qwen3-vl
```

Or one stage at a time — each is cached and resumable, and `select` never
re-decodes the video, so it is cheap to re-tune:

```bash
uv run uiscope -w work scan demo.mp4
uv run uiscope -w work select --srt demo.srt --period 15 --max-frames 400
uv run uiscope -w work capture --cursor-trail
uv run uiscope -w work enrich --vlm-base-url http://10.0.0.34:8000/v1
uv run uiscope -w work assemble -o bundle
```

`python -m uiscope ...` works identically inside an activated environment.

Then point an agent at `bundle/` and tell it to read `README_FOR_AGENT.md`.

## Stages

| stage | does | cost on 2h |
|---|---|---|
| `scan` | one low-res decode pass → frame cache, hash timeline, local-change grid | a few min, ~415 MB cache |
| `select` | merge transcript / pixel / periodic triggers → keyframe list | seconds |
| `capture` | full-res PNG per keyframe, optional cursor trail | ~1–4 min |
| `enrich` | OCR + structured VLM caption per frame | depends on endpoint |
| `assemble` | `index.md`, `manifest.json`, `frames/`, `ocr/` | seconds |

## Triggers

Three sources, unioned then deduplicated:

- **deixis** — the narrator is pointing at something (`if I click here`,
  `notice`, `this brings up`). Fires at offsets *after* the cue start, because
  narration leads action by roughly half a second to two seconds. SRT has no
  word-level timings, so the offsets (`0.6, 1.8, 3.2s`) are a spread rather than
  a point estimate; three grabs is cheaper than missing the moment.
- **change** — two pixel metrics. A global perceptual hash catches page
  navigations. A local grid metric catches dropdowns, tooltips and validation
  errors, which barely move the global hash at all.
- **periodic** — a floor, default every 20s, so there are no dark gaps.

## Three things the test run settled

These were all found by running the pipeline against a synthetic session with a
dropdown open for only 1.5 seconds. Each is a case where the obvious design is
wrong, so they are worth knowing before you tune anything.

**A global hash cannot see a dropdown.** Opening one moved the 64-bit dhash by 4
bits where a page navigation moved it by 17 — under any threshold that isn't
also firing on noise. Hence the local grid. But it has to be the mean of the
*absolute* per-pixel differences per cell, not the difference of cell means:
dropdowns are dark text on a light panel over a light background, and the signed
means cancel almost exactly. And the metric is the mean of the top-k cells
rather than the single max, because a moving cursor lights one cell while a
panel lights several adjacent ones — that change alone moved the cursor noise
floor from 11.2 to 2.8 against a dropdown signal of 8.7.

**Pixels decide *when*, narration decides *what*.** When a deixis candidate and a
change candidate merge, the change timestamp must win. Deixis timing is a
guessed offset from a cue start; the change timestamp is the observed moment the
screen settled. Keeping the deixis time captured the instant *before* the
dropdown opened — the frame looked fine and was useless. The two priorities are
separate tables in `select.py` for this reason.

**Never dedup a change-triggered frame.** At scan resolution a small panel over
its own background is nearly indistinguishable from the background, so
perceptual dedup discards exactly the frames carrying enum domains. The change
detector has already proven the screen differs; redundancy is bounded by
`min_gap` and `--max-frames` instead.

After all three fixes the 1.5s dropdown was captured and OCR recovered all four
status values — the single highest-value frame in the session, and the one the
naive design missed completely.

## Tuning

`scan` prints the observed distributions of both change metrics; `select` prints
the auto-chosen local threshold alongside the median and p99. If you are getting
too many frames, raise `--change-threshold` and `--period`, or cap with
`--max-frames` (keeps the best-scoring). Too few: lower `--deixis-min-score` to
1, which fires on schema vocabulary alone.

For dense UIs at 4K, raise `--scan-width 320 --scan-height 180`. The default
160×90 is tuned for 1080p; the local metric loses small panels below that.

Budget roughly 150–400 keyframes for a 2h session. `index.md` stays in the low
hundreds of KB, which fits in context; the PNGs are opened selectively.

## Cursor trails

`--cursor-trail` composites the pointer path over the preceding 2s as a fading
orange line with an endpoint marker. Mouse movement carries a lot of
demonstrator intent — "this column is the foreign key" while hovering over it —
but produces almost no pixel change, so a still frame loses it entirely. The
trail converts that temporal signal into a spatial one a vision model can read.

Detection is heuristic: a short window is decoded at moderate resolution,
consecutive frames are differenced, and the centroid is accepted only when the
change is small and localised. When the screen is busy it reports nothing rather
than guessing, so absence of a trail means low confidence, not a stationary
mouse. If your recording has no visible cursor, leave the flag off.

## Captions

`enrich` does two independent passes: OCR, and a structured caption from a
vision model. The caption pass is what produces `kind`, `entities`, `fields`,
`enum_values` and `relations` — the structure the agent filters on. OCR alone
gives you raw text with no shape to it.

Nothing here assumes a running model. `--vlm-base-url` takes any
OpenAI-compatible `/v1/chat/completions`; without it the pass is skipped and
the bundle ships with `caption: null` on every frame. To serve one locally:

```bash
uv venv ungitable/vlm/.venv
uv pip install --python ungitable/vlm/.venv/bin/python \
    --index-url https://download.pytorch.org/whl/cu130 torch torchvision
uv pip install --python ungitable/vlm/.venv/bin/python \
    transformers accelerate fastapi uvicorn pillow huggingface_hub

ungitable/vlm/.venv/bin/python tools/vlm_server.py \
    --model Qwen/Qwen2.5-VL-7B-Instruct --port 8001 --batch-size 8
```

Then point `enrich` at it. Captions are cached per frame, so this can be run
long after `capture` without redoing any decode work:

```bash
uv run uiscope -w work enrich --vlm-base-url http://localhost:8001/v1 \
    --vlm-model Qwen/Qwen2.5-VL-7B-Instruct --workers 8 --vlm-timeout 900
uv run uiscope -w work assemble -o bundle
```

The torch index URL is CUDA-version specific; pick the one matching your
driver. `tools/vlm_server.py` needs its own environment and is deliberately not
a dependency of uiscope — the pipeline runs without it.

Three things that will bite you:

- **Pick a non-reasoning model.** A reasoning model spends the token budget on
  its thinking trace and returns `content: null` before ever emitting the
  answer. `enrich` reports this rather than crashing, but every frame fails.
  Raise `--vlm-max-tokens` well past the trace length, or serve a model that
  answers directly.
- **Raise `--vlm-timeout` when the server batches.** A batching server holds
  each request until its batch fills, so the timeout has to cover the whole
  batch. The 120s that suffices for one caption is not enough for eight.
- **Match `--workers` to the server's batch size.** Batched decode is bound by
  memory bandwidth, not compute: eight sequences through one forward pass cost
  about what one costs. Leaving workers at 1 against a batching server gives up
  most of the throughput — measured at 3.7x on a 7B model.

## Layout

```
src/uiscope/
    cli.py        argument parsing and stage dispatch
    media.py      ffmpeg/ffprobe wrappers, perceptual hashing, change metrics
    srtparse.py   SRT parsing and transcript trigger scoring
    scan.py       stage 1
    select.py     stage 2
    capture.py    stage 3
    enrich.py     stage 4
    assemble.py   stage 5
tests/            unit tests — no video or ffmpeg required
docs/             example output
```

Stage modules depend on `media` and `srtparse`, never on each other; they
communicate only through files in the working directory.

## Development

```bash
uv run pytest
```

The tests cover the parts that can be exercised without a video: SRT parsing
and cue scoring, the hashing and change metrics, and keyframe selection driven
by a synthetic scan cache. The three findings in the section above are encoded
as tests, so a regression on any of them fails rather than silently degrading
the bundle. Anything touching ffmpeg is not covered.

## Notes

- Transcript is optional. Without `--srt` you get pixel and periodic triggers
  only, which is materially worse — the narration is half the signal.
- `enrich` talks to any OpenAI-compatible `/v1/chat/completions`. Set
  `OPENAI_API_KEY` if the endpoint wants auth.
- OCR and captions are cached per frame; re-running only fills gaps unless you
  pass `--force`.
