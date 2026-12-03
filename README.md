# video-xscribe

Turns a video into something an agent can read: what was said, and what was on
screen while it was being said.

```bash
xscribe run talk.mp4
```

That transcribes the speech, samples the picture once a second, keeps the
frames that differ from one another, OCRs them, and writes `talk.xscribe/` - a
markdown index with the transcript and the frames interleaved in time order,
plus the frames themselves.

It is built for videos where people talk over something with text on it:
recorded meetings and screen shares, lectures and conference talks, tutorials,
product demos. Language models cannot take video as input; this produces the
text-and-image artifact that stands in for it.

## Install

```bash
sudo apt-get install ffmpeg tesseract-ocr    # or: brew install ffmpeg tesseract
uv sync
```

`ffmpeg`, `ffprobe` and `tesseract` must be on PATH; `uv` cannot install them.
The first run downloads a Whisper model (about 500 MB for the default `small`)
into the Hugging Face cache.

## Use

```bash
uv run xscribe run talk.mp4                       # -> talk.xscribe/
uv run xscribe run talk.mp4 -o out --interval 5   # sample every 5s instead of 1s
uv run xscribe run talk.mp4 --srt talk.srt        # bring your own transcript
uv run xscribe run talk.mp4 --no-transcribe       # frames and OCR only
uv run xscribe --profile ui run demo.mp4          # reconstructing an app from a demo
```

Then point an agent at the output directory and tell it to read
`README_FOR_AGENT.md`.

### What you get

```
talk.xscribe/
    README_FOR_AGENT.md   how to read the rest
    index.md              transcript and frames, interleaved by timestamp
    manifest.json         the same frames as structured records
    transcript.srt        the transcript on its own
    frames/f0000.png ...  full-resolution frames
    ocr/f0000.txt ...     OCR text per frame, greppable
    .work/                caches; safe to delete once you are done re-running
```

[`docs/example-index.md`](docs/example-index.md) is the `index.md` from a
24-second, three-slide test video.

### The options that matter

| flag | default | |
|---|---|---|
| `--interval N` | `1` | sample the picture every N seconds |
| `--keep-all` | off | keep every sample, even when nothing changed |
| `--max-frames N` | none | cap the number of frames, best-scoring kept |
| `--image-format` | `png` | `jpg` is several times smaller |
| `--asr-model` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--language` | detect | spoken language, e.g. `en` |
| `--ocr-lang` | `eng` | tesseract languages, e.g. `eng+deu` |
| `--srt FILE` | | use this transcript; skip transcription |
| `--vlm-base-url` | | add vision-model captions (see [Captions](#captions)) |
| `--profile` | `general` | `ui` for software walkthroughs (see [Profiles](#profiles)) |

`xscribe run --help` lists the rest.

## Running it from other machines

If you have several machines and one of them is the obvious place to do the
work, install xscribe there only and use `tools/xscribe-remote` everywhere
else. It copies the video to that host with rsync, runs `xscribe run` there
over ssh, and copies the finished bundle back. The other machines need only
ssh and rsync - no ffmpeg, no tesseract, no models.

On the host, once:

```bash
uv tool install --editable .      # puts xscribe at ~/.local/bin/xscribe
```

On each other machine, once - copy the script anywhere on your PATH and say
which host to use:

```bash
mkdir -p ~/.config/xscribe && echo my-host > ~/.config/xscribe/host
```

Then, from any directory:

```bash
xscribe-remote talk.mp4                         # -> ./talk.xscribe/
xscribe-remote talk.mp4 --interval 5 --profile ui
xscribe-remote talk.mp4 --srt talk.srt          # local files are sent along
```

Every `xscribe run` flag is passed through. The host has to be reachable with
a plain `ssh my-host`. The video and caches are removed from the host when the
bundle has been fetched; `--keep` leaves them, so that a re-run with different
flags skips the upload, the scan and the transcription. A failed run always
keeps them, so the same command resumes.

## How frames are chosen

The guarantee is the interval: the picture is sampled every `--interval`
seconds, so anything that stays on screen that long is seen.

Sampling that densely would be useless without deduplication - a slide that
sits there for a minute would appear sixty times. So each sample is compared
with the frames already kept, and one that looks the same is folded into the
earlier frame, which records the other times it was seen (`also seen at ...`).
On an hour-long screen recording a one-second interval comes out at around 470
frames rather than 3,700. `--keep-all` turns the deduplication off.

Two further triggers add frames at moments the interval would land near but not
on:

- **change** - the picture changed. A global perceptual hash catches whole-screen
  changes (a new slide, a page navigation); a local grid metric catches small
  ones (a dropdown opening, a tooltip, a line of terminal output), which barely
  move the global hash. The frame is taken once the screen has *settled*, so a
  half-drawn menu is not what gets captured.
- **deixis** - the speaker is pointing at something (`as you can see here`,
  `if I click this`, `notice`). Fires shortly after the cue starts, because
  narration leads action by about half a second to two seconds.

Every frame in the bundle lists the triggers that produced it.

### Three things worth knowing before tuning

These were found by running the pipeline against a synthetic session with a
dropdown open for only 1.5 seconds. Each is a case where the obvious design is
wrong, and each is pinned by a test.

**A global hash cannot see a dropdown.** Opening one moved the 64-bit dhash by 4
bits where a page navigation moved it by 17 - under any threshold that isn't
also firing on noise. Hence the local grid. It has to be the mean of the
*absolute* per-pixel differences per cell, not the difference of cell means:
dropdowns are dark text on a light panel over a light background, and the signed
means cancel almost exactly. And the metric is the mean of the top-k cells
rather than the single max, because a moving cursor lights one cell while a
panel lights several adjacent ones.

**Pixels decide *when*, narration decides *what*.** When a deixis candidate and a
change candidate merge, the change timestamp wins. Deixis timing is a guessed
offset from a cue start; the change timestamp is the observed moment the screen
settled. Keeping the deixis time captured the instant *before* the dropdown
opened.

**A change-triggered frame is never deduplicated.** At scan resolution a small
panel over its own background is nearly indistinguishable from the background,
so perceptual dedup would discard exactly the frames worth keeping. The change
detector has already established that the screen differs.

## Stages

`run` is six stages. Each caches its output in the working directory and can be
re-run on its own:

```bash
uv run xscribe -w work scan talk.mp4
uv run xscribe -w work transcribe
uv run xscribe -w work select --interval 2 --max-frames 400
uv run xscribe -w work capture
uv run xscribe -w work enrich
uv run xscribe -w work assemble -o bundle
```

| stage | does | cost on a 1h video |
|---|---|---|
| `scan` | one low-res decode pass → frame cache and change timeline | 1-2 min, ~200 MB cache (4× that above 1080p) |
| `transcribe` | Whisper → `transcript.srt` | 15-20 min on CPU with `small` |
| `select` | interval + change + deixis triggers → keyframe list | seconds |
| `capture` | one full-resolution image per keyframe | 1-2 min |
| `enrich` | OCR per frame, optionally a caption per frame | a few min of OCR; captions depend on the endpoint |
| `assemble` | writes the bundle | seconds |

`select` never re-decodes the video, so it is cheap to re-tune: change the
interval or the thresholds, then re-run `select`, `capture`, `enrich` and
`assemble`. Frames, OCR and captions for moments that are still selected are
reused. Running `run` again does the same thing: the scan and the transcript
are reused as long as the video file has not changed, and `--force` redoes
everything.

`scan` prints the observed distributions of both change metrics and `select`
prints the threshold it chose, which is where to look when you are getting too
many frames (raise `--interval` or `--change-threshold`, or cap with
`--max-frames`) or too few.

## Transcripts

Transcription runs [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
locally. Whisper's own segments run up to 30 seconds, so the words are
regrouped into cues of a sentence or so; the timestamps in `index.md` are then
close enough to line speech up with frames.

Whisper does not identify speakers, and it mishears names. If you have a better
transcript - corrected by hand, or exported from a meeting tool with speaker
labels - pass it with `--srt` and it is used as-is.

A video with no audio track, or one with no detectable speech, produces a
bundle of frames and OCR only, and `README_FOR_AGENT.md` says so.

## Captions

OCR gives you the text on a frame with no shape to it. With `--vlm-base-url`,
`enrich` also asks a vision model for a structured description of each frame -
what kind of thing it is, its title, a summary, the key text, and whatever
plain OCR loses (the structure of a table or chart, what a diagram connects).

It takes any OpenAI-compatible `/v1/chat/completions` endpoint; set
`OPENAI_API_KEY` or `XSCRIBE_API_KEY` if it wants auth. Without the flag the
pass is skipped and the bundle is OCR-only. Captions are cached per frame, so
they can be added long after the first run:

```bash
uv run xscribe run talk.mp4 --vlm-base-url http://localhost:8001/v1 \
    --vlm-model Qwen/Qwen2.5-VL-7B-Instruct --workers 8 --vlm-timeout 900
```

`--vlm-prompt-file` replaces the prompt. Whatever JSON keys the model returns
are carried into `index.md` and `manifest.json`.

To serve a model locally, `tools/vlm_server.py` is a minimal batching server
for the Qwen2.5-VL family. It needs its own environment and is deliberately not
a dependency of xscribe:

```bash
uv venv vlm-env
uv pip install --python vlm-env/bin/python \
    --index-url https://download.pytorch.org/whl/cu130 torch torchvision
uv pip install --python vlm-env/bin/python \
    transformers accelerate fastapi uvicorn pillow huggingface_hub

vlm-env/bin/python tools/vlm_server.py \
    --model Qwen/Qwen2.5-VL-7B-Instruct --port 8001 --batch-size 8
```

The torch index URL is CUDA-version specific; pick the one matching your driver.

Three things that will bite you:

- **Pick a non-reasoning model.** A reasoning model spends the token budget on
  its thinking trace and returns `content: null` before ever emitting the
  answer. `enrich` reports this rather than crashing, but every frame fails.
  Raise `--vlm-max-tokens` well past the trace length, or serve a model that
  answers directly.
- **Raise `--vlm-timeout` when the server batches.** A batching server holds
  each request until its batch fills, so the timeout has to cover the whole
  batch.
- **Match `--workers` to the server's batch size.** Leaving workers at 1
  against a batching server gives up most of the throughput - measured at 3.7x
  on a 7B model.

Captions are an index, not a record. They are generated and they contain
errors; the frame is the ground truth.

## Profiles

A profile is what changes with the *subject* of the video: the caption prompt,
which words in the transcript count as a trigger, and the instructions the
bundle gives its reader.

- **`general`** (default) - any video with speech and on-screen text.
- **`ui`** - a walkthrough of a software application, where the goal is to
  reconstruct the system. Captions extract entities, fields, enum values,
  actions and relations; data-model vocabulary in the narration (`field`,
  `foreign key`, `status`, `one-to-many`) triggers a capture; and
  `README_FOR_AGENT.md` describes how to rebuild a schema from the result.

Both are defined in `src/xscribe/profiles.py`.

## Cursor trails

`--cursor-trail` composites the pointer's path over the preceding 2 seconds
onto each frame as a fading orange line. Mouse movement carries a lot of
presenter intent - hovering over the thing being talked about - but produces
almost no pixel change, so a still frame loses it. Detection is heuristic and
conservative: when the screen is busy it draws nothing rather than guess.

## Limits

- Deduplication compares frames at scan resolution. A change small enough to
  slip under both the change detector and the duplicate test - a single
  character typed, say - can be folded into the previous frame. `--keep-all`
  trades bundle size for certainty.
- Camera footage changes constantly, so nearly every sample is kept: about one
  frame per interval. Use a longer `--interval`, and `--image-format jpg`.
- Tesseract is good at clean screen text and poor at handwriting, stylised
  fonts and text over photographs. Captions do better on those.
- One video stream and one audio stream are read - the first of each.

## Layout

```
src/xscribe/
    cli.py         argument parsing and stage dispatch
    media.py       ffmpeg/ffprobe wrappers, perceptual hashing, change metrics
    srtparse.py    SRT reading and writing, transcript trigger scoring
    profiles.py    per-subject prompts, vocabulary and reader instructions
    scan.py        stage 1
    transcribe.py  stage 2
    select.py      stage 3
    capture.py     stage 4
    enrich.py      stage 5
    assemble.py    stage 6
tools/xscribe-remote  run on another machine over ssh, fetch the bundle
tools/vlm_server.py   optional local caption server
tests/                unit tests - no video, model or ffmpeg required
```

Stages communicate only through files in the working directory.

## Development

```bash
uv run pytest
```

The tests cover what can be exercised without a video: SRT handling and cue
scoring, regrouping words into cues, the hashing and change metrics, keyframe
selection against a synthetic scan cache, scan-cache reuse, caption parsing,
and bundle assembly against a fake working directory. Anything that shells out to ffmpeg, Whisper
or tesseract is not covered.

## License

MIT
