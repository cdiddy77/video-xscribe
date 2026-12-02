"""Stage 2 - transcribe.

Speech to a timed transcript, so the pipeline needs nothing but the video.

  work/transcript.srt   the transcript, as short cues
  work/transcript.json  model, detected language, cue count

Runs faster-whisper locally. Word timestamps are requested and the words are
regrouped into short cues rather than keeping Whisper's own segments, which run
up to 30 seconds: the transcript-side triggers in `select` fire at an offset
from a cue's start, so a cue has to be short for that offset to mean anything.

Pass `--srt` to `select` (or to `run`) to use a transcript you already have -
a human-corrected one, or one with speaker names - and skip this stage.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from . import media, srtparse

SAMPLE_RATE = 16000
MAX_CUE_SECONDS = 8.0
MAX_CUE_CHARS = 140
PAUSE_SPLIT = 0.8       # a silence this long always ends a cue
_SENTENCE_END = (".", "?", "!", "。", "？", "！")
_CLAUSE_END = _SENTENCE_END + (",", ";", ":", "，", "；")


def load_audio(video: str | Path) -> np.ndarray:
    """Decode the first audio stream to 16 kHz mono float32."""
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-map", "0:a:0",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"],
        capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"ffmpeg could not decode audio from {video}:\n"
                         f"{r.stderr.decode('utf-8', 'replace')[-2000:]}")
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def chunk_words(words: list[dict], max_seconds: float = MAX_CUE_SECONDS,
                max_chars: int = MAX_CUE_CHARS,
                pause: float = PAUSE_SPLIT) -> list[dict]:
    """Group [{start, end, text}] words into cues of readable length.

    A cue ends at a long pause, at the end of a sentence, or - once it is more
    than half full - at any clause boundary. It is cut mid-clause only when it
    would otherwise overrun the limits.
    """
    cues: list[dict] = []
    cur: list[dict] = []

    def flush(upto: int | None = None):
        take = cur if upto is None else cur[:upto]
        if take:
            text = "".join(w["text"] for w in take).strip()
            if text:
                cues.append({"start": round(take[0]["start"], 3),
                             "end": round(take[-1]["end"], 3), "text": text})
        del cur[:len(take)]

    for w in words:
        if cur and w["start"] - cur[-1]["end"] >= pause:
            flush()
        cur.append(w)
        dur = w["end"] - cur[0]["start"]
        chars = sum(len(x["text"]) for x in cur)
        text = w["text"].rstrip()
        if text.endswith(_SENTENCE_END):
            flush()
        elif text.endswith(_CLAUSE_END):
            if dur > max_seconds / 2 or chars > max_chars / 2:
                flush()
        elif len(cur) > 1 and (dur > max_seconds or chars > max_chars):
            # Over the limit with no boundary at this word. Cut before it, so
            # the cue that is emitted stays within the limits.
            flush(len(cur) - 1)
    flush()
    return cues


def _whisper(model: str, device: str, compute_type: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise SystemExit(
            "faster-whisper is not installed, so there is nothing to transcribe "
            "with. Install it (`uv sync`), or pass --srt with an existing "
            "transcript, or --no-transcribe to go without one.")
    # cpu_threads is left at ctranslate2's default of four on purpose: sixteen
    # threads measured thirteen times *slower* on a 20-core machine.
    return WhisperModel(model, device=device, compute_type=compute_type)


def run(workdir: str, video: str | None = None, model: str = "small",
        language: str | None = None, device: str = "auto",
        compute_type: str = "auto", force: bool = False,
        verbose: bool = True) -> list[dict]:
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    srt_path, info_path = work / "transcript.srt", work / "transcript.json"

    if video is None:
        video = json.loads((work / "scan.json").read_text())["video"]

    if srt_path.exists() and info_path.exists() and not force:
        prior = json.loads(info_path.read_text())
        if prior.get("model") == model and prior.get("requested_language") == language:
            cues = srtparse.parse_srt(srt_path)
            if verbose:
                print(f"[transcribe] cached: {len(cues)} cues ({srt_path})")
            return cues

    media.require_ffmpeg()
    if not media.probe(video)["has_audio"]:
        if verbose:
            print("[transcribe] no audio stream - skipping")
        return []

    if verbose:
        print(f"[transcribe] loading whisper '{model}'", flush=True)
    wm = _whisper(model, device, compute_type)
    audio = load_audio(video)
    total = len(audio) / SAMPLE_RATE
    segments, info = wm.transcribe(audio, language=language, vad_filter=True,
                                   word_timestamps=True)
    if verbose:
        print(f"[transcribe] {total / 60:.1f} min of audio, language "
              f"{info.language} (p={info.language_probability:.2f})", flush=True)

    words: list[dict] = []
    next_report = 300.0
    for seg in segments:        # a generator: the decoding happens here
        if seg.words:
            words += [{"start": w.start, "end": w.end, "text": w.word}
                      for w in seg.words]
        else:
            words.append({"start": seg.start, "end": seg.end, "text": " " + seg.text})
        if verbose and seg.end >= next_report:
            print(f"[transcribe]   {seg.end / 60:.0f}/{total / 60:.0f} min", flush=True)
            next_report = seg.end + 300.0

    cues = chunk_words(words)
    srtparse.write_srt(cues, srt_path)
    info_path.write_text(json.dumps({
        "model": model, "requested_language": language,
        "language": info.language,
        "language_probability": round(float(info.language_probability), 3),
        "duration": round(total, 2), "cues": len(cues),
    }, indent=2))
    if verbose:
        print(f"[transcribe] done: {len(cues)} cues -> {srt_path}")
        if not cues:
            print("[transcribe] WARNING: the audio track has no detectable speech. "
                  "The bundle will have frames and OCR only; pass --srt if you "
                  "have a transcript from elsewhere.")
    return cues
