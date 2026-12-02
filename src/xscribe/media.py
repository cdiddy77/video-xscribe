"""ffmpeg/ffprobe wrappers and perceptual hashing."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found on PATH. Install ffmpeg and retry.")


def probe(video: str | Path) -> dict:
    """Return {duration, width, height, fps, has_audio} for a video file.

    Width, height and fps describe the first video stream.
    """
    if not Path(video).is_file():
        raise SystemExit(f"no such file: {video}")
    r = subprocess.run(
        ["ffprobe", "-v", "error",
         "-show_entries", "stream=codec_type,width,height,avg_frame_rate:format=duration",
         "-of", "json", str(video)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise SystemExit(f"ffprobe could not read {video}:\n{r.stderr.strip()[-2000:]}")
    data = json.loads(r.stdout)
    streams = data.get("streams") or []
    st = next((s for s in streams if s.get("codec_type") == "video"), None)
    if st is None:
        raise SystemExit(f"{video} has no video stream.")
    num, _, den = (st.get("avg_frame_rate") or "0/1").partition("/")
    try:
        fps = float(num) / float(den) if float(den) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    return {
        "duration": float(data.get("format", {}).get("duration", 0.0)),
        "width": int(st.get("width", 0)),
        "height": int(st.get("height", 0)),
        "fps": fps,
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def auto_scan_size(video_w: int, video_h: int, width: int | None = None,
                   height: int | None = None) -> tuple[int, int]:
    """Scan resolution for a video, keeping its aspect ratio.

    160 wide is enough to see a dropdown open on a 1080p recording; above that
    the local change metric starts losing small panels, so the width doubles.
    The height follows the source, so a 4:3 or portrait video is not squashed
    into 16:9 on its way into the change detector.
    """
    if width is None:
        width = 160 if video_w <= 1920 else 320
    if height is None:
        height = round(width * video_h / video_w) if video_w else 90
    # the change grid is 9 rows by 16 columns and needs a pixel per cell
    return max(int(width), 16), max(int(height), 9)


def decode_gray_stream(video: str | Path, fps: float, width: int, height: int):
    """Yield successive downscaled grayscale frames as HxW uint8 arrays.

    ffmpeg's stderr goes to a temp file rather than a pipe. Nothing here reads
    a stderr pipe while draining stdout, so a chatty decoder (one warning per
    frame on a damaged stream) would fill the 64 KB pipe buffer and deadlock
    both processes. A file has no such limit, and it lets a non-zero exit
    surface the actual ffmpeg error instead of silently yielding no frames.
    """
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-map", "0:v:0",
        "-vf", f"fps={fps},scale={width}:{height}:flags=area,format=gray",
        "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    nbytes = width * height
    with tempfile.TemporaryFile() as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf,
                                bufsize=nbytes * 16)
        try:
            while True:
                buf = proc.stdout.read(nbytes)
                if not buf or len(buf) < nbytes:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width)
        finally:
            if proc.stdout:
                proc.stdout.close()
            proc.wait()
        if proc.returncode not in (0, None):
            errf.seek(0)
            err = errf.read().decode("utf-8", "replace").strip()
            raise SystemExit(
                f"ffmpeg failed on {video} (exit {proc.returncode}):\n{err[-2000:]}")


def grab_frame(video: str | Path, t: float, dest: str | Path) -> bool:
    """Extract a single full-resolution frame at timestamp t.

    The format follows the extension of `dest`: .png is lossless, .jpg is
    several times smaller and fine for anything that is not small text.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    quality = ["-q:v", "2"] if dest.suffix.lower() in (".jpg", ".jpeg") else []
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{max(t, 0):.3f}",
         "-i", str(video), "-map", "0:v:0", "-frames:v", "1", *quality,
         "-update", "1", str(dest)],
        capture_output=True, text=True,
    )
    return r.returncode == 0 and dest.exists() and dest.stat().st_size > 0


# --- perceptual hashing -----------------------------------------------------

def dhash(frame: np.ndarray, size: int = 8) -> int:
    """64-bit difference hash of a 2D grayscale array."""
    img = Image.fromarray(frame, mode="L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def hamming(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


def block_absdiff(prev: np.ndarray, cur: np.ndarray,
                  cols: int = 16, rows: int = 9) -> np.ndarray:
    """Mean absolute pixel difference per grid cell, shape [rows, cols].

    A 64-bit global hash summarises the whole screen and is blind to small local
    changes: an opening dropdown moves it by ~4 bits where a page navigation
    moves it by ~17. A grid catches the local case - but it must be the mean of
    the absolute differences, not the difference of the means. Dropdowns are
    dark text on a light panel over a light background, so the signed means
    cancel and the panel disappears from the signal entirely.

    A moving cursor touches only a handful of pixels in one cell, so it stays
    well below any panel-sized change.
    """
    h, w = prev.shape
    bh, bw = h // rows, w // cols
    d = np.abs(prev[:bh * rows, :bw * cols].astype(np.int16)
               - cur[:bh * rows, :bw * cols].astype(np.int16)).astype(np.float32)
    return d.reshape(rows, bh, cols, bw).mean(axis=(1, 3))


def topk_mean(blocks: np.ndarray, topk: int = 4) -> np.ndarray:
    """Per-frame local change metric: mean of the top-k cells of each grid.

    Shared by `scan` (which prints its distribution for tuning) and `select`
    (which thresholds it). They must compute it identically or the numbers scan
    reports describe a different metric than the one select actually uses.

    Averaging the top-k cells rather than taking the single max is what keeps a
    moving cursor from firing the detector: a cursor lights one cell, a panel
    lights several adjacent ones.
    """
    b = np.asarray(blocks, dtype=np.float32).reshape(len(blocks), -1)
    k = min(max(int(topk), 1), b.shape[1])
    return np.sort(b, axis=1)[:, -k:].mean(axis=1)


def hamming_array(hashes: np.ndarray, ref: int) -> np.ndarray:
    """Vectorised hamming distance of a uint64 array against one hash."""
    x = np.bitwise_xor(hashes.astype(np.uint64), np.uint64(ref))
    view = x.view(np.uint8).reshape(-1, 8)
    return _POPCOUNT[view].sum(axis=1)
