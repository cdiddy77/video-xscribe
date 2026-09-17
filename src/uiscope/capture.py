"""Stage 3 - capture.

Pulls the full-resolution PNG for each selected keyframe.

Optionally composites a cursor motion trail. Mouse movement carries a lot of
demonstrator intent ("this column is the foreign key" while hovering over it)
but produces almost no pixel change, so it is invisible to a still frame. The
trail turns that temporal signal into a spatial one a vision model can read.

Cursor detection is heuristic: decode a short window before the keyframe at
moderate resolution, diff consecutive frames, and accept the centroid of the
changed pixels when the change is small and localised (a moving pointer) rather
than broad (a repaint). It is deliberately conservative - when the screen is
busy it reports nothing instead of guessing.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import media

TRAIL_WINDOW = 2.0      # seconds of history to draw
TRAIL_FPS = 12.0
TRAIL_W, TRAIL_H = 480, 270
DIFF_THRESH = 18        # per-pixel intensity delta counting as movement
MAX_CHANGE_FRAC = 0.01  # above this the frame is repainting, not just a cursor


def track_cursor(video: str, t: float, window: float = TRAIL_WINDOW) -> list[tuple[float, float]]:
    """Return normalised (x, y) cursor positions over the window ending at t."""
    start = max(t - window, 0.0)
    nbytes = TRAIL_W * TRAIL_H
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{start:.3f}", "-i", str(video),
           "-t", f"{min(window, t - start) + 0.1:.3f}",
           "-vf", f"fps={TRAIL_FPS},scale={TRAIL_W}:{TRAIL_H}:flags=area,format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    # stderr is discarded, not piped: nothing drains it while stdout is being
    # read, and a trail is a nicety that stays silent rather than guessing.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frames = []
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if not buf or len(buf) < nbytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(TRAIL_H, TRAIL_W))
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()

    pts: list[tuple[float, float]] = []
    budget = MAX_CHANGE_FRAC * nbytes
    for a, b in zip(frames, frames[1:]):
        diff = np.abs(a.astype(np.int16) - b.astype(np.int16)) > DIFF_THRESH
        count = int(diff.sum())
        if count == 0 or count > budget:
            continue
        ys, xs = np.nonzero(diff)
        pts.append((float(xs.mean()) / TRAIL_W, float(ys.mean()) / TRAIL_H))
    return pts


def draw_trail(img: Image.Image, pts: list[tuple[float, float]]) -> Image.Image:
    """Composite a fading cursor trail with an endpoint marker."""
    if len(pts) < 2:
        return img
    W, H = img.size
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    xy = [(p[0] * W, p[1] * H) for p in pts]
    n = len(xy) - 1
    for i, (p0, p1) in enumerate(zip(xy, xy[1:])):
        frac = (i + 1) / max(n, 1)
        alpha = int(40 + 175 * frac)
        width = max(2, int(2 + 4 * frac))
        d.line([p0, p1], fill=(255, 64, 0, alpha), width=width)
    ex, ey = xy[-1]
    r = max(10, int(min(W, H) * 0.012))
    d.ellipse([ex - r, ey - r, ex + r, ey + r], outline=(255, 64, 0, 235), width=max(2, r // 4))
    d.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=(255, 64, 0, 255))
    return Image.alpha_composite(base, overlay).convert("RGB")


def run(workdir: str, cursor_trail: bool = False, force: bool = False,
        verbose: bool = True) -> list[dict]:
    work = Path(workdir)
    meta = json.loads((work / "scan.json").read_text())
    doc = json.loads((work / "keyframes.json").read_text())
    kfs = doc["keyframes"]
    video = meta["video"]
    outdir = work / "frames"
    outdir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for i, kf in enumerate(kfs):
        dest = outdir / f"{kf['id']}.png"
        if dest.exists() and not force:
            kf["image"] = f"frames/{dest.name}"
            ok += 1
            continue
        if not media.grab_frame(video, kf["t"], dest):
            kf["image"] = None
            continue
        if cursor_trail:
            try:
                pts = track_cursor(video, kf["t"])
                if len(pts) >= 2:
                    img = draw_trail(Image.open(dest), pts)
                    img.save(dest)
                    kf["cursor_points"] = len(pts)
                    kf["cursor_end"] = [round(pts[-1][0], 4), round(pts[-1][1], 4)]
            except Exception as exc:  # trail is a nicety, never fatal
                kf["cursor_error"] = str(exc)
        kf["image"] = f"frames/{dest.name}"
        ok += 1
        if verbose and (i + 1) % 25 == 0:
            print(f"[capture]   {i + 1}/{len(kfs)}", flush=True)

    (work / "keyframes.json").write_text(json.dumps(doc, indent=2))
    if verbose:
        print(f"[capture] wrote {ok}/{len(kfs)} frames to {outdir}"
              + (" (with cursor trails)" if cursor_trail else ""))
    return kfs
