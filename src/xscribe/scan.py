"""Stage 1 - scan.

One cheap decode pass over the video at low resolution. Produces:
  work/frames.dat   raw uint8 grayscale frame cache (memmap-able)
  work/hashes.npy   uint64 dhash per scanned frame
  work/blocks.npy   per-frame 9x16 grid of local change magnitude
  work/scan.json    metadata + per-frame hamming and block deltas

The frame cache is what makes later stages fast: change stabilisation and
cursor tracking both need to look at neighbouring frames without re-decoding.
Cost is roughly (w*h) bytes per scanned frame - ~415 MB for 2h at 4fps/160x90.

The scan size follows the video: 160 wide (320 above 1080p), with the height
taken from the source aspect ratio.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import media


def _fingerprint(video: str, fps: float, width: int, height: int, topk: int) -> dict:
    """What a cached scan has to match to be reused."""
    st = Path(video).stat()
    return {"video": str(Path(video).resolve()), "size": st.st_size,
            "mtime": int(st.st_mtime), "scan_fps": fps, "scan_width": width,
            "scan_height": height, "local_topk": topk}


def _cached(work: Path, fp: dict) -> dict | None:
    try:
        meta = json.loads((work / "scan.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("fingerprint") != fp:
        return None
    cache = work / "frames.dat"
    want = meta["n_frames"] * meta["scan_width"] * meta["scan_height"]
    if not (cache.exists() and cache.stat().st_size == want
            and (work / "hashes.npy").exists() and (work / "blocks.npy").exists()):
        return None
    return meta


def run(video: str, workdir: str, fps: float = 4.0, width: int | None = None,
        height: int | None = None, local_topk: int = 4, force: bool = False,
        verbose: bool = True) -> dict:
    media.require_ffmpeg()
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)

    info = media.probe(video)
    width, height = media.auto_scan_size(info["width"], info["height"], width, height)
    fp = _fingerprint(video, fps, width, height, local_topk)
    if not force:
        meta = _cached(work, fp)
        if meta is not None:
            if verbose:
                print(f"[scan] cached: {meta['n_frames']} frames ({work})")
            return meta
    if verbose:
        dur = info["duration"]
        print(f"[scan] {video}  {info['width']}x{info['height']}  "
              f"{dur / 60:.1f} min  src {info['fps']:.2f} fps")
        print(f"[scan] decoding at {fps} fps -> {width}x{height} gray "
              f"(~{int(dur * fps)} frames, ~{dur * fps * width * height / 1e6:.0f} MB cache)")

    cache_path = work / "frames.dat"
    hashes: list[int] = []
    blocks: list[np.ndarray] = []
    prev = None
    n = 0
    with open(cache_path, "wb") as fh:
        for frame in media.decode_gray_stream(video, fps, width, height):
            fh.write(frame.tobytes())
            hashes.append(media.dhash(frame))
            blocks.append(media.block_absdiff(prev, frame) if prev is not None
                          else np.zeros((9, 16), dtype=np.float32))
            prev = frame.copy()
            n += 1
            if verbose and n % 1000 == 0:
                print(f"[scan]   {n} frames ({n / fps / 60:.1f} min)", flush=True)

    if n == 0:
        raise SystemExit("No frames decoded - check the video path and codec support.")

    harr = np.array(hashes, dtype=np.uint64)
    np.save(work / "hashes.npy", harr)
    barr = np.stack(blocks).astype(np.float16)
    np.save(work / "blocks.npy", barr)

    deltas = [0] + [media.hamming(hashes[i - 1], hashes[i]) for i in range(1, n)]
    # Same top-k mean that `select` thresholds. Reporting the per-cell max here
    # instead would print a distribution for a metric nothing downstream uses,
    # so any threshold read off it would be wrong.
    block_deltas = [round(float(x), 2) for x in media.topk_mean(barr, local_topk)]

    meta = {
        "fingerprint": fp,
        "video": str(Path(video).resolve()),
        "scan_fps": fps,
        "scan_width": width,
        "scan_height": height,
        "local_topk": local_topk,
        "n_frames": n,
        "duration": info["duration"],
        "video_width": info["width"],
        "video_height": info["height"],
        "video_fps": info["fps"],
        "has_audio": info["has_audio"],
        "deltas": deltas,
        "block_deltas": block_deltas,
    }
    (work / "scan.json").write_text(json.dumps(meta))

    if verbose:
        d = np.array(deltas[1:]) if n > 1 else np.array([0])
        b = np.array(block_deltas[1:]) if n > 1 else np.array([0.0])
        print(f"[scan] done: {n} frames.")
        print(f"[scan]   hash delta  median={np.median(d):.0f} p90={np.percentile(d, 90):.0f} "
              f"p99={np.percentile(d, 99):.0f} max={d.max():.0f}")
        print(f"[scan]   local delta median={np.median(b):.1f} p90={np.percentile(b, 90):.1f} "
              f"p99={np.percentile(b, 99):.1f} max={b.max():.1f}  (top-{local_topk} mean)")
    return meta


def load(workdir: str) -> tuple[dict, np.ndarray, np.memmap]:
    """Return (meta, hashes, frame cache memmap of shape [n, h, w])."""
    work = Path(workdir)
    meta = json.loads((work / "scan.json").read_text())
    hashes = np.load(work / "hashes.npy")
    frames = np.memmap(
        work / "frames.dat", dtype=np.uint8, mode="r",
        shape=(meta["n_frames"], meta["scan_height"], meta["scan_width"]),
    )
    return meta, hashes, frames
