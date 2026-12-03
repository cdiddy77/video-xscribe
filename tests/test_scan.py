"""Scan cache reuse. The decode itself needs ffmpeg and is not covered."""
from __future__ import annotations

import json

import numpy as np

from xscribe import scan


def _cache(tmp_path, video):
    work = tmp_path / "work"
    work.mkdir()
    fp = scan._fingerprint(str(video), 4.0, 16, 9, 4)
    (work / "frames.dat").write_bytes(b"\x00" * (3 * 16 * 9))
    np.save(work / "hashes.npy", np.zeros(3, dtype=np.uint64))
    np.save(work / "blocks.npy", np.zeros((3, 9, 16), dtype=np.float16))
    (work / "scan.json").write_text(json.dumps({
        "fingerprint": fp, "n_frames": 3, "scan_width": 16, "scan_height": 9}))
    return work, fp


def test_an_unchanged_video_reuses_its_scan(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 10)
    work, fp = _cache(tmp_path, video)
    assert scan._cached(work, fp)["n_frames"] == 3


def test_a_replaced_video_is_rescanned(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 10)
    work, _ = _cache(tmp_path, video)
    video.write_bytes(b"x" * 11)
    assert scan._cached(work, scan._fingerprint(str(video), 4.0, 16, 9, 4)) is None


def test_different_scan_settings_are_rescanned(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 10)
    work, _ = _cache(tmp_path, video)
    assert scan._cached(work, scan._fingerprint(str(video), 8.0, 16, 9, 4)) is None


def test_a_truncated_frame_cache_is_not_trusted(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 10)
    work, fp = _cache(tmp_path, video)
    (work / "frames.dat").write_bytes(b"\x00" * 100)        # interrupted scan
    assert scan._cached(work, fp) is None
