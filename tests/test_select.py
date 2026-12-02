"""Keyframe selection: trigger generation, merging and duplicate rejection.

Everything here runs against a synthetic scan cache, so no video, no ffmpeg.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from xscribe import select

FPS = 4.0
N = 40


def _cfg(**over):
    cfg = dict(select.DEFAULTS)
    cfg["local_threshold"] = 5.0
    cfg.update(over)
    return cfg


def _meta(deltas, duration=10.0):
    return {"deltas": deltas, "scan_fps": FPS, "duration": duration}


# --- helpers ---------------------------------------------------------------

def test_timecode_formatting():
    assert select._tc(0) == "00:00:00"
    assert select._tc(3661.5) == "01:01:01"


def test_descriptor_shape_at_the_default_scan_size():
    assert select._descriptor(np.zeros((90, 160), dtype=np.uint8)).shape == (18, 32)


def test_descriptor_degrades_instead_of_raising_on_small_frames():
    # below 18x32 the grid clamps to the frame rather than reshaping past it
    assert select._descriptor(np.zeros((9, 16), dtype=np.uint8)).shape == (9, 16)


def test_descriptor_of_a_flat_frame_is_flat():
    d = select._descriptor(np.full((90, 160), 7, dtype=np.uint8))
    assert np.all(d == 7.0)


# --- periodic --------------------------------------------------------------

def test_periodic_lays_down_a_floor_up_to_the_duration():
    got = select._periodic_candidates({"duration": 65.0}, _cfg(period=20.0))
    assert [c["t"] for c in got] == [20.0, 40.0, 60.0]
    assert {c["source"] for c in got} == {"periodic"}


# --- deixis ----------------------------------------------------------------

def _cue(start, end, score):
    return {"start": start, "end": end, "score": score, "text": ""}


def test_deixis_fires_at_every_offset_after_the_cue_start():
    cfg = _cfg()
    got = select._deixis_candidates([_cue(10.0, 11.0, 3)], {"duration": 100.0}, cfg)
    assert [c["t"] for c in got] == pytest.approx([10.6, 11.8, 13.2])
    assert got[0]["cue"] == 0
    assert got[0]["score"] == 3


def test_deixis_stops_at_the_end_of_the_cue_plus_slack():
    # limit is end + 2.5, so the 3.2s offset falls outside
    got = select._deixis_candidates([_cue(10.0, 10.0, 3)], {"duration": 100.0}, _cfg())
    assert [c["t"] for c in got] == pytest.approx([10.6, 11.8])


def test_deixis_ignores_cues_below_the_score_gate():
    got = select._deixis_candidates([_cue(10.0, 11.0, 1)], {"duration": 100.0},
                                    _cfg(deixis_min_score=2))
    assert got == []


# --- change ----------------------------------------------------------------

def test_a_quiet_video_produces_no_change_candidates():
    got = select._change_candidates(_meta([0] * N), np.zeros(N), _cfg())
    assert got == []


def test_global_hash_jump_fires_after_the_screen_settles():
    deltas = [0] * N
    deltas[20] = 30                      # a page navigation
    got = select._change_candidates(_meta(deltas), np.zeros(N), _cfg())
    assert len(got) == 1
    # onset at frame 20, two quiet frames -> settled at 22, plus settle_pad
    assert got[0]["t"] == pytest.approx(22 / FPS + 0.15)
    assert got[0]["source"] == "change"
    assert got[0]["score"] == 30


def test_local_metric_alone_fires_when_the_global_hash_barely_moves():
    """The dropdown case: 4 bits of hash movement, hidden under any threshold."""
    deltas = [0] * N
    deltas[20] = 4
    local = np.zeros(N)
    local[20] = 20.0
    got = select._change_candidates(_meta(deltas), local, _cfg(change_threshold=12))
    assert len(got) == 1
    assert got[0]["score"] == 20


def test_a_never_settling_screen_gives_up_at_max_wait():
    deltas = [30] * N
    got = select._change_candidates(_meta(deltas, duration=20.0), np.zeros(N),
                                    _cfg(max_wait=2.5))
    # first onset at frame 1, bailing out max_wait*fps = 10 frames later
    assert got[0]["t"] == pytest.approx(11 / FPS + 0.15)


# --- run() over a synthetic scan cache -------------------------------------

def _fake_scan(tmp_path, deltas, h=18, w=32, duration=10.0):
    """Write the artifacts `scan` would have produced, for a blank video."""
    work = tmp_path / "work"
    work.mkdir()
    (work / "frames.dat").write_bytes(b"\x00" * (N * h * w))
    np.save(work / "hashes.npy", np.zeros(N, dtype=np.uint64))
    np.save(work / "blocks.npy", np.zeros((N, 9, 16), dtype=np.float16))
    (work / "scan.json").write_text(json.dumps({
        "video": "/nonexistent/demo.mp4",
        "scan_fps": FPS, "scan_width": w, "scan_height": h, "local_topk": 4,
        "n_frames": N, "duration": duration,
        "video_width": 1920, "video_height": 1080, "video_fps": 30.0,
        "deltas": deltas, "block_deltas": [0.0] * N,
    }))
    return work


def test_identical_periodic_frames_collapse_to_one(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    out = select.run(str(work), None, verbose=False, period=3.0)
    assert len(out) == 1
    kf = out[0]
    assert kf["id"] == "f0000"
    assert kf["t"] == 3.0
    assert kf["trigger"] == "periodic"
    # the dropped candidates are recorded rather than lost
    assert kf["also_at"] == [6.0, 9.0]


def test_run_writes_keyframes_json(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    out = select.run(str(work), None, verbose=False, period=3.0)
    doc = json.loads((work / "keyframes.json").read_text())
    assert doc["keyframes"] == out
    assert doc["config"]["period"] == 3.0


def test_a_change_frame_survives_dedup_against_an_identical_frame(tmp_path):
    """The pixels are identical, so only the change exemption can keep this."""
    deltas = [0] * N
    deltas[20] = 30
    work = _fake_scan(tmp_path, deltas)
    out = select.run(str(work), None, verbose=False, period=3.0)
    assert len(out) == 2
    change = out[1]
    assert change["trigger"] == "change"
    assert change["timed_by"] == "change"
    assert change["t"] == pytest.approx(5.65)
    assert change["score"] == 30
    # the nearby periodic candidate merged into it rather than displacing it
    assert change["triggers"] == ["change", "periodic"]


def test_max_frames_keeps_the_highest_value_triggers(tmp_path):
    deltas = [0] * N
    deltas[20] = 30
    work = _fake_scan(tmp_path, deltas)
    out = select.run(str(work), None, verbose=False, period=3.0, max_frames=1)
    assert len(out) == 1
    assert out[0]["trigger"] == "change"


# --- interval sampling ------------------------------------------------------

def test_the_default_interval_is_one_second():
    assert select.DEFAULTS["period"] == 1.0


def test_interval_timestamps_do_not_drift():
    got = select._periodic_candidates({"duration": 3600.0}, _cfg(period=0.1))
    assert got[-1]["t"] == 3599.9
    assert len(got) == 35999


def test_keep_all_retains_every_sample_of_a_static_video(tmp_path):
    """The minimum bar: with dedup off, one frame per interval, no exceptions."""
    work = _fake_scan(tmp_path, [0] * N)
    out = select.run(str(work), None, verbose=False, period=1.0, keep_all=True)
    assert [k["t"] for k in out] == [float(t) for t in range(1, 10)]
    assert all(k["also_at"] == [] for k in out)


def test_a_one_second_interval_is_not_halved_by_the_dedup_window(tmp_path):
    # min_gap defaults to 1.2s, wider than the interval; it has to give way
    work = _fake_scan(tmp_path, [0] * N)
    select.run(str(work), None, verbose=False, period=1.0, keep_all=True)
    cfg = json.loads((work / "keyframes.json").read_text())["config"]
    assert cfg["min_gap"] == 0.75


def test_an_explicit_min_gap_is_respected(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    out = select.run(str(work), None, verbose=False, period=1.0, keep_all=True,
                     min_gap=2.5)
    assert [k["t"] for k in out] == [1.0, 4.0, 7.0]


def test_a_static_video_still_collapses_by_default(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    out = select.run(str(work), None, verbose=False)
    assert len(out) == 1
    assert out[0]["also_at"] == [float(t) for t in range(2, 10)]


# --- transcript resolution and profiles -------------------------------------

SRT = "1\n00:00:02,000 --> 00:00:04,000\nThe status field is a foreign key.\n"


def test_the_transcribed_srt_is_picked_up_without_being_named(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    (work / "transcript.srt").write_text(SRT)
    select.run(str(work), None, verbose=False)
    assert len(json.loads((work / "cues.json").read_text())) == 1


def test_an_explicit_srt_beats_the_transcribed_one(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    (work / "transcript.srt").write_text(SRT)
    mine = tmp_path / "mine.srt"
    mine.write_text("1\n00:00:01,000 --> 00:00:02,000\nCorrected by hand.\n")
    select.run(str(work), str(mine), verbose=False)
    assert json.loads((work / "cues.json").read_text())[0]["text"] == "Corrected by hand."


def test_a_missing_srt_is_an_error_not_a_silent_fallback(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    with pytest.raises(SystemExit, match="no such transcript"):
        select.run(str(work), str(tmp_path / "typo.srt"), verbose=False)


def test_rerunning_without_a_transcript_clears_the_old_cues(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    (work / "cues.json").write_text('[{"start": 1, "end": 2, "text": "old"}]')
    select.run(str(work), None, verbose=False)
    assert json.loads((work / "cues.json").read_text()) == []


def test_schema_vocabulary_only_triggers_under_the_ui_profile(tmp_path):
    work = _fake_scan(tmp_path, [0] * N)
    (work / "transcript.srt").write_text(SRT)
    select.run(str(work), None, verbose=False, profile="ui")
    ui = json.loads((work / "cues.json").read_text())[0]
    select.run(str(work), None, verbose=False, profile="general")
    general = json.loads((work / "cues.json").read_text())[0]
    assert "foreign key" in ui["hits"] and ui["score"] >= 2
    assert general["score"] == 0
    assert json.loads((work / "keyframes.json").read_text())["config"]["profile"] == "general"
