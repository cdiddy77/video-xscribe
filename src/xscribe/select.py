"""Stage 3 - select.

Three trigger sources, unioned then deduplicated:

  deixis    the speaker is pointing at something ("if I click here...").
            Fires at offsets after the cue start, because narration leads action.
  change    two pixel metrics, captured *after* the screen settles so we don't
            photograph a half-drawn menu. A global perceptual hash catches page
            navigations; a local grid metric (mean of the top-k cells of the
            per-block absolute difference) catches dropdowns, tooltips and
            validation errors, which barely move the global hash. Taking the
            top-k mean rather than the single max is what keeps a moving cursor
            from firing it - a cursor lights one cell, a panel lights several
            adjacent ones.
  periodic  the guarantee: one sample every `period` seconds (default 1), so
            nothing that stays on screen for a second can be missed, whatever
            the other two triggers make of it.

Sampling that densely is only affordable because of the deduplication below: a
slide that sits on screen for a minute is sampled sixty times and kept once.
`keep_all` turns that off, for when every sample has to survive.

Deduplication is two-pass: temporal (collapse candidates within min_gap) then
perceptual (drop frames near-identical to one already accepted). The perceptual
pass needs both a matching hash *and* a low pixel distance against a downsampled
appearance descriptor, because a hash match alone would discard an open dropdown
as a duplicate of the list view underneath it - which is precisely the frame
worth keeping. A dropped candidate donates its transcript references to the
survivor rather than vanishing, so nothing loses its link to the narration.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import media, profiles, scan as scan_mod, srtparse

# Two different notions of priority, and conflating them is a bug.
# VALUE ranks how much a trigger tells us: narration beats pixels.
# TIME ranks who gets to decide *when* to grab the frame: pixels beat narration,
# because a deixis timestamp is a guessed offset from the cue start whereas a
# change timestamp is the observed moment the screen settled. Keeping the deixis
# time when both fire captures the instant *before* the dropdown opens.
VALUE_PRIORITY = {"deixis": 3, "change": 2, "periodic": 1}
TIME_PRIORITY = {"change": 3, "deixis": 2, "periodic": 1}
PRIORITY = VALUE_PRIORITY

DEFAULTS = dict(
    deixis_min_score=2,
    deixis_offsets=(0.6, 1.8, 3.2),
    change_threshold=12,     # global hamming delta that counts as a change
    local_threshold=None,    # top-k block metric; None = auto from the video
    local_topk=4,            # cells averaged for the local metric
    stable_delta=3,          # consecutive hash delta below this = settled
    stable_run=2,            # frames of quiet required
    max_wait=2.5,            # seconds before we give up waiting for a settle
    settle_pad=0.15,         # extra pause after settle, seconds
    period=1.0,              # sampling interval, seconds
    min_gap=1.2,             # temporal dedup window, seconds (capped below period)
    keep_all=False,          # skip perceptual dedup: keep every sample
    profile=profiles.DEFAULT,
    dup_threshold=6,         # hamming below this = candidate duplicate...
    dup_pixel=1.5,           # ...and mean abs intensity distance below this too
    dup_lookback=40,         # how many accepted frames to compare against
    max_frames=0,            # 0 = uncapped
)


def _deixis_candidates(cues, meta, cfg):
    out = []
    dur = meta["duration"]
    for i, c in enumerate(cues):
        if c["score"] < cfg["deixis_min_score"]:
            continue
        limit = min(c["end"] + 2.5, dur)
        for off in cfg["deixis_offsets"]:
            t = c["start"] + off
            if t > limit or t > dur:
                break
            out.append({"t": t, "source": "deixis", "score": c["score"], "cue": i})
    return out


def local_metric(workdir: str, n: int, topk: int = 4) -> np.ndarray:
    """Mean of the top-k per-block absolute differences, per frame."""
    path = Path(workdir) / "blocks.npy"
    if not path.exists():
        return np.zeros(n, dtype=np.float32)
    return media.topk_mean(np.load(path), topk)


def _change_candidates(meta, local, cfg):
    deltas = meta["deltas"]
    fps = meta["scan_fps"]
    n = len(deltas)
    max_wait_f = max(1, int(cfg["max_wait"] * fps))
    lt = cfg["local_threshold"]
    quiet_lt = lt * 0.5
    out = []
    i = 1
    while i < n:
        if deltas[i] <= cfg["change_threshold"] and local[i] <= lt:
            i += 1
            continue
        onset, quiet, j = i, 0, i
        while j < n and (j - onset) < max_wait_f:
            j += 1
            if j < n and deltas[j] <= cfg["stable_delta"] and local[j] <= quiet_lt:
                quiet += 1
                if quiet >= cfg["stable_run"]:
                    break
            else:
                quiet = 0
        t = j / fps + cfg["settle_pad"]
        if t <= meta["duration"]:
            span = slice(onset, j + 1)
            score = max(int(max(deltas[span] or [0])), int(local[span].max()))
            out.append({"t": t, "source": "change", "score": score, "cue": None})
        i = max(j + 1, onset + 1)
    return out


def _periodic_candidates(meta, cfg):
    out, period = [], cfg["period"]
    if period <= 0:
        return out
    # i * period rather than a running sum, which drifts over a long video
    i = 1
    while i * period < meta["duration"]:
        out.append({"t": round(i * period, 3), "source": "periodic", "score": 0, "cue": None})
        i += 1
    return out


def resolve_srt(workdir: str, srt: str | None) -> str | None:
    """An explicit transcript wins; otherwise use the one `transcribe` wrote."""
    if srt:
        if not Path(srt).is_file():
            raise SystemExit(f"no such transcript: {srt}")
        return srt
    own = Path(workdir) / "transcript.srt"
    return str(own) if own.exists() else None


def run(workdir: str, srt: str | None = None, verbose: bool = True, **overrides) -> list[dict]:
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    work = Path(workdir)
    meta, hashes, cache = scan_mod.load(workdir)
    # Inherit the k the scan actually reported its distribution for, so the
    # threshold printed by `scan` and the one applied here describe one metric.
    if overrides.get("local_topk") is None and "local_topk" in meta:
        cfg["local_topk"] = meta["local_topk"]

    # A dedup window wider than the sampling interval would merge neighbouring
    # samples and quietly halve the rate the user asked for.
    if overrides.get("min_gap") is None and cfg["period"] > 0:
        cfg["min_gap"] = round(min(cfg["min_gap"], 0.75 * cfg["period"]), 3)

    profile = profiles.get(cfg["profile"])
    srt = resolve_srt(workdir, srt)
    cues = (srtparse.score_cues(srtparse.parse_srt(srt), schema=profile.schema_vocab)
            if srt else [])
    # Always rewritten, so re-running without a transcript does not leave the
    # previous run's cues behind for `enrich` and `assemble` to pick up.
    (work / "cues.json").write_text(json.dumps(cues))
    if verbose:
        print(f"[select] transcript: {len(cues)} cues from {srt}" if srt
              else "[select] no transcript - pixel and periodic triggers only")

    local = local_metric(workdir, meta["n_frames"], cfg["local_topk"])
    if cfg["local_threshold"] is None:
        # Auto: sit above the ambient floor (cursor motion, carets, spinners)
        # but well below any real panel-sized change.
        cfg["local_threshold"] = round(float(max(5.0, 3.0 * np.median(local))), 2)
        if verbose:
            print(f"[select] local threshold auto = {cfg['local_threshold']} "
                  f"(median {np.median(local):.2f}, p99 {np.percentile(local, 99):.2f})")

    cands = _periodic_candidates(meta, cfg) + _change_candidates(meta, local, cfg)
    if cues:
        cands += _deixis_candidates(cues, meta, cfg)
    cands.sort(key=lambda c: (c["t"], -TIME_PRIORITY[c["source"]]))

    if verbose:
        by = {}
        for c in cands:
            by[c["source"]] = by.get(c["source"], 0) + 1
        print(f"[select] candidates: {by} (total {len(cands)})")

    # pass 1: temporal merge
    merged: list[dict] = []
    for c in cands:
        if merged and c["t"] - merged[-1]["t"] < cfg["min_gap"]:
            prev = merged[-1]
            if TIME_PRIORITY[c["source"]] > TIME_PRIORITY[prev["time_source"]]:
                prev["t"], prev["time_source"] = c["t"], c["source"]
            if VALUE_PRIORITY[c["source"]] > VALUE_PRIORITY[prev["source"]]:
                prev["source"] = c["source"]
            prev["sources"].add(c["source"])
            prev["score"] = max(prev["score"], c["score"])
            if c["cue"] is not None:
                prev["cues"].add(c["cue"])
        else:
            merged.append({
                "t": c["t"], "source": c["source"], "time_source": c["source"],
                "score": c["score"],
                "sources": {c["source"]},
                "cues": {c["cue"]} if c["cue"] is not None else set(),
            })

    # pass 2: perceptual dedup
    n = meta["n_frames"]
    fps = meta["scan_fps"]
    accepted: list[dict] = []
    for m in merged:
        idx = min(max(int(round(m["t"] * fps)), 0), n - 1)
        h = int(hashes[idx])
        desc = _descriptor(cache[idx])
        dup = None
        # A change-triggered frame is exempt: the detector already established
        # that the screen differs from what preceded it, and at scan resolution
        # a small panel (an open dropdown over the list behind it) can be almost
        # indistinguishable from its own background. Deduping those away loses
        # exactly the frames that carry enum domains. Redundancy is bounded by
        # min_gap and max_frames instead.
        if "change" not in m["sources"] and not cfg["keep_all"]:
            for prev in reversed(accepted[-cfg["dup_lookback"]:]):
                if (media.hamming(prev["hash"], h) < cfg["dup_threshold"]
                        and float(np.abs(prev["desc"] - desc).mean()) < cfg["dup_pixel"]):
                    dup = prev
                    break
        if dup is not None:
            dup["cues"].update(m["cues"])
            dup["also_at"].append(round(m["t"], 2))
            continue
        accepted.append({
            "t": round(m["t"], 2), "frame_idx": idx, "hash": h, "desc": desc,
            "source": m["source"], "time_source": m["time_source"],
            "sources": m["sources"],
            "score": m["score"], "cues": m["cues"], "also_at": [],
        })

    if cfg["max_frames"] and len(accepted) > cfg["max_frames"]:
        keep = sorted(accepted, key=lambda a: (-PRIORITY[a["source"]], -a["score"]))[:cfg["max_frames"]]
        accepted = sorted(keep, key=lambda a: a["t"])

    out = []
    for i, a in enumerate(accepted):
        out.append({
            "id": f"f{i:04d}",
            "t": a["t"],
            "timecode": _tc(a["t"]),
            "frame_idx": a["frame_idx"],
            "hash": a["hash"],
            "trigger": a["source"],
            "timed_by": a["time_source"],
            "triggers": sorted(a["sources"]),
            "score": a["score"],
            "cue_ids": sorted(a["cues"]),
            "also_at": a["also_at"],
        })
    (work / "keyframes.json").write_text(json.dumps({"config": cfg, "keyframes": out}, indent=2))

    if verbose:
        by = {}
        for k in out:
            by[k["trigger"]] = by.get(k["trigger"], 0) + 1
        mins = meta["duration"] / 60 or 1
        print(f"[select] merged {len(cands)} -> {len(out)} keyframes "
              f"({len(out) / mins:.1f}/min) by trigger: {by}")
    return out


def _descriptor(frame: np.ndarray) -> np.ndarray:
    """Coarse appearance vector used for duplicate rejection.

    The grid is clamped to the frame rather than the block size, because below
    18x32 a floor of one pixel per block leaves the crop smaller than the grid
    it is reshaped into and the reshape raises. Only the default 160x90 divides
    evenly; a smaller --scan-width has to degrade to a coarser descriptor.
    """
    h, w = frame.shape
    rows, cols = min(18, h), min(32, w)
    bh, bw = h // rows, w // cols
    crop = frame[:bh * rows, :bw * cols].astype(np.float32)
    return crop.reshape(rows, bh, cols, bw).mean(axis=(1, 3))


def _tc(t: float) -> str:
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"
