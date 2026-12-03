"""Argument parsing only - nothing here touches a video."""
from __future__ import annotations

from xscribe.cli import _select_kwargs, build_parser


def test_run_needs_nothing_but_a_video():
    a = build_parser().parse_args(["run", "talk.mp4"])
    assert a.video == "talk.mp4"
    assert a.srt is None and not a.no_transcribe and not a.no_ocr
    assert a.vlm_base_url is None                   # captions are opt-in


def test_unset_select_flags_fall_through_to_the_defaults():
    a = build_parser().parse_args(["run", "talk.mp4"])
    assert set(_select_kwargs(a).values()) == {None}


def test_interval_and_its_old_name_are_the_same_flag():
    p = build_parser()
    assert p.parse_args(["run", "v.mp4", "--interval", "5"]).period == 5.0
    assert p.parse_args(["select", "--period", "5"]).period == 5.0


def test_all_is_kept_as_an_alias_for_run():
    assert build_parser().parse_args(["all", "v.mp4"]).video == "v.mp4"


def test_profile_is_a_global_flag():
    a = build_parser().parse_args(["--profile", "ui", "select"])
    assert _select_kwargs(a)["profile"] == "ui"


def test_profile_is_also_accepted_after_run():
    p = build_parser()
    assert p.parse_args(["run", "v.mp4", "--profile", "ui"]).profile == "ui"
    # and an unset copy after `run` does not clobber the global one
    assert p.parse_args(["--profile", "ui", "run", "v.mp4"]).profile == "ui"
    assert p.parse_args(["run", "v.mp4"]).profile is None
