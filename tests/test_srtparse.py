"""Transcript parsing and cue scoring - pure text, no video needed."""
from __future__ import annotations

from xscribe import srtparse

SAMPLE = """1
00:00:01,000 --> 00:00:03,500
Hello <i>there</i>

2
00:00:05,000 --> 00:00:06,000
Second line
continues

3
00:00:07,000 --> 00:00:08,000
<b></b>
"""


def _write(tmp_path, text, encoding="utf-8"):
    p = tmp_path / "t.srt"
    p.write_text(text, encoding=encoding)
    return p


def test_parses_times_and_strips_tags(tmp_path):
    cues = srtparse.parse_srt(_write(tmp_path, SAMPLE))
    # the third block's body is only markup, so it drops out
    assert len(cues) == 2
    assert cues[0] == {"start": 1.0, "end": 3.5, "text": "Hello there"}
    assert cues[1]["text"] == "Second line continues"


def test_fractional_seconds_are_left_padded(tmp_path):
    # ",5" is five hundred milliseconds, not five
    cues = srtparse.parse_srt(_write(tmp_path, "1\n00:00:01,5 --> 00:00:02.25\nx\n"))
    assert cues[0]["start"] == 1.5
    assert cues[0]["end"] == 2.25


def test_out_of_order_blocks_are_sorted(tmp_path):
    text = ("1\n00:00:09,000 --> 00:00:10,000\nlate\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nearly\n")
    cues = srtparse.parse_srt(_write(tmp_path, text))
    assert [c["text"] for c in cues] == ["early", "late"]


def test_blocks_without_a_timing_line_are_skipped(tmp_path):
    text = "WEBVTT\n\n1\n00:00:01,000 --> 00:00:02,000\nkept\n"
    cues = srtparse.parse_srt(_write(tmp_path, text))
    assert [c["text"] for c in cues] == ["kept"]


def test_bom_is_tolerated(tmp_path):
    cues = srtparse.parse_srt(_write(tmp_path, SAMPLE, encoding="utf-8-sig"))
    assert cues[0]["text"] == "Hello there"


# --- scoring ---------------------------------------------------------------

def test_unremarkable_speech_scores_zero():
    score, hits = srtparse.score_cue("The weather is fine.")
    assert score == 0
    assert hits == []


def test_strong_deixis_outweighs_schema_vocabulary():
    strong, _ = srtparse.score_cue("Notice this field.")
    schema, _ = srtparse.score_cue("The status.")
    # STRONG counts 2 per distinct term, SCHEMA 1
    assert schema == 1
    assert strong > schema


def test_distinct_terms_in_one_group_each_add_weight():
    score, hits = srtparse.score_cue("Notice this field.")
    assert set(hits) == {"this field", "notice", "field"}
    assert score == srtparse.W_STRONG * 2 + srtparse.W_SCHEMA


def test_repeated_term_counts_once():
    once, _ = srtparse.score_cue("Click here.")
    twice, _ = srtparse.score_cue("Click here, then click here.")
    assert once == twice


def test_schema_only_cue_falls_below_the_default_deixis_gate():
    from xscribe.select import DEFAULTS
    score, _ = srtparse.score_cue("The status.")
    assert score < DEFAULTS["deixis_min_score"]


def test_window_text_gathers_overlapping_cues_only():
    cues = [
        {"start": 0.0, "end": 1.0, "text": "far before"},
        {"start": 5.0, "end": 6.0, "text": "just before"},
        {"start": 11.0, "end": 12.0, "text": "just after"},
        {"start": 30.0, "end": 31.0, "text": "far after"},
    ]
    got = srtparse.window_text(cues, 10.0, before=8.0, after=8.0)
    assert got == "just before just after"
