"""Regrouping whisper's words into cues. No model or audio involved."""
from __future__ import annotations

from xscribe import srtparse
from xscribe.transcribe import chunk_words


def _words(text, start=0.0, each=0.4, gap=0.0):
    out, t = [], start
    for w in text.split():
        out.append({"start": t, "end": t + each, "text": " " + w})
        t += each + gap
    return out


def test_a_sentence_becomes_one_cue_with_the_words_span():
    cues = chunk_words(_words("So this is the claims list."))
    assert cues == [{"start": 0.0, "end": 2.4, "text": "So this is the claims list."}]


def test_cues_break_at_sentence_ends():
    cues = chunk_words(_words("First thing. Second thing."))
    assert [c["text"] for c in cues] == ["First thing.", "Second thing."]
    assert cues[1]["start"] == 0.8


def test_a_long_pause_ends_a_cue_without_punctuation():
    words = _words("before the pause") + _words("after it", start=10.0)
    assert [c["text"] for c in chunk_words(words)] == ["before the pause", "after it"]


def test_an_unpunctuated_ramble_is_cut_at_the_duration_limit():
    cues = chunk_words(_words(" ".join(["word"] * 60)), max_seconds=7.0)
    assert len(cues) > 1
    assert all(c["end"] - c["start"] <= 7.0 + 1e-6 for c in cues)
    assert sum(len(c["text"].split()) for c in cues) == 60      # nothing dropped


def test_a_comma_breaks_only_once_the_cue_is_half_full():
    short = chunk_words(_words("Well, hello there."))
    assert len(short) == 1
    long_ = chunk_words(_words("one two three four five six seven eight nine ten, "
                               "and then some more."), max_seconds=7.0)
    assert long_[0]["text"].endswith("ten,")


def test_whitespace_only_input_yields_nothing():
    assert chunk_words([{"start": 0.0, "end": 1.0, "text": "  "}]) == []
    assert chunk_words([]) == []


def test_written_srt_reads_back_identically(tmp_path):
    cues = [{"start": 1.0, "end": 3.5, "text": "Hello there."},
            {"start": 3661.25, "end": 3663.0, "text": "An hour in."}]
    path = tmp_path / "t.srt"
    srtparse.write_srt(cues, path)
    assert "01:01:01,250 --> 01:01:03,000" in path.read_text()
    assert srtparse.parse_srt(path) == cues
