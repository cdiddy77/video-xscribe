"""Bundle assembly: the agent README, and a full assemble over a fake work dir."""
from __future__ import annotations

import json

import pytest

from xscribe import assemble
from xscribe.assemble import _caption_lines, _fmt_ts, agent_readme


def test_timestamp_formatting():
    assert _fmt_ts(0) == "00:00:00"
    assert _fmt_ts(59.9) == "00:00:59"
    assert _fmt_ts(3661) == "01:01:01"


# --- the bundle's own instructions -----------------------------------------

def test_general_readme_carries_no_reverse_engineering_advice():
    t = agent_readme(True)
    assert t.startswith("# Video bundle")
    assert "schema" not in t and "enum" not in t


def test_ui_readme_directs_the_agent_at_caption_fields():
    t = agent_readme(True, "ui")
    assert "caption.enum_values" in t
    assert 'kind == "dropdown_open"' in t
    assert "no captions" not in t


@pytest.mark.parametrize("profile", ["general", "ui"])
def test_caption_free_readme_says_so_and_points_at_the_recovery_path(profile):
    t = agent_readme(False, profile)
    assert "**This bundle has no captions**" in t
    assert "--vlm-base-url" in t
    assert "without repeating any decode\nor capture work" in t


def test_caption_free_ui_steps_never_reference_caption_keys():
    """The numbered steps must not send an agent looking for absent keys.

    The disclaimer after them names `caption.*` on purpose, to disown it, so
    only the steps themselves are checked.
    """
    t = agent_readme(False, "ui")
    steps = t[t.index("\n1. "):t.index("**This bundle has no captions**")]
    assert "caption." not in steps
    assert "ocr/" in steps          # it points somewhere useful instead


def test_caveats_name_only_what_the_bundle_has():
    assert "Captions, OCR results and the transcript are" in agent_readme(True)
    assert "OCR results and the transcript are" in agent_readme(False)
    silent = agent_readme(False, has_transcript=False)
    assert "OCR results are machine-generated" in silent
    assert "**This bundle has no transcript**" in silent


def test_unknown_profile_is_refused():
    with pytest.raises(SystemExit, match="unknown profile"):
        agent_readme(True, "nope")


# --- caption rendering ------------------------------------------------------

def test_caption_lines_render_whatever_keys_the_prompt_returned():
    lines = _caption_lines({
        "kind": "slide", "title": "T", "summary": "S",       # laid out elsewhere
        "key_text": ["Q3 revenue", "up 12%"], "topics": [], "details": "",
        "custom_key": {"a": 1},
    })
    assert lines == ["- **key text:** Q3 revenue; up 12%",
                     '- **custom key:** {"a": 1}']


def test_ui_field_lists_keep_their_compact_form():
    lines = _caption_lines({"fields": [
        {"label": "Status", "value_kind": "enum", "required": True}, "Notes"]})
    assert lines == ["- **fields:** Status (enum) *; Notes"]


# --- run() over a fake work directory --------------------------------------

def _fake_work(tmp_path, cues=True):
    work = tmp_path / "work"
    (work / "frames").mkdir(parents=True)
    (work / "enrich").mkdir()
    (work / "scan.json").write_text(json.dumps({
        "video": "/secret/place/talk.mp4", "duration": 90.0,
        "video_width": 1280, "video_height": 720}))
    kfs = []
    for i, (t, ocr) in enumerate([(5.0, "Agenda\nIntro"), (6.0, "Agenda  Intro"),
                                  (30.0, "Results")]):
        fid = f"f{i:04d}"
        (work / "frames" / f"{fid}.jpg").write_bytes(b"img")
        (work / "enrich" / f"{fid}.json").write_text(json.dumps({"ocr": ocr, "t": t}))
        kfs.append({"id": fid, "t": t, "timecode": _fmt_ts(t), "triggers": ["periodic"],
                    "also_at": [], "image": f"frames/{fid}.jpg"})
    (work / "keyframes.json").write_text(json.dumps(
        {"config": {"profile": "general"}, "keyframes": kfs}))
    (work / "cues.json").write_text(json.dumps(
        [{"start": 4.0, "end": 6.0, "text": "Here is the agenda.", "score": 2}]
        if cues else []))
    return work


def test_assemble_writes_a_complete_bundle(tmp_path):
    out = tmp_path / "bundle"
    assemble.run(str(_fake_work(tmp_path)), str(out), verbose=False)
    index = (out / "index.md").read_text()
    assert index.startswith("# talk\n")                 # title falls back to the file name
    assert index.index("Here is the agenda.") < index.index("f0000")
    assert (out / "frames" / "f0000.jpg").read_bytes() == b"img"
    assert (out / "ocr" / "f0002.txt").read_text() == "Results"
    assert "Here is the agenda." in (out / "transcript.srt").read_text()
    assert (out / "README_FOR_AGENT.md").read_text().startswith("# Video bundle")


def test_repeated_ocr_is_stated_once(tmp_path):
    out = tmp_path / "bundle"
    assemble.run(str(_fake_work(tmp_path)), str(out), verbose=False)
    index = (out / "index.md").read_text()
    assert index.count("- **ocr:** Agenda Intro") == 1
    assert "- **ocr:** same text as f0000" in index


def test_the_build_machine_path_stays_out_of_the_bundle(tmp_path):
    out = tmp_path / "bundle"
    assemble.run(str(_fake_work(tmp_path)), str(out), verbose=False)
    for p in out.rglob("*"):
        if p.is_file():
            assert b"/secret/place" not in p.read_bytes(), p.name
    assert json.loads((out / "manifest.json").read_text())["source"] == "talk.mp4"


def test_no_transcript_means_no_transcript_file_and_a_warning(tmp_path):
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "transcript.srt").write_text("left over from an earlier run")
    assemble.run(str(_fake_work(tmp_path, cues=False)), str(out), verbose=False)
    assert not (out / "transcript.srt").exists()
    assert "**This bundle has no transcript**" in (out / "README_FOR_AGENT.md").read_text()


def test_enrichment_from_an_earlier_selection_is_not_attached(tmp_path):
    """Frame ids are reassigned by every select; a record must match by time."""
    work = _fake_work(tmp_path)
    (work / "enrich" / "f0002.json").write_text(json.dumps({"ocr": "STALE", "t": 99.0}))
    out = tmp_path / "bundle"
    assemble.run(str(work), str(out), verbose=False)
    assert "STALE" not in (out / "index.md").read_text()
    assert not (out / "ocr" / "f0002.txt").exists()


def test_reassembling_drops_frames_the_new_selection_no_longer_has(tmp_path):
    work, out = _fake_work(tmp_path), tmp_path / "bundle"
    assemble.run(str(work), str(out), verbose=False)
    doc = json.loads((work / "keyframes.json").read_text())
    doc["keyframes"] = doc["keyframes"][:1]
    (work / "keyframes.json").write_text(json.dumps(doc))
    assemble.run(str(work), str(out), verbose=False)
    assert sorted(p.name for p in (out / "frames").iterdir()) == ["f0000.jpg"]
    assert sorted(p.name for p in (out / "ocr").iterdir()) == ["f0000.txt"]


def test_answering_guidance_matches_what_the_bundle_has():
    full = agent_readme(True)
    assert "Cite a timestamp" in full
    assert "Captions are an index" in full and "Speech recognition mishears" in full
    bare = agent_readme(False, has_transcript=False)
    assert "Cite a timestamp" in bare
    assert "Captions are an index" not in bare
    assert "Speech recognition mishears" not in bare
    assert "there is no speech to go on" in bare
