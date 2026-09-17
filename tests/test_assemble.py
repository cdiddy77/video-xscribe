"""Bundle assembly helpers."""
from __future__ import annotations

from uiscope.assemble import _fmt_ts, agent_readme


def test_timestamp_formatting():
    assert _fmt_ts(0) == "00:00:00"
    assert _fmt_ts(59.9) == "00:00:59"
    assert _fmt_ts(3661) == "01:01:01"


def test_captioned_readme_directs_the_agent_at_caption_fields():
    t = agent_readme(True)
    assert "caption.enum_values" in t
    assert 'kind == "dropdown_open"' in t
    assert "no captions" not in t


def test_caption_free_readme_says_so_up_front():
    t = agent_readme(False)
    assert "**This bundle has no captions**" in t
    assert "`null`" in t


def test_caption_free_steps_never_reference_caption_keys():
    """The numbered steps must not send an agent looking for absent keys.

    The disclaimer above them names those keys on purpose, to disown them, so
    only the steps themselves are checked.
    """
    t = agent_readme(False)
    steps = t[t.index("\n1. "):t.index("## Caveats")]
    assert "caption." not in steps
    assert "ocr/" in steps          # it points somewhere useful instead


def test_caption_free_readme_points_at_the_recovery_path():
    t = agent_readme(False)
    assert "--vlm-base-url" in t
    assert "without repeating any decode or capture work" in t


def test_caveats_name_only_what_the_bundle_has():
    assert "Captions and OCR are machine-generated" in agent_readme(True)
    assert "OCR results are machine-generated" in agent_readme(False)
