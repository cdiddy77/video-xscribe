"""Caption parsing. Pure text handling - no model or network involved."""
from __future__ import annotations

import pytest

from uiscope.enrich import _parse_caption

GOOD = '{"kind": "list_view", "title": "Cases", "fields": [{"label": "Status"}]}'


def test_plain_json_parses():
    assert _parse_caption(GOOD)["kind"] == "list_view"


def test_fenced_json_parses():
    assert _parse_caption(f"```json\n{GOOD}\n```")["title"] == "Cases"


def test_json_embedded_in_prose_is_recovered():
    got = _parse_caption(f"Here is the description:\n{GOOD}\nHope that helps.")
    assert got["kind"] == "list_view"


def test_truncated_json_raises_rather_than_caching_a_fragment():
    """A cut-off caption must fail loudly so a later run retries it.

    The unparsed fallback would otherwise store the fragment as a successful
    caption, and `enrich` skips frames that already have one - so the field
    list would be lost permanently on exactly the densest screens.
    """
    fragment = '{"kind": "list_view", "fields": [{"label": "Claim'
    with pytest.raises(RuntimeError, match="truncated"):
        _parse_caption(fragment, finish_reason="length", max_tokens=900)


def test_the_error_names_the_flag_that_fixes_it():
    with pytest.raises(RuntimeError, match="--vlm-max-tokens"):
        _parse_caption('{"kind": "list', finish_reason="length")


def test_complete_json_is_kept_even_when_the_budget_ran_out():
    # finish_reason says length, but it parsed, so there is nothing wrong
    assert _parse_caption(GOOD, finish_reason="length")["kind"] == "list_view"


def test_unparseable_prose_falls_back_without_raising():
    got = _parse_caption("The screen shows a list of cases.", finish_reason="stop")
    assert got["_unparsed"] is True
    assert "list of cases" in got["summary"]


def test_fallback_summary_is_bounded():
    got = _parse_caption("x" * 5000, finish_reason="stop")
    assert len(got["summary"]) == 600
