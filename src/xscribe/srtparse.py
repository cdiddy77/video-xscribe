"""SRT parsing and transcript-side trigger scoring."""
from __future__ import annotations

import re
from pathlib import Path

_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})")
_TAG = re.compile(r"<[^>]+>|\{\\[^}]*\}")


def _to_sec(m) -> float:
    h, mnt, s, ms = m
    return int(h) * 3600 + int(mnt) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def parse_srt(path: str | Path) -> list[dict]:
    """Parse an SRT file into [{start, end, text}] sorted by start time."""
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    cues: list[dict] = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        ti = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if ti is None:
            continue
        times = _TIME.findall(lines[ti])
        if len(times) < 2:
            continue
        body = _TAG.sub("", " ".join(lines[ti + 1:])).strip()
        body = re.sub(r"\s+", " ", body)
        if not body:
            continue
        cues.append({"start": _to_sec(times[0]), "end": _to_sec(times[1]), "text": body})
    cues.sort(key=lambda c: c["start"])
    return cues


def _srt_time(t: float) -> str:
    ms = int(round(max(t, 0.0) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[dict], path: str | Path) -> None:
    """Write [{start, end, text}] as an SRT file that `parse_srt` reads back."""
    blocks = [f"{i}\n{_srt_time(c['start'])} --> {_srt_time(c['end'])}\n{c['text']}\n"
              for i, c in enumerate(cues, 1)]
    Path(path).write_text("\n".join(blocks), encoding="utf-8")


# --- trigger vocabulary -----------------------------------------------------
# STRONG: the speaker is pointing at something on screen right now.
# ACTION: an interaction is about to happen or just happened.
# SCHEMA: domain/data-model vocabulary worth capturing even without deixis.
#         Only meaningful when the video is a software walkthrough, so it is
#         scored only under the `ui` profile.

STRONG = [
    r"\bright here\b", r"\bover here\b", r"\bup here\b", r"\bdown here\b", r"\bin here\b",
    r"\bhere\b", r"\bthis (?:one|screen|page|view|panel|tab|field|column|row|table|list|form|button|menu|dialog|modal|section|part)\b",
    r"\bnotice\b", r"\bwatch\b", r"\byou(?:'ll| will) see\b", r"\byou can see\b", r"\bas you can see\b",
    r"\blook at\b", r"\bsee (?:the|this|that|how)\b", r"\bshows? up\b", r"\bshowing\b",
    r"\bbrings? up\b", r"\bpulls? up\b", r"\bpops? up\b", r"\bappears?\b", r"\bcomes? up\b",
    r"\bon the left\b", r"\bon the right\b", r"\bat the top\b", r"\bat the bottom\b",
]

ACTION = [
    r"\bclick(?:s|ing|ed)?\b", r"\btap(?:s|ping|ped)?\b", r"\bselect(?:s|ing|ed)?\b",
    r"\bchoose\b", r"\bpick\b", r"\bopen(?:s|ing|ed)?\b", r"\bexpand(?:s|ing|ed)?\b",
    r"\bnavigate\b", r"\bgo(?:es)? to\b", r"\bhit(?:s|ting)?\b", r"\bpress(?:es|ing|ed)?\b",
    r"\bdrill (?:in|down)\b", r"\bswitch(?:es|ing)? to\b", r"\bscroll(?:s|ing)?\b",
    r"\bif (?:i|you|we)\b", r"\bwhen (?:i|you|we)\b", r"\blet me\b", r"\bi(?:'ll| will)\b",
    r"\bwe(?:'ll| will)\b", r"\bgoing to\b", r"\bgonna\b",
    r"\bhover\b", r"\btoggle\b", r"\bfilter(?:s|ing)?\b", r"\bsort(?:s|ing)?\b",
    r"\bsave(?:s|d)?\b", r"\bsubmit(?:s|ted)?\b", r"\bcreate(?:s|d)?\b", r"\bedit(?:s|ing)?\b",
    r"\bdelete(?:s|d)?\b", r"\badd(?:s|ing)?\b", r"\bupload(?:s|ed)?\b", r"\bsearch(?:es|ing)?\b",
]

SCHEMA = [
    r"\bfield\b", r"\bcolumn\b", r"\brow\b", r"\btable\b", r"\brecord\b", r"\bentity\b",
    r"\battribute\b", r"\bproperty\b", r"\bschema\b", r"\bdatabase\b", r"\bkey\b",
    r"\bforeign key\b", r"\bprimary key\b", r"\bid\b", r"\bidentifier\b", r"\breference\b",
    r"\bstatus\b", r"\bstate\b", r"\btype\b", r"\bcategory\b", r"\bflag\b", r"\benum\b",
    r"\brelation(?:ship)?\b", r"\bparent\b", r"\bchild\b", r"\bnested\b", r"\blinked to\b",
    r"\bassociated with\b", r"\bbelongs to\b", r"\bmany\b", r"\bone[- ]to[- ]\w+\b",
    r"\brequired\b", r"\boptional\b", r"\bvalidat\w+\b", r"\bdefault\b", r"\baudit\b",
    r"\btimestamp\b", r"\bcreated (?:by|at|on)\b", r"\bupdated (?:by|at|on)\b",
    r"\bworkflow\b", r"\bpermission\b", r"\brole\b", r"\btenant\b", r"\baccount\b",
    r"\bdropdown\b", r"\bdrop[- ]down\b", r"\bpicklist\b", r"\blookup\b",
]

_STRONG_RE = [re.compile(p, re.I) for p in STRONG]
_ACTION_RE = [re.compile(p, re.I) for p in ACTION]
_SCHEMA_RE = [re.compile(p, re.I) for p in SCHEMA]

W_STRONG, W_ACTION, W_SCHEMA = 2, 1, 1


def score_cue(text: str, schema: bool = True) -> tuple[int, list[str]]:
    """Return (score, matched terms) for one transcript cue."""
    hits: list[str] = []
    score = 0
    groups = [(_STRONG_RE, W_STRONG), (_ACTION_RE, W_ACTION)]
    if schema:
        groups.append((_SCHEMA_RE, W_SCHEMA))
    for group, weight in groups:
        seen = set()
        for rx in group:
            m = rx.search(text)
            if m:
                term = m.group(0).lower()
                if term in seen:
                    continue
                seen.add(term)
                hits.append(term)
                score += weight
    return score, hits


def score_cues(cues: list[dict], schema: bool = True) -> list[dict]:
    out = []
    for c in cues:
        s, hits = score_cue(c["text"], schema)
        d = dict(c)
        d["score"], d["hits"] = s, hits
        out.append(d)
    return out


def window_text(cues: list[dict], t: float, before: float = 8.0, after: float = 8.0) -> str:
    """Transcript text surrounding a timestamp, for frame context."""
    parts = [c["text"] for c in cues if c["end"] >= t - before and c["start"] <= t + after]
    return " ".join(parts).strip()
