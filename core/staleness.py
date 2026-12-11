#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The dependency graph, which currently lives in shell-script comments.

    the facts (board, print size, canvas, anchor, thickness)
        |                         |
        v                         v
     template                camera field  ──>  projector field

Move the camera and both fields go stale. Move the projector and only the
projector field does. Reprint or remount the sheet and everything does,
including the template every later check is checked against.

Nothing in the existing code knows any of this. It is written in prose at the
top of four shell scripts and enforced by memory. Making it an object is the
one feature in this project that genuinely needs an application rather than a
command line.

Two kinds of stale are distinguished, and the difference matters:

  OUTDATED   this application made the file, and the facts have changed
             since. Exact, because the facts it was made under were recorded.
  CONFLICT   the file's own recorded geometry disagrees with the canvas in
             front of you. Never benign. This is the 114 mm that a 12x16
             sheet on a 16x20 canvas produces with every residual green.

A third state is the honest one that software cannot clear by itself:

  UNCHECKED  nobody has ever compared this against a physical object.

What is deliberately NOT used here is "the profile file is newer than the
.npz". That rule fires every time the profile is saved for any reason - a
renamed canvas, a changed camera index - so within a week it is amber all the
time and gets trained away, which is worse than not having it. Staleness is
decided by comparing the geometry the file RECORDS against the geometry the
canvas CLAIMS, plus a stamp of the facts an artifact was produced under when
this application produced it. A warning that cannot be trained away is the
only kind worth printing.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field as dfield
from pathlib import Path

from . import fieldio

OK = "ok"
MISSING = "missing"
OUTDATED = "outdated"
CONFLICT = "conflict"
BLOCKED = "blocked"


@dataclass
class Node:
    key: str
    label: str
    state: str = MISSING
    path: Path | None = None
    mtime: float = 0.0
    detail: str = ""
    reasons: list = dfield(default_factory=list)

    @property
    def when(self) -> str:
        if not self.mtime:
            return "never"
        return time.strftime("%d %b %H:%M", time.localtime(self.mtime))

    @property
    def ok(self) -> bool:
        return self.state == OK


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


# --------------------------------------------------------------------------
#  the facts an artifact was made under
# --------------------------------------------------------------------------
def facts_hash(canvas) -> str:
    """A fingerprint of everything that changes what a measurement means.

    Not the whole profile: renaming a canvas or changing which camera index
    it uses does not invalidate a millimetre. Only these eight do."""
    blob = "|".join(str(v) for v in (
        canvas.canvas_w_in, canvas.canvas_h_in, canvas.board,
        canvas.board_rev, canvas.print_size, canvas.anchor_x_mm,
        canvas.anchor_y_mm, canvas.thickness_mm))
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _state_path(canvas) -> Path:
    return canvas.toml_path.with_suffix(".state.json")


def _state(canvas) -> dict:
    p = _state_path(canvas)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def stamp(canvas, key: str):
    """Record which facts an artifact was produced under.

    Only written when THIS application produced it. A file made by the shell
    scripts has no stamp, and then the honest answer is that its provenance
    cannot be checked - which is what gets displayed, rather than a guess in
    either direction."""
    d = _state(canvas)
    d[key] = {"facts": facts_hash(canvas), "when": time.time()}
    _state_path(canvas).parent.mkdir(parents=True, exist_ok=True)
    _state_path(canvas).write_text(json.dumps(d, indent=1), encoding="utf-8")


def _stamp_state(canvas, key, st):
    """(state, detail) from the stamp, or (None, note) when there is none."""
    rec = st.get(key)
    if not rec:
        return None, "made outside this app, so the facts it used are unknown"
    if rec.get("facts") != facts_hash(canvas):
        return OUTDATED, "the facts changed after it was made"
    return OK, ""


def graph(canvas) -> dict:
    """{key: Node} for template, camera field, projector field."""
    state = _state(canvas)
    blockers = canvas.blockers()

    nodes = {}

    # -- the template -----------------------------------------------------
    t = Node("template", "Drawn model of the canvas", path=canvas.template_path)
    t.mtime = _mtime(t.path)
    if blockers:
        t.state, t.reasons = BLOCKED, list(blockers)
    elif not t.mtime:
        t.state = MISSING
        t.detail = "Every later check is checked against this."
    else:
        st, note = _stamp_state(canvas, "template", state)
        t.state = st or OK
        t.detail = note or "drawn to the current facts"
    nodes["template"] = t

    # -- the camera field -------------------------------------------------
    c = Node("field", "Camera view", path=canvas.field_path)
    c.mtime = _mtime(c.path)
    if blockers:
        c.state, c.reasons = BLOCKED, list(blockers)
    elif not c.mtime:
        c.state = MISSING
        c.detail = "The camera has never been measured against this canvas."
    else:
        geom = fieldio.geometry_of(c.path)
        if geom and geom.get("kind") != fieldio.CAMERA:
            c.state = CONFLICT
            c.reasons = [f"{c.path.name} is a projector field, not a camera "
                         f"field. Same keys, same shapes, opposite meaning."]
        else:
            con = fieldio.conflicts(canvas, geom)
            if con:
                c.state, c.reasons = CONFLICT, con
            else:
                st, _note = _stamp_state(canvas, "field", state)
                c.state = st or OK
                if st == OUTDATED:
                    c.detail = "the facts changed after it was measured"
            c.detail = c.detail or fieldio.quality(geom)
    nodes["field"] = c

    # -- the projector field ----------------------------------------------
    p = Node("projfield", "Projection", path=canvas.projfield_path)
    p.mtime = _mtime(p.path)
    if blockers:
        p.state, p.reasons = BLOCKED, list(blockers)
    elif not p.mtime:
        p.state = MISSING
        p.detail = "The projector has never been measured."
    else:
        geom = fieldio.geometry_of(p.path)
        if geom and geom.get("kind") != fieldio.PROJECTOR:
            p.state = CONFLICT
            p.reasons = [f"{p.path.name} is a camera field, not a projector "
                         f"field."]
        else:
            con = fieldio.conflicts(canvas, geom)
            if c.mtime and p.mtime < c.mtime:
                con = con + [
                    "The camera view was re-measured after this. The "
                    "projection was measured through the camera, so it was "
                    "measured through a map that no longer exists."]
            if con:
                p.state, p.reasons = CONFLICT, con
            else:
                st, _note = _stamp_state(canvas, "projfield", state)
                p.state = st or OK
                if st == OUTDATED:
                    p.detail = "the facts changed after it was measured"
            p.detail = p.detail or fieldio.quality(geom)
    nodes["projfield"] = p
    return nodes


def headline(canvas) -> str:
    """One sentence for a card. An event or a lack of one - never a verdict."""
    bl = canvas.blockers()
    if bl:
        return "The sheet has not been measured"
    g = graph(canvas)
    bad = [n for n in g.values() if n.state == CONFLICT]
    if bad:
        return f"{bad[0].label}: disagrees with this canvas"
    missing = [n for n in g.values() if n.state == MISSING]
    if missing:
        return f"{missing[0].label}: never measured"
    old = [n for n in g.values() if n.state == OUTDATED]
    if old:
        return f"{old[0].label}: older than the facts"
    last = checks_last(canvas)
    if not last:
        return "Never checked against anything physical"
    return f"Checked {_ago(last['when'])} — {last['what']}"


def _ago(ts: float) -> str:
    d = max(0.0, time.time() - ts)
    if d < 3600:
        return "just now" if d < 300 else f"{int(d // 60)} min ago"
    if d < 86400:
        return f"{int(d // 3600)} h ago"
    n = int(d // 86400)
    return "yesterday" if n == 1 else f"{n} days ago"


# --------------------------------------------------------------------------
#  the check log - the only thing allowed to be called "checked"
# --------------------------------------------------------------------------
# "Checked" is an event, not a quality. It means a human compared the model
# against a physical object on a date. A converged fit, a small residual and a
# detected marker count are self-consistency, and self-consistency is exactly
# what stays intact in every failure this project is about.
CHECKS = {
    "ruler": "Ruler on the projected 50 mm grid",
    "rect": "Lit rectangle on the canvas edge",
    "template": "Drawn template on the printed ink",
    "strip": "Bare strip of canvas measured",
}


def checks_path(canvas) -> Path:
    return canvas.toml_path.with_suffix(".checks.jsonl")


def checks_log(canvas) -> list[dict]:
    p = checks_path(canvas)
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def record_check(canvas, which: str, passed: bool, note: str = ""):
    p = checks_path(canvas)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"when": time.time(), "what": CHECKS.get(which, which),
           "key": which, "passed": bool(passed), "note": note}
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def checks_last(canvas, which=None):
    rows = [r for r in checks_log(canvas)
            if r.get("passed") and (which is None or r.get("key") == which)]
    return rows[-1] if rows else None


def checks_summary(canvas) -> list[tuple[str, str, str]]:
    """[(key, label, when)] for all four checks, oldest truth first."""
    out = []
    for k, label in CHECKS.items():
        last = checks_last(canvas, k)
        out.append((k, label, _ago(last["when"]) if last else "never"))
    return out
