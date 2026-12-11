#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Saved placements of the reference - one per part of the picture.

A photograph is not a projective image of the painting that will be made from
it. The dress lines up exactly and the face is two millimetres out; both look
right, and which one you want depends on what you are painting in the next
twenty minutes. Nudging back and forth by hand between them is four keypresses
and a guess, done forty times a session.

So a placement gets a name and a key. "dress", "face", "the hand" - each one
is a `dx dy sx sy theta` with the viewport it was found at, recalled in one
press and left exactly as it was found.

**These move the picture, not the model.** That distinction is the one this
whole project is built on and it does not get blurred here: a saved alignment
is a statement about a photograph, not a correction to the geometry. If the
*canvas* is in the wrong place, no number in this file helps and the Check
room is where it shows. The file sits beside the three adjustment files for
exactly that reason - `overlay_adjust` places a picture in the camera view,
`proj_adjust` places it in the projection, and the one inside `projfield.npz`
corrects the projector mapping itself. Four questions, four files.

`overlay_adjust.npz` stays what it was: the current placement, written by `p`,
read by `fieldcalib.py overlay` and by the shell scripts. Recalling an
alignment sets it; nothing here changes what the command line sees.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import projcalib as pc

MAX = 8                      # F1..F8, and more than that is a filing system


@dataclass
class Alignment:
    name: str
    adjust: tuple = pc.ZERO_ADJ          # dx, dy, sx, sy, theta
    view: dict = field(default_factory=dict)   # z, ox, oy - where you were
    ref: str = ""                        # which reference it was found on
    when: float = 0.0

    @property
    def dx(self):
        return float(self.adjust[0])

    @property
    def dy(self):
        return float(self.adjust[1])

    def describe(self) -> str:
        dx, dy, sx, sy, th = self.adjust
        bits = []
        if dx or dy:
            bits.append(f"{dx:+.1f}, {dy:+.1f} mm")
        if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
            bits.append(f"×{sx:.3f}/{sy:.3f}")
        if th:
            bits.append(f"{th:+.2f}°")
        return "   ".join(bits) or "as measured"

    def same_as(self, adjust) -> bool:
        return all(abs(float(a) - float(b)) < 1e-9
                   for a, b in zip(self.adjust, adjust))


def path(canvas) -> Path:
    return canvas.toml_path.with_suffix(".alignments.json")


def load(canvas) -> list[Alignment]:
    p = path(canvas)
    if not p.exists():
        return []
    try:
        rows = json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []
    out = []
    for r in rows[:MAX]:
        try:
            out.append(Alignment(
                name=str(r.get("name", "")),
                adjust=tuple(float(v) for v in r.get("adjust", pc.ZERO_ADJ)),
                view=dict(r.get("view") or {}),
                ref=str(r.get("ref", "")),
                when=float(r.get("when", 0.0))))
        except (TypeError, ValueError):
            continue
    return out


def save(canvas, items):
    p = path(canvas)
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for a in list(items)[:MAX]:
        d = asdict(a)
        d["adjust"] = [float(v) for v in a.adjust]
        rows.append(d)
    p.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def add(canvas, name, adjust, view=None, ref=""):
    """Add or replace by name. Returns the new list.

    Replacing by name rather than appending is deliberate: the usual gesture
    is "the face has drifted, re-save it", not "I would like a second face"."""
    items = [a for a in load(canvas) if a.name != name]
    items.append(Alignment(name=str(name), adjust=tuple(adjust),
                           view=dict(view or {}), ref=str(ref or ""),
                           when=time.time()))
    items = items[-MAX:]
    save(canvas, items)
    return items


def remove(canvas, name):
    items = [a for a in load(canvas) if a.name != name]
    save(canvas, items)
    return items
