#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The command lines, built from a canvas. Rule 7 of the design.

The GUI does not reimplement calibration; it *runs* the tools that already do
it, and shows the exact command line it ran, copy-pasteable. That is worth
more than it looks:

  * it is the escape hatch. The moment the app does something you disagree
    with, you reproduce it in a terminal in ten seconds.
  * it is the proof. The app cannot quietly pass a different flag than the one
    it displays, because the displayed string is what was executed.
  * it is free live preview, with every existing hotkey and every existing HUD
    number intact, at zero risk to the accuracy that took months to get.

The `--adjust none` distinction is preserved here and is not a detail: the
check command forces it (a hand nudge hides exactly what a check is looking
for) and the working command keeps it (a reference has to be placeable). Two
commands, same program, opposite policy, exactly as the two shell scripts.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

from .profile import home


def _py():
    return sys.executable or "python"


def _canvas_flags(c):
    return ["--canvas-w-in", f"{c.canvas_w_in:g}",
            "--canvas-h-in", f"{c.canvas_h_in:g}"]


def _board_flags(c):
    f = ["--board", c.board]
    if c.print_size:
        f += ["--print-size", c.print_size]
    if str(c.board_rev).strip().lower() != "auto":
        f += ["--board-rev", str(c.board_rev)]
    return f


def _anchor_flags(c):
    return ["--grid-anchor-x", f"{c.anchor_x_mm:g}",
            "--grid-anchor-y", f"{c.anchor_y_mm:g}"]


# --------------------------------------------------------------------------
#  the five steps
# --------------------------------------------------------------------------
def gen_template(c):
    """STEP 1. Draw the model: the sheet where the model thinks the sheet is."""
    return [_py(), "artprojector.py", "gen-template",
            *_board_flags(c), *_canvas_flags(c), *_anchor_flags(c),
            "--out", c.template_file]


def calibrate_camera(c):
    """STEP 2. Measure where the printed grid lands in the camera frame."""
    return [_py(), "fieldcalib.py", "calibrate",
            "--cam", str(c.cam),
            *_board_flags(c), *_canvas_flags(c), *_anchor_flags(c),
            "--thickness", f"{c.thickness_mm:g}",
            "--out", c.field_file]


def check_camera(c, ref=None):
    """STEP 2b. The drawn template over the live frame. NUDGE FORCED TO ZERO.

    `--adjust none` is the whole point of this command: nothing is loaded,
    nothing is saved, and it means the same thing on any machine. A saved
    nudge would hide exactly the error being hunted."""
    return [_py(), "fieldcalib.py", "overlay",
            "--cam", str(c.cam),
            *_board_flags(c), *_canvas_flags(c),
            "--field", c.field_file,
            "--ref", ref or c.template_file,
            "--adjust", "none"]


def overlay(c, ref=None, extra=()):
    """Any image over the live camera view, with the saved nudge kept."""
    return [_py(), "fieldcalib.py", "overlay",
            "--cam", str(c.cam),
            *_board_flags(c), *_canvas_flags(c), *_anchor_flags(c),
            "--thickness", f"{c.thickness_mm:g}",
            "--field", c.field_file,
            "--adjust", c.overlay_adjust_file,
            "--ref", ref or c.template_file, *extra]


def calibrate_projector(c, display=None):
    """STEP 3. Measure canvas mm -> projector px, through the camera field.

    Take the printed sheet OFF the canvas first and do not move the camera:
    printed black reflects about a tenth of what paper does, so the sheet
    simply swallows the projected markers."""
    disp = display or c.output_screen("projector") or "1"
    return [_py(), "fieldproj.py", "calibrate",
            "--cam", str(c.cam), "--display", str(disp),
            "--board", c.board, *_canvas_flags(c),
            "--field", c.field_file,
            "--out", c.projfield_file,
            "--verify-image", c.template_file]


def project(c, ref=None, display=None, ctl=None, extra=()):
    """STEP 4. Project. No camera involved - the mapping outlives it."""
    disp = display or c.output_screen("projector") or "1"
    cmd = [_py(), "fieldproj.py", "project",
           "--field-proj", c.projfield_file,
           "--adjust", c.proj_adjust_file,
           "--ref", ref or c.template_file,
           "--display", str(disp)]
    if ctl is not None:
        cmd += ["--ctl-display", str(ctl)]
    return cmd + list(extra)


def make_refs(image, levels=(4,), modes=("bw",), out="ref"):
    cmd = [_py(), "make_refs.py", str(image), "--levels",
           *[str(n) for n in levels], "--modes", *modes, "--out", out]
    return cmd


def grid_probe(c):
    """Why is the grid not being seen? Three failures wear the same face."""
    return [_py(), "artprojector.py", "grid-probe",
            "--board", c.board, "--cam", str(c.cam)]


STEPS = [
    ("template", "Draw the model", gen_template,
     "A canvas-sized picture with the sheet drawn where the model thinks it "
     "is. Everything later is checked against this."),
    ("field", "Measure the camera", calibrate_camera,
     "Aim the camera so the whole sheet is in frame, then leave it alone - "
     "the projector step measures through it."),
    ("check", "Check the camera", check_camera,
     "The drawn template over the live frame, with every nudge forced to "
     "zero. The drawn markers must sit on the printed ones."),
    ("projfield", "Measure the projector", calibrate_projector,
     "Take the printed sheet off the canvas first. Do not move the camera."),
]


def display_line(argv) -> str:
    """What to show the human: exactly what ran, pasteable into a shell."""
    return " ".join(shlex.quote(str(a)) for a in argv)


def cwd() -> Path:
    return home()
