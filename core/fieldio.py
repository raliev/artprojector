#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reading the saved fields, without the side effects.

`fieldcalib.load_field` and `fieldproj.load_projfield` both adopt the board
geometry they were fitted to by writing `artprojector`'s module globals as a
side effect of reading a file. That is right for a one-shot CLI and wrong for
anything that holds two canvases at once, or that wants to *compare* what a
file says against what the canvas in front of you says.

So these loaders return the geometry instead of installing it. Same bytes,
same `Field` / `ProjMap` objects, same formats - the shell scripts and these
read each other's files forever.

The one check that is kept, loudly: a camera field and a projector field are
written by the same `Field.save`, so they have the same keys and the same
shapes, and handing one tool the other's file draws confident nonsense. The
only thing that tells them apart is `proj_w`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import fieldcalib as fc
import fieldproj as fp
import projcalib as pc

CAMERA = "camera"
PROJECTOR = "projector"


class WrongFieldKind(Exception):
    """A camera field was handed to the projector, or the other way round."""


def kind(path) -> str | None:
    """'camera' | 'projector' | None (missing or not a field at all)."""
    try:
        with np.load(path, allow_pickle=False) as d:
            if "H" not in d or "pts_mm" not in d:
                return None
            return PROJECTOR if "proj_w" in d.files else CAMERA
    except Exception:
        return None


def _meta(d, skip=()):
    out = {}
    for k in d.files:
        if k in skip:
            continue
        v = d[k]
        if v.ndim == 0:
            out[k] = v.item()
        elif v.size <= 8:
            out[k] = v.tolist()
    return out


def geometry_of(path) -> dict | None:
    """What canvas / board / print scale / anchor a saved field was made with.

    This is what lets the UI put the file's idea of the canvas next to the
    profile's idea of the canvas, permanently and side by side, instead of
    silently adopting one of them. The README's canvas-conflict warning fires
    only when the user *typed* `--canvas-w-in`; in a GUI there is always a
    value in a widget, so that safeguard has to be rebuilt as a comparison,
    not inherited as a condition."""
    try:
        d = np.load(path, allow_pickle=False)
    except Exception:
        return None
    with d:
        g = {"kind": PROJECTOR if "proj_w" in d.files else CAMERA,
             "path": str(path)}
        if "canvas_w" in d:
            g["canvas_w"] = float(d["canvas_w"])
            g["canvas_h"] = float(d["canvas_h"])
        if "board" in d:
            g["board"] = str(d["board"])
        if "board_rev" in d:
            g["board_rev"] = int(d["board_rev"])
        if "grid_anchor" in d:
            g["anchor"] = [float(v) for v in d["grid_anchor"]]
        if "print_scale" in d:
            g["print_scale"] = [float(v) for v in d["print_scale"]]
        if "thickness" in d:
            g["thickness"] = float(d["thickness"])
        for k in ("when", "frames", "n_markers", "rms_mm", "holdout_mm",
                  "rms_px", "camera_field", "display", "proj_w", "proj_h"):
            if k in d.files:
                v = d[k]
                g[k] = v.item() if v.ndim == 0 else v.tolist()
        if "span" in d.files:
            g["span"] = [float(v) for v in d["span"]]
        return g


def load_camera_field(path, lam=None, extrap=None, thickness=None):
    """(Field, geometry dict). Nothing global is touched."""
    path = Path(path)
    if not path.exists():
        return None, None
    with np.load(path, allow_pickle=False) as d:
        if "proj_w" in d.files:
            raise WrongFieldKind(
                f"{path.name} is a PROJECTOR field (canvas mm -> projector "
                f"px). The camera view needs the file `calibrate` wrote.")
        f = fc.Field(d["H"], d["pts_mm"], d["pts_px"],
                     int(d["cam_w"]), int(d["cam_h"]),
                     float(d["lam"]) if lam is None else lam,
                     float(d["extrap"]) if extrap is None else extrap,
                     float(d["thickness"]) if thickness is None else thickness)
        f.frames = int(d["frames"]) if "frames" in d.files else 0
    return f, geometry_of(path)


def load_projector_field(path, lam=None):
    """(ProjMap, geometry, spec). Nothing global is touched.

    `spec` is the projector frame the fit was measured against; the output
    window must be exactly that size or the projection is resampled and every
    residual still reads green (see the DPI trap in the design)."""
    path = Path(path)
    if not path.exists():
        return None, None, None
    with np.load(path, allow_pickle=False) as d:
        if "proj_w" not in d.files:
            raise WrongFieldKind(
                f"{path.name} is a CAMERA field (canvas mm -> camera px). "
                f"The projector needs the file `fieldproj calibrate` wrote.")
        field = fc.Field(d["H"], d["pts_mm"], d["pts_px"],
                         int(d["cam_w"]), int(d["cam_h"]),
                         float(d["lam"]) if lam is None else lam,
                         float(d["extrap"]))
        pmap = fp.ProjMap(
            field,
            list(d["adjust"]) if "adjust" in d.files else pc.ZERO_ADJ,
            d["corner_adjust"] if "corner_adjust" in d.files
            else np.zeros((4, 2)))
        spec = {"proj_w": int(d["proj_w"]), "proj_h": int(d["proj_h"]),
                "cell": int(d["cell_px"]) if "cell_px" in d.files else 0,
                "cols": int(d["cols"]) if "cols" in d.files else 1,
                "rows": int(d["rows"]) if "rows" in d.files else 1,
                "marker": int(d["marker_px"]) if "marker_px" in d.files else 0,
                "ox": 0, "oy": 0, "white": 255, "asked": 0}
    return pmap, geometry_of(path), spec


# --------------------------------------------------------------------------
#  the hand nudges
# --------------------------------------------------------------------------
def load_adjust(path):
    """(dx, dy, sx, sy, theta) or None. Never silently zero.

    A leftover nudge is one of the documented ways this tool lies: an 8 mm dy
    tuned for an older sheet is reapplied to the new one, invisibly, forever.
    The UI badges a non-zero nudge permanently; this is what it reads."""
    try:
        d = np.load(path, allow_pickle=False)
    except Exception:
        return None
    with d:
        try:
            adj = (float(d["dx"]), float(d["dy"]), float(d["sx"]),
                   float(d["sy"]), float(d["theta"]))
        except KeyError:
            if "adjust" in d.files:
                adj = tuple(float(v) for v in d["adjust"])
            else:
                return None
    return adj


def adjust_is_zero(adj) -> bool:
    return adj is None or tuple(adj) == tuple(pc.ZERO_ADJ)


def describe_adjust(adj) -> str:
    if adjust_is_zero(adj):
        return "none"
    dx, dy, sx, sy, th = adj
    bits = []
    if dx or dy:
        bits.append(f"moved {dx:+.1f}, {dy:+.1f} mm")
    if sx != 1.0 or sy != 1.0:
        bits.append(f"scaled {sx:.3f} x {sy:.3f}")
    if th:
        bits.append(f"rotated {th:+.2f}°")
    return ", ".join(bits) or "none"


# --------------------------------------------------------------------------
#  comparing a file against the canvas in front of you
# --------------------------------------------------------------------------
def conflicts(canvas, geom) -> list[str]:
    """Every way a saved field disagrees with the canvas it is about to serve.

    Returned as sentences, to be displayed next to the result rather than
    logged. Disagreement here is a blocking state, not a warning: a 12x16
    sheet looks identical on a 12x16 canvas and a 16x20 one, and the
    difference is 114 mm of drawing."""
    if not geom:
        return []
    out = []
    if "canvas_w" in geom:
        if (abs(geom["canvas_w"] - canvas.canvas_w_mm) > 0.5
                or abs(geom["canvas_h"] - canvas.canvas_h_mm) > 0.5):
            out.append(
                f"This canvas is {canvas.canvas_w_mm:.0f}x"
                f"{canvas.canvas_h_mm:.0f} mm; the measurement was made on "
                f"{geom['canvas_w']:.0f}x{geom['canvas_h']:.0f} mm. "
                f"Everything drawn edge to edge is stretched by the "
                f"difference.")
    if "board" in geom and geom["board"] != canvas.board:
        out.append(f"The sheet on the wall is now '{canvas.board}'; this was "
                   f"measured against '{geom['board']}'.")
    if "print_scale" in geom and canvas.print_scale:
        gs, cs = geom["print_scale"], canvas.print_scale
        if abs(gs[0] - cs[0]) > 1e-3 or abs(gs[1] - cs[1]) > 1e-3:
            out.append(
                f"Print scale differs: measured with "
                f"{gs[0]:.4f}x{gs[1]:.4f}, this canvas says "
                f"{cs[0]:.4f}x{cs[1]:.4f}. The millimetre itself is in "
                f"question - put a ruler on the board.")
    if "anchor" in geom:
        ax, ay = geom["anchor"]
        if abs(ax - canvas.anchor_x_mm) > 0.05 or abs(ay - canvas.anchor_y_mm) > 0.05:
            out.append(f"Mounting offset differs: measured with "
                       f"{ax:g}, {ay:g} mm; this canvas says "
                       f"{canvas.anchor_x_mm:g}, {canvas.anchor_y_mm:g} mm.")
    return out


def hull_mm(path, extrap=None):
    """The region the model actually knows about, in canvas mm.

    The convex hull of the control points, grown by the extrapolation margin.
    Outside it the correction is frozen and the plain homography carries the
    drawing - which is fine, and is also invisible to every residual in the
    program, because every residual is computed on markers and every marker is
    inside this hull. So it gets drawn instead."""
    try:
        with np.load(path, allow_pickle=False) as d:
            pts = np.asarray(d["pts_mm"], np.float64)
            ex = float(d["extrap"]) if extrap is None else float(extrap)
    except Exception:
        return None
    if len(pts) < 3:
        return None
    return fc._hull(pts, ex)


def coverage(canvas, path) -> float | None:
    """Fraction of the canvas the measurement actually covers, 0..1."""
    hull = hull_mm(path)
    if hull is None:
        return None
    W, H = canvas.canvas_w_mm, canvas.canvas_h_mm
    quad = np.array([[-W, -H], [0.0, -H], [0.0, 0.0], [-W, 0.0]], np.float32)
    inter, _ = cv2.intersectConvexConvex(
        quad, np.asarray(hull, np.float32), handleNested=True)
    return float(inter) / float(W * H) if W and H else None


def reach(canvas, pmap, spec, n=41) -> float | None:
    """Fraction of the canvas the projector's frame actually lands on.

    A different question from `coverage`, and both matter. Coverage asks how
    much of the canvas was *measured*; reach asks how much of it can be *lit*
    at all. A projector aimed slightly short leaves a strip of canvas that
    simply never receives any light, and nothing in the fit notices - the
    mapping is perfectly correct about pixels that are off the end of the
    frame."""
    try:
        W, H = canvas.canvas_w_mm, canvas.canvas_h_mm
        gx, gy = np.meshgrid(np.linspace(-W, 0.0, n), np.linspace(-H, 0.0, n))
        q = pmap(np.stack([gx.ravel(), gy.ravel()], axis=1))
        inside = ((q[:, 0] >= 0) & (q[:, 0] < spec["proj_w"])
                  & (q[:, 1] >= 0) & (q[:, 1] < spec["proj_h"]))
        return float(inside.mean())
    except Exception:
        return None


def quality(geom) -> str:
    """The one honest sentence about a saved field, or why there isn't one."""
    if not geom:
        return "never measured"
    if geom.get("kind") == PROJECTOR:
        ho = geom.get("holdout_mm")
        if ho is not None and np.isfinite(ho):
            return (f"{ho:.2f} mm between the markers, on "
                    f"{int(geom.get('n_markers', 0))} markers")
        return (f"{int(geom.get('n_markers', 0))} markers, too few for a "
                f"holdout check")
    n = geom.get("frames", 0)
    return f"{int(n)} frames averaged" if n else "measured"
