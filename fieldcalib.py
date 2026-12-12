#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fieldcalib.py
=============

EXPERIMENTAL. A second, independent calibration that does not try to explain
the camera - it memorises it.

artprojector.py models the camera the textbook way: one homography for the
plane plus a global lens (k1, k2, and optionally k3/p1/p2 and a shifted
principal point). Everything that model cannot express ends up as residual,
and the residual is not noise - it is structure. A plastic lens that is not
radially symmetric, a sensor that is not quite square to the mount, paper that
is not quite flat, a canvas that bows a little: all of it is smooth, all of it
is repeatable, and none of it fits k1/k2. The symptom is exactly the one in
the photograph that started this file - the grid lands perfectly over one part
of the board and a marker-width out over another, and no amount of tuning k1
can fix both at once, because the two regions disagree about what k1 should be.

So: don't fit a lens. Fit the board.

The calibration here keeps the correspondences themselves - every ArUco corner,
where it IS in the camera against where it SHOULD be in millimetres - and
interpolates between them with a thin-plate spline. The spline is written as a
correction ON TOP of the global homography, which is what makes it safe: the
homography carries the perspective (and extrapolates sanely), the spline
carries only the leftovers, which are small, smooth and measured. With no
smoothing the spline passes exactly through every corner, so the model
reproduces the measurement by construction; between corners it is the smoothest
surface that does so, which for a lens is exactly the right prior.

That buys a non-uniform warp: different parts of the reference are stretched,
sheared and rotated by different amounts, because that is what the camera did
to the board. It costs the thing a parametric model gives for free - the right
to speak about places it has never looked. Outside the convex hull of the
markers the correction is held at its boundary value instead of being
extrapolated (see `_clamp_convex`), because a thin-plate spline extrapolates
enthusiastically and wrongly.

What this is good for: a fixed camera looking at a fixed canvas, where the
reference has to land on the paint and nothing else matters. What it is not:
a lens calibration. Move the camera and every number here is void - there is
no model to carry over, which is the whole point.

  python fieldcalib.py calibrate --board 12x16     # look at the grid, save field.npz
  python fieldcalib.py overlay --ref check-12x16.png
  python fieldcalib.py report                      # how good is the saved field

Nothing here writes calibration.npz or overlay_adjust.npz; the ordinary
pipeline is untouched and the two can be compared side by side.
"""

import argparse
import os
import sys
import time

import numpy as np
import cv2

import artprojector as ap
import gridtarget as gt

FIELD_FILE = "field.npz"
FIELD_ADJUST_FILE = "field_adjust.npz"

# How far past the measured markers the correction is allowed to reach before
# it is frozen, in mm. One cell: enough to cover the printed border and the
# first millimetres of bare canvas without inventing a lens out there.
EXTRAP_MM = gt.CELL_MM

# Spacing, in pixels, of the lattice the dense warps are evaluated on. The
# correction is nearly a smooth surface, so it is computed every `step` pixels
# and bilinearly filled in between; that turns a 5-megapixel spline evaluation
# (minutes) into a 100,000-point one (a couple of seconds).
#
# "Nearly": r^2 ln r has a log singularity in its second derivative AT a
# control point, so the lattice error falls off roughly linearly with the step
# rather than quadratically, and the worst of it sits on the markers
# themselves. Measured on fieldtest.py's deliberately nasty synthetic lens
# (34 px of correction, several times what a real one needs): 0.27 px worst at
# step 8, 0.14 at step 4. Six is the knee - a twentieth of a millimetre on the
# board, well under what the corners themselves are worth.
MAP_STEP = 6
# ...and of the world-space lattice used for the rectified view, in px per mm.
LAT_PPM = 1.0


# ==========================================================================
#  THIN-PLATE SPLINE
#
#  The 2-D interpolant that minimises bending energy: of all the surfaces that
#  pass through the data, the one that is least contorted. It is the standard
#  answer for "I have scattered measurements of something smooth", and the
#  reason it suits a lens is that a lens IS bending energy - whatever the glass
#  does, it does gradually.
#
#  Written here rather than taken from cv2.createThinPlateSplineShapeTransformer
#  because that class only transforms points, has no way to say "no smoothing",
#  and gives no access to the fit - and the fit is the thing being judged.
# ==========================================================================
def _kernel(a, b):
    """U(r) = r^2 ln r between every a and every b. (len(a), len(b))."""
    d2 = ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :]
          - 2.0 * (a @ b.T))
    np.maximum(d2, 0.0, out=d2)
    out = np.zeros_like(d2)
    m = d2 > 0.0
    # r^2 ln r = (r^2 ln r^2)/2 - one log instead of a square root and a log
    out[m] = 0.5 * d2[m] * np.log(d2[m])
    return out


class TPS:
    """Scattered (src -> val) interpolation. val may have any width.

    `lam` is the smoothing: 0 interpolates the data exactly, larger values
    trade fidelity at the control points for a flatter surface between them.
    It is dimensionless because the control points are normalised to zero mean
    and unit RMS radius first - which is also what keeps the linear system
    conditioned, since r^2 ln r over coordinates in the hundreds of millimetres
    spans many orders of magnitude.
    """

    CHUNK = 4096                    # query points per kernel block

    def __init__(self, src, val, lam=0.0):
        src = np.asarray(src, np.float64).reshape(-1, 2)
        val = np.asarray(val, np.float64).reshape(len(src), -1)
        n = len(src)
        if n < 3:
            raise ValueError("a thin-plate spline needs at least 3 points")
        self.mu = src.mean(axis=0)
        self.sc = float(np.sqrt((((src - self.mu) ** 2).sum(1)).mean()))
        self.sc = max(self.sc, 1e-9)
        s = (src - self.mu) / self.sc
        self.src = s
        K = _kernel(s, s)
        if lam:
            K[np.diag_indices_from(K)] += lam
        P = np.hstack([np.ones((n, 1)), s])
        L = np.zeros((n + 3, n + 3), np.float64)
        L[:n, :n] = K
        L[:n, n:] = P
        L[n:, :n] = P.T
        Y = np.zeros((n + 3, val.shape[1]), np.float64)
        Y[:n] = val
        try:
            sol = np.linalg.solve(L, Y)
        except np.linalg.LinAlgError:
            # duplicated control points, or a degenerate (collinear) layout
            sol = np.linalg.lstsq(L, Y, rcond=None)[0]
        self.W, self.A = sol[:n], sol[n:]

    def __call__(self, pts):
        p = (np.asarray(pts, np.float64).reshape(-1, 2) - self.mu) / self.sc
        out = np.empty((len(p), self.W.shape[1]), np.float64)
        for i in range(0, len(p), self.CHUNK):
            q = p[i:i + self.CHUNK]
            out[i:i + self.CHUNK] = (
                _kernel(q, self.src) @ self.W
                + np.hstack([np.ones((len(q), 1)), q]) @ self.A)
        return out


# ==========================================================================
#  THE MEASURED REGION
# ==========================================================================
def _hull(pts, margin=0.0):
    """Convex hull of the control points, optionally grown by `margin` mm."""
    h = cv2.convexHull(np.asarray(pts, np.float32).reshape(-1, 1, 2))
    h = h.reshape(-1, 2).astype(np.float64)
    if margin > 0.0 and len(h) >= 3:
        c = h.mean(axis=0)
        r = float(np.linalg.norm(h - c, axis=1).mean())
        h = c + (h - c) * (1.0 + margin / max(r, 1e-9))
    return h


def _clamp_convex(pts, hull, chunk=65536):
    """Points outside `hull`, moved to the nearest point ON it.

    This is how the correction is stopped from extrapolating. Evaluating the
    spline at the clamped point instead of the real one holds the correction
    constant along the outward normal past the edge of what was measured: the
    warp stays continuous, it simply stops learning. A thin-plate spline left
    to extrapolate does the opposite - its r^2 ln r terms grow without bound,
    and a reference drawn a few centimetres past the last marker comes out
    visibly bent in a direction nothing ever measured.
    """
    if hull is None or len(hull) < 3:
        return pts
    A = hull
    E = np.roll(hull, -1, axis=0) - A
    nrm = np.stack([E[:, 1], -E[:, 0]], axis=1)
    c = hull.mean(axis=0)
    # orient the normals outward, whichever way round convexHull wound them
    inward = ((c - A) * nrm).sum(1)
    nrm = nrm * -np.sign(np.where(np.abs(inward) < 1e-12, 1.0, inward))[:, None]
    EE = np.maximum((E * E).sum(1), 1e-12)
    res = np.array(pts, np.float64, copy=True).reshape(-1, 2)
    for i in range(0, len(res), chunk):
        P = res[i:i + chunk]
        d = ((P[:, None, :] - A[None, :, :]) * nrm[None, :, :]).sum(-1)
        out = (d > 0.0).any(axis=1)
        if not out.any():
            continue
        Q = P[out]
        t = np.clip((((Q[:, None, :] - A[None]) * E[None]).sum(-1) / EE), 0.0, 1.0)
        proj = A[None] + t[:, :, None] * E[None]
        j = ((proj - Q[:, None, :]) ** 2).sum(-1).argmin(axis=1)
        P[out] = proj[np.arange(len(Q)), j]
    return res


def _persp(pts, M):
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(M, np.float64)).reshape(-1, 2)


# ==========================================================================
#  THE FIELD
# ==========================================================================
class Field:
    """world mm <-> camera px, as a homography plus a measured correction.

    Two splines, not one inverted numerically: `fwd` corrects mm -> px and
    `inv` corrects px -> mm, each fitted from the same correspondences read in
    the opposite direction. They agree exactly at every control point (both
    interpolate there) and differ by a second-order whisker in between, which
    is cheaper and better conditioned than iterating the forward map.

    `thickness` is the one piece of parametric modelling left, and it is not
    about the lens: the ink sits that far above the canvas, so a camera looking
    from the side sees the two planes offset. The shift is exactly the
    homography H_ink^-1 . H_canvas applied to the world point before the field
    is asked anything, so it composes with the correction instead of fighting
    it.
    """

    def __init__(self, H, pts_mm, pts_px, cam_w, cam_h,
                 lam=0.0, extrap=EXTRAP_MM, thickness=0.0):
        self.H = np.asarray(H, np.float64)
        self.Hi = np.linalg.inv(self.H)
        self.pts_mm = np.asarray(pts_mm, np.float64).reshape(-1, 2)
        self.pts_px = np.asarray(pts_px, np.float64).reshape(-1, 2)
        self.cam_w, self.cam_h = int(cam_w), int(cam_h)
        self.lam, self.extrap = float(lam), float(extrap)

        base_px = _persp(self.pts_mm, self.H)
        self.fwd = TPS(self.pts_mm, self.pts_px - base_px, self.lam)
        base_mm = _persp(self.pts_px, self.Hi)
        self.inv = TPS(base_mm, self.pts_mm - base_mm, self.lam)
        self.hull_f = _hull(self.pts_mm, self.extrap)
        self.hull_i = _hull(base_mm, self.extrap)
        self.set_thickness(thickness)

    # -- the plane the field speaks about ---------------------------------
    def set_thickness(self, mm):
        """Move the field off the ink and onto the canvas `mm` beneath it."""
        self.thickness = float(mm or 0.0)
        self.Tp = self.Tpi = None
        if not self.thickness:
            return
        Hc = ap.offset_homography(self.H, self.cam_w, self.cam_h, self.thickness)
        if Hc is None or Hc is self.H:
            self.thickness = 0.0
            return
        self.Tp = self.Hi @ np.asarray(Hc, np.float64)   # canvas mm -> ink mm
        self.Tpi = np.linalg.inv(self.Tp)

    # -- the two directions -----------------------------------------------
    def world_to_cam(self, pts_mm):
        p = np.asarray(pts_mm, np.float64).reshape(-1, 2)
        if self.Tp is not None:
            p = _persp(p, self.Tp)
        return _persp(p, self.H) + self.fwd(_clamp_convex(p, self.hull_f))

    def cam_to_world(self, pts_px):
        q = np.asarray(pts_px, np.float64).reshape(-1, 2)
        p0 = _persp(q, self.Hi)
        p = p0 + self.inv(_clamp_convex(p0, self.hull_i))
        if self.Tpi is not None:
            p = _persp(p, self.Tpi)
        return p

    # -- what it is worth --------------------------------------------------
    def residuals(self):
        """Per-control-point error of the homography alone, and of the field.

        Returns (rms_H_px, max_H_px, rms_field_px, px_per_mm). The second pair
        is near zero whenever lam is 0 - that is what interpolation means, and
        it is NOT a quality figure. holdout() is the quality figure."""
        d0 = np.linalg.norm(_persp(self.pts_mm, self.H) - self.pts_px, axis=1)
        was, self.Tp = self.Tp, None     # measure on the plane that was measured
        d1 = np.linalg.norm(self.world_to_cam(self.pts_mm) - self.pts_px, axis=1)
        self.Tp = was
        return (float(np.sqrt((d0 ** 2).mean())), float(d0.max()),
                float(np.sqrt((d1 ** 2).mean())), self.px_per_mm())

    def px_per_mm(self):
        return ap.plane_px_per_mm(self.H, [self.pts_mm.mean(axis=0)])

    def holdout(self, keep=4, lam=None):
        """Refit without every `keep`-th marker, then look at what was left out.

        The only honest number this calibration has. Fitting an interpolant and
        then reporting how well it reproduces its own data measures nothing;
        asking it about a marker it has never seen measures exactly the thing
        that matters, because every point of the reference between the markers
        is in that position.

        Markers go out whole (4 corners at a time): leaving out one corner of a
        marker whose other three are still in would be answered by those three,
        not by the field.

        A held-out marker that was on the EDGE of the board is dropped from the
        score instead of failing it. Removing it does not ask the field to
        interpolate, it asks it to extrapolate, which is the one thing this
        model openly cannot do and the one thing it is never asked to do in
        practice - the markers really are there, all the way to the border.
        Scoring it anyway would quote a number several times worse than what
        the overlay actually delivers.

        Returns (rms_px, max_px, n_tested) or None."""
        n = len(self.pts_mm) // 4
        if n < 8:
            return None
        test = np.zeros(n, bool)
        test[::keep] = True
        if test.all() or not test.any():
            return None
        em = np.repeat(test, 4)
        try:
            f = Field(self.H, self.pts_mm[~em], self.pts_px[~em],
                      self.cam_w, self.cam_h,
                      self.lam if lam is None else lam, self.extrap)
        except (ValueError, np.linalg.LinAlgError):
            return None
        q = self.pts_mm[em]
        inside = np.linalg.norm(_clamp_convex(q, _hull(self.pts_mm[~em]))
                                - q, axis=1) < 1e-9
        if inside.sum() < 8:
            return None
        d = np.linalg.norm(f.world_to_cam(q)[inside] - self.pts_px[em][inside],
                           axis=1)
        return float(np.sqrt((d ** 2).mean())), float(d.max()), int(inside.sum())

    # -- dense maps --------------------------------------------------------
    def cam_to_world_map(self, w=0, h=0, step=MAP_STEP):
        """(h, w, 2) float32: world mm under every camera pixel.

        Built on a lattice every `step` px and bilinearly filled in, which is
        exact to well under a tenth of a pixel for a surface this smooth and is
        the difference between 0.5 s and several minutes."""
        w, h = int(w or self.cam_w), int(h or self.cam_h)
        nx, ny = max(2, w // step + 2), max(2, h // step + 2)
        sx, sy = (w - 1) / (nx - 1.0), (h - 1) / (ny - 1.0)
        gx, gy = np.meshgrid(np.arange(nx) * sx, np.arange(ny) * sy)
        lat = self.cam_to_world(np.stack([gx.ravel(), gy.ravel()], axis=1))
        lat = lat.reshape(ny, nx, 2).astype(np.float32)
        return _upsample(lat, sx, sy, w, h)

    def world_lattice(self, x0, y0, x1, y1, ppm=LAT_PPM):
        """(lat, x0, y0, ppm): camera px for a lattice over a world rectangle.

        The forward direction cached in world space, so that any rectified view
        - at any zoom - is a bilinear lookup into it rather than a fresh spline
        evaluation. The lattice node (i, j) is the world point
        (x0 + i/ppm, y0 + j/ppm), which is the convention cv2.remap samples in."""
        nx = max(2, int(np.ceil((x1 - x0) * ppm)) + 1)
        ny = max(2, int(np.ceil((y1 - y0) * ppm)) + 1)
        gx, gy = np.meshgrid(x0 + np.arange(nx) / ppm, y0 + np.arange(ny) / ppm)
        lat = self.world_to_cam(np.stack([gx.ravel(), gy.ravel()], axis=1))
        return lat.reshape(ny, nx, 2).astype(np.float32), x0, y0, float(ppm)

    # -- persistence -------------------------------------------------------
    def save(self, path, **extra):
        np.savez(path, H=self.H, pts_mm=self.pts_mm, pts_px=self.pts_px,
                 cam_w=self.cam_w, cam_h=self.cam_h, lam=self.lam,
                 extrap=self.extrap, thickness=self.thickness, **extra)

    def scaled_to(self, w, h):
        """The same field, re-expressed at another capture resolution.

        Only valid when the other mode is the same field of view sampled more
        coarsely - a cropped sensor mode is a different camera and nothing here
        can tell. Pixels scale, so the correspondences scale and the fit is
        simply redone."""
        if (w, h) == (self.cam_w, self.cam_h):
            return self
        s = np.array([w / float(self.cam_w), h / float(self.cam_h)])
        S = np.diag([s[0], s[1], 1.0])
        return Field(S @ self.H, self.pts_mm, self.pts_px * s, w, h,
                     self.lam, self.extrap, self.thickness)


def _upsample(lat, sx, sy, w, h):
    """Bilinearly blow a lattice (node (i,j) at pixel (i*sx, j*sy)) up to w x h."""
    mx = np.tile((np.arange(w, dtype=np.float32) / sx), (h, 1))
    my = np.repeat((np.arange(h, dtype=np.float32) / sy)[:, None], w, axis=1)
    return cv2.remap(lat, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def load_field(path=FIELD_FILE, lam=None, extrap=None, thickness=None):
    """Read a saved field, and adopt the board geometry it was fitted to.

    The weights are not stored, the correspondences are: a fit is a few
    hundred milliseconds and the measurements are the thing worth keeping, so
    the smoothing can be changed on any run without going back to the camera."""
    try:
        d = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        return None
    # A projector field is written by the same Field.save and loads here
    # without a murmur - same keys, same shapes, same board geometry. Only its
    # pixels are the PROJECTOR's, so every overlay drawn through it lands
    # somewhere arbitrary in the camera view and nothing says why. The one
    # thing that distinguishes the two is what fieldproj adds beside them.
    if "proj_w" in d:
        raise SystemExit(
            f"[field] {path} is a PROJECTOR field (canvas mm -> projector px), "
            f"not a camera field.\n"
            f"        fieldcalib wants the one `fieldcalib.py calibrate` wrote "
            f"- field.npz, or whatever --out named.\n"
            f"        To PROJECT through this file use `fieldproj.py project "
            f"--field-proj {path}`.")
    if "board" in d:
        ap.use_grid_target(str(d["board"]))
        if "board_rev" in d:
            ap.set_board_rev(int(d["board_rev"]))
    if "grid_anchor" in d:
        ap.GRID_ANCHOR_X_MM, ap.GRID_ANCHOR_Y_MM = (float(v) for v in d["grid_anchor"])
    if "print_scale" in d:
        # the one number no residual can contradict, so it travels with the
        # measurement rather than with the command line (see ap.GRID_PRINT_SX)
        ap.GRID_PRINT_SX, ap.GRID_PRINT_SY = (float(v) for v in d["print_scale"])
        ap.GRID_PRINT_FROM_FILE = ap.grid_scaled()
    if "canvas_w" in d:
        fw, fh = float(d["canvas_w"]), float(d["canvas_h"])
        # The canvas is the one thing here that is never measured: the board is
        # mounted flush in the bottom-right corner, so a 12x16 sheet looks
        # exactly the same on a 12x16 canvas and on a 16x20 one. The file's
        # figure is right by default; when the command line insists otherwise,
        # it wins - but silently taking a 114 mm difference either way is how
        # every drawing ends up off the canvas with every residual still green.
        if ap.CANVAS_EXPLICIT and (abs(fw - ap.CANVAS_W) > 0.5
                                   or abs(fh - ap.CANVAS_H) > 0.5):
            print(f"[field] !! CANVAS CONFLICT: --canvas-w-in/-h-in says "
                  f"{ap.CANVAS_W:.1f}x{ap.CANVAS_H:.1f} mm, {path} was "
                  f"measured on {fw:.1f}x{fh:.1f} mm.\n"
                  f"        Using the command line. If the field really was "
                  f"made on the other canvas, everything drawn edge-to-edge "
                  f"is stretched by the difference.")
        else:
            ap.CANVAS_W, ap.CANVAS_H = fw, fh
    f = Field(d["H"], d["pts_mm"], d["pts_px"],
              int(d["cam_w"]), int(d["cam_h"]),
              float(d["lam"]) if lam is None else lam,
              float(d["extrap"]) if extrap is None else extrap,
              float(d["thickness"]) if thickness is None else thickness)
    f.frames = int(d["frames"]) if "frames" in d else 0
    return f


# ==========================================================================
#  CALIBRATE: accumulate the corners, fit, look at it, save
# ==========================================================================
# How far the corners may move between frames before the running average is
# treated as spoiled rather than noisy. Sub-pixel jitter is what the average is
# for; a shifted camera or a nudged board is a different measurement entirely,
# and averaging across the move would quietly produce a field that fits neither.
MOVE_RESET_PX = 2.0
REFIT_PERIOD_S = 0.4               # the spline is too slow to refit on every frame


class Accumulator:
    """Running mean of every marker corner, over as many frames as it is given.

    Averaging is the cheapest accuracy available here. ArUco's subpixel corner
    is worth something like a tenth of a pixel, the camera is on a tripod and
    the board is on a wall, so thirty frames of the same scene cut the corner
    noise by about five - and with an interpolating spline, corner noise is not
    averaged away later: it is reproduced exactly, as a ripple in the warp
    between the markers."""

    def __init__(self):
        self.sum = {}              # (col,row) -> (4,2) float64
        self.n = {}                # (col,row) -> int
        self.frames = 0

    def clear(self):
        self.__init__()

    def add(self, found):
        """found: [(col,row,quad)] in camera px. Returns the median move, px."""
        move, common = 0.0, 0
        if self.sum:
            d = [np.linalg.norm(q - self.sum[(c, r)] / self.n[(c, r)], axis=1).mean()
                 for (c, r, q) in found if (c, r) in self.sum]
            if d:
                move, common = float(np.median(d)), len(d)
        if common >= 4 and move > MOVE_RESET_PX:
            self.clear()
        for (c, r, q) in found:
            k = (c, r)
            if k in self.sum:
                self.sum[k] += q
                self.n[k] += 1
            else:
                self.sum[k] = np.asarray(q, np.float64).copy()
                self.n[k] = 1
        if found:
            self.frames += 1
        return move

    def mean(self, min_frames=1):
        """[(col, row, (4,2) mean quad)] for the cells seen often enough.

        A cell that appeared in two frames out of eighty is a cell that was
        half occluded, or at the edge of the frame, or a misread that happened
        twice; it is not a cell that was measured, and letting it pin the
        spline would bend the whole neighbourhood around it."""
        need = max(1, min_frames)
        return [(c, r, self.sum[(c, r)] / self.n[(c, r)])
                for (c, r) in self.sum if self.n[(c, r)] >= need]


def _correspondences(matches, marker_model):
    """[(col,row,quad)] -> (pts_mm, pts_px, cells), corner for corner."""
    mm, px, cells = [], [], []
    for (c, r, q) in matches:
        if (c, r) not in marker_model:
            continue
        mm.append(np.asarray(marker_model[(c, r)], np.float64))
        px.append(np.asarray(q, np.float64).reshape(4, 2))
        cells.append((c, r))
    if not mm:
        return None, None, []
    return np.vstack(mm), np.vstack(px), cells


# ==========================================================================
#  THROWING OUT A MARKER - AND ONLY THE RIGHT ONE
#
#  This calibration has exactly one kind of outlier to fear, and it is not
#  noise: a marker that was half hidden, read anyway, and whose id ArUco's
#  error correction repaired into a different VALID id. detect_grid_cells
#  already drops the ids that are on no board at all, but roughly a fifth of
#  the dictionary is on this one, so some survive - and such a marker is
#  perfectly measured and attributed to the wrong cell, which puts a control
#  point a whole cell pitch from the truth. A spline that interpolates its data
#  exactly will go there, and take the surrounding few centimetres with it.
#
#  The usual guard, RANSAC against the global homography at 3-4 px, is actively
#  wrong here. The residual against the global homography IS the distortion
#  this file exists to capture: on a wide view of a cheap lens it reaches tens
#  of pixels, so a pixel threshold rejects a third of the board as "outliers"
#  and the field is then fitted to whichever half happened to agree, with the
#  rest left to extrapolation. Measured on fieldtest.py's rendered scene:
#  98 markers of 192 kept, 0.15 mm of error turning into 25 mm.
#
#  So the test is local instead. Each marker is compared against a homography
#  fitted to its NEIGHBOURS - the markers within two cells, excluding itself.
#  Over a 5x5-cell patch the lens is very nearly a homography, so that fit is
#  good to a fraction of a pixel, and the comparison is no longer between the
#  marker and the lens but between the marker and the board around it. A
#  distorted marker agrees with its neighbours (they are distorted the same
#  way); a mislabelled one is a cell pitch away from them, whatever the lens
#  is doing. The threshold can then be tight in the unit that matters.
# ==========================================================================
NEIGH_CELLS = 2                    # radius, in cells, of the local fit
LOCAL_OUTLIER_CELLS = 0.3          # a mislabelled marker is 1.0 away
LONE_OUTLIER_CELLS = 0.5           # fallback when there are no neighbours


def _local_outliers(pts_mm, pts_px, cells, thr=LOCAL_OUTLIER_CELLS,
                    cell_mm=None):
    """Which markers agree with their own neighbourhood. -> boolean keep mask.

    `cell_mm` is the lattice pitch in world millimetres, and it is a parameter
    rather than a constant because this test is also what fieldproj.py uses on
    the PROJECTED lattice, whose cells are whatever the projector's pixels
    make them - usually two or three times the printed board's inch. Leaving
    it at the board's pitch there would make the threshold several times
    tighter than intended and start throwing out honest markers."""
    n = len(cells)
    keep = np.ones(n, bool)
    if n < 6:
        return keep
    cell_mm = min(ap.grid_cell_mm()) if cell_mm is None else float(cell_mm)
    idx = {cr: i for i, cr in enumerate(cells)}
    mm = pts_mm.reshape(n, 4, 2)
    px = pts_px.reshape(n, 4, 2)
    rng = range(-NEIGH_CELLS, NEIGH_CELLS + 1)
    for i, (c, r) in enumerate(cells):
        nb = [idx[(c + dc, r + dr)] for dc in rng for dr in rng
              if (dc or dr) and (c + dc, r + dr) in idx]
        if len(nb) < 4:
            continue
        # plain least squares, not RANSAC: a bad marker among two dozen good
        # neighbours moves this fit by a fortieth of a cell, and the threshold
        # has an order of magnitude of room for that
        Hl, _ = cv2.findHomography(mm[nb].reshape(-1, 2).astype(np.float32),
                                   px[nb].reshape(-1, 2).astype(np.float32), 0)
        if Hl is None:
            continue
        d = np.median(np.linalg.norm(_persp(mm[i], Hl) - px[i], axis=1))
        cell_px = cell_mm * ap.plane_px_per_mm(Hl, [mm[i].mean(axis=0)])
        if d > thr * cell_px:
            keep[i] = False
    return keep


def _fit(matches, marker_model, cam_w, cam_h, lam, extrap, thickness=0.0):
    """Homography + field from the averaged corners, or (None, None, reason)."""
    pts_mm, pts_px, cells = _correspondences(matches, marker_model)
    if pts_mm is None or len(cells) < 3:
        return None, None, "fewer than 3 markers on the board"
    dropped = 0
    if len(cells) >= 6:
        keep = _local_outliers(pts_mm, pts_px, cells)
        if keep.sum() >= 3 and not keep.all():
            dropped = int((~keep).sum())
            em = np.repeat(keep, 4)
            pts_mm, pts_px = pts_mm[em], pts_px[em]
            cells = [c for c, k in zip(cells, keep) if k]
    W = pts_mm.astype(np.float32)
    I = pts_px.astype(np.float32)
    if len(cells) == 1:
        H = cv2.getPerspectiveTransform(W, I)
    else:
        # LMedS, not RANSAC: it needs no pixel threshold - which cannot be
        # chosen before the scale is known, and the scale comes from a
        # homography - and it tolerates up to half the data being wrong, far
        # more than a decode error ever produces. What it is for here is only
        # to keep a stray marker out of the BASE fit; the field is what carries
        # the rest, and every marker left is in it.
        H, _ = cv2.findHomography(W, I, cv2.LMEDS)
    if H is None:
        return None, None, "no homography"
    if dropped == 0 and 4 <= len(cells) < 6:
        # too few markers for a neighbourhood; fall back to the global fit,
        # loosely, measured at each marker's own scale
        d = np.linalg.norm(_persp(pts_mm, H) - pts_px, axis=1).reshape(-1, 4)
        thr = np.array([LONE_OUTLIER_CELLS * min(ap.grid_cell_mm())
                        * ap.plane_px_per_mm(H, [p]) for p in
                        pts_mm.reshape(-1, 4, 2).mean(axis=1)])
        keep = (d < thr[:, None]).sum(axis=1) >= 2
        if keep.sum() >= 3 and not keep.all():
            dropped = int((~keep).sum())
            em = np.repeat(keep, 4)
            pts_mm, pts_px = pts_mm[em], pts_px[em]
            cells = [c for c, k in zip(cells, keep) if k]
            H, _ = cv2.findHomography(pts_mm.astype(np.float32),
                                      pts_px.astype(np.float32), cv2.LMEDS)
            if H is None:
                return None, None, "no homography"
    try:
        f = Field(H, pts_mm, pts_px, cam_w, cam_h, lam, extrap, thickness)
    except (ValueError, np.linalg.LinAlgError) as e:
        return H, None, f"spline failed ({e})"
    f.dropped = dropped
    f.cells = cells
    return H, f, None


def _draw_cells(vis, field, cell_model, cells, pad=1, color=(255, 255, 0)):
    """The printed grid, drawn where the field says it is.

    Only around the cells that were actually measured, and in one spline call
    for all of them. This is the check that matters in the window: the markers
    themselves are pinned by construction, but the CELL borders run between
    them, so a line that lands on the ink is interpolation working and a line
    that misses is interpolation guessing."""
    if not cells:
        return
    cs = [c for (c, _) in cells]
    rs = [r for (_, r) in cells]
    sub = [v for k, v in cell_model.items()
           if min(cs) - pad <= k[0] <= max(cs) + pad
           and min(rs) - pad <= k[1] <= max(rs) + pad]
    if not sub:
        return
    q = field.world_to_cam(np.vstack(sub))
    np.clip(q, -1e5, 1e5, out=q)
    polys = np.round(q.reshape(-1, 4, 2)).astype(np.int32)
    cv2.polylines(vis, list(polys), True, color, 1, cv2.LINE_AA)


def _draw_canvas_outline(vis, field, color=(0, 200, 255)):
    box = np.array([[-ap.CANVAS_W, -ap.CANVAS_H], [0.0, -ap.CANVAS_H],
                    [0.0, 0.0], [-ap.CANVAS_W, 0.0]], np.float64)
    p = field.world_to_cam(box)
    if np.all(np.abs(p) < 1e5):
        cv2.polylines(vis, [np.round(p).astype(np.int32)], True, color, 2,
                      cv2.LINE_AA)


def _hud(vis, lines):
    y = 30
    for ln in lines:
        cv2.putText(vis, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)
        y += 32


def _report(field, prefix="[field]"):
    rms_h, max_h, rms_f, ppm = field.residuals()
    print(f"{prefix} {len(field.pts_mm) // 4} markers, "
          f"{len(field.pts_mm)} corners, lam={field.lam:g}")
    print(f"{prefix} one homography alone: {rms_h:.2f} px rms, {max_h:.2f} px "
          f"worst ({rms_h / max(ppm, 1e-9):.2f} / {max_h / max(ppm, 1e-9):.2f} mm "
          f"on the board) - this is what the global fit has to explain away")
    print(f"{prefix} with the field: {rms_f:.3f} px rms at the control points "
          f"(it interpolates them, so this is bookkeeping, not accuracy)")
    ho = field.holdout()
    if ho:
        print(f"{prefix} leave-one-in-four-out: {ho[0]:.2f} px rms, {ho[1]:.2f} px "
              f"worst on {ho[2]} corners it was not shown "
              f"({ho[0] / max(ppm, 1e-9):.3f} mm) - THIS is what to believe; it "
              f"is what the reference will be worth between the markers")
    else:
        print(f"{prefix} too few markers for a holdout check - get more of the "
              f"board into the frame before trusting any of this")


def calibrate(cap, args):
    cell_model = ap.build_grid_cell_model()
    marker_model = ap.build_grid_marker_model()
    acc = Accumulator()
    lam, extrap = args.lam, args.extrap
    min_frames = max(1, args.min_frames)
    frozen = False                 # stop accumulating (e.g. to walk in front)
    field, H, why, ho = None, None, "no frame yet", None
    t_fit = 0.0
    show_h = True

    win = "fieldcalib"
    ap.make_window(win)
    if ap.grid_scaled():
        print(ap.print_scale_note())
    note = ap.board_coverage_note(args.extrap)
    if note:
        print(note)
    print(f"[field] EXPERIMENTAL calibration: the grid is memorised, not "
          f"modelled.\n"
          f"        Point the camera at the board and leave it alone - every "
          f"frame is averaged\n"
          f"        into the corner positions, and a move of more than "
          f"{MOVE_RESET_PX:.0f} px resets the average.\n"
          f"        Cyan is the printed grid drawn through the field; magenta "
          f"is the same grid\n"
          f"        through one homography alone, which is what the ordinary "
          f"calibration can do.\n"
          f"        The two separating is the effect this mode exists for.\n"
          f"        SPACE freeze/thaw  x clear  v report  h hide magenta  "
          f"c save  q quit")

    while True:
        raw = ap.read_frame(cap)
        if raw is None:
            print("[field] no frame"); break
        h, w = raw.shape[:2]
        found, foreign, clipped = ap.detect_grid_cells(raw, 0.0, 0.0)
        move = 0.0 if frozen else acc.add(found)

        # The periodic refit - plus one the moment there is enough to fit at
        # all. REFIT_PERIOD_S is tuned for "keep it current", not for "start",
        # and on a fast camera (or a frame that is handed over faster than the
        # period) it would otherwise be most of a second before the first field
        # appears, with 'c' refusing to save data that is already in hand.
        if acc.sum and ((time.time() - t_fit) > REFIT_PERIOD_S
                        or (field is None and acc.frames == min_frames)):
            H, field, why = _fit(acc.mean(min_frames), marker_model, w, h,
                                 lam, extrap, args.thickness)
            # the holdout costs one more fit and is the only number here worth
            # watching, so it is not an on-demand extra: 14 ms on a full 12x16
            # board, against the 40 ms the fit itself takes
            ho = field.holdout() if field is not None else None
            t_fit = time.time()

        vis = raw.copy()
        for (c, r, q) in found:
            cv2.polylines(vis, [np.round(q).astype(np.int32)], True,
                          (0, 220, 0), 2, cv2.LINE_AA)
        if field is not None:
            cells = [(c, r) for (c, r, _) in acc.mean(min_frames)]
            if show_h and H is not None:
                ap.draw_model(vis, H, {k: v for k, v in cell_model.items()
                                       if k in set(cells)},
                              ap.CONSENSUS_COLOR, 1)
            _draw_cells(vis, field, cell_model, cells)
            _draw_canvas_outline(vis, field)

        n = len(acc.sum)
        lines = [f"markers={n} averaged over {acc.frames} frames"
                 f"{'  [FROZEN]' if frozen else ''}"
                 f"{f'  [{clipped} at the frame edge]' if clipped else ''}"
                 f"{f'  [{foreign} not on the {ap.GRID_BOARD} board]' if foreign else ''}"
                 f"{f'  move={move:.2f}px' if move else ''}"]
        if field is not None:
            rms_h, max_h, _, ppm = field.residuals()
            lines.append(f"one homography misses by {rms_h:.2f} px rms / "
                         f"{max_h:.2f} px worst  ({max_h / max(ppm, 1e-9):.2f} mm "
                         f"on the board at {ppm:.2f} px/mm)"
                         + (f"   [{field.dropped} marker(s) dropped as "
                            f"mislabelled]" if field.dropped else ""))
            lines.append(
                f"field holdout: {ho[0]:.2f} px rms / {ho[1]:.2f} px worst on "
                f"{ho[2]} corners it was not shown "
                f"({ho[0] / max(ppm, 1e-9):.3f} mm) - this is the number"
                if ho else
                "field holdout: too few markers to check - get more of the "
                "board into the frame")
        elif acc.frames < min_frames:
            lines.append(f"no field yet: averaging the first {min_frames} "
                         f"frames ({acc.frames} so far)")
        else:
            lines.append(f"no field: {why}")
        lines.append(f"board={ap.GRID_BOARD} rev={gt.ID_REV}  "
                     f"corner at ({ap.GRID_ANCHOR_X_MM:+.0f},"
                     f"{ap.GRID_ANCHOR_Y_MM:+.0f})mm  lam={lam:g}  "
                     f"extrap={extrap:.0f}mm"
                     + (f"  thick={args.thickness:.2f}mm" if args.thickness else ""))
        lines.append("SPACE freeze  x clear  v report  h magenta  c save  q quit")
        _hud(vis, lines)

        cv2.imshow(win, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord(' '):
            frozen = not frozen
        elif key == ord('x'):
            acc.clear(); field, H, ho = None, None, None
            print("[field] accumulator cleared")
        elif key == ord('h'):
            show_h = not show_h
        elif key == ord('v') and field is not None:
            _report(field)
        elif key == ord('c'):
            if field is None and acc.sum:
                # fit now rather than report the last periodic attempt: that
                # one may be older than the markers currently on screen
                H, field, why = _fit(acc.mean(min_frames), marker_model, w, h,
                                     lam, extrap, args.thickness)
                ho = field.holdout() if field is not None else None
            if field is None:
                print(f"[field] nothing to save: {why}")
                continue
            if acc.frames < 5:
                print(f"[field] NOTE: only {acc.frames} frames averaged. Corner "
                      f"noise is interpolated exactly by this model, so let it "
                      f"run a few seconds longer.")
            _report(field)
            field.save(args.out, board=ap.GRID_BOARD, board_rev=gt.ID_REV,
                       canvas_w=ap.CANVAS_W, canvas_h=ap.CANVAS_H,
                       grid_anchor=np.array([ap.GRID_ANCHOR_X_MM,
                                             ap.GRID_ANCHOR_Y_MM]),
                       print_scale=np.array(ap.grid_print_scale()),
                       frames=acc.frames, cells=np.array(
                           [[c, r] for (c, r, _) in acc.mean(min_frames)]),
                       # written only here, and only after a fit: this file
                       # has no "re-save what was loaded" path, so the date
                       # is always the date of the measurement. The projector
                       # field compares itself against it.
                       when=time.strftime("%Y-%m-%d %H:%M:%S"))
            print(f"[field] saved to {args.out} ({len(field.pts_mm) // 4} "
                  f"markers, {acc.frames} frames, {w}x{h})")
            break

    cv2.destroyWindow(win)


# ==========================================================================
#  OVERLAY
# ==========================================================================
def world_map_raw(wmap, src, ow, oh):
    """World mm under every pixel of the un-rectified view.

    `src` is display px -> camera px (the viewport, a homography), and WARP_
    INVERSE_MAP means warpPerspective samples the camera-sized world map at
    exactly that camera pixel. One bilinear fetch, no spline."""
    return cv2.warpPerspective(wmap, src, (ow, oh),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def world_map_rect(base, ow, oh):
    """World mm under every pixel of the rectified view - exactly, by definition.

    The rectified view IS world space: `base` (display px -> world mm) is
    affine, so this is arithmetic rather than a lookup, and nothing the field
    knows enters into it."""
    gx, gy = np.meshgrid(np.arange(ow, dtype=np.float64),
                         np.arange(oh, dtype=np.float64))
    return np.stack([base[0, 0] * gx + base[0, 1] * gy + base[0, 2],
                     base[1, 0] * gx + base[1, 1] * gy + base[1, 2]],
                    axis=2).astype(np.float32)


def cam_map_from_lattice(lat_tuple, wdisp):
    """Camera px under every display px, via the cached world->camera lattice.

    The forward direction is needed per display pixel in the rectified view,
    and evaluating the spline there every time the zoom changes would be
    seconds. The lattice is evaluated once over the canvas; this is the
    bilinear lookup into it."""
    lat, x0, y0, ppm = lat_tuple
    return cv2.remap(lat,
                     ((wdisp[:, :, 0] - x0) * ppm).astype(np.float32),
                     ((wdisp[:, :, 1] - y0) * ppm).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _affine_map(wmap, Ti):
    """Apply a 3x3 (affine) to a dense (h,w,2) map of points. -> (mx, my)."""
    wx, wy = wmap[:, :, 0], wmap[:, :, 1]
    mx = (Ti[0, 0] * wx + Ti[0, 1] * wy + Ti[0, 2]).astype(np.float32)
    my = (Ti[1, 0] * wx + Ti[1, 1] * wy + Ti[1, 2]).astype(np.float32)
    if abs(Ti[2, 0]) > 1e-12 or abs(Ti[2, 1]) > 1e-12 or abs(Ti[2, 2] - 1) > 1e-12:
        d = (Ti[2, 0] * wx + Ti[2, 1] * wy + Ti[2, 2]).astype(np.float32)
        np.divide(mx, d, out=mx); np.divide(my, d, out=my)
    return mx, my


def overlay(cap, args):
    field = load_field(args.field, args.lam if args.lam_given else None,
                       args.extrap if args.extrap_given else None,
                       args.thickness if args.thickness_given else None)
    if field is None:
        print(f"[overlay] no {args.field} - run `fieldcalib.py calibrate` first.")
        return
    if ap.grid_scaled():
        print(ap.print_scale_note())
    note = ap.board_coverage_note(field.extrap)
    if note:
        print(note)
    refs = ap.list_reference_images(args.ref)
    if not refs:
        print(f"[overlay] no reference images in {args.ref}")
        return
    adjust_path = ap.adjust_file(args.adjust)
    dx, dy, sx, sy, theta, alpha = ap.load_overlay_adjust(adjust_path)

    canny_lo, canny_hi, blur = 50, 150, 3
    ref_full, ref_neg, ref_invert = None, None, False
    epts, elens, rh, rw, ref_i = None, [], 0, 0, 0
    render_mode, show, show_help, rectified = "contours", True, True, False
    color_i = 0

    def ref_layer():
        nonlocal ref_neg
        if not ref_invert:
            return ref_full
        if ref_neg is None:
            ref_neg = cv2.bitwise_not(ref_full)
        return ref_neg

    def load_ref(i):
        nonlocal ref_full, ref_neg, rh, rw, ref_i, epts, elens
        img = cv2.imread(refs[i])
        if img is None:
            print(f"[overlay] could not read the reference: {refs[i]}")
            return False
        ref_i, ref_full, ref_neg = i, ap._resize_max(img, 2400), None
        rh, rw = ref_full.shape[:2]
        epts, elens = ap.edges_to_polylines(
            ap.extract_edges(ref_full, canny_lo, canny_hi, blur, max_side=10 ** 9))
        print(f"[overlay] reference {i + 1}/{len(refs)}: {refs[i]}")
        return True

    if not load_ref(0):
        return

    # --- caches -----------------------------------------------------------
    # Nothing here changes per frame: the field is fixed, the alignment moves
    # only on a keypress and the viewport only on the mouse. So every spline
    # evaluation and every dense map is computed when its inputs change and
    # held, and the frame loop is left with one warp and one blend - which is
    # the difference between an interactive overlay and a slideshow.
    WMAP = None             # (cam_h, cam_w, 2) world mm under each camera px
    LAT = None              # world-space lattice of camera px, for rectified
    cache = {"view": None, "t": None, "pts": None,
             "wdisp": None, "cammap": None, "mref": None,
             "world_pts": None, "cam_pts": None}
    A = B = None
    aw = ah = bw = bh = ow = oh = 0
    snap, delta_on, delta_thr = None, False, 18

    win = "field overlay"
    ap.make_window(win)
    view = {"z": 1.0, "ox": 0.0, "oy": 0.0, "W": 1, "H": 1,
            "pan": False, "zoomdrag": False, "lx": 0, "ly": 0}

    def clampv(v, lo, hi):
        return max(lo, min(hi, v))

    def zoom_at(px, py, factor):
        W, Hh, z = view["W"], view["H"], view["z"]
        nz = clampv(z * factor, 1.0, 25.0)
        nx = view["ox"] + (px / W) / z
        ny = view["oy"] + (py / Hh) / z
        view["ox"] = clampv(nx - (px / W) / nz, 0.0, max(0.0, 1.0 - 1.0 / nz))
        view["oy"] = clampv(ny - (py / Hh) / nz, 0.0, max(0.0, 1.0 - 1.0 / nz))
        view["z"] = nz

    def on_mouse(event, x, y, flags, param):
        W, Hh = view["W"], view["H"]
        if W <= 1 or Hh <= 1:
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            hi = (flags >> 16) & 0xFFFF
            if hi >= 0x8000:
                hi -= 0x10000
            if hi:
                zoom_at(x, y, 1.2 if hi > 0 else 1 / 1.2)
        elif event == cv2.EVENT_LBUTTONDOWN:
            view["pan"] = True; view["lx"], view["ly"] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            view["pan"] = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            view["zoomdrag"] = True; view["lx"], view["ly"] = x, y
        elif event == cv2.EVENT_RBUTTONUP:
            view["zoomdrag"] = False
        elif event == cv2.EVENT_MOUSEMOVE and view["pan"]:
            z = view["z"]
            view["ox"] = clampv(view["ox"] - (x - view["lx"]) / (W * z),
                                0.0, max(0.0, 1.0 - 1.0 / z))
            view["oy"] = clampv(view["oy"] - (y - view["ly"]) / (Hh * z),
                                0.0, max(0.0, 1.0 - 1.0 / z))
            view["lx"], view["ly"] = x, y
        elif event == cv2.EVENT_MOUSEMOVE and view["zoomdrag"]:
            zoom_at(W / 2, Hh / 2, 1.0 + (view["ly"] - y) * 0.004)
            view["lx"], view["ly"] = x, y

    cv2.setMouseCallback(win, on_mouse)
    fps, t_prev = 0.0, None

    while True:
        frame = ap.read_frame(cap)
        if frame is None:
            print("[overlay] no frame"); break
        now = time.time()
        if t_prev:
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        fh, fw = frame.shape[:2]
        if (fw, fh) != (field.cam_w, field.cam_h):
            print(f"[overlay] capture is {fw}x{fh}, the field was measured at "
                  f"{field.cam_w}x{field.cam_h} - rescaling it")
            field = field.scaled_to(fw, fh)
            WMAP, LAT, A, B = None, None, None, None
            cache["view"] = cache["t"] = None
        if WMAP is None:
            t0 = time.time()
            WMAP = field.cam_to_world_map(fw, fh, args.map_step)
            print(f"[overlay] camera->canvas map built "
                  f"({fw}x{fh}, {time.time() - t0:.2f}s)")

        # Each view keeps its OWN output size. Deriving ow/oh only when the
        # transform is first built looks equivalent and is not: toggle 'r'
        # twice and the raw view would be rendered at the corrected view's
        # size, which is a different aspect ratio and, at zoom 1, a frame that
        # no longer matches the masks drawn over it.
        if rectified:
            if A is None:
                A, aw, ah = ap.corrected_view_transform(field.H, fw, fh)
                m = ap.CORRECTED_MARGIN_MM
                t0 = time.time()
                LAT = field.world_lattice(-ap.CANVAS_W - m, -ap.CANVAS_H - m,
                                          m, m, args.lat_ppm)
                print(f"[overlay] corrected view {aw}x{ah}, canvas->camera "
                      f"lattice at {args.lat_ppm:g} px/mm "
                      f"({time.time() - t0:.2f}s)")
            ow, oh = aw, ah
            base = A @ ap.view_zoom_matrix(view, ow, oh)     # disp px -> world mm
            src = None
        else:
            if B is None:
                B, bw, bh = ap.raw_view_transform(fw, fh)
            ow, oh = bw, bh
            src = B @ ap.view_zoom_matrix(view, ow, oh)      # disp px -> cam px

        # ---- caches keyed on what actually changes --------------------------
        vkey = (rectified, round(view["z"], 6), round(view["ox"], 6),
                round(view["oy"], 6), ow, oh, fw, fh)
        tkey = (dx, dy, sx, sy, theta, rw, rh)
        if cache["view"] != vkey:
            if rectified:
                cache["wdisp"] = world_map_rect(base, ow, oh)
                cache["cammap"] = cam_map_from_lattice(LAT, cache["wdisp"])
            else:
                cache["wdisp"] = world_map_raw(WMAP, src, ow, oh)
                cache["cammap"] = None
            cache["view"] = vkey
            cache["mref"] = None
        if cache["t"] != tkey:
            T = ap.ref_to_world(rw, rh, dx, dy, sx, sy, theta)
            cache["world_pts"] = cv2.perspectiveTransform(epts, T) if len(epts) else epts
            cache["cam_pts"] = (
                field.world_to_cam(cache["world_pts"].reshape(-1, 2))
                .reshape(-1, 1, 2).astype(np.float32) if len(epts) else epts)
            cache["Ti"] = np.linalg.inv(T)
            cache["t"] = tkey
            cache["mref"] = None
        if cache["mref"] is None and render_mode != "contours":
            cache["mref"] = _affine_map(cache["wdisp"], cache["Ti"])

        # ---- the bottom layer ----------------------------------------------
        bottom = snap if (delta_on and snap is not None
                          and snap.shape == frame.shape) else frame
        use_delta = bottom is snap
        if rectified:
            disp = cv2.remap(bottom, cache["cammap"], None, cv2.INTER_LINEAR)
            live = cv2.remap(frame, cache["cammap"], None,
                             cv2.INTER_LINEAR) if use_delta else None
        elif np.allclose(src, np.eye(3)):
            disp = bottom.copy()
            live = frame if use_delta else None
        else:
            disp = cv2.warpPerspective(bottom, src, (ow, oh),
                                       flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            live = cv2.warpPerspective(
                frame, src, (ow, oh),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) if use_delta else None
        ch, cw = disp.shape[:2]

        # ---- the reference --------------------------------------------------
        if show:
            if render_mode == "contours":
                if rectified:
                    pts = cv2.perspectiveTransform(cache["world_pts"],
                                                   np.linalg.inv(base))
                else:
                    pts = cv2.perspectiveTransform(cache["cam_pts"],
                                                   np.linalg.inv(src))
                ap.draw_polylines_blended(disp, pts, elens, np.eye(3),
                                          ap.OVERLAY_COLORS[color_i], alpha)
            else:
                mx, my = cache["mref"]
                if render_mode in ("multiply", "overlay"):
                    warped = cv2.remap(ref_layer(), mx, my, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=(255, 255, 255))
                    over = (cv2.multiply(warped, disp, scale=1.0 / 255.0)
                            if render_mode == "multiply"
                            else ap.draw_auto_ink(disp, warped))
                else:
                    over = disp.copy()
                    cv2.remap(ref_layer(), mx, my, cv2.INTER_LINEAR, dst=over,
                              borderMode=cv2.BORDER_TRANSPARENT)
                disp = cv2.addWeighted(disp, 1.0 - alpha, over, alpha, 0.0)

        if use_delta:
            dm = ap.delta_mask(snap, frame, delta_thr)
            if rectified:
                dmask = cv2.remap(dm, cache["cammap"] * np.float32(
                    [dm.shape[1] / float(fw), dm.shape[0] / float(fh)]),
                    None, cv2.INTER_NEAREST)
            else:
                Ms = np.diag([dm.shape[1] / float(fw),
                              dm.shape[0] / float(fh), 1.0]) @ src
                dmask = cv2.warpPerspective(
                    dm, Ms, (ow, oh),
                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            cv2.copyTo(live, dmask, disp)

        view["W"], view["H"] = cw, ch
        if show_help:
            _hud_small(disp, [
                f"FIELD overlay (experimental)  ref {ref_i + 1}/{len(refs)}: "
                f"{os.path.basename(refs[ref_i])}",
                f"dx={dx:+.0f}mm dy={dy:+.0f}mm  sx={sx:.3f} sy={sy:.3f}  "
                f"rot={theta:+.1f}deg",
                f"mode={render_mode}{' INV' if ref_invert else ''}  "
                f"alpha={alpha:.2f}  zoom={view['z']:.1f}x  "
                f"Canny={canny_lo}/{canny_hi}  overlay={'on' if show else 'off'}  "
                f"view={'corrected' if rectified else 'raw (as the camera sees it)'}",
                f"field: {len(field.pts_mm) // 4} markers  lam={field.lam:g}  "
                f"extrap={field.extrap:.0f}mm"
                + (f"  thick={field.thickness:.2f}mm" if field.thickness else "")
                + f"  delta={'on' if use_delta else 'off'}"
                + f"  cam={fw}x{fh}  render={cw}x{ch}  {fps:.1f} fps",
                "w/a/s/d move  z/x scale  [ ] X  - = Y  ,/. rot  i reset adj  "
                "p save adj  m mode  I invert  9/0 alpha  1/2 3/4 canny  "
                "n snap  t delta  r corrected  <-/-> ref  q quit"])
        ap.draw_ref_dots(disp, ref_i, len(refs))
        cv2.imshow(win, disp)

        key = cv2.waitKeyEx(1)
        if key in ap.KEY_PREV or key in ap.KEY_NEXT:
            nxt = ref_i + (1 if key in ap.KEY_NEXT else -1)
            if 0 <= nxt < len(refs):
                load_ref(nxt)
                cache["t"] = None
            continue
        k = key & 0xFF
        if k in (ord('q'), 27):
            break
        elif k == ord(' '):
            view["z"], view["ox"], view["oy"] = 1.0, 0.0, 0.0
        elif k == ord('a'):
            dx -= 2.0
        elif k == ord('d'):
            dx += 2.0
        elif k == ord('w'):
            dy -= 2.0
        elif k == ord('s'):
            dy += 2.0
        elif k == ord('x'):
            sx *= 1.01; sy *= 1.01
        elif k == ord('z'):
            sx /= 1.01; sy /= 1.01
        elif k == ord(']'):
            sx *= 1.01
        elif k == ord('['):
            sx /= 1.01
        elif k == ord('='):
            sy *= 1.01
        elif k == ord('-'):
            sy /= 1.01
        elif k == ord('.'):
            theta += 0.5
        elif k == ord(','):
            theta -= 0.5
        elif k == ord('i'):
            dx, dy, sx, sy, theta = 0.0, 0.0, 1.0, 1.0, 0.0
        elif k == ord('m'):
            render_mode = ap.RENDER_MODES[
                (ap.RENDER_MODES.index(render_mode) + 1) % len(ap.RENDER_MODES)]
        elif k == ord('I'):
            ref_invert = not ref_invert
        elif k == ord('0'):
            alpha = min(1.0, alpha + 0.05)
        elif k == ord('9'):
            alpha = max(0.0, alpha - 0.05)
        elif k == ord('o'):
            show = not show
        elif k == ord('c'):
            color_i = (color_i + 1) % len(ap.OVERLAY_COLORS)
        elif k == ord('r'):
            rectified = not rectified
            cache["view"] = None
        elif k == ord('h'):
            show_help = not show_help
        elif k == ord('n'):
            snap, delta_on = frame.copy(), True
            print("[overlay] snapshot taken, delta on")
        elif k == ord('t'):
            if snap is None:
                snap = frame.copy()
            delta_on = not delta_on
        elif k == ord('5'):
            delta_thr = max(1, delta_thr - 2)
        elif k == ord('6'):
            delta_thr = min(255, delta_thr + 2)
        elif k == ord('p'):
            if adjust_path is None:
                print("[overlay] --adjust none: nowhere to save.")
            else:
                np.savez(adjust_path, dx=dx, dy=dy, sx=sx, sy=sy, theta=theta,
                         alpha=alpha)
                print(f"[overlay] adjustment saved to {adjust_path}")
        elif k in (ord('1'), ord('2'), ord('3'), ord('4')):
            if k == ord('1'):
                canny_lo = max(0, canny_lo - 5)
            elif k == ord('2'):
                canny_lo = min(canny_hi - 1, canny_lo + 5)
            elif k == ord('3'):
                canny_hi = max(canny_lo + 1, canny_hi - 5)
            else:
                canny_hi = min(500, canny_hi + 5)
            epts, elens = ap.edges_to_polylines(
                ap.extract_edges(ref_full, canny_lo, canny_hi, blur,
                                 max_side=10 ** 9))
            cache["t"] = None

    cv2.destroyWindow(win)


def _hud_small(img, lines):
    y = 26
    for ln in lines:
        cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 1, cv2.LINE_AA)
        y += 24


# ==========================================================================
#  CLI
# ==========================================================================
def main():
    p = argparse.ArgumentParser(
        description="EXPERIMENTAL per-region calibration: memorise the grid as "
                    "the camera sees it, then bend the reference the same way.")
    p.add_argument("mode", choices=["calibrate", "overlay", "report"])
    p.add_argument("--cam", type=int, default=ap.CAM_INDEX)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--board", default="12x16",
                   help="which printed grid (see gridtarget.py)")
    p.add_argument("--board-rev", default=None)
    p.add_argument("--grid-anchor-x", type=float, default=0.0,
                   help="mm from the canvas RIGHT edge to the board's right "
                        "printed border, negative if the board stops short")
    p.add_argument("--grid-anchor-y", type=float, default=0.0)
    p.add_argument("--print-size", default=None,
                   help="the printed board AS MEASURED on the wall, across its "
                        "outer border lines: 'WxH' in inches (11.5x15.33) or "
                        "'292x389mm'. Default: printed at 100%%. A uniform "
                        "scale is absorbed exactly by the homography, so no "
                        "residual anywhere can find it - including this one. "
                        "Saved with the field.")
    p.add_argument("--canvas-w-in", type=float, default=None,
                   help="canvas width in inches, when the canvas is not the "
                        "same size as the printed board. The board is always "
                        "bottom-right-flush, so a 12x16 sheet calibrates a "
                        "16x20 canvas: --board 12x16 --canvas-w-in 16 "
                        "--canvas-h-in 20. Only the rectangle the board "
                        "occupies is measured - the rest is extrapolated")
    p.add_argument("--canvas-h-in", type=float, default=None,
                   help="canvas height in inches")
    p.add_argument("--thickness", type=float, default=0.0,
                   help="mm the printed target sits above the canvas")
    p.add_argument("--field", default=FIELD_FILE, help="the field file to read")
    p.add_argument("--out", default=FIELD_FILE, help="where calibrate writes it")
    p.add_argument("--ref", default="check-12x16.png",
                   help="reference image for overlay, or a folder of them")
    p.add_argument("--adjust", default=FIELD_ADJUST_FILE,
                   help="file the manual nudge is kept in; 'none' for no nudge "
                        "at all, which is what checking the calibration wants")
    p.add_argument("--lam", type=float, default=0.0,
                   help="spline smoothing. 0 (the default) passes exactly "
                        "through every measured corner; raise it if the corners "
                        "are noisy and the warp ripples between markers")
    p.add_argument("--extrap", type=float, default=EXTRAP_MM,
                   help=f"mm past the outermost marker that the correction is "
                        f"allowed to reach before it is frozen "
                        f"(default {EXTRAP_MM:.1f})")
    p.add_argument("--min-frames", type=int, default=3,
                   help="a cell must appear in this many frames to be used")
    p.add_argument("--map-step", type=int, default=MAP_STEP,
                   help="px between lattice nodes of the dense warp")
    p.add_argument("--lat-ppm", type=float, default=LAT_PPM,
                   help="px per mm of the world lattice for the corrected view")
    p.add_argument("--view-max", type=int, default=None)
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--display", default=None)
    p.add_argument("--no-keep-awake", action="store_true")
    args = p.parse_args()
    args.lam_given = "--lam" in sys.argv
    args.extrap_given = "--extrap" in sys.argv
    args.thickness_given = "--thickness" in sys.argv
    # np.savez adds '.npz' and np.load does not, so a name given without it
    # would be written to one file and read from another (see ap.npz_path).
    # --adjust goes through ap.adjust_file, which does this itself.
    args.field = ap.npz_path(args.field)
    args.out = ap.npz_path(args.out)

    if args.width:
        ap.REQ_WIDTH = args.width
    if args.height:
        ap.REQ_HEIGHT = args.height
    if args.view_max:
        ap.DISPLAY_MAX = args.view_max
    ap.FULLSCREEN = args.fullscreen
    ap.DISPLAY_TARGET = args.display

    # This mode only ever speaks to the ArUco grid: there is nothing to
    # memorise on a six-square sheet, and the whole idea needs control points
    # spread over the canvas rather than six of them in one corner.
    ap.use_grid_target(args.board)
    if args.board_rev is not None:
        ap.set_board_rev(args.board_rev)
    ap.require_valid_board_rev()
    ap.GRID_ANCHOR_X_MM, ap.GRID_ANCHOR_Y_MM = args.grid_anchor_x, args.grid_anchor_y
    if args.print_size is not None:
        ap.set_print_size(args.print_size)
        ap.GRID_PRINT_EXPLICIT = True
    ap.CANVAS_W, ap.CANVAS_H = gt.board_size_mm(args.board)
    if args.canvas_w_in:
        ap.CANVAS_W, ap.CANVAS_EXPLICIT = args.canvas_w_in * ap.MM_PER_IN, True
    if args.canvas_h_in:
        ap.CANVAS_H, ap.CANVAS_EXPLICIT = args.canvas_h_in * ap.MM_PER_IN, True

    if args.mode == "report":
        f = load_field(args.field,
                       args.lam if args.lam_given else None,
                       args.extrap if args.extrap_given else None,
                       args.thickness if args.thickness_given else None)
        if f is None:
            print(f"[field] no {args.field}")
            return
        print(f"[field] {args.field}: measured at {f.cam_w}x{f.cam_h} over "
              f"{getattr(f, 'frames', 0)} frames, board {ap.GRID_BOARD}, "
              f"canvas {ap.CANVAS_W:.1f}x{ap.CANVAS_H:.1f} mm")
        if ap.grid_scaled():
            print(ap.print_scale_note())
        note = ap.board_coverage_note(f.extrap)
        if note:
            print(note)
        _report(f)
        return

    awake = (ap.KeepAwake(f"fieldcalib {args.mode}").start()
             if not args.no_keep_awake else None)
    cap = ap.open_camera(args.cam)
    try:
        if args.mode == "calibrate":
            calibrate(cap, args)
        else:
            overlay(cap, args)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if awake is not None:
            awake.stop()


if __name__ == "__main__":
    main()
