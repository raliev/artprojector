#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fieldproj.py
============

EXPERIMENTAL. The projector half of the field calibration - projcalib.py and
project.py as they would be if neither the camera nor the projector were
assumed to be a pinhole.

The chain is the same one projcalib describes:

    projector px  -->  camera px  -->  canvas mm

and so is the trick that makes it measurable: fill the projector with a
lattice of ArUco markers, let the camera read whichever ones fall in its
frame, and each marker says which projector pixel it came from. What changes
is what the two arrows are.

  projcalib : both are homographies. The camera one comes from
              calibration.npz (plus a global k1/k2 lens), the projector one is
              fitted here. Everything a homography cannot express - the
              camera's lens past k1/k2, the PROJECTOR's lens, a canvas that is
              not flat, a mount that is not square - lands in the residual,
              and the residual is reported in millimetres precisely because
              there is nowhere else for it to go.

  fieldproj : both are fields (fieldcalib.Field) - a homography plus a
              thin-plate spline through the measured correspondences. The
              camera one is read from field.npz; the projector one is fitted
              here, in exactly the same way, from projector pixels instead of
              printed millimetres.

So the projector's own distortion is learned rather than tolerated, and it is
learned THROUGH the camera field, which means the printed board is what
ultimately defines where a millimetre is. Project the template back and it
lands on the printed template line for line, which is the whole point.

    python fieldproj.py calibrate --cam 0 --display 1 --board 12x16
    python fieldproj.py project --ref check-12x16-1.png --display 1 --ctl-display 0

The windows, the keys and the reports are projcalib's and project.py's,
reused where they are reusable and mirrored where they are not; the only
thing you have to do differently is run `fieldcalib.py calibrate` first
instead of `artprojector.py calibrate`.

Take the printed board OFF the canvas before measuring the projector, and do
not touch the camera. The camera field is already made; it converts camera
pixels to millimetres whatever happens to be hanging there, so the board has
no job left - and it has a cost, because printed black reflects roughly a
tenth of what paper does and a projected marker landing on printed ink loses
its bits. In the simulation (fieldprojtest.py) the same projection decodes 16
markers with the board on and 58 with it off. Put the board back afterwards
and press 'v': the projected template landing on the printed one is the check
that closes the loop, and it is worth doing every time.

Two things this inherits from fieldcalib and cannot escape:

  * The camera must not have moved since field.npz was made. There is no
    model to carry over - that is the point of a field - so a nudged camera
    is not a small error, it is a void calibration.
  * A field knows nothing outside the markers it was measured from. Projected
    markers that land off the printed board are DROPPED rather than converted
    through an extrapolated camera field, because a confident wrong millimetre
    is worse than a missing one. That is also why the projection is only
    trustworthy over the canvas itself.

Nothing here writes projector.npz or project_adjust.npz; projcalib.py and
project.py keep working exactly as before and the two can be compared.
"""

import argparse
import os
import time

import numpy as np
import cv2

import artprojector as ap
import gridtarget as gt
import projcalib as pc
import project as pj
import fieldcalib as fc

PROJFIELD_FILE = "projfield.npz"
PROJFIELD_ADJUST_FILE = "projfield_adjust.npz"

# How far past the measured markers the projector correction may reach before
# it is frozen. In millimetres on the canvas, like the camera's, because the
# projector field's domain IS canvas millimetres.
PROJ_EXTRAP_MM = 25.4


# ==========================================================================
#  THE MAPPING
# ==========================================================================
class ProjMap:
    """canvas mm -> projector px, measured, with the hand adjustment in front.

    Callable, which is the whole design: pc.xform() accepts a callable, so
    every drawing and reporting routine in projcalib - canvas_test_image,
    canvas_rect_image, corner_arrow, geometry_report, local_scale - works on
    this object unchanged, without any of them learning what a spline is.

    The adjustment goes on the MILLIMETRE side, exactly as pc.apply_adjust
    puts it: a drawing is authored in mm and has to land at adjusted mm, so
    projector px = field(A(p)). Keeping it there rather than folding it into
    the fit is projcalib's rule and a good one - a measured mapping and a
    hand-tuned one should never become indistinguishable."""

    def __init__(self, field, adj=pc.ZERO_ADJ, corners=None):
        self.field = field                       # canvas mm <-> projector px
        self.adj = list(pc.ZERO_ADJ)
        self.corners = np.zeros((4, 2))
        self.set_adjust(adj, corners)

    # -- the adjustment ----------------------------------------------------
    def set_adjust(self, adj=None, corners=None):
        if adj is not None:
            self.adj = [float(v) for v in adj]
        if corners is not None:
            self.corners = np.asarray(corners, np.float64).reshape(4, 2)
        self.A = pc.corner_matrix(self.corners) @ pc.adjust_matrix(self.adj)
        self.Ai = np.linalg.inv(self.A)
        return self

    @property
    def adjusted(self):
        return tuple(self.adj) != pc.ZERO_ADJ or bool(self.corners.any())

    # -- the two directions, both callable ---------------------------------
    def __call__(self, pts_mm):
        """canvas mm -> projector px."""
        return self.field.world_to_cam(fc._persp(pts_mm, self.A))

    def inverse(self, pts_px):
        """projector px -> canvas mm."""
        return fc._persp(self.field.cam_to_world(pts_px), self.Ai)

    # `fit["H_pm"]` in projcalib's vocabulary: px -> mm, as a callable
    @property
    def pm(self):
        return self.inverse

    # -- dense maps, for warping whole images ------------------------------
    def world_map(self, step=fc.MAP_STEP):
        """(ph, pw, 2) float32: the canvas mm under every projector pixel.

        Cached on the field rather than on self, because it is the expensive
        half and the adjustment - which is what actually changes while someone
        is nudging the picture - is a 3x3 applied afterwards."""
        key = ("wmap", step)
        got = getattr(self.field, "_cache", {}).get(key)
        if got is None:
            got = self.field.cam_to_world_map(self.field.cam_w,
                                              self.field.cam_h, step)
            if not hasattr(self.field, "_cache"):
                self.field._cache = {}
            self.field._cache[key] = got
        return got

    def pixel_map(self, T, step=fc.MAP_STEP):
        """(mx, my) float32 maps: projector px -> source px, for cv2.remap.

        `T` is the source image's own pixel -> canvas mm transform, so the
        composition is  projector px -> mm (measured) -> mm (authored) ->
        source px, and all but the first step is one 3x3."""
        return fc._affine_map(self.world_map(step),
                              np.linalg.inv(np.asarray(T, np.float64)) @ self.Ai)

    def canvas_polygon(self, n=48):
        """The canvas outline in projector px, as a dense polygon.

        Dense because a field does not take straight lines to straight lines:
        the canvas edge is a gentle curve in projector pixels, and four points
        joined by four straight lines would cut the corners off the mask by
        however much the projector's lens bends."""
        q = pc.canvas_quad_mm()
        edge = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
            edge.append(a + (b - a) * t)
        p = self(np.vstack(edge))
        np.clip(p, -1e5, 1e5, out=p)
        return np.round(p).astype(np.int32)


# ==========================================================================
#  MEASURING
# ==========================================================================
def _marker_cells(spec, ids):
    """Lattice (col, row) of each projected marker id - for the outlier test."""
    return [(int(m) % spec["cols"], int(m) // spec["cols"]) for m in ids]


def fit_projector_field(obs, spec, camfield, lam=0.0, extrap=PROJ_EXTRAP_MM):
    """(ProjMap, info) from the observed markers, or (None, reason).

    `obs` is [(id, mean quad in RAW camera px)]. The camera field turns those
    into canvas millimetres, and the pair (canvas mm, projector px) is then
    exactly the kind of correspondence fieldcalib.Field was written for -
    only with the projector in the role the camera played there.

    Two filters, in this order and for different reasons:

      * markers whose canvas position falls outside the region the CAMERA
        field actually measured. The projector lights up the wall as well as
        the canvas, and a camera field asked about the wall answers with its
        boundary value - confidently, and wrongly. Dropping them costs the
        edges of the projection, which were never going to be right.
      * markers that disagree with their own lattice neighbours, which is
        fieldcalib's test for an id that ArUco's error correction invented.
        An interpolating spline will go exactly where a bad control point
        tells it to, so this is not optional."""
    if len(obs) < 4:
        return None, f"only {len(obs)} steady markers (4 is the floor)"
    P = np.vstack([pc.marker_corners(spec, mid) for mid, _ in obs])
    C = np.vstack([np.asarray(q, np.float64).reshape(4, 2) for _, q in obs])
    M = camfield.cam_to_world(C)

    # --- inside what the camera field actually measured? ------------------
    # hull_f, not the bare hull of the markers: the camera field is declared
    # good for `extrap` millimetres past its outermost marker (that is what
    # the clamp is for, and what the overlay already relies on), and the
    # printed board's markers stop 4.7 mm inside the canvas edge. Measuring to
    # the strict hull would throw away every projected marker that straddles
    # the canvas edge and leave the outer centimetre of the canvas with no
    # projector measurement at all.
    hull = camfield.hull_f
    inside = np.linalg.norm(fc._clamp_convex(M, hull) - M, axis=1) < 1e-9
    keep = inside.reshape(-1, 4).sum(axis=1) == 4      # whole markers only
    n_out = int((~keep).sum())
    if keep.sum() < 4:
        return None, (f"only {int(keep.sum())} of {len(obs)} markers landed on "
                      f"the part of the canvas the camera field measured - aim "
                      f"the projector at the board, or widen the camera "
                      f"calibration")
    obs = [o for o, k in zip(obs, keep) if k]
    em = np.repeat(keep, 4)
    P, C, M = P[em], C[em], M[em]

    H0, _ = cv2.findHomography(M.astype(np.float32), P.astype(np.float32),
                               cv2.LMEDS)
    if H0 is None:
        return None, "no homography through the markers"

    # --- a marker that disagrees with its neighbours ----------------------
    # after H0, because the test is scaled by the lattice pitch and the
    # lattice pitch in millimetres is only known once there is a mapping
    cell_mm = spec["cell"] / max(ap.plane_px_per_mm(H0, [M.mean(axis=0)]), 1e-9)
    cells = _marker_cells(spec, [mid for mid, _ in obs])
    good = fc._local_outliers(M, P, cells, cell_mm=cell_mm)
    n_bad = int((~good).sum())
    if good.sum() >= 4 and not good.all():
        obs = [o for o, g in zip(obs, good) if g]
        em = np.repeat(good, 4)
        P, C, M = P[em], C[em], M[em]
        H1, _ = cv2.findHomography(M.astype(np.float32), P.astype(np.float32),
                                   cv2.LMEDS)
        if H1 is not None:
            H0 = H1
    try:
        field = fc.Field(H0, M, P, spec["proj_w"], spec["proj_h"], lam, extrap)
    except (ValueError, np.linalg.LinAlgError) as e:
        return None, f"spline failed ({e})"

    pmap = ProjMap(field)
    # Residuals, in the units each one means something in. The projector-pixel
    # one is the fit's own; the millimetre one is what it costs on the canvas,
    # and it is the only one worth quoting across rooms.
    d_px = np.linalg.norm(pmap(M) - P, axis=1)
    ppm = pc.local_scale(pmap, -ap.CANVAS_W / 2.0, -ap.CANVAS_H / 2.0)
    d_mm = d_px / max(ppm, 1e-9)
    ho = field.holdout()
    info = {"n": len(obs), "npts": len(P), "dropped_out": n_out,
            "dropped_bad": n_bad,
            "rms_mm": float(np.sqrt(np.mean(d_mm ** 2))),
            "max_mm": float(d_mm.max()),
            "rms_px": float(np.sqrt(np.mean(d_px ** 2))),
            "holdout_px": ho[0] if ho else float("nan"),
            "holdout_mm": (ho[0] / max(ppm, 1e-9)) if ho else float("nan"),
            "span_x": float(P[:, 0].max() - P[:, 0].min()) / spec["proj_w"],
            "span_y": float(P[:, 1].max() - P[:, 1].min()) / spec["proj_h"],
            "ids": [mid for mid, _ in obs]}
    return pmap, info


def fit_dict(pmap, info, spec):
    """The shape projcalib's reporting routines expect, around a ProjMap.

    `rms_mm` is the HOLDOUT, not the residual at the control points. The
    residual there is zero - the spline interpolates its data - and handing
    projcalib's geometry report a zero would turn its one honest quality line
    into a boast. The holdout is the number that answers the same question
    the residual answers for a homography: how far out is this between the
    markers."""
    ho = info.get("holdout_mm", float("nan"))
    return {"H_pm": pmap.pm, "H_mp": pmap, "measured": True,
            "n": info["n"], "npts": info["npts"],
            "rms_mm": ho if np.isfinite(ho) else info["rms_mm"],
            "max_mm": info["max_mm"],
            "rms_px": info["rms_px"],
            "span_x": info["span_x"], "span_y": info["span_y"],
            "adj": pmap.adj, "corners": pmap.corners}


def field_report(info):
    lines = [f"[pfield] fit: {info['n']} markers / {info['npts']} corners"
             + (f", {info['dropped_out']} dropped for landing off the measured "
                f"board" if info["dropped_out"] else "")
             + (f", {info['dropped_bad']} dropped as mislabelled"
                if info["dropped_bad"] else "")]
    lines.append(f"[pfield] at the control points: {info['rms_px']:.2f} px rms "
                 f"({info['rms_mm']:.3f} mm on the canvas) - the spline "
                 f"interpolates them, so this is bookkeeping")
    if np.isfinite(info["holdout_px"]):
        lines.append(f"[pfield] leave-one-in-four-out: "
                     f"{info['holdout_px']:.2f} projector px "
                     f"({info['holdout_mm']:.3f} mm on the canvas) on markers "
                     f"it was not shown - THIS is what the projection is worth "
                     f"between the markers")
    else:
        lines.append("[pfield] too few markers for a holdout check - more of "
                     "the projected lattice has to be in the camera frame "
                     "before any of this is worth trusting")
    return lines


# ==========================================================================
#  WHAT THE PROJECTOR SHOWS
# ==========================================================================
def image_projection(pmap, spec, img_bgr, fit_mode="stretch", gain=1.0,
                     invert=False, outline=False, clip=True):
    """A reference image, bent so that it lands where the canvas really is.

    projcalib's version is one warpPerspective; this one is a remap through
    the dense projector-pixel -> canvas-mm map, because that map is not a
    matrix. The clip to the canvas is the same idea as project.render's and
    matters more here, not less: light past the canvas edge is both a
    distraction and a false reading of where the edge is."""
    pw, ph = spec["proj_w"], spec["proj_h"]
    ih, iw = img_bgr.shape[:2]
    T = pj.image_to_mm(iw, ih, fit_mode)
    mx, my = pmap.pixel_map(T)
    src = cv2.bitwise_not(img_bgr) if invert else img_bgr
    out = cv2.remap(src, mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    quad = pmap.canvas_polygon()
    if clip:
        mask = np.zeros((ph, pw), np.uint8)
        cv2.fillPoly(mask, [quad], 255)
        out = cv2.bitwise_and(out, out, mask=mask)
    if gain != 1.0:
        out = cv2.convertScaleAbs(out, alpha=float(gain), beta=0)
    if outline:
        cv2.polylines(out, [quad], True, (0, 160, 255), 2, cv2.LINE_AA)
    return out


def canvas_rect_image(pmap, spec, level=255):
    """The canvas lit white and nothing else - the fastest check there is."""
    img = np.zeros((spec["proj_h"], spec["proj_w"], 3), np.uint8)
    cv2.fillPoly(img, [pmap.canvas_polygon()], (level, level, level))
    return img


def canvas_test_image(pmap, spec, step_mm=50.0):
    """projcalib's metric test grid, drawn through the field.

    Not pc.canvas_test_image: that one joins its grid points with straight
    projector-pixel lines, which is right for a homography and wrong here -
    a 400 mm line across a projector with any barrel at all is a curve, and
    drawing it straight would hide exactly the error this file exists to
    remove. Every line is therefore sampled along its length."""
    pw, ph = spec["proj_w"], spec["proj_h"]
    img = np.zeros((ph, pw, 3), np.uint8)
    W, H = ap.CANVAS_W, ap.CANVAS_H

    def line(p0, p1, color, th, n=24):
        t = np.linspace(0.0, 1.0, n)[:, None]
        p = pmap(np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * t)
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e5:
            return
        cv2.polylines(img, [np.round(p).astype(np.int32)], False, color, th,
                      cv2.LINE_AA)

    x = 0.0
    while x <= W + 1e-6:
        line((-x, -H), (-x, 0.0), (90, 90, 90), 1); x += step_mm
    y = 0.0
    while y <= H + 1e-6:
        line((-W, -y), (0.0, -y), (90, 90, 90), 1); y += step_mm
    q = pc.canvas_quad_mm()
    for i in range(4):
        line(q[i], q[(i + 1) % 4], (255, 255, 255), 3)
    line((-W, -H), (0.0, 0.0), (0, 160, 255), 1)
    line((0.0, -H), (-W, 0.0), (0, 160, 255), 1)
    tl = pmap([(-W + 12, -H + 34)])[0]
    if np.all(np.isfinite(tl)) and np.abs(tl).max() < 1e5:
        cv2.putText(img, "TOP-LEFT", tuple(np.round(tl).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 160, 255), 2, cv2.LINE_AA)
    cen = pmap([(-W / 2, -H / 2)])[0]
    if np.all(np.isfinite(cen)) and np.abs(cen).max() < 1e5:
        cv2.putText(img, f"{W:.0f} x {H:.0f} mm  ({step_mm:.0f} mm grid)",
                    tuple(np.round(cen + [-140, 0]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ==========================================================================
#  PERSISTENCE
# ==========================================================================
def save_projfield(path, pmap, info, spec, display, camfield_file, when=None):
    """Write the fit. `when` is WHEN IT WAS MEASURED, not when it was written.

    The two are the same for a fresh measurement and must not be for a
    re-save: pressing ENTER without pressing 'c' re-writes the fit the file
    was loaded with, and if that stamped itself with the current time the
    file would claim to have been measured through a camera field that did
    not exist when it was made. Everything downstream - the staleness graph
    above all - then reads a measurement as current when it is not, and the
    projection lands a hundred millimetres out with every residual green.
    `saved` records the write, which is what a file listing shows anyway."""
    pmap.field.save(
        path, adjust=np.array(pmap.adj),
        corner_adjust=pmap.corners,
        proj_w=spec["proj_w"], proj_h=spec["proj_h"],
        cell_px=spec["cell"], cols=spec["cols"], rows=spec["rows"],
        marker_px=spec["marker"], dict_id=pc.PROJ_DICT_ID,
        canvas_w=ap.CANVAS_W, canvas_h=ap.CANVAS_H,
        board=ap.GRID_BOARD, board_rev=gt.ID_REV,
        grid_anchor=np.array([ap.GRID_ANCHOR_X_MM, ap.GRID_ANCHOR_Y_MM]),
        print_scale=np.array(ap.grid_print_scale()),
        # the headline number is the holdout, for the reason fit_dict gives;
        # the interpolation residual is kept beside it rather than in its place
        rms_mm=(info["holdout_mm"] if np.isfinite(info["holdout_mm"])
                else info["rms_mm"]),
        rms_interp_mm=info["rms_mm"], rms_px=info["rms_px"],
        holdout_mm=info["holdout_mm"], n_markers=info["n"],
        span=np.array([info["span_x"], info["span_y"]]),
        camera_field=str(camfield_file), display=str(display),
        when=str(when) if when else time.strftime("%Y-%m-%d %H:%M:%S"),
        saved=time.strftime("%Y-%m-%d %H:%M:%S"))


WHEN_FMT = "%Y-%m-%d %H:%M:%S"


def when_ts(when):
    """A saved `when` string as a unix time, or None if it cannot be read.

    Old files have no `when` at all and files written by hand may have
    anything in it; the caller falls back to the file's mtime, which is the
    honest answer rather than a guess."""
    try:
        return time.mktime(time.strptime(str(when).strip(), WHEN_FMT))
    except (ValueError, TypeError):
        return None


def load_projfield(path=PROJFIELD_FILE, lam=None):
    """(ProjMap, meta) or (None, None). Adopts the board geometry it was made with."""
    try:
        d = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        return None, None
    # the mirror of fieldcalib.load_field's check: a camera field loads here
    # just as quietly, and spec_from_meta would then invent a projector
    if "proj_w" not in d:
        raise SystemExit(
            f"[pfield] {path} is a CAMERA field (canvas mm -> camera px), not "
            f"a projector field.\n"
            f"         The projector one is written by `fieldproj.py "
            f"calibrate` - projfield.npz, or whatever --out named.")
    if "board" in d:
        ap.use_grid_target(str(d["board"]))
        if "board_rev" in d:
            ap.set_board_rev(int(d["board_rev"]))
    if "grid_anchor" in d:
        ap.GRID_ANCHOR_X_MM, ap.GRID_ANCHOR_Y_MM = (float(v) for v in d["grid_anchor"])
    if "print_scale" in d:
        ap.GRID_PRINT_SX, ap.GRID_PRINT_SY = (float(v) for v in d["print_scale"])
        ap.GRID_PRINT_FROM_FILE = ap.grid_scaled()
    ap.CANVAS_W, ap.CANVAS_H = float(d["canvas_w"]), float(d["canvas_h"])
    field = fc.Field(d["H"], d["pts_mm"], d["pts_px"],
                     int(d["cam_w"]), int(d["cam_h"]),
                     float(d["lam"]) if lam is None else lam,
                     float(d["extrap"]))
    pmap = ProjMap(field, list(d["adjust"]) if "adjust" in d else pc.ZERO_ADJ,
                   d["corner_adjust"] if "corner_adjust" in d else np.zeros((4, 2)))
    meta = {k: d[k] for k in d.files if k not in
            ("H", "pts_mm", "pts_px", "adjust", "corner_adjust")}
    return pmap, meta


def spec_from_meta(meta):
    """The lattice the fit was measured with, for the reports that quote it."""
    return {"proj_w": int(meta["proj_w"]), "proj_h": int(meta["proj_h"]),
            "cell": int(meta.get("cell_px", 0)), "cols": int(meta.get("cols", 1)),
            "rows": int(meta.get("rows", 1)),
            "marker": int(meta.get("marker_px", 0)),
            "ox": 0, "oy": 0, "white": 255, "asked": 0}


# ==========================================================================
#  CALIBRATE
# ==========================================================================
def calibrate(cap, args, camfield, spec, mons, pw, ph, pname, proj_i, cam_i):
    pmap, info = None, None
    # What the fit on disk was measured as, kept so that a re-save cannot
    # quietly re-attribute it to now and to this camera field. Set only while
    # nothing has been measured in this session.
    loaded_when, loaded_camfield = None, None
    verify_img = cv2.imread(args.verify_image) if args.verify_image else None
    if args.verify_image and verify_img is None:
        print(f"[pfield] could not read --verify-image {args.verify_image}")

    saved, meta = load_projfield(args.out)
    if saved is not None:
        pmap = saved
        info = {"n": int(meta.get("n_markers", 0)), "npts": 0,
                "rms_mm": float(meta.get("rms_mm", np.nan)), "max_mm": np.nan,
                "rms_px": float(meta.get("rms_px", np.nan)),
                "holdout_px": np.nan,
                "holdout_mm": float(meta.get("holdout_mm", np.nan)),
                "dropped_out": 0, "dropped_bad": 0,
                "span_x": float(meta["span"][0]) if "span" in meta else np.nan,
                "span_y": float(meta["span"][1]) if "span" in meta else np.nan}
        loaded_when = str(meta.get("when", "")) or None
        loaded_camfield = str(meta.get("camera_field", "")) or args.field
        print(f"[pfield] {args.out} loaded: a fit from {str(meta.get('when',''))} "
              f"({info['rms_mm']:.2f} mm rms over {info['n']} markers). "
              f"'r'/'g'/'v' project through it straight away; 'c' only if the "
              f"projector or the canvas has moved.")
        # The projector field was measured THROUGH the camera field. If that
        # file has been written since, this fit is describing a camera that
        # no longer exists, and nothing else in the run will say so: the fit's
        # own residuals are computed against its own markers and stay green.
        ts = when_ts(loaded_when)
        try:
            cam_mtime = os.path.getmtime(args.field)
        except OSError:
            cam_mtime = None
        if ts and cam_mtime and cam_mtime > ts + 1:
            print(f"[pfield] !! {args.field} was re-measured "
                  f"{time.strftime(WHEN_FMT, time.localtime(cam_mtime))}, "
                  f"AFTER this fit was measured ({loaded_when}). The fit was "
                  f"made through the old camera field, so it is stale no "
                  f"matter how good its residuals look. Press 'c'.")
        if loaded_camfield != args.field:
            print(f"[pfield] !! it was measured through {loaded_camfield} and "
                  f"this run was given --field {args.field}.")
        if (int(meta["proj_w"]), int(meta["proj_h"])) != (pw, ph):
            print(f"[pfield] !! it was made on a {int(meta['proj_w'])}x"
                  f"{int(meta['proj_h'])} projector frame and this one is "
                  f"{pw}x{ph} - the mapping is in pixels. Measure again.")
        if pmap.adjusted:
            print(f"[pfield] !! it carries a HAND ADJUSTMENT, applied to "
                  f"everything projected: {pc.adjust_text(fit_dict(pmap, info, spec))}")

    pwin = ap.make_window("projector", fullscreen=True,
                          display=proj_i if proj_i is not None else args.display)
    cwin = pc.camera_window("projector field calibration", mons, cam_i)
    mode, dirty, corner_i = "pattern", True, None

    while True:
        frame = ap.read_frame(cap)
        if frame is None:
            print("[pfield] no frame from the camera"); break
        cam_h, cam_w = frame.shape[:2]
        if (cam_w, cam_h) != (camfield.cam_w, camfield.cam_h):
            print(f"[pfield] capture is {cam_w}x{cam_h}, the camera field was "
                  f"measured at {camfield.cam_w}x{camfield.cam_h} - rescaling")
            camfield = camfield.scaled_to(cam_w, cam_h)

        if dirty:
            if mode == "pattern":
                shown = pc.pattern_image(spec)
            elif mode == "grid" and pmap is not None:
                shown = canvas_test_image(pmap, spec)
            elif mode == "rect" and pmap is not None:
                shown = canvas_rect_image(pmap, spec, spec["white"])
            elif mode == "image" and pmap is not None and verify_img is not None:
                shown = image_projection(pmap, spec, verify_img)
            else:
                shown = np.zeros((ph, pw, 3), np.uint8)
            if corner_i is not None and pmap is not None and mode != "pattern":
                pc.corner_arrow(shown, pmap, corner_i)
            cv2.imshow(pwin, shown)
            cv2.waitKey(1)
            pc.flush(cap)
            dirty = False
            continue

        # the lens is the field's business, so the detector gets the raw frame
        # and no k1/k2 at all - exactly as in fieldcalib
        live, foreign, clipped = (pc.detect_projected(frame, spec, 0.0, 0.0)
                                  if mode == "pattern" else ([], 0, 0))
        vis = frame.copy()
        for mid, q in live:
            cv2.polylines(vis, [np.round(q).astype(np.int32)], True,
                          (0, 220, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, str(mid), tuple(np.round(q.mean(axis=0)).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA)
        # the canvas, where the CAMERA FIELD says it is - a curve, so sampled
        cq = camfield.world_to_cam(_dense_quad(pc.canvas_quad_mm()))
        if np.all(np.isfinite(cq)) and np.abs(cq).max() < 1e5:
            cv2.polylines(vis, [np.round(cq).astype(np.int32)], True,
                          (255, 0, 255), 2, cv2.LINE_AA)
        if pmap is not None:
            # and the projector's frame, where THIS fit says it lands: through
            # the projector field to millimetres, then through the camera field
            # back into this frame's pixels
            fp = _dense_quad(np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float))
            fq = camfield.world_to_cam(pmap.inverse(fp))
            if np.all(np.isfinite(fq)) and np.abs(fq).max() < 1e5:
                cv2.polylines(vis, [np.round(fq).astype(np.int32)], True,
                              (0, 200, 255), 2, cv2.LINE_AA)
            if corner_i is not None:
                pc.corner_arrow(vis, camfield.world_to_cam, corner_i)

        hud = [f"mode={mode}  markers={len(live)}"
               f"{f'  [{clipped} at the frame edge]' if clipped else ''}"
               f"{f'  [{foreign} not from this lattice]' if foreign else ''}"
               f"  lattice={spec['cols']}x{spec['rows']}@{spec['cell']}px"
               f"  white={spec['white']}",
               (f"fit: {info['n']} markers, {info['rms_mm']:.2f} mm rms, "
                f"holdout {info['holdout_mm']:.3f} mm; cell = "
                f"{spec['cell'] / max(pc.local_scale(pmap, -ap.CANVAS_W / 2, -ap.CANVAS_H / 2), 1e-9):.0f}"
                f" mm on the canvas" if pmap is not None else
                "no fit yet - get the projected markers into the frame and press 'c'"),
               (pc.adjust_text(fit_dict(pmap, info, spec))
                + ("" if pmap.adjusted else "  (none)") if pmap is not None else ""),
               (f"TAB: a/d w/s move the {pc.CORNER_NAMES[corner_i]} CORNER alone"
                if corner_i is not None else
                "TAB: a/d w/s move the whole projection; TAB picks a corner"),
               "magenta = canvas (camera FIELD)   orange = projector frame "
               "(this fit)   raw frame, undistorted by nothing",
               "c measure  ENTER save  p/g/r/v/k project  a/d w/s move  "
               "z/x scale  , . rot  i reset  n/m cells  9/0 white  q quit"]
        y = 34
        for ln in hud:
            cv2.putText(vis, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, ln, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
            y += 32
        cv2.imshow(cwin, ap._resize_max(vis, 1400))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('c'):
            if mode != "pattern":
                mode, dirty = "pattern", True
                continue
            seen = {}
            for _ in range(args.frames):
                f = ap.read_frame(cap)
                if f is None:
                    break
                for mid, q in pc.detect_projected(f, spec, 0.0, 0.0)[0]:
                    seen.setdefault(mid, []).append(q)
            obs = pc.average_observations(seen, max(2, args.frames // 2))
            new, newinfo = fit_projector_field(obs, spec, camfield,
                                               args.lam, args.extrap)
            if new is None:
                print(f"[pfield] no fit: {newinfo}")
                if not seen:
                    print("[pfield] nothing decoded at all. Check the "
                          "projector's image flip - a mirrored marker never "
                          "decodes - and dim the pattern with '9' if it is "
                          "blown out.")
            else:
                if pmap is not None and pmap.adjusted:
                    new.set_adjust(pmap.adj, pmap.corners)
                    print(f"[pfield] the hand adjustment carried over onto the "
                          f"new fit: {pc.adjust_text(fit_dict(new, newinfo, spec))}")
                pmap, info = new, newinfo
                loaded_when, loaded_camfield = None, None   # measured HERE now
                for ln in field_report(info):
                    print(ln)
                for ln in pc.geometry_report(fit_dict(pmap, info, spec), spec):
                    print(ln)
                print("[pfield] 'r'/'g'/'v' project it back onto the canvas to "
                      "check it by eye; ENTER saves.")
        elif key in (13, 10, ord('S')):
            if pmap is None or info is None:
                print("[pfield] nothing to save - press 'c' to measure.")
            else:
                fresh = bool(info.get("npts"))
                if not fresh:
                    print(f"[pfield] nothing was measured in this session; "
                          f"re-saving the fit {args.out} was loaded with, plus "
                          f"whatever the adjustment is now. It keeps its "
                          f"original measurement date ({loaded_when}) - this "
                          f"write does not make it current.")
                save_projfield(args.out, pmap, info, spec, pname,
                               args.field if fresh else loaded_camfield,
                               when=None if fresh else loaded_when)
                print(f"[pfield] saved to {args.out}: canvas mm -> projector "
                      f"px, holdout {info['holdout_mm']:.3f} mm over "
                      f"{info['n']} markers"
                      + ("." if fresh else ", measured "
                         f"{loaded_when} through {loaded_camfield}."))
        elif key in (ord('p'), ord('g'), ord('r'), ord('v'), ord('k')):
            want = {"p": "pattern", "g": "grid", "r": "rect",
                    "v": "image", "k": "black"}[chr(key)]
            if want not in ("pattern", "black") and pmap is None:
                print("[pfield] measure first ('c').")
            elif want == "image" and verify_img is None:
                print("[pfield] no --verify-image to show.")
            else:
                mode, dirty = want, True
                if want == "grid":
                    print("[pfield] measure the 50 mm squares on the canvas. "
                          "If they are not 50 mm the millimetre itself is "
                          "wrong - a scaled print of the board, see "
                          "--print-size - and everything is off by that "
                          "factor. If they are 50 mm but the white border "
                          "misses the canvas edge, the canvas is not the size "
                          "the model thinks (--canvas-w-in/-h-in).")
        elif key in (ord('9'), ord('0')):
            spec["white"] = int(np.clip(spec["white"]
                                        + (-15 if key == ord('9') else 15), 60, 255))
            dirty = True
        elif key in (ord('n'), ord('m')):
            args.cells = max(2, args.cells + (-1 if key == ord('n') else 1))
            spec = pc.pattern_spec(pw, ph, args.cells, spec["white"])
            args.cells = spec["cols"]
            print(f"[pfield] lattice {spec['cols']}x{spec['rows']} cells of "
                  f"{spec['cell']} px, {spec['marker']} px markers")
            mode, dirty = "pattern", True
        elif key == 9:                                      # TAB
            corner_i = None if corner_i == 3 else (0 if corner_i is None
                                                   else corner_i + 1)
            print("[pfield] a/d w/s move the whole projection again"
                  if corner_i is None else
                  f"[pfield] a/d w/s now move the {pc.CORNER_NAMES[corner_i]} "
                  f"corner alone")
            dirty = True
        elif pmap is not None and corner_i is not None and key in (
                ord('a'), ord('d'), ord('w'), ord('s')):
            c = pmap.corners.copy()
            c[corner_i] += {ord('a'): (-pc.MOVE_MM, 0.0),
                            ord('d'): (+pc.MOVE_MM, 0.0),
                            ord('w'): (0.0, -pc.MOVE_MM),
                            ord('s'): (0.0, +pc.MOVE_MM)}[key]
            pmap.set_adjust(corners=c)
            dirty = True
        elif pmap is not None and key in (
                ord('a'), ord('d'), ord('w'), ord('s'), ord('z'), ord('x'),
                ord('['), ord(']'), ord('-'), ord('='), ord(','), ord('.'),
                ord('i')):
            pmap.set_adjust(*_nudge(pmap.adj, pmap.corners, key))
            if mode == "pattern":
                print(f"[pfield] {pc.adjust_text(fit_dict(pmap, info, spec))} "
                      f"- press 'r' or 'g' to see it on the canvas")
            dirty = True

    cv2.destroyAllWindows()


def _dense_quad(q, n=24):
    """A 4-point polygon resampled along its edges - fields bend straight lines."""
    q = np.asarray(q, np.float64)
    out = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(a + (b - a) * t)
    return np.vstack(out)


def _nudge(adj, corners, key):
    """projcalib's adjustment keys, as (adj, corners)."""
    dx, dy, sx, sy, th = adj
    S, M, R = pc.SCALE_STEP, pc.MOVE_MM, pc.ROT_DEG
    if key == ord('a'):
        dx -= M
    elif key == ord('d'):
        dx += M
    elif key == ord('w'):
        dy -= M
    elif key == ord('s'):
        dy += M
    elif key == ord('x'):
        sx, sy = sx * S, sy * S
    elif key == ord('z'):
        sx, sy = sx / S, sy / S
    elif key == ord(']'):
        sx *= S
    elif key == ord('['):
        sx /= S
    elif key == ord('='):
        sy *= S
    elif key == ord('-'):
        sy /= S
    elif key == ord('.'):
        th += R
    elif key == ord(','):
        th -= R
    elif key == ord('i'):
        return list(pc.ZERO_ADJ), np.zeros((4, 2))
    return [dx, dy, sx, sy, th], corners


# ==========================================================================
#  PROJECT
# ==========================================================================
def project(args):
    pmap, meta = load_projfield(args.field_proj)
    if pmap is None:
        print(f"[pfield] no {args.field_proj} - run "
              f"`fieldproj.py calibrate` first.")
        return
    spec = spec_from_meta(meta)
    if args.canvas_w_in:
        ap.CANVAS_W = args.canvas_w_in * ap.MM_PER_IN
    if args.canvas_h_in:
        ap.CANVAS_H = args.canvas_h_in * ap.MM_PER_IN
    print(f"[pfield] {args.field_proj}: fitted {str(meta.get('when', ''))}, "
          f"{int(meta.get('n_markers', 0))} markers, holdout "
          f"{float(meta.get('holdout_mm', np.nan)):.3f} mm on the canvas, "
          f"canvas {ap.CANVAS_W:.0f}x{ap.CANVAS_H:.0f} mm, projector frame "
          f"{spec['proj_w']}x{spec['proj_h']}")
    if ap.grid_scaled():
        print(ap.print_scale_note())
    note = ap.board_coverage_note()
    if note:
        print(note)

    refs = ap.list_reference_images(args.ref)
    if not refs:
        print(f"[pfield] no images in {args.ref}"); return
    mons = ap.list_displays()
    if mons:
        print("[pfield] monitors: " + ", ".join(
            f"[{i}] {n} {w}x{h}+{x}+{y}" for i, (n, x, y, w, h) in enumerate(mons)))
    pw, ph, pname, proj_i = pc.projector_size(mons, args.display)
    if (pw, ph) != (spec["proj_w"], spec["proj_h"]):
        print(f"[pfield] !! the fit was made on a {spec['proj_w']}x"
              f"{spec['proj_h']} frame and this monitor is {pw}x{ph}. The "
              f"mapping is in pixels: recalibrate, or it lands wrong by that "
              f"ratio.")
    ctl_i = pc.camera_display(mons, proj_i, args.ctl_display)

    # the session's own placement file, on top of whatever the fit carries
    adj = pj.load_adjust(args.adjust)
    base_adj, base_cor = list(pmap.adj), pmap.corners.copy()
    if tuple(adj) != pc.ZERO_ADJ:
        print(f"[pfield] a saved placement was loaded from {args.adjust} and is "
              f"applied to EVERY reference: dx={adj[0]:+.1f}mm dy={adj[1]:+.1f}mm "
              f"sx={adj[2]:.3f} sy={adj[3]:.3f} rot={adj[4]:+.1f}deg ('i' zeroes it)")

    img, ref_i = None, 0

    def load_ref(i):
        nonlocal img, ref_i
        got = cv2.imread(refs[i])
        if got is None:
            print(f"[pfield] could not read {refs[i]}"); return False
        img, ref_i = got, i
        print(f"[pfield] reference {i + 1}/{len(refs)}: {refs[i]} "
              f"({got.shape[1]}x{got.shape[0]})")
        return True

    if not load_ref(0):
        return

    def compose():
        """The fit's own adjustment with this session's on top of it."""
        a = [base_adj[0] + adj[0], base_adj[1] + adj[1],
             base_adj[2] * adj[2], base_adj[3] * adj[3], base_adj[4] + adj[4]]
        pmap.set_adjust(a, base_cor)

    awake = None if args.no_keep_awake else ap.KeepAwake("fieldproj").start()
    pwin = ap.make_window("projection", fullscreen=True,
                          display=proj_i if proj_i is not None else args.display)
    cwin = pc.camera_window("projection control", mons, ctl_i, frac=0.45)
    gain, invert, outline, blackout = args.gain, args.invert, False, False
    fit_mode, dirty = args.fit, True
    try:
        while True:
            if dirty:
                compose()
                shown = (np.zeros((ph, pw, 3), np.uint8) if blackout else
                         image_projection(pmap, spec, img, fit_mode, gain,
                                          invert, outline))
                cv2.imshow(pwin, shown)
                ppm = pc.local_scale(pmap, -ap.CANVAS_W / 2, -ap.CANVAS_H / 2)
                dx, dy, sx, sy, th = adj
                cv2.imshow(cwin, pj.hud_image([
                    f"FIELD projection   {refs[ref_i]}   [{ref_i + 1}/{len(refs)}]"
                    f"   {img.shape[1]}x{img.shape[0]} px",
                    f"canvas {ap.CANVAS_W:.0f} x {ap.CANVAS_H:.0f} mm at "
                    f"{ppm:.2f} projector px/mm ({ppm * 25.4:.0f} dpi)   fit={fit_mode}",
                    f"placement  dx={dx:+.1f}mm dy={dy:+.1f}mm  sx={sx:.3f} "
                    f"sy={sy:.3f}  rot={th:+.1f}deg"
                    + ("   (on top of the fit's own adjustment)"
                       if tuple(base_adj) != pc.ZERO_ADJ or base_cor.any() else ""),
                    f"gain={gain:.2f}  invert={'on' if invert else 'off'}  "
                    f"outline={'on' if outline else 'off'}"
                    f"{'  BLACKOUT' if blackout else ''}",
                    "LEFT/RIGHT ref   a/d w/s move   z/x scale   [ ] - = axes",
                    ", . rotate   i reset   p save   9/0 gain   I invert",
                    "b outline   k blackout   f stretch/contain   q quit",
                ]))
                dirty = False

            key = cv2.waitKeyEx(30)
            if key == -1:
                continue
            if key in ap.KEY_PREV or key in ap.KEY_NEXT:
                nxt = ref_i + (1 if key in ap.KEY_NEXT else -1)
                if 0 <= nxt < len(refs) and load_ref(nxt):
                    dirty = True
                continue
            k = key & 0xFF
            if k in (ord('q'), 27):
                break
            elif k in (ord('a'), ord('d'), ord('w'), ord('s'), ord('z'),
                       ord('x'), ord('['), ord(']'), ord('-'), ord('='),
                       ord(','), ord('.'), ord('i')):
                adj, _ = _nudge(adj, np.zeros((4, 2)), k)
            elif k == ord('p'):
                pj.save_adjust(args.adjust, adj, gain)
                print(f"[pfield] placement saved to {args.adjust}")
            elif k == ord('9'):
                gain = max(0.05, gain - 0.05)
            elif k == ord('0'):
                gain = min(4.0, gain + 0.05)
            elif k == ord('I'):
                invert = not invert
            elif k == ord('b'):
                outline = not outline
            elif k == ord('k'):
                blackout = not blackout
            elif k == ord('f'):
                fit_mode = "contain" if fit_mode == "stretch" else "stretch"
            else:
                continue
            dirty = True
    finally:
        cv2.destroyAllWindows()
        if awake is not None:
            awake.stop()


# ==========================================================================
#  CLI
# ==========================================================================
def main():
    p = argparse.ArgumentParser(
        description="EXPERIMENTAL: calibrate and drive the projector through "
                    "fields instead of homographies (see fieldcalib.py).")
    p.add_argument("mode", choices=["calibrate", "project"])
    p.add_argument("--cam", type=int, default=ap.CAM_INDEX)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--display", default=None,
                   help="the monitor the projector is (index or name)")
    p.add_argument("--cam-display", default=None,
                   help="where the camera window goes during calibration")
    p.add_argument("--ctl-display", default=None,
                   help="where the control window goes while projecting")
    p.add_argument("--proj-size", default=None, help="WxH of the projector frame")
    p.add_argument("--cells", type=int, default=pc.DEFAULT_COLS)
    p.add_argument("--cell-px", type=int, default=None)
    p.add_argument("--white", type=int, default=255)
    p.add_argument("--frames", type=int, default=12,
                   help="camera frames averaged per measurement")
    p.add_argument("--board", default="12x16")
    p.add_argument("--board-rev", default=None)
    p.add_argument("--grid-anchor-x", type=float, default=None)
    p.add_argument("--grid-anchor-y", type=float, default=None)
    p.add_argument("--print-size", default=None,
                   help="the printed board as measured; normally comes from "
                        "the camera field and does not need repeating here")
    p.add_argument("--canvas-w-in", type=float, default=None,
                   help="canvas width in inches; normally comes from the "
                        "camera field and does not need repeating here")
    p.add_argument("--canvas-h-in", type=float, default=None,
                   help="canvas height in inches")
    p.add_argument("--field", default=fc.FIELD_FILE,
                   help="the CAMERA field to measure through "
                        "(fieldcalib.py calibrate writes it)")
    p.add_argument("--out", default=PROJFIELD_FILE,
                   help="where the projector field is written")
    p.add_argument("--field-proj", default=PROJFIELD_FILE,
                   help="the projector field `project` reads")
    p.add_argument("--ref", default="check-12x16.png",
                   help="image to project, or a folder of them")
    p.add_argument("--adjust", default=PROJFIELD_ADJUST_FILE)
    p.add_argument("--verify-image", default="check-12x16.png",
                   help="what 'v' projects during calibration")
    p.add_argument("--fit", choices=["stretch", "contain"], default="stretch")
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--invert", action="store_true")
    p.add_argument("--lam", type=float, default=0.0,
                   help="smoothing of the projector spline; 0 interpolates")
    p.add_argument("--extrap", type=float, default=PROJ_EXTRAP_MM,
                   help="mm past the measured markers the correction may reach")
    p.add_argument("--no-keep-awake", action="store_true")
    args = p.parse_args()
    args.field = ap.npz_path(args.field)
    args.out = ap.npz_path(args.out)
    args.field_proj = ap.npz_path(args.field_proj)
    args.adjust = ap.npz_path(args.adjust)
    if args.width:
        ap.REQ_WIDTH = args.width
    if args.height:
        ap.REQ_HEIGHT = args.height

    if args.mode == "project":
        # project needs no camera and no camera field: the mapping it uses is
        # between the projector and the canvas, and it outlives both
        project(args)
        return

    # --- the camera field is the measuring instrument ---------------------
    ap.use_grid_target(args.board)
    if args.board_rev is not None:
        ap.set_board_rev(args.board_rev)
    camfield = fc.load_field(args.field)
    if camfield is None:
        print(f"[pfield] no {args.field} - calibrate the CAMERA first:\n"
              f"         python fieldcalib.py calibrate --board {args.board}")
        return
    # anything given on the command line wins over what the field carries
    if args.grid_anchor_x is not None:
        ap.GRID_ANCHOR_X_MM = args.grid_anchor_x
    if args.grid_anchor_y is not None:
        ap.GRID_ANCHOR_Y_MM = args.grid_anchor_y
    if args.print_size is not None:
        ap.set_print_size(args.print_size)
        ap.GRID_PRINT_EXPLICIT = True
    if args.canvas_w_in:
        ap.CANVAS_W = args.canvas_w_in * ap.MM_PER_IN
    if args.canvas_h_in:
        ap.CANVAS_H = args.canvas_h_in * ap.MM_PER_IN
    print(f"[pfield] camera field {args.field}: "
          f"{len(camfield.pts_mm) // 4} markers at "
          f"{camfield.cam_w}x{camfield.cam_h}, board {ap.GRID_BOARD}, canvas "
          f"{ap.CANVAS_W:.0f}x{ap.CANVAS_H:.0f} mm")
    if ap.grid_scaled():
        print(ap.print_scale_note())
    note = ap.board_coverage_note(camfield.extrap)
    if note:
        print(note)

    mons = ap.list_displays()
    if mons:
        print("[pfield] monitors: " + ", ".join(
            f"[{i}] {n} {w}x{h}+{x}+{y}" for i, (n, x, y, w, h) in enumerate(mons)))
    pw, ph, pname, proj_i = pc.projector_size(mons, args.display, args.proj_size)
    cam_i = pc.camera_display(mons, proj_i, args.cam_display)
    spec = pc.pattern_spec(pw, ph, args.cells, args.white, args.cell_px)
    args.cells = spec["cols"]
    print(f"[pfield] projector '{pname}' {pw}x{ph}: lattice {spec['cols']}x"
          f"{spec['rows']} cells of {spec['cell']} px, {spec['marker']} px "
          f"markers (DICT_5X5_1000)")
    print("[pfield] TAKE THE PRINTED BOARD OFF THE CANVAS before measuring, "
          "and leave the camera exactly where it is.\n"
          "         The camera field is already measured - it maps camera "
          "pixels to millimetres whatever is\n"
          "         on the canvas - so the board has nothing left to do here, "
          "and it actively gets in the way:\n"
          "         printed black reflects about a tenth of what paper does, "
          "so a projected marker thrown\n"
          "         onto printed ink loses its bits. Measured in simulation: "
          "16 markers decoded with the\n"
          "         board on against 58 with it off, from the same projection.\n"
          "         Put it back on afterwards and press 'v' - the template "
          "landing on the printed template\n"
          "         is the check that closes the loop.\n"
          "[pfield] the camera must not have moved since fieldcalib ran - "
          "nothing here can tell if it has.\n"
          "         Dim the room, keep the keyboard focus on the camera "
          "window.\n"
          "         c measure   ENTER save   p/g/r/v/k project   "
          "a/d w/s move   z/x scale   , . rot   i reset   q quit")

    awake = None if args.no_keep_awake else ap.KeepAwake("fieldproj").start()
    cap = ap.open_camera(args.cam)
    try:
        calibrate(cap, args, camfield, spec, mons, pw, ph, pname, proj_i, cam_i)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if awake is not None:
            awake.stop()


if __name__ == "__main__":
    main()
