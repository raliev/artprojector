#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic check of fieldcalib's maths, with no camera and no window.

A fake camera is built with a homography plus a deliberately NON-parametric
warp - a lens that is not radially symmetric, which is exactly the thing
k1/k2 cannot express and the thing that made the real grid land perfectly on
half the board and a millimetre out on the other half. Marker corners are
generated through it, the field is fitted to them, and then the field is asked
about places it was not shown.

  python fieldtest.py
"""
import numpy as np
import cv2

import artprojector as ap
import gridtarget as gt
import fieldcalib as fc

BOARD = "12x16"
CAM_W, CAM_H = 2592, 1944


def fake_camera(pts_mm, strength=1.0):
    """World mm -> camera px through a homography and an asymmetric warp."""
    q = fc._persp(pts_mm, H_TRUE)
    x = (q[:, 0] - CAM_W / 2.0) / CAM_W
    y = (q[:, 1] - CAM_H / 2.0) / CAM_W
    r2 = x * x + y * y
    # radial (what k1/k2 CAN do) + a skewed, decentred term (what they cannot)
    dx = (-0.18 * r2 + 0.09 * r2 * r2) * x + 0.035 * y * y - 0.02 * x * y
    dy = (-0.18 * r2 + 0.09 * r2 * r2) * y - 0.045 * x * x * y + 0.015 * x
    return q + strength * CAM_W * np.stack([dx, dy], axis=1)


ap.use_grid_target(BOARD)
ap.GRID_ANCHOR_X_MM = ap.GRID_ANCHOR_Y_MM = 0.0
ap.CANVAS_W, ap.CANVAS_H = gt.board_size_mm(BOARD)

# a plausible off-axis view of the canvas
src = np.array([[-ap.CANVAS_W, -ap.CANVAS_H], [0, -ap.CANVAS_H],
                [0, 0], [-ap.CANVAS_W, 0]], np.float32)
dst = np.array([[180, 90], [2380, 230], [2290, 1880], [240, 1700]], np.float32)
H_TRUE = cv2.getPerspectiveTransform(src, dst)

marker_model = ap.build_grid_marker_model()
cell_model = ap.build_grid_cell_model()
cells = sorted(marker_model)
pts_mm = np.vstack([marker_model[c] for c in cells]).astype(np.float64)
pts_px = fake_camera(pts_mm)

print(f"{len(cells)} markers, {len(pts_mm)} corners")

# ---- what a single homography can do with this ----------------------------
H_fit, _ = cv2.findHomography(pts_mm.astype(np.float32),
                              pts_px.astype(np.float32), 0)
d = np.linalg.norm(fc._persp(pts_mm, H_fit) - pts_px, axis=1)
ppm = ap.plane_px_per_mm(H_fit, [pts_mm.mean(axis=0)])
print(f"homography alone        : {np.sqrt((d**2).mean()):.2f} px rms, "
      f"{d.max():.2f} px worst  ({d.max()/ppm:.2f} mm)")

# ---- and with k1/k2 fitted the way artprojector does ----------------------
matches = [(c, r, fake_camera(marker_model[(c, r)]).astype(np.float32))
           for (c, r) in cells]
k1, k2, info = ap.fit_lens(matches, CAM_W, CAM_H, 0.0, 0.0)
und = ap.undistort_points(pts_px, k1, k2, CAM_W, CAM_H)
Hk, _ = cv2.findHomography(pts_mm.astype(np.float32), und.astype(np.float32), 0)
dk = np.linalg.norm(fc._persp(pts_mm, Hk) - und, axis=1)
print(f"homography + fitted lens: {np.sqrt((dk**2).mean()):.2f} px rms, "
      f"{dk.max():.2f} px worst  ({dk.max()/ppm:.2f} mm)   "
      f"k1={k1:+.4f} k2={k2:+.4f}")

# ---- the field -------------------------------------------------------------
field = fc.Field(H_fit, pts_mm, pts_px, CAM_W, CAM_H, lam=0.0)
d = np.linalg.norm(field.world_to_cam(pts_mm) - pts_px, axis=1)
print(f"field, at its own points: {np.sqrt((d**2).mean()):.4f} px rms "
      f"(should be ~0: it interpolates)")

ho = field.holdout()
print(f"field, leave-1-in-4-out : {ho[0]:.3f} px rms, {ho[1]:.3f} px worst on "
      f"{ho[2]} unseen corners  ({ho[1]/ppm:.4f} mm)")

# between the markers: the cell borders, which nothing ever measured
cpts = np.vstack([cell_model[c] for c in cells]).astype(np.float64)
dc = np.linalg.norm(field.world_to_cam(cpts) - fake_camera(cpts), axis=1)
print(f"field, on CELL corners  : {np.sqrt((dc**2).mean()):.3f} px rms, "
      f"{dc.max():.3f} px worst  (never measured, strictly interpolated)")
dkc = np.linalg.norm(fc._persp(cpts, Hk)
                     - ap.undistort_points(fake_camera(cpts), k1, k2,
                                           CAM_W, CAM_H), axis=1)
print(f"  ...the lens model, same: {np.sqrt((dkc**2).mean()):.3f} px rms, "
      f"{dkc.max():.3f} px worst")

# ---- round trip ------------------------------------------------------------
probe = np.random.default_rng(0).uniform(
    [-ap.CANVAS_W, -ap.CANVAS_H], [0, 0], size=(2000, 2))
rt = field.cam_to_world(field.world_to_cam(probe))
e = np.linalg.norm(rt - probe, axis=1)
print(f"round trip mm->px->mm   : {e.mean()*1000:.3f} um mean, "
      f"{e.max()*1000:.3f} um worst")

# ---- outside the board: the correction must be frozen, not extrapolated ----
far = np.array([[-ap.CANVAS_W - 200, -ap.CANVAS_H - 200],
                [200, 200], [-ap.CANVAS_W / 2, -ap.CANVAS_H - 500]])
q = field.world_to_cam(far)
base = fc._persp(far, field.H)
print(f"outside the hull, the correction stays bounded: "
      f"{np.linalg.norm(q - base, axis=1).max():.1f} px "
      f"(biggest correction inside: "
      f"{np.linalg.norm(field.world_to_cam(pts_mm) - fc._persp(pts_mm, field.H), axis=1).max():.1f} px)")

# ---- the dense maps --------------------------------------------------------
import time
t0 = time.time()
wmap = field.cam_to_world_map(CAM_W, CAM_H, fc.MAP_STEP)
t_map = time.time() - t0
sample = np.array([[300, 250], [1300, 900], [2300, 1700], [1000, 1800]], np.float64)
got = np.stack([wmap[int(y), int(x)] for (x, y) in sample])
want = field.cam_to_world(sample)
print(f"cam->world map {wmap.shape} in {t_map:.2f}s, lattice error "
      f"{np.linalg.norm(got - want, axis=1).max()*1000:.1f} um "
      f"({np.linalg.norm(got - want, axis=1).max()*ppm:.4f} px)")

t0 = time.time()
lat, x0, y0, lppm = field.world_lattice(-ap.CANVAS_W - 20, -ap.CANVAS_H - 20,
                                        20, 20, fc.LAT_PPM)
t_lat = time.time() - t0
mw = np.array([[-200.0, -300.0], [-50.5, -111.25], [-290.0, -400.0]])
mx = ((mw[:, 0] - x0) * lppm).astype(np.float32)
my = ((mw[:, 1] - y0) * lppm).astype(np.float32)
got = cv2.remap(lat, mx.reshape(-1, 1), my.reshape(-1, 1),
                cv2.INTER_LINEAR).reshape(-1, 2)
want = field.world_to_cam(mw)
print(f"world->cam lattice {lat.shape} in {t_lat:.2f}s, error "
      f"{np.linalg.norm(got - want, axis=1).max():.4f} px")

# ---- a missing block of markers (an occluded corner of the board) ----------
keep = [i for i, (c, r) in enumerate(cells) if not (c < 4 and r < 5)]
em = np.repeat(np.isin(np.arange(len(cells)), keep), 4)
f2 = fc.Field(H_fit, pts_mm[em], pts_px[em], CAM_W, CAM_H, lam=0.0)
miss = np.vstack([cell_model[cells[i]] for i in range(len(cells))
                  if i not in keep]).astype(np.float64)
dm = np.linalg.norm(f2.world_to_cam(miss) - fake_camera(miss), axis=1)
print(f"a 4x5 block of markers hidden: the field is "
      f"{np.sqrt((dm**2).mean()):.2f} px rms / {dm.max():.2f} px worst there "
      f"({dm.max()/ppm:.2f} mm) - extrapolation is the one thing it cannot do")

# ---- how fine the lattices really need to be ------------------------------
rng = np.random.default_rng(1)
qs = rng.uniform([2, 2], [CAM_W - 3, CAM_H - 3], size=(4000, 2))
want = field.cam_to_world(qs)
for step in (4, 8, 16, 32):
    m = field.cam_to_world_map(CAM_W, CAM_H, step)
    got = cv2.remap(m, qs[:, 0].astype(np.float32).reshape(-1, 1),
                    qs[:, 1].astype(np.float32).reshape(-1, 1),
                    cv2.INTER_LINEAR).reshape(-1, 2)
    e = np.linalg.norm(got - want, axis=1) * ppm
    print(f"  cam->world map step={step:>2}: {e.mean():.4f} px mean, "
          f"{e.max():.4f} px worst")

ws = rng.uniform([-ap.CANVAS_W, -ap.CANVAS_H], [0, 0], size=(4000, 2))
want = field.world_to_cam(ws)
for lppm in (0.5, 1.0, 2.0):
    lat, x0, y0, pp = field.world_lattice(-ap.CANVAS_W - 20, -ap.CANVAS_H - 20,
                                          20, 20, lppm)
    got = cv2.remap(lat, ((ws[:, 0] - x0) * pp).astype(np.float32).reshape(-1, 1),
                    ((ws[:, 1] - y0) * pp).astype(np.float32).reshape(-1, 1),
                    cv2.INTER_LINEAR).reshape(-1, 2)
    e = np.linalg.norm(got - want, axis=1)
    print(f"  world->cam lattice {lppm:g} px/mm: {e.mean():.4f} px mean, "
          f"{e.max():.4f} px worst")

# ==========================================================================
#  THE OVERLAY'S PLUMBING
#
#  Not the model this time, the wiring: a display pixel must end up fetching
#  the reference pixel that fieldcalib.Field says belongs there, through every
#  cached map in between. Checked against the direct, slow computation at a
#  few thousand random display pixels, in both views and at zoom.
# ==========================================================================
print()
WMAP = field.cam_to_world_map(CAM_W, CAM_H, fc.MAP_STEP)
rw, rh = 1200, 1600                      # a pretend reference image
T = ap.ref_to_world(rw, rh, 3.0, -2.0, 1.01, 0.99, 0.7)
Ti = np.linalg.inv(T)

B, ow, oh = ap.raw_view_transform(CAM_W, CAM_H)
for z, ox, oy in ((1.0, 0.0, 0.0), (6.0, 0.3, 0.4)):
    v = {"z": z, "ox": ox, "oy": oy}
    src = B @ ap.view_zoom_matrix(v, ow, oh)
    wdisp = fc.world_map_raw(WMAP, src, ow, oh)
    mx, my = fc._affine_map(wdisp, Ti)
    px = rng.integers([0, 0], [ow, oh], size=(3000, 2))
    got = np.stack([mx[px[:, 1], px[:, 0]], my[px[:, 1], px[:, 0]]], axis=1)
    want = fc._persp(field.cam_to_world(fc._persp(px.astype(np.float64), src)), Ti)
    e = np.linalg.norm(got - want, axis=1)
    print(f"raw view  zoom={z:>4.1f}: display px -> ref px is "
          f"{e.mean():.4f} px mean, {e.max():.4f} px worst off the direct answer")

A, ow, oh = ap.corrected_view_transform(field.H, CAM_W, CAM_H)
LAT = field.world_lattice(-ap.CANVAS_W - ap.CORRECTED_MARGIN_MM,
                          -ap.CANVAS_H - ap.CORRECTED_MARGIN_MM,
                          ap.CORRECTED_MARGIN_MM, ap.CORRECTED_MARGIN_MM,
                          fc.LAT_PPM)
for z, ox, oy in ((1.0, 0.0, 0.0), (6.0, 0.3, 0.4)):
    v = {"z": z, "ox": ox, "oy": oy}
    base = A @ ap.view_zoom_matrix(v, ow, oh)
    wdisp = fc.world_map_rect(base, ow, oh)
    cammap = fc.cam_map_from_lattice(LAT, wdisp)
    px = rng.integers([0, 0], [ow, oh], size=(3000, 2))
    w_got = np.stack([wdisp[px[:, 1], px[:, 0], 0], wdisp[px[:, 1], px[:, 0], 1]], 1)
    w_want = fc._persp(px.astype(np.float64), base)
    c_got = np.stack([cammap[px[:, 1], px[:, 0], 0],
                      cammap[px[:, 1], px[:, 0], 1]], 1)
    c_want = field.world_to_cam(w_want)
    print(f"rect view zoom={z:>4.1f}: display px -> world is "
          f"{np.linalg.norm(w_got - w_want, axis=1).max()*ppm:.5f} px worst; "
          f"-> camera px is {np.linalg.norm(c_got - c_want, axis=1).max():.4f} px worst")

# and the thing the whole file is for: a point of the reference, drawn where
# the field says it goes, lands where the fake camera actually put the board
ref_pts = rng.uniform([0, 0], [rw, rh], size=(500, 2))
w = fc._persp(ref_pts, T)
inside = (w[:, 0] > -ap.CANVAS_W) & (w[:, 0] < 0) & (w[:, 1] > -ap.CANVAS_H) & (w[:, 1] < 0)
e = np.linalg.norm(field.world_to_cam(w[inside]) - fake_camera(w[inside]), axis=1)
print(f"reference px -> camera px, against the truth: {e.mean():.3f} px mean, "
      f"{e.max():.3f} px worst  ({e.max()/ppm:.3f} mm on the canvas)")


# ==========================================================================
#  THE WHOLE THING, ON A RENDERED SHEET
#
#  Everything above feeds the field perfect corners. This renders the actual
#  printed PDF through the fake camera, hands the frames to the real ArUco
#  detector, averages them the way the calibrate window does, and then asks
#  what a point drawn anywhere on the canvas would miss by - in millimetres,
#  which is the only unit the answer matters in.
#
#    python fieldtest.py --scene
# ==========================================================================
def scene_check(frames=12, seed=0):
    import synthtest as st
    st.TRUE_LENS = None

    def inverse_map(w, h, iters=20):
        """raw px -> ideal px, by inverting fake_camera's displacement."""
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        p = np.stack([xx.ravel(), yy.ravel()], 1)
        g = p.copy()
        for _ in range(iters):
            # fake_camera's warp, expressed on image points rather than mm
            x = (g[:, 0] - CAM_W / 2.0) / CAM_W
            y = (g[:, 1] - CAM_H / 2.0) / CAM_W
            r2 = x * x + y * y
            dx = (-0.18 * r2 + 0.09 * r2 * r2) * x + 0.035 * y * y - 0.02 * x * y
            dy = (-0.18 * r2 + 0.09 * r2 * r2) * y - 0.045 * x * x * y + 0.015 * x
            g = g + (p - (g + CAM_W * np.stack([dx, dy], 1)))
        return (g[:, 0].reshape(h, w).astype(np.float32),
                g[:, 1].reshape(h, w).astype(np.float32))

    mx, my = inverse_map(CAM_W, CAM_H)
    acc = fc.Accumulator()
    for i in range(frames):
        ideal = st.render_grid_scene(H_TRUE, 0.0, 0.0, CAM_W, CAM_H, ppm=8.0,
                                     seed=seed + i, board=BOARD)
        raw = cv2.remap(ideal, mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        found, foreign, clipped = ap.detect_grid_cells(raw, 0.0, 0.0)
        acc.add(found)
        if i == 0:
            print(f"\nrendered sheet: {len(found)} markers detected"
                  f"{f', {clipped} clipped' if clipped else ''}"
                  f"{f', {foreign} foreign' if foreign else ''}")
    matches = acc.mean(min_frames=3)
    Hf, f3, why = fc._fit(matches, marker_model, CAM_W, CAM_H, 0.0, fc.EXTRAP_MM)
    if f3 is None:
        print(f"  no field: {why}")
        return
    print(f"  {len(matches)} markers averaged over {acc.frames} frames, "
          f"{f3.dropped} dropped as mislabelled")
    fc._report(f3, "  ")

    # the question the painter asks: a point drawn on the canvas, how far out?
    probe = np.random.default_rng(7).uniform(
        [-ap.CANVAS_W, -ap.CANVAS_H], [0, 0], size=(4000, 2))
    truth = fake_camera(probe)
    pp = ap.plane_px_per_mm(f3.H, [probe.mean(axis=0)])
    e = np.linalg.norm(f3.world_to_cam(probe) - truth, axis=1) / pp
    ins = np.linalg.norm(fc._clamp_convex(probe, fc._hull(f3.pts_mm)) - probe,
                         axis=1) < 1e-9
    print(f"  FIELD      : a point drawn on the canvas lands {e.mean():.3f} mm "
          f"from where it belongs on average, {e.max():.3f} mm at worst")
    print(f"               ...and {e[ins].mean():.3f} / {e[ins].max():.3f} mm "
          f"over the {100*ins.mean():.0f}% of the canvas that is inside the "
          f"markers, which is all of it that was measured")

    # the same measurement for the model artprojector fits
    k1b, k2b, _ = ap.fit_lens(matches, CAM_W, CAM_H, 0.0, 0.0)
    pm = np.vstack([marker_model[(c, r)] for (c, r, _) in matches])
    pu = ap.undistort_points(np.vstack([q for (_, _, q) in matches]),
                             k1b, k2b, CAM_W, CAM_H)
    Hb, _ = cv2.findHomography(pm.astype(np.float32), pu.astype(np.float32), 0)
    eb = np.linalg.norm(
        fc._persp(probe, Hb) - ap.undistort_points(truth, k1b, k2b, CAM_W, CAM_H),
        axis=1) / pp
    print(f"  k1/k2 model: {eb.mean():.3f} mm on average, {eb.max():.3f} mm at "
          f"worst  (k1={k1b:+.4f} k2={k2b:+.4f})")
    ap.set_lens_extras()


import sys
if "--scene" in sys.argv:
    scene_check()


# ==========================================================================
#  A PRINT THAT CAME OUT SMALL
#
#  The board is rendered at 0.9583 of full size and mounted flush with the
#  bottom-right corner of a 12x16 canvas - a print dialog left on "fit to
#  page". Nothing in the image can see it: a uniform scale of the model is
#  absorbed exactly by the homography, so the marker fit is perfect either
#  way. What it moves is the canvas, which no marker measures.
#
#    python fieldtest.py --print
# ==========================================================================
def print_scale_check(scale=11.5 / 12.0):
    import synthtest as st
    st.TRUE_LENS = None
    cols, rows = gt.board_spec(BOARD)
    sheet, real_ppm = st.rasterize_board(BOARD, 8.0)
    sheet = cv2.cvtColor((28 + sheet.astype(np.float32) * (232 - 28) / 255.0
                          ).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    sh, sw = sheet.shape[:2]
    # the sheet, scaled, hung off the bottom-right corner of the canvas
    bw, bh = cols * gt.CELL_MM * scale, rows * gt.CELL_MM * scale
    S = np.array([[scale / real_ppm, 0, -bw + 0.5 * scale / real_ppm],
                  [0, scale / real_ppm, -bh + 0.5 * scale / real_ppm],
                  [0, 0, 1.0]])
    rng = np.random.default_rng(3)
    frame = cv2.GaussianBlur(rng.integers(40, 110, (CAM_H, CAM_W, 3)
                                          ).astype(np.uint8), (0, 0), 25)
    warped = cv2.warpPerspective(sheet, H_TRUE @ S, (CAM_W, CAM_H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), H_TRUE @ S,
                               (CAM_W, CAM_H), flags=cv2.INTER_AREA)
    frame[mask > 127] = warped[mask > 127]
    frame = cv2.GaussianBlur(frame, (0, 0), 1.2)

    canvas = np.array([[-ap.CANVAS_W, -ap.CANVAS_H], [0.0, -ap.CANVAS_H],
                       [0.0, 0.0], [-ap.CANVAS_W, 0.0]])
    truth = fc._persp(canvas, H_TRUE)          # where the canvas corners really are
    names = ("top-left", "top-right", "bottom-right", "bottom-left")

    print(f"\nthe board is printed at {scale:.4f} of full size "
          f"({cols * scale:.2f}x{rows * scale:.2f} in on a {cols}x{rows} in canvas)")
    for size in (None, f"{cols * scale}x{rows * scale}"):
        ap.GRID_PRINT_SX = ap.GRID_PRINT_SY = 1.0
        if size:
            ap.set_print_size(size)
        mm = ap.build_grid_marker_model()
        found, _, _ = ap.detect_grid_cells(frame, 0.0, 0.0)
        W = np.vstack([mm[(c, r)] for (c, r, _) in found if (c, r) in mm])
        I = np.vstack([q for (c, r, q) in found if (c, r) in mm])
        H, _ = cv2.findHomography(W.astype(np.float32), I.astype(np.float32), 0)
        res = np.linalg.norm(fc._persp(W, H) - I, axis=1)
        ppm = ap.plane_px_per_mm(H, [W.mean(axis=0)])
        d = np.linalg.norm(fc._persp(canvas, H) - truth, axis=1) / ppm
        print(f"  --print-size {size or '(not given: the model says 100%)'}")
        print(f"      marker fit: {len(found)} markers, {res.max():.2f} px worst "
              f"- the fit cannot tell the two apart")
        print(f"      canvas corner lands out by: "
              + ",  ".join(f"{n} {v:.1f} mm" for n, v in zip(names, d)))
    ap.GRID_PRINT_SX = ap.GRID_PRINT_SY = 1.0


if "--print" in sys.argv:
    print_scale_check()
