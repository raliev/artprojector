#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fieldprojtest.py - the projector chain, end to end, with no hardware.

A whole room is simulated: a canvas with the printed ArUco board on it, a
projector that throws a lattice at it through a lens that is NOT a pinhole,
and a camera that photographs the result through a lens that is not one
either. Then the real code runs over it - fieldcalib to measure the camera,
fieldproj to measure the projector - and the question is asked that the
painter actually cares about:

    ask the projector to light up a point on the canvas.
    how far from that point does the light land?

Both answers are printed: fieldproj's (two fields), and projcalib's (two
homographies) measured from exactly the same frames.

  python fieldprojtest.py
  python fieldprojtest.py --pdist 0      # a projector that IS a pinhole
"""
import argparse
import time

import numpy as np
import cv2

import artprojector as ap
import gridtarget as gt
import projcalib as pc
import fieldcalib as fc
import fieldproj as fp
import synthtest as st

BOARD = "12x16"
CAM_W, CAM_H = 2592, 1944
PROJ_W, PROJ_H = 1920, 1080
CPPM = 6.0                         # px per mm of the simulated canvas
MARGIN_MM = 80.0                   # how much wall is modelled around the canvas
PAPER = 235                        # reflectance of the paper / bare canvas
INK = 30                           # ...and of the printed black


# ==========================================================================
#  THE ROOM
# ==========================================================================
def camera_warp(q, strength=1.0):
    """Ideal camera px -> what this camera's lens actually delivers.

    Radial plus a skewed, decentred term: the part k1/k2 can express and the
    part they cannot, which is the whole reason fieldcalib exists."""
    x = (q[:, 0] - CAM_W / 2.0) / CAM_W
    y = (q[:, 1] - CAM_H / 2.0) / CAM_W
    r2 = x * x + y * y
    dx = (-0.18 * r2 + 0.09 * r2 * r2) * x + 0.035 * y * y - 0.02 * x * y
    dy = (-0.18 * r2 + 0.09 * r2 * r2) * y - 0.045 * x * x * y + 0.015 * x
    return q + strength * CAM_W * np.stack([dx, dy], axis=1)


def proj_warp(p, strength=1.0):
    """Ideal projector px -> where the projector's lens really puts them.

    Barrel with a little decentring - a projector lens is better than a
    webcam's but it is not nothing, and at 2.4 px/mm a few pixels is a
    millimetre on the canvas."""
    x = (p[:, 0] - PROJ_W / 2.0) / PROJ_W
    y = (p[:, 1] - PROJ_H / 2.0) / PROJ_W
    r2 = x * x + y * y
    dx = (-0.055 * r2 + 0.012 * r2 * r2) * x + 0.004 * y * y
    dy = (-0.055 * r2 + 0.012 * r2 * r2) * y - 0.006 * x * y
    return p + strength * PROJ_W * np.stack([dx, dy], axis=1)


def invert_warp(f, pts, iters=25):
    """g with f(g(p)) = p, by fixed point. Fine for warps this gentle."""
    g = np.array(pts, np.float64, copy=True)
    for _ in range(iters):
        g += pts - f(g)
    return g


class Room:
    def __init__(self, pdist=1.0, cdist=1.0, seed=0):
        ap.use_grid_target(BOARD)
        ap.GRID_ANCHOR_X_MM = ap.GRID_ANCHOR_Y_MM = 0.0
        ap.CANVAS_W, ap.CANVAS_H = gt.board_size_mm(BOARD)
        self.W, self.H = ap.CANVAS_W, ap.CANVAS_H
        self.pdist, self.cdist = pdist, cdist

        # --- the camera: an oblique view that fills most of the frame ------
        self.H_cam = cv2.getPerspectiveTransform(
            np.float32([[-self.W, -self.H], [0, -self.H], [0, 0], [-self.W, 0]]),
            np.float32([[180, 90], [2380, 230], [2290, 1880], [240, 1700]]))
        # --- the projector: landscape frame, portrait canvas, off-axis -----
        s = 0.90 * PROJ_H / self.H                 # the canvas fills 90% of the height
        cx, cy = PROJ_W / 2.0, PROJ_H / 2.0
        self.H_proj = cv2.getPerspectiveTransform(
            np.float32([[-self.W, -self.H], [0, -self.H], [0, 0], [-self.W, 0]]),
            np.float32([[cx - self.W * s / 2 - 26, cy - self.H * s / 2 + 9],
                        [cx + self.W * s / 2 - 14, cy - self.H * s / 2 - 12],
                        [cx + self.W * s / 2 + 21, cy + self.H * s / 2 + 6],
                        [cx - self.W * s / 2 + 4, cy + self.H * s / 2 - 3]]))

        # --- the canvas, as an image in millimetres ------------------------
        self.x0, self.y0 = -self.W - MARGIN_MM, -self.H - MARGIN_MM
        self.cw = int(round((self.W + 2 * MARGIN_MM) * CPPM))
        self.ch = int(round((self.H + 2 * MARGIN_MM) * CPPM))
        # Reflectance, not ink: black print reflects something like a tenth of
        # what paper does, and the difference matters here - a projected
        # marker thrown onto printed ink is not black, it is dark, and whether
        # it still decodes is exactly the question this simulation can answer.
        sheet, _ = st.rasterize_board(BOARD, 8.0)
        board = cv2.resize(sheet, (int(round(self.W * CPPM)),
                                   int(round(self.H * CPPM))),
                           interpolation=cv2.INTER_AREA)
        board = (INK + board.astype(np.float32) * (PAPER - INK) / 255.0
                 ).astype(np.uint8)
        rng = np.random.default_rng(seed)
        wall = cv2.GaussianBlur(rng.integers(95, 125, (self.ch, self.cw)
                                             ).astype(np.uint8), (0, 0), 9)
        i0, j0 = int(round(MARGIN_MM * CPPM)), int(round(MARGIN_MM * CPPM))
        bh, bw = board.shape[:2]
        self.plain = wall.copy()            # the canvas with the board taken off
        self.plain[j0:j0 + bh, i0:i0 + bw] = PAPER
        self.boarded = wall.copy()          # ...and with it still on
        self.boarded[j0:j0 + bh, i0:i0 + bw] = board
        self.board_rect = (i0, j0, bw, bh)

        # --- the two dense maps that make a frame -------------------------
        # canvas-image px -> projector px (so the pattern can be laid down)
        gx, gy = np.meshgrid(np.arange(self.cw), np.arange(self.ch))
        mm = np.stack([self.x0 + gx.ravel() / CPPM,
                       self.y0 + gy.ravel() / CPPM], axis=1)
        p = self.mm_to_proj(mm)
        self.c2p = (p[:, 0].reshape(self.ch, self.cw).astype(np.float32),
                    p[:, 1].reshape(self.ch, self.cw).astype(np.float32))
        # camera px -> canvas-image px
        gx, gy = np.meshgrid(np.arange(CAM_W), np.arange(CAM_H))
        q = np.stack([gx.ravel().astype(np.float64), gy.ravel().astype(np.float64)], 1)
        ideal = invert_warp(lambda a: camera_warp(a, self.cdist), q)
        m = fc._persp(ideal, np.linalg.inv(self.H_cam))
        self.k2c = (((m[:, 0] - self.x0) * CPPM).reshape(CAM_H, CAM_W).astype(np.float32),
                    ((m[:, 1] - self.y0) * CPPM).reshape(CAM_H, CAM_W).astype(np.float32))

    # -- the ground truth, both directions ---------------------------------
    def mm_to_proj(self, mm):
        return proj_warp(fc._persp(mm, self.H_proj), self.pdist)

    def proj_to_mm(self, p):
        ideal = invert_warp(lambda a: proj_warp(a, self.pdist), np.asarray(p, float))
        return fc._persp(ideal, np.linalg.inv(self.H_proj))

    def mm_to_cam(self, mm):
        return camera_warp(fc._persp(mm, self.H_cam), self.cdist)

    # -- a photograph ------------------------------------------------------
    def frame(self, pattern=None, board=True, ambient=0.30, lit=0.85,
              noise=2.0, seed=0):
        """One camera frame of the canvas, with `pattern` thrown on it."""
        albedo = self.boarded if board else self.plain
        surf = albedo.astype(np.float32) * ambient
        if pattern is not None:
            pat = pattern if pattern.ndim == 2 else cv2.cvtColor(
                pattern, cv2.COLOR_BGR2GRAY)
            light = cv2.remap(pat, self.c2p[0], self.c2p[1], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # the light reflects off whatever it lands on
            surf += light.astype(np.float32) * (albedo / 255.0) * lit
        surf = np.clip(surf, 0, 255).astype(np.uint8)
        img = cv2.remap(surf, self.k2c[0], self.k2c[1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=20)
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        if noise:
            rng = np.random.default_rng(seed)
            img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


# ==========================================================================
#  THE TEST
# ==========================================================================
def measure_camera(room, frames=10):
    """fieldcalib, on photographs of the printed board with the projector off."""
    acc = fc.Accumulator()
    marker_model = ap.build_grid_marker_model()
    for i in range(frames):
        f = room.frame(None, board=True, ambient=0.95, lit=0.0, seed=100 + i)
        found, _, _ = ap.detect_grid_cells(f, 0.0, 0.0)
        acc.add(found)
    H, field, why = fc._fit(acc.mean(3), marker_model, CAM_W, CAM_H, 0.0,
                            fc.EXTRAP_MM)
    if field is None:
        raise SystemExit(f"camera field failed: {why}")
    ho = field.holdout()
    ppm = ap.plane_px_per_mm(field.H, [field.pts_mm.mean(0)])
    print(f"camera field : {len(field.pts_mm) // 4} markers over {acc.frames} "
          f"frames, holdout {ho[0]:.2f} px = {ho[0] / ppm:.3f} mm")
    return field


def observe_pattern(room, spec, frames=8, board=False):
    """What the camera reports about the projected lattice."""
    pat = pc.pattern_image(spec)
    seen = {}
    for i in range(frames):
        f = room.frame(pat, board=board, seed=200 + i)
        for mid, q in pc.detect_projected(f, spec, 0.0, 0.0)[0]:
            seen.setdefault(mid, []).append(q)
    return pc.average_observations(seen, max(2, frames // 2)), len(seen)


def probe_points(room, n=3000, seed=11):
    """Canvas points to judge the result at - inside the printed board."""
    rng = np.random.default_rng(seed)
    return rng.uniform([-room.W, -room.H], [0.0, 0.0], size=(n, 2))


def local_ppm(room, m0):
    """Projector px per canvas mm at `m0`, from the truth."""
    m0 = np.asarray(m0, np.float64).reshape(2)
    p = room.mm_to_proj(np.array([m0, m0 + [1.0, 0.0], m0 + [0.0, 1.0]]))
    J = np.column_stack([p[1] - p[0], p[2] - p[0]])
    return float(np.sqrt(abs(np.linalg.det(J))))


def score(name, mm_to_proj, room, probe):
    """How far the light lands from where it was asked to, in mm on the canvas.

    Measured in projector pixels and divided by the projector's own px/mm,
    because that is what a millimetre of miss on the canvas IS."""
    want = room.mm_to_proj(probe)              # where the truth puts those mm
    got = np.asarray(mm_to_proj(probe), np.float64).reshape(-1, 2)
    e = np.linalg.norm(got - want, axis=1) / local_ppm(room, probe.mean(0))
    print(f"  {name:<34}: {e.mean():.3f} mm mean, {e.max():.3f} mm worst")
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pdist", type=float, default=1.0,
                   help="how much projector lens distortion (1 = the default)")
    p.add_argument("--cdist", type=float, default=1.0,
                   help="how much camera lens distortion")
    p.add_argument("--cells", type=int, default=16)
    a = p.parse_args()

    t0 = time.time()
    room = Room(pdist=a.pdist, cdist=a.cdist)
    print(f"room built in {time.time() - t0:.1f}s: canvas "
          f"{room.W:.0f}x{room.H:.0f} mm, camera {CAM_W}x{CAM_H}, projector "
          f"{PROJ_W}x{PROJ_H}")
    spec = pc.pattern_spec(PROJ_W, PROJ_H, a.cells, 255)
    print(f"lattice {spec['cols']}x{spec['rows']} cells of {spec['cell']} px")

    camfield = measure_camera(room)

    # Does the printed board have to come off? It is the first practical
    # question of the whole exercise and it has a physical answer: a projected
    # marker thrown onto printed ink reflects a tenth of what it does on
    # paper, so the two patterns fight. The camera field does not care - it
    # was measured already and maps camera px to millimetres whatever is on
    # the canvas - so taking the board off costs nothing and is tested here.
    for on in (True, False):
        o, n = observe_pattern(room, spec, board=on)
        print(f"projected    : board {'ON ' if on else 'OFF'} -> {len(o):3d} "
              f"steady markers of {n} decoded, out of "
              f"{spec['cols'] * spec['rows']} in the lattice")
        if not on:
            obs = o

    probe = probe_points(room)
    print("\nask the projector to light up a point on the canvas - "
          "how far away does the light land?")

    # --- fieldproj: two fields -------------------------------------------
    pmap, info = fp.fit_projector_field(obs, spec, camfield)
    if pmap is None:
        raise SystemExit(f"projector field failed: {info}")
    for ln in fp.field_report(info):
        print("    " + ln)
    e_field = score("FIELD  (camera field + proj field)", pmap, room, probe)
    # Where the lattice actually reached. The markers sit at cell centres, so
    # the measured region stops half a lattice cell short of wherever the
    # outermost marker landed, and past that the correction is frozen rather
    # than extrapolated - on purpose, but it is not free.
    hull = fc._hull(pmap.field.pts_mm, 0.0)
    ins = np.linalg.norm(fc._clamp_convex(probe, hull) - probe, axis=1) < 1e-9
    print(f"      ...over the {100 * ins.mean():.0f}% of the canvas the "
          f"projected lattice reached: {e_field[ins].mean():.3f} mm mean, "
          f"{e_field[ins].max():.3f} mm worst")
    if (~ins).any():
        print(f"      ...and over the {100 * (~ins).mean():.0f}% outside it "
              f"(a frozen correction): {e_field[~ins].mean():.3f} / "
              f"{e_field[~ins].max():.3f} mm")

    # --- projcalib: two homographies, from the same frames ---------------
    # the camera half as artprojector would have it: one homography through
    # the best global k1/k2 it can fit
    matches = [(c, r, q) for (c, r, q) in
               [(k[0], k[1], camfield.pts_px[i * 4:(i + 1) * 4])
                for i, k in enumerate(camfield.cells)]]
    k1, k2, _ = ap.fit_lens(matches, CAM_W, CAM_H, 0.0, 0.0)
    und = ap.undistort_points(camfield.pts_px, k1, k2, CAM_W, CAM_H)
    H_cam, _ = cv2.findHomography(camfield.pts_mm.astype(np.float32),
                                  und.astype(np.float32), 0)
    obs_u = [(mid, ap.undistort_points(q.astype(np.float32), k1, k2, CAM_W, CAM_H)
              .astype(np.float64)) for mid, q in obs]
    hfit = pc.fit_projector(obs_u, spec, H_cam)
    ap.set_lens_extras()
    if hfit is None:
        print("  projcalib could not fit")
    else:
        print(f"    [proj] homography fit: {hfit['n']} markers, "
              f"{hfit['rms_mm']:.2f} mm rms / {hfit['max_mm']:.2f} mm worst "
              f"residual (k1={k1:+.4f} k2={k2:+.4f})")
        score("HOMOGRAPHY (projcalib + k1/k2)",
              lambda m: pc.xform(hfit["H_mp"], m), room, probe)

    print(f"\n({100 * (e_field < 0.5).mean():.0f}% of the canvas is within "
          f"0.5 mm with the fields)")


if __name__ == "__main__":
    main()
