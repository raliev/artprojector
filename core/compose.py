#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The live camera view with a reference laid into it.

This is the compositor out of `fieldcalib.overlay` - contours / image /
multiply / overlay, raw or rectified, with the same caches - lifted out of its
`while True:` loop and given a `render(frame)` method instead. The loop was a
disguise: everything in it is a pure function of (frame, field, reference,
placement, mode), and the only reason it looked like a loop was that it owned
a window.

Nothing here is a reimplementation. Every geometric step calls the same
function the command line calls, so the two cannot drift: `world_map_raw`,
`world_map_rect`, `cam_map_from_lattice`, `_affine_map`, `ref_to_world`,
`draw_polylines_blended`, `draw_auto_ink`, `extract_edges`. If the overlay in
the GUI and the overlay in the terminal ever disagree, that is a bug in one
caller, not two pipelines.

What it costs, measured on this machine at 1920x1080: one `remap` ~1 ms, the
composite 9-20 ms. What it does NOT cost per frame, because it is cached: the
camera->canvas dense map (~0.8 s) and the canvas->camera lattice (~1.2 s).
Those are rebuilt only when the field, the capture size or the viewport
changes, which is the difference between an interactive overlay and a
slideshow.
"""

from __future__ import annotations

import cv2
import numpy as np

import artprojector as ap
import fieldcalib as fc

MODES = ("contours", "image", "multiply", "overlay")
MODE_LABEL = {
    "contours": "contours — the reference as line work",
    "image": "image — the reference laid over the frame",
    "multiply": "multiply — only darkens, so your paint shows through",
    "overlay": "overlay — ink that reads on dark paint as well as light",
}


class CameraView:
    """A field, a reference, and a placement. Hand it frames, get pictures.

    The caller must have activated the canvas profile first
    (`core.profile.activate`), because the rectified view is framed on the
    canvas and the canvas lives in `artprojector`'s globals."""

    def __init__(self, field, map_step=None, lat_ppm=None):
        self.field = field
        self.map_step = int(map_step or fc.MAP_STEP)
        self.lat_ppm = float(lat_ppm or fc.LAT_PPM)

        self.mode = "contours"
        self.rectified = False
        self.show = True
        self.alpha = 0.75
        self.invert = False
        self.color_i = 0
        self.canny = (50, 150, 3)
        self.adjust = (0.0, 0.0, 1.0, 1.0, 0.0)      # dx dy sx sy theta
        self.view = {"z": 1.0, "ox": 0.0, "oy": 0.0, "W": 1, "H": 1}

        self._ref = None
        self._ref_neg = None
        self._rw = self._rh = 0
        self._epts, self._elens = None, []

        self._wmap = None        # world mm under every camera px
        self._lat = None         # world-space lattice of camera px
        self._A = self._B = None
        self._aw = self._ah = self._bw = self._bh = 0
        self._cache = {"view": None, "t": None, "wdisp": None,
                       "cammap": None, "mref": None,
                       "world_pts": None, "cam_pts": None}
        self.last_size = (0, 0)
        self.warming = False

    # -- what is being drawn ----------------------------------------------
    def set_reference(self, img_bgr):
        if img_bgr is None:
            self._ref = self._ref_neg = None
            self._epts, self._elens = None, []
            self._rw = self._rh = 0
        else:
            self._ref = ap._resize_max(img_bgr, 2400)
            self._ref_neg = None
            self._rh, self._rw = self._ref.shape[:2]
            self._recut()
        self._cache["t"] = None
        self._cache["mref"] = None

    def _recut(self):
        lo, hi, blur = self.canny
        self._epts, self._elens = ap.edges_to_polylines(
            ap.extract_edges(self._ref, lo, hi, blur, max_side=10 ** 9))

    def set_canny(self, lo=None, hi=None, blur=None):
        lo = self.canny[0] if lo is None else max(1, int(lo))
        hi = self.canny[1] if hi is None else max(lo + 1, int(hi))
        blur = self.canny[2] if blur is None else int(blur)
        self.canny = (lo, hi, blur)
        if self._ref is not None:
            self._recut()
            self._cache["t"] = None

    def set_adjust(self, adj):
        self.adjust = tuple(float(v) for v in adj)
        self._cache["t"] = None

    def set_rectified(self, on: bool):
        if bool(on) != self.rectified:
            self.rectified = bool(on)
            self._cache["view"] = None

    def set_zoom(self, z=None, ox=None, oy=None):
        if z is not None:
            self.view["z"] = max(1.0, min(25.0, float(z)))
        if ox is not None:
            self.view["ox"] = float(ox)
        if oy is not None:
            self.view["oy"] = float(oy)
        lim = max(0.0, 1.0 - 1.0 / self.view["z"])
        self.view["ox"] = max(0.0, min(lim, self.view["ox"]))
        self.view["oy"] = max(0.0, min(lim, self.view["oy"]))
        self._cache["view"] = None

    def _layer(self):
        if not self.invert:
            return self._ref
        if self._ref_neg is None:
            self._ref_neg = cv2.bitwise_not(self._ref)
        return self._ref_neg

    # -- the expensive half, built once ------------------------------------
    def warm(self, cam_w, cam_h):
        """Build the dense maps. Seconds; call it off the GUI thread.

        The two expensive products are cached ON THE FIELD, not on self, so
        that two views of the same canvas - the check panel and the monitor
        beside the easel - pay for them once. That is the same trick
        `fieldproj.ProjMap.world_map` already uses, for the same reason."""
        self.warming = True
        try:
            if (cam_w, cam_h) != (self.field.cam_w, self.field.cam_h):
                self.field = self.field.scaled_to(cam_w, cam_h)
                self._wmap = self._lat = None
                self._A = self._B = None
                self._cache["view"] = self._cache["t"] = None
            store = getattr(self.field, "_cache", None)
            if store is None:
                store = self.field._cache = {}
            kw = ("wmap", cam_w, cam_h, self.map_step)
            kl = ("lat", round(ap.CANVAS_W, 3), round(ap.CANVAS_H, 3),
                  self.lat_ppm)
            if self._wmap is None:
                if kw not in store:
                    store[kw] = self.field.cam_to_world_map(
                        cam_w, cam_h, self.map_step)
                self._wmap = store[kw]
            if self._A is None:
                self._A, self._aw, self._ah = ap.corrected_view_transform(
                    self.field.H, cam_w, cam_h)
            if self._lat is None:
                if kl not in store:
                    m = ap.CORRECTED_MARGIN_MM
                    store[kl] = self.field.world_lattice(
                        -ap.CANVAS_W - m, -ap.CANVAS_H - m, m, m, self.lat_ppm)
                self._lat = store[kl]
            if self._B is None:
                self._B, self._bw, self._bh = ap.raw_view_transform(
                    cam_w, cam_h)
            self.last_size = (cam_w, cam_h)
        finally:
            self.warming = False

    def ready(self, cam_w, cam_h) -> bool:
        return (self._wmap is not None and self._lat is not None
                and (cam_w, cam_h) == self.last_size)

    # -- one frame ---------------------------------------------------------
    def render(self, frame):
        """The picture to show. `frame` is a raw camera frame."""
        if frame is None:
            return None
        fh, fw = frame.shape[:2]
        if not self.ready(fw, fh):
            self.warm(fw, fh)

        if self.rectified:
            ow, oh = self._aw, self._ah
            base = self._A @ ap.view_zoom_matrix(self.view, ow, oh)
            src = None
        else:
            ow, oh = self._bw, self._bh
            base = None
            src = self._B @ ap.view_zoom_matrix(self.view, ow, oh)

        c = self._cache
        vkey = (self.rectified, round(self.view["z"], 6),
                round(self.view["ox"], 6), round(self.view["oy"], 6),
                ow, oh, fw, fh)
        tkey = tuple(self.adjust) + (self._rw, self._rh)
        if c["view"] != vkey:
            if self.rectified:
                c["wdisp"] = fc.world_map_rect(base, ow, oh)
                c["cammap"] = fc.cam_map_from_lattice(self._lat, c["wdisp"])
            else:
                c["wdisp"] = fc.world_map_raw(self._wmap, src, ow, oh)
                c["cammap"] = None
            c["view"], c["mref"] = vkey, None
        if c["t"] != tkey and self._ref is not None:
            dx, dy, sx, sy, th = self.adjust
            T = ap.ref_to_world(self._rw, self._rh, dx, dy, sx, sy, th)
            pts = self._epts if self._epts is not None else np.empty((0, 1, 2),
                                                                     np.float32)
            c["world_pts"] = (cv2.perspectiveTransform(pts, T)
                              if len(pts) else pts)
            c["cam_pts"] = (self.field.world_to_cam(
                c["world_pts"].reshape(-1, 2)).reshape(-1, 1, 2)
                .astype(np.float32) if len(pts) else pts)
            c["Ti"] = np.linalg.inv(T)
            c["t"], c["mref"] = tkey, None
        if c["mref"] is None and self.mode != "contours" and self._ref is not None:
            c["mref"] = fc._affine_map(c["wdisp"], c["Ti"])

        # the bottom layer
        if self.rectified:
            disp = cv2.remap(frame, c["cammap"], None, cv2.INTER_LINEAR)
        elif np.allclose(src, np.eye(3)):
            disp = frame.copy()
        else:
            disp = cv2.warpPerspective(
                frame, src, (ow, oh),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

        # the reference
        if self.show and self._ref is not None:
            if self.mode == "contours":
                if self.rectified:
                    p = cv2.perspectiveTransform(c["world_pts"],
                                                 np.linalg.inv(base))
                else:
                    p = cv2.perspectiveTransform(c["cam_pts"],
                                                 np.linalg.inv(src))
                ap.draw_polylines_blended(
                    disp, p, self._elens, np.eye(3),
                    ap.OVERLAY_COLORS[self.color_i % len(ap.OVERLAY_COLORS)],
                    self.alpha)
            else:
                mx, my = c["mref"]
                if self.mode in ("multiply", "overlay"):
                    warped = cv2.remap(self._layer(), mx, my, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=(255, 255, 255))
                    over = (cv2.multiply(warped, disp, scale=1.0 / 255.0)
                            if self.mode == "multiply"
                            else ap.draw_auto_ink(disp, warped))
                else:
                    over = disp.copy()
                    cv2.remap(self._layer(), mx, my, cv2.INTER_LINEAR, dst=over,
                              borderMode=cv2.BORDER_TRANSPARENT)
                disp = cv2.addWeighted(disp, 1.0 - self.alpha, over,
                                       self.alpha, 0.0)

        self.view["W"], self.view["H"] = disp.shape[1], disp.shape[0]
        return disp

    # -- what the view is worth -------------------------------------------
    def note(self) -> str:
        f = self.field
        bits = [f"{len(f.pts_mm) // 4} markers",
                f"extrapolated past {f.extrap:.0f} mm"]
        if f.thickness:
            bits.append(f"sheet {f.thickness:.2f} mm thick")
        return " · ".join(bits)
