#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Which screens exist, and which one is the projector.

Three facts shape this file.

1. **A screen is identified by name, model and serial - never by position.**
   The existing tool resolves `--display` against `xrandr --listmonitors`
   coordinates, and the README documents the defect honestly: a mirrored pair
   reports both monitors at +0+0 and then no coordinate can tell them apart.
   Qt gives us a name, a manufacturer, a model and a serial number, so the
   defect simply goes away.

2. **A native-Wayland client cannot position its own window.** The protocol
   has no client-side placement, which is why the current code uses xrandr and
   `cv2.moveWindow` and why that only works at all under XWayland. Qt's
   `QWindow.setScreen()` + `showFullScreen()` is the portable replacement and
   the only thing that works natively. We still verify afterwards (see
   `verify_placement`) rather than trust it.

3. **Zero, one or two extra screens are all normal.** There may be no
   projector. There may be a projector and an easel monitor. The same screen
   may be the projector on one canvas and the easel monitor on another. So a
   screen is never "the projector" - it is whatever a canvas has assigned it
   to, and the assignment is per canvas.

Works on Linux and macOS. The Qt path is used whenever a QGuiApplication is
up; the subprocess fallbacks exist so the headless side can answer too.
"""

from __future__ import annotations

import platform
import re
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Screen:
    name: str = ""
    manufacturer: str = ""
    model: str = ""
    serial: str = ""
    x: int = 0
    y: int = 0
    width: int = 0          # logical px, as Qt reports geometry
    height: int = 0
    dpr: float = 1.0        # devicePixelRatio
    refresh: float = 0.0
    primary: bool = False

    @property
    def physical_width(self) -> int:
        """What the framebuffer actually is. The number the projector field
        was measured against, and the one a scaled desktop quietly changes."""
        return int(round(self.width * self.dpr))

    @property
    def physical_height(self) -> int:
        return int(round(self.height * self.dpr))

    @property
    def key(self) -> str:
        """Stable identity across unplugs, as far as the platform allows."""
        bits = [b for b in (self.manufacturer, self.model, self.serial) if b]
        return "/".join(bits) if bits else self.name

    def label(self) -> str:
        bits = [self.name or "?"]
        if self.model:
            bits.append(self.model)
        bits.append(f"{self.physical_width}x{self.physical_height}")
        if self.dpr != 1.0:
            bits.append(f"@{self.dpr:g}x")
        if self.primary:
            bits.append("primary")
        return "  ".join(bits)


# --------------------------------------------------------------------------
#  enumeration
# --------------------------------------------------------------------------
def _qt_screens():
    try:
        from PySide6.QtGui import QGuiApplication
    except Exception:
        return None
    app = QGuiApplication.instance()
    if app is None:
        return None
    prim = QGuiApplication.primaryScreen()
    out = []
    for s in QGuiApplication.screens():
        g = s.geometry()
        out.append(Screen(name=s.name() or "", manufacturer=s.manufacturer() or "",
                          model=s.model() or "", serial=s.serialNumber() or "",
                          x=g.x(), y=g.y(), width=g.width(), height=g.height(),
                          dpr=float(s.devicePixelRatio()),
                          refresh=float(s.refreshRate()), primary=(s is prim)))
    return out


def _xrandr_screens():
    try:
        out = subprocess.run(["xrandr", "--listmonitors"], timeout=5,
                             capture_output=True, text=True).stdout
    except Exception:
        return []
    res = []
    for i, ln in enumerate(out.splitlines()[1:]):
        m = re.search(r"(\d+)/\d+x(\d+)/\d+\+(-?\d+)\+(-?\d+)\s+(\S+)", ln)
        if m:
            w, h, x, y, name = m.groups()
            res.append(Screen(name=name, x=int(x), y=int(y),
                              width=int(w), height=int(h),
                              primary="*" in ln.split(":")[0]))
    return res


def _macos_screens():
    try:
        out = subprocess.run(
            ["system_profiler", "SPDisplaysDataType"], timeout=10,
            capture_output=True, text=True).stdout
    except Exception:
        return []
    res, name, main = [], None, False
    for ln in out.splitlines():
        s = ln.strip()
        if s.endswith(":") and not s.startswith(("Resolution", "Display Type",
                                                 "Main Display", "Mirror")):
            name, main = s[:-1], False
        m = re.search(r"Resolution:\s*(\d+)\s*x\s*(\d+)", s)
        if m and name:
            res.append(Screen(name=name, model=name,
                              width=int(m.group(1)), height=int(m.group(2)),
                              primary=main))
        if s.startswith("Main Display: Yes") and res:
            res[-1] = Screen(**{**res[-1].__dict__, "primary": True})
    return res


def screens() -> list[Screen]:
    """Every screen, Qt first because Qt is what will own the window."""
    qt = _qt_screens()
    if qt:
        return qt
    if platform.system() == "Darwin":
        mac = _macos_screens()
        if mac:
            return mac
    return _xrandr_screens()


def find(spec, pool=None) -> Screen | None:
    """Resolve a saved assignment - a name, a key, or an index - to a screen.

    Name first, then the manufacturer/model/serial key, then an index, and
    only then give up. An index is accepted because that is what the existing
    conf files store (`PROJ_DISPLAY=1`), and refusing to read them would make
    importing a conf a lie."""
    pool = screens() if pool is None else pool
    if not pool or spec in (None, ""):
        return None
    s = str(spec).strip()
    for sc in pool:
        if sc.name and sc.name.lower() == s.lower():
            return sc
    for sc in pool:
        if sc.key and sc.key.lower() == s.lower():
            return sc
    try:
        i = int(s)
    except ValueError:
        return None
    return pool[i] if 0 <= i < len(pool) else None


def others(exclude, pool=None) -> list[Screen]:
    pool = screens() if pool is None else pool
    names = {getattr(e, "name", e) for e in (exclude or [])}
    return [s for s in pool if s.name not in names]


def mirrored(pool=None) -> list[tuple[Screen, Screen]]:
    """Pairs that occupy the same rectangle - i.e. are showing the same thing.

    Worth naming out loud: a mirrored projector takes the desktop's layout,
    so a fullscreen window lands on both, and nothing downstream can notice.
    Qt's names still distinguish them, which is the whole reason for binding
    by name."""
    pool = screens() if pool is None else pool
    out = []
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            if (a.x, a.y, a.width, a.height) == (b.x, b.y, b.width, b.height):
                out.append((a, b))
    return out


# --------------------------------------------------------------------------
#  trust, then verify
# --------------------------------------------------------------------------
def verify_placement(window, want: Screen, spec=None) -> list[str]:
    """Did the window actually land where we asked, at the size we need?

    Rule 6: the output screen is verified, not requested. Two different things
    are checked and both are silent-wrong failures:

      * the window is on another screen - Wayland may refuse placement, a
        compositor may have its own opinion, a hotplug may have moved it;
      * the surface is not the size the projector field was measured at -
        a desktop at 125% makes a 1920x1080 projector report 1536x864, the
        projection is resampled down and back up, and every residual still
        reads green while the geometry is out by 1.25x.
    """
    msgs = []
    try:
        got = window.screen()
        got_name = got.name() if got is not None else ""
    except Exception:
        got_name = ""
    if want and got_name and got_name != want.name:
        msgs.append(f"asked for '{want.name}', the window is on '{got_name}'")
    if spec:
        try:
            dpr = float(window.devicePixelRatio())
            pw = int(round(window.width() * dpr))
            ph = int(round(window.height() * dpr))
        except Exception:
            return msgs
        want_w, want_h = int(spec["proj_w"]), int(spec["proj_h"])
        if (pw, ph) != (want_w, want_h):
            msgs.append(
                f"the projection was measured on a {want_w}x{want_h} frame, "
                f"this surface is {pw}x{ph}. Scaling it would move every "
                f"millimetre without changing any residual. Set the display "
                f"to 100% scaling, or re-measure.")
    return msgs
