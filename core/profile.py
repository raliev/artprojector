#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A canvas: everything the model needs to know about one physical canvas.

This is `canvas-16x20.conf` turned into an object, and it keeps the conf's
most important property - it is a *witness statement*, not a settings bag.
Every value that cannot be verified by any residual anywhere carries its
provenance (`typed` / `measured` / `inherited` / `assumed`), because the
whole point of this project is that those values are wrong in silence.

The three that matter, from the README:

  print_size   a uniform print scale is absorbed EXACTLY by the homography.
               No residual, anywhere, downstream, can notice it. It therefore
               has NO DEFAULT: a profile without it is incomplete and the UI
               must refuse to calibrate.
  anchor       nothing in the frame marks the canvas edge, so a board mounted
               a centimetre in reads perfect and is a centimetre out.
  thickness    the ink sits above the canvas; a camera at an angle sees that
               as millimetres sideways.

`activate()` is the one place in the entire program that writes the geometry
globals in `artprojector`. See core/__init__.py.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

try:                                   # 3.11+
    import tomllib
except ModuleNotFoundError:            # pragma: no cover
    tomllib = None

import artprojector as ap
import gridtarget as gt

MM_PER_IN = 25.4

# Provenance tags. Rule 1 of the design: nothing runs on a default for an
# unverifiable parameter, and the tag is displayed beside the result.
TYPED = "typed"            # the human entered it
MEASURED = "measured"      # the human measured a physical object and entered it
INHERITED = "inherited"    # adopted from a saved .npz
ASSUMED = "assumed"        # nobody has ever checked this
UNSET = "unset"            # and it is not allowed to run


def home() -> Path:
    """Where canvases and files live. The project directory, unless told."""
    env = os.environ.get("ARTPROJECTOR_HOME")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def canvases_dir() -> Path:
    return home() / "canvases"


# --------------------------------------------------------------------------
#  print size
# --------------------------------------------------------------------------
def parse_print_size(spec):
    """'11.5x15.333' | '292x389mm' | '11.5x15.33in' -> (w_mm, h_mm).

    Same grammar as `artprojector.set_print_size`, deliberately: the string in
    a profile is the string you would have typed on the command line, so the
    two can never drift and `export_sh` is a copy."""
    s = str(spec).strip().lower().replace('"', "in").replace("''", "in")
    unit = MM_PER_IN
    if s.endswith("mm"):
        s, unit = s[:-2].strip(), 1.0
    elif s.endswith("in"):
        s = s[:-2].strip()
    parts = re.split(r"[x,*]", s)
    if len(parts) != 2:
        raise ValueError(f"print size {spec!r}: expected WxH, e.g. 11.5x15.33")
    return tuple(float(p) * unit for p in parts)


# --------------------------------------------------------------------------
#  the canvas
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Canvas:
    name: str                                 # slug, and the file name
    title: str = ""                           # what the painter calls it

    # --- the facts that cannot be measured by the software ---------------
    canvas_w_in: float = 12.0
    canvas_h_in: float = 16.0
    board: str = "12x16"                      # the SHEET on the wall
    board_rev: str = "auto"
    print_size: str | None = None             # REQUIRED. No default. Ever.
    anchor_x_mm: float = 0.0
    anchor_y_mm: float = 0.0
    thickness_mm: float = 0.0

    # --- hardware --------------------------------------------------------
    cam: int = 0
    outputs: tuple = ()                       # (OutputSlot, ...), see below

    # --- files, relative to home() ---------------------------------------
    field_file: str = "field.npz"
    projfield_file: str = "projfield.npz"
    overlay_adjust_file: str = "field_adjust.npz"
    proj_adjust_file: str = "projfield_adjust.npz"
    template_file: str = "check.png"
    ref: str = ""                             # last reference used

    provenance: dict = field(default_factory=dict)

    # -- derived -----------------------------------------------------------
    @property
    def canvas_w_mm(self) -> float:
        return self.canvas_w_in * MM_PER_IN

    @property
    def canvas_h_mm(self) -> float:
        return self.canvas_h_in * MM_PER_IN

    def why(self, key: str) -> str:
        """Provenance of one value, defaulting honestly rather than kindly."""
        if key in self.provenance:
            return self.provenance[key]
        if key == "print_size":
            return UNSET if not self.print_size else TYPED
        if key in ("anchor_x_mm", "anchor_y_mm", "thickness_mm"):
            return ASSUMED
        return TYPED

    @property
    def print_scale(self):
        """(sx, sy): printed size / nominal size. (1, 1) only if asserted.

        None when the size has not been measured OR cannot be read. Half a
        measurement is not a measurement, and a half-typed one - the state
        this is in for most of the keystrokes it takes to enter - must not
        raise out of a property that everything else calls."""
        sh = self.sheet_mm
        if sh is None:
            return None
        try:
            cols, rows = gt.board_spec(self.board)
        except Exception:
            return None
        return sh[0] / (cols * gt.CELL_MM), sh[1] / (rows * gt.CELL_MM)

    @property
    def cell_mm(self):
        """What one printed cell actually measures. The falsifiable number."""
        s = self.print_scale
        return None if s is None else (gt.CELL_MM * s[0], gt.CELL_MM * s[1])

    @property
    def sheet_mm(self):
        """The printed sheet's size in mm, as measured. None if unreadable."""
        if not self.print_size:
            return None
        try:
            return parse_print_size(self.print_size)
        except (ValueError, TypeError):
            return None

    def blockers(self):
        """Why this canvas may not be calibrated yet. Empty = good to go."""
        out = []
        if not self.print_size:
            out.append(
                "The printed sheet has not been measured. A print scaled by "
                "4% is the normal case, and no residual anywhere can ever "
                "notice it - so this is required, not optional.")
        elif self.sheet_mm is None:
            out.append(
                f"'{self.print_size}' is not a size I can read. Two numbers: "
                f"11.5x15.333 (inches), or 292x389mm.")
        try:
            gt.board_spec(self.board)
        except Exception:
            out.append(f"'{self.board}' is not a board gridtarget knows.")
        sh = self.sheet_mm
        if sh and (sh[0] > self.canvas_w_mm + 1.0 or sh[1] > self.canvas_h_mm + 1.0):
            out.append(
                f"The sheet ({sh[0]:.0f}x{sh[1]:.0f} mm) is bigger than the "
                f"canvas ({self.canvas_w_mm:.0f}x{self.canvas_h_mm:.0f} mm). "
                f"That is allowed - the overhanging cells are used too - but "
                f"check you did not name the canvas as the board.")
        return out

    # -- paths -------------------------------------------------------------
    def path(self, which: str) -> Path:
        return home() / getattr(self, f"{which}_file")

    @property
    def field_path(self) -> Path:
        return self.path("field")

    @property
    def projfield_path(self) -> Path:
        return self.path("projfield")

    @property
    def template_path(self) -> Path:
        return self.path("template")

    @property
    def toml_path(self) -> Path:
        return canvases_dir() / f"{self.name}.toml"

    def replace(self, **kw) -> "Canvas":
        return replace(self, **kw)

    # -- persistence -------------------------------------------------------
    def save(self):
        canvases_dir().mkdir(parents=True, exist_ok=True)
        self.toml_path.write_text(self.to_toml(), encoding="utf-8")
        return self.toml_path

    def to_toml(self) -> str:
        def q(v):
            if isinstance(v, bool):
                return "true" if v else "false"
            if isinstance(v, (int, float)):
                return repr(v)
            return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'

        L = [f"# artprojector canvas: {self.title or self.name}",
             "#",
             "# This file is a witness statement, not a settings bag. Values",
             "# tagged 'assumed' below have never been checked by anyone and",
             "# cannot be checked by the software - see [provenance].",
             "",
             f"name = {q(self.name)}",
             f"title = {q(self.title)}",
             "",
             "# The canvas you paint on.",
             f"canvas_w_in = {self.canvas_w_in!r}",
             f"canvas_h_in = {self.canvas_h_in!r}",
             "",
             "# The printed sheet taped flush to its BOTTOM-RIGHT corner.",
             "# print_size is that sheet AS MEASURED across its outer border",
             "# lines. There is no sane default for it.",
             f"board = {q(self.board)}",
             f"board_rev = {q(self.board_rev)}",
             f"print_size = {q(self.print_size) if self.print_size else '\"\"'}",
             "",
             "# mm from the canvas edges to the board's printed border.",
             f"anchor_x_mm = {self.anchor_x_mm!r}",
             f"anchor_y_mm = {self.anchor_y_mm!r}",
             "# mm the sheet sits above the canvas (paper, tape, card).",
             f"thickness_mm = {self.thickness_mm!r}",
             "",
             f"cam = {self.cam!r}",
             f"ref = {q(self.ref)}",
             "",
             "# Files, relative to the artprojector directory. These are the",
             "# same .npz files the shell scripts read and write.",
             f"field_file = {q(self.field_file)}",
             f"projfield_file = {q(self.projfield_file)}",
             f"overlay_adjust_file = {q(self.overlay_adjust_file)}",
             f"proj_adjust_file = {q(self.proj_adjust_file)}",
             f"template_file = {q(self.template_file)}",
             ""]
        if self.outputs:
            for o in self.outputs:
                L += ["[[outputs]]",
                      f"role = {q(o.role)}",
                      f"screen = {q(o.screen)}",
                      f"width = {o.width!r}",
                      f"height = {o.height!r}",
                      ""]
        L += ["[provenance]"]
        for k in ("canvas_w_in", "canvas_h_in", "board", "print_size",
                  "anchor_x_mm", "anchor_y_mm", "thickness_mm"):
            L.append(f"{k} = {q(self.why(k))}")
        L.append("")
        return "\n".join(L)

    # -- the escape hatch --------------------------------------------------
    def export_sh(self) -> str:
        """The `canvas-*.conf` this canvas is equivalent to, verbatim.

        Rule 7 of the design: the CLI remains the ground truth. This is how
        you get back out of the GUI, and it is also how the GUI proves it is
        doing what it says."""
        return "\n".join([
            f"# Generated by artprojector studio from canvases/{self.name}.toml",
            f"# {self.title or self.name}",
            "#",
            "# The board is ALWAYS mounted flush with the BOTTOM-RIGHT corner",
            "# of the canvas. That corner is the origin of the whole model.",
            "",
            f"BOARD={self.board}",
            f"PRINT_SIZE={self.print_size or '### NOT MEASURED - refusing ###'}",
            "",
            f'CANVAS="--canvas-w-in {self.canvas_w_in:g} '
            f'--canvas-h-in {self.canvas_h_in:g}"',
            f'ANCHOR="--grid-anchor-x {self.anchor_x_mm:g} '
            f'--grid-anchor-y {self.anchor_y_mm:g}"',
            f'THICKNESS="--thickness {self.thickness_mm:g}"',
            "",
            f"FIELD={self.field_file}",
            f"PROJFIELD={self.projfield_file}",
            f"OVERLAY_ADJUST={self.overlay_adjust_file}",
            f"PROJADJUST={self.proj_adjust_file}",
            f"REF={self.template_file}",
            "",
            f"CAM={self.cam}",
            f"PROJ_DISPLAY={self.output_screen('projector') or 1}",
            "CTL_DISPLAY=0",
            ""])

    def output_screen(self, role):
        for o in self.outputs:
            if o.role == role:
                return o.screen
        return None


@dataclass(frozen=True)
class OutputSlot:
    """One display, and what it is being used for.

    A role, not a device: the same physical screen can be the projector on
    one canvas and the easel monitor on another, and there may be none, one
    or two of them. Bound by NAME, never by position - a mirrored pair
    reports the same position and then no coordinate can tell them apart."""
    role: str = "projector"          # projector | easel | control
    screen: str = ""                 # QScreen.name(), e.g. "DP-2", "HDMI-A-1"
    width: int = 0                   # what it was when calibrated
    height: int = 0


ROLES = ("projector", "easel", "control")
ROLE_LABEL = {"projector": "Projector — light on the canvas",
              "easel": "Easel monitor — a window onto the canvas",
              "control": "Control — the app itself"}


# --------------------------------------------------------------------------
#  reading
# --------------------------------------------------------------------------
def load(path) -> Canvas:
    path = Path(path)
    if tomllib is None:                        # pragma: no cover
        raise RuntimeError("python 3.11+ required for tomllib")
    d = tomllib.loads(path.read_text(encoding="utf-8"))
    outs = tuple(OutputSlot(role=o.get("role", "projector"),
                            screen=o.get("screen", ""),
                            width=int(o.get("width", 0)),
                            height=int(o.get("height", 0)))
                 for o in d.get("outputs", []))
    known = {f.name for f in Canvas.__dataclass_fields__.values()}
    kw = {k: v for k, v in d.items() if k in known and k not in
          ("outputs", "provenance")}
    kw["outputs"] = outs
    kw["provenance"] = dict(d.get("provenance", {}))
    kw.setdefault("name", path.stem)
    if not kw.get("print_size"):
        kw["print_size"] = None
    return Canvas(**kw)


def all_canvases():
    d = canvases_dir()
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.toml")):
        try:
            out.append(load(p))
        except Exception as e:                 # a broken profile must be visible
            print(f"[canvas] {p.name}: {e}")
    return out


def last_opened() -> str:
    """Which canvas was open last. One line, so it cannot become a format."""
    f = canvases_dir() / ".last"
    try:
        return f.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def set_last_opened(name: str):
    try:
        canvases_dir().mkdir(parents=True, exist_ok=True)
        (canvases_dir() / ".last").write_text(str(name), encoding="utf-8")
    except OSError:
        pass


def slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(title).strip().lower()).strip("-")
    return s or "canvas"


# --------------------------------------------------------------------------
#  importing an existing canvas-*.conf
# --------------------------------------------------------------------------
_CONF_RE = re.compile(r'^\s*([A-Z_]+)\s*=\s*(.*?)\s*$')


def import_conf(path) -> Canvas:
    """Read one of the existing `canvas-*.conf` files.

    These are the thing being replaced, and their contents are hard-won: the
    measured print size in particular. Importing rather than re-asking is the
    difference between the app being adopted and being abandoned on its first
    screen."""
    path = Path(path)
    env = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.lstrip().startswith("#"):
            continue
        m = _CONF_RE.match(ln)
        if m:
            k, v = m.group(1), m.group(2)
            if v[:1] in "\"'" and v[-1:] == v[:1]:
                v = v[1:-1]
            else:
                # `FIELD=field-16x20.npz   # camera field: ...` - shell keeps
                # the comment out of the value, and so must we.
                v = v.split("#", 1)[0].strip()
            env[k] = v

    def flag(blob, name, cast=float, default=0.0):
        m = re.search(rf"{name}\s+(-?[\d.]+)", blob or "")
        return cast(m.group(1)) if m else default

    canvas = env.get("CANVAS", "")
    name = path.stem.replace("canvas-", "").replace(".conf", "")
    c = Canvas(
        name=slug(name),
        title=name,
        canvas_w_in=flag(canvas, "--canvas-w-in", float, 12.0),
        canvas_h_in=flag(canvas, "--canvas-h-in", float, 16.0),
        board=env.get("BOARD", "12x16"),
        print_size=env.get("PRINT_SIZE") or None,
        anchor_x_mm=flag(env.get("ANCHOR", ""), "--grid-anchor-x", float, 0.0),
        anchor_y_mm=flag(env.get("ANCHOR", ""), "--grid-anchor-y", float, 0.0),
        thickness_mm=flag(env.get("THICKNESS", ""), "--thickness", float, 0.0),
        cam=int(env.get("CAM", 0) or 0),
        field_file=env.get("FIELD", "field.npz"),
        projfield_file=env.get("PROJFIELD", "projfield.npz"),
        overlay_adjust_file=env.get("OVERLAY_ADJUST", "field_adjust.npz"),
        proj_adjust_file=env.get("PROJADJUST", "projfield_adjust.npz"),
        template_file=env.get("REF", "check.png"),
        provenance={"print_size": MEASURED if env.get("PRINT_SIZE") else UNSET,
                    "anchor_x_mm": ASSUMED, "anchor_y_mm": ASSUMED,
                    "thickness_mm": ASSUMED,
                    "canvas_w_in": TYPED, "canvas_h_in": TYPED,
                    "board": TYPED},
    )
    screen = env.get("PROJ_DISPLAY")
    if screen:
        c = c.replace(outputs=(OutputSlot(role="projector", screen=str(screen)),))
    return c


def discover_confs():
    return sorted(home().glob("canvas-*.conf"))


# --------------------------------------------------------------------------
#  THE choke point
# --------------------------------------------------------------------------
ACTIVE: Canvas | None = None


def activate(c: Canvas):
    """Push a canvas into `artprojector`'s module globals. The ONLY place.

    The geometry model in this project is process-global (21 `global`
    statements in artprojector.py, and both field loaders write `ap.*` as a
    side effect of reading a file). Rather than rewrite that, the GUI keeps
    exactly one canvas active and funnels every change through here, so there
    is one line to read when the millimetres go wrong.

    Returns the canvas, so `c = activate(c)` reads as the assertion it is."""
    global ACTIVE
    if c.print_size is None:
        raise ValueError(
            f"canvas '{c.name}' has no measured print size; refusing to build "
            f"a geometry model from a guess")
    ap.use_grid_target(c.board)
    ap.TARGET_EXPLICIT = True
    if str(c.board_rev).strip().lower() != "auto":
        ap.set_board_rev(int(c.board_rev))
        ap.BOARD_REV_EXPLICIT = True
    else:
        ap.set_board_rev("auto")
    ap.GRID_ANCHOR_X_MM = float(c.anchor_x_mm)
    ap.GRID_ANCHOR_Y_MM = float(c.anchor_y_mm)
    ap.GRID_ANCHOR_EXPLICIT = True
    ap.set_print_size(c.print_size)
    ap.GRID_PRINT_EXPLICIT = True
    ap.CANVAS_W, ap.CANVAS_H = c.canvas_w_mm, c.canvas_h_mm
    ap.CANVAS_EXPLICIT = True
    ap.TARGET_THICKNESS_MM = float(c.thickness_mm)
    ap.THICKNESS_EXPLICIT = True
    ACTIVE = c
    return c


def assert_active(c: Canvas):
    """Guard for anything that reads the globals (canvas_quad_mm, image_to_mm,
    canvas_test_image, ...). A silent mismatch here is exactly the class of
    bug this whole project is about."""
    if ACTIVE is None or ACTIVE.name != c.name:
        raise RuntimeError(
            f"canvas '{c.name}' is not the active geometry model "
            f"(active: {ACTIVE.name if ACTIVE else 'none'}). "
            f"Call core.profile.activate() first.")
