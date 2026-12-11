# artprojector studio — design

A desktop application that replaces the `canvas-*.sh` scripts: one window that
owns the camera, the projector or the easel monitor, every canvas profile, the
calibration and the references — and that is honest about what it does not know.

This document is the design, not the implementation plan alone. It was written
from three passes over the existing tool: a painter's pass (what a session at
the easel actually looks like), an adversarial pass (what a GUI structurally
destroys), and an architecture pass (what the code can and cannot be made to
do). Where those three disagreed, the disagreement is recorded and resolved in
the open, because the resolutions are the interesting part.

---

## 0. The two sentences

**The app's job is to answer two questions and never confuse them:**
*where is the canvas?* and *what should be on it?*

Everything geometric — board, print scale, anchor, thickness, camera field,
projector field, the nudges — answers the first. Everything pictorial —
reference, posterize level, contours, opacity, invert — answers the second.
The current tool has three adjustment files precisely because these are
different questions; the README spends a page defending that. The app does not
explain the distinction, it *embodies* it: the two questions live in different
rooms, and no control appears in both.

---

## 1. What is wrong with what exists

Nothing is wrong with the engine. `synthtest.py` says 0.04 mm where the camera
is looking; the line snap, the lens fit, the field model and the projector
field are the hard part and they work. What is wrong is everything around them:

- **Seven commands, four `.npz` files, one `.conf`, per canvas.** Each canvas
  size means another copy of the script set.
- **The dependency graph lives in shell comments.** `projfield` depends on
  `field` depends on (camera pose, board, print size, anchor, thickness).
  Moving the camera invalidates both. Moving the projector invalidates one.
  Reprinting the sheet invalidates everything including `check-16x20.png`.
  *Nothing in the code knows this.* It is written in prose at the top of four
  scripts and enforced by memory.
- **The camera is reopened between steps.** `calibrate` exits, `overlay`
  reopens the device — six attempts, "sometimes does not stream on the first
  open". The README's warning *"the camera must not move between calibrate and
  overlay"* exists because of a process boundary that does not need to exist.
- **Two files with identical keys mean opposite things.** `field-*.npz` is
  canvas mm → camera px; `projfield-*.npz` is canvas mm → projector px. Handing
  one tool the other's file used to draw nonsense in silence; it now raises, but
  only because somebody noticed.
- **Nothing is runnable from the easel.** Every control is a keystroke on a
  keyboard two metres away from where the painter is standing with a wet brush.

And one thing that is right and must survive: **the scripts are falsifiable.**
Every command line is visible, every parameter is typed, and when something is
wrong you can reproduce it in a terminal in ten seconds. A GUI that cannot be
falsified this way is worse than the scripts no matter how pretty it is.

---

## 2. The one idea: canvas-millimetre space

There is exactly one coordinate system in this application: **millimetres on
the canvas, origin at the bottom-right corner, as the printed board defines
it.** Everything else is a *view* of that space:

| view | the map | who provides it |
|---|---|---|
| what the camera sees | canvas mm → camera px | `field.npz` |
| what the projector lights | canvas mm → projector px | `projfield.npz` |
| what the easel monitor shows | canvas mm → monitor px | measured screen scale (no calibration) |
| what the main window shows | canvas mm → widget px | zoom/pan |
| where the reference sits | image px → canvas mm | the placement |

The user never picks a field file. **The user picks a view, and the view knows
its map.** This is not a convenience; it is the structural fix for the one
confusion the README spends a whole section on. You cannot hand the projector a
camera field if the only thing you can select is "the projector".

### The canvas diagram

One small picture, ~220 px tall, is present in **every room** of the app. It is
the canvas-millimetre space drawn to scale, and every geometric fact in the
application is a statement about it:

```
   ┌──────────────────────────────────────────┐  16 × 20 in canvas
   │░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│
   │░░░░░░░░░░░░░░ not measured ░░░░░░░░░░░░░░│  ← hatched: extrapolated
   │░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░│     45 % of this canvas
   │░░░░░░┌────────────────────────────┐░░░░░░│
   │░░░░░░│                            │░░░░░░│
   │░░░░░░│      12 × 16 sheet         │░░░░░░│  ← the printed board,
   │░░░░░░│      measured 11.5×15.333  │░░░░░░│     flush bottom-right
   │░░░░░░│  ╭──────── camera ─────╮   │░░░░░░│  ← what the camera sees
   │░░░░░░│  ╰─────────────────────╯   │░░░░░░│
   │░░░░░░└────────────────────────────┘░░░░░░│
   └──────────────────────────────────────────┘
      ▒▒▒ projector footprint, 112 % of canvas ▒▒▒
```

It carries, simultaneously and always: the canvas rectangle; the printed sheet
inside it (or overhanging it); the hull of the markers actually measured plus
the extrapolation margin, with everything outside it **hatched**; the camera's
field of view; the projector footprint and its overshoot; and where the current
reference lands.

The critic's demand was *"the unmeasured region is drawn, not reported"* — a
percentage in a status bar is the number most likely to be large and least
likely to be read. The painter's demand was *"show me the shape, never the
number"*. The canvas diagram is both, and it also happens to be the clearest
possible explanation of the thing you actually do: **a 12×16 sheet calibrating
a 16×20 canvas.** You see the small rectangle in the big one. Nothing needs
saying.

---

## 3. Vocabulary

The words the UI uses, and the words it never uses.

| the app says | which means | the app never says |
|---|---|---|
| **Canvas** | a physical canvas you paint on: size, the board on it, the camera aimed at it | profile, project, document |
| **Board** | the printed ArUco sheet taped to it, *measured* | target, fiducial, marker set |
| **Camera view** | canvas mm → camera px | field, homography, TPS |
| **Projection** | canvas mm → projector px | projfield, `H_mm_to_proj` |
| **Nudge** | a hand adjustment, always named with what it moves | adjust, `*_adjust.npz` |
| **Reference stack** | the pictures for this session, in two axes | ref folder |
| **Check** | a physical act with a date | verify, validate, test |

Three nudges exist and keep three names, because they answer three questions:
**Move the projection** (the mapping is wrong), **Place the picture in the
projection**, **Place the picture in the camera view**. Unify them into
"Placement" and you destroy the only thing that answers *"is the mapping wrong
or is the picture wrong?"*

---

## 4. Three sessions

### (a) Projector, 16×20, three hours

**0:00** Open the app. One screen, canvases as cards with a thumbnail of the
last camera view. Tap **16×20 — Metro**. No file dialog, no wizard.

**0:10** The card reads *"Projection checked 2 days ago — ruler, by you."* Tap
**Check**. The projector throws a white rectangle the exact size of the canvas
and a 50 mm grid. The painter looks at the *canvas*, not the screen: the lit
edge sits on the canvas edge. One button, thumb-sized: **Yes, that's it.** If
it had not, the nudge arrows and the four-corner mode are right there — used
twice a year.

**0:30** The reference stack for this session is already built: photo, squint,
4-level posterize, contour line art. Pick contours, invert (white on black —
the canvas stays nearly dark and the eyes survive), dim to 40 %, trace. Twenty-
five minutes.

**0:55** Projection **off**. Completely off: you cannot judge a colour with a
projector lighting the canvas, and an app that does not understand this is
useless after the first hour. The easel monitor switches to the reference,
large, beside a mirrored live view of the canvas.

**1:00–3:30** Painting. Twice an hour, one key on the keyboard lying beside
the easel: the projection flashes
the contours for two seconds, the painter sees that a shoulder has crept 15 mm,
taps again, dark. *That flash — under three seconds, no mouse, no UI — is the
feature this app is remembered for.*

### (b) No projector: a monitor beside the easel

The second display stands to the right of the easel at eye height, showing the
live camera view of the canvas with the reference laid into it, in **corrected
proportions** — not the trapezoid the camera sees. The painter draws by eye,
glances right, draws.

The monitor is not interactive. Full-bleed, no chrome, no HUD, one small status
dot in a corner. All controls are on the keyboard — the one on the laptop
behind, or a second one lying on the taboret.

Multiply and overlay modes matter enormously here: you must see the paint
already on the canvas *through* the reference. Once the canvas is dark, multiply
dies and overlay must take over. The app does that on one slider labelled
**Reference strength** — and names the blend it chose, in the control window,
where it can be overridden. (Auto is allowed only when it is visible and
reversible.)

### (c) The canvas came off the easel yesterday

This must be ninety seconds or the app is a toy. Two paths, neither of which
involves reprinting or re-taping anything:

1. **Project the rectangle.** The projection is bound to the *canvas*, not the
   camera, so it is still valid. Slide the canvas on the easel until the lit
   edge is flush. Physical, obvious, no screen.
2. **Re-register by the painting.** The app kept yesterday's camera view. It
   compares today's live frame and says *"canvas is 6 mm left, 2° rotated"* —
   and offers to absorb it instead of making you move anything.

**Re-seating is a first-class operation with its own button**, not a special
case of calibration. Being sent back through a full calibration to put a canvas
back on an easel is the single most likely reason this app gets abandoned.

---

## 5. The shape of the app

Five rooms, not a wizard. **Every step is independently runnable in any order,
and the app states what that makes stale.** The user is the person who wrote
the 0.05 mm line snap; he will want step 3 without step 1 (the projector moved,
the camera did not), and a modal wizard is the wrong shape for a dependency
graph.

```
┌─ artprojector studio ───────────────────────────────────────────────┐
│  CANVASES │ SET UP │ CHECK │ PAINT │ REFERENCES          ● 16×20    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   [ the room ]                                  ┌─────────────────┐ │
│                                                 │  canvas diagram │ │
│                                                 │   (always here) │ │
│                                                 └─────────────────┘ │
│                                                 what is stale:      │
│                                                   • projection      │
├─────────────────────────────────────────────────────────────────────┤
│ cam 0 · 1920×1080 · 28 fps │ out: DP-2 projector │ ⌨ last command ▾ │
└─────────────────────────────────────────────────────────────────────┘
```

The status bar is permanent and names the three things that are easy to get
wrong without noticing: which camera, which output and in which role, and
**the last command line the app ran** — copy-pasteable, one click. The moment
the GUI does something the user disagrees with, he must be able to reproduce it
in a terminal within ten seconds, or he goes back to the scripts. Which, note,
still work. Which is why they must keep working.

---

## 6. CANVASES — the home room and the staleness graph

Cards, one per canvas. Each card carries the canvas diagram as its thumbnail,
and a dependency graph with real timestamps:

```
┌─ 16 × 20 — Metro ────────────────────────────────────┐
│  ┌────────────┐   board      12×16 sheet, measured   │
│  │ ░░░░░░░░░░ │              11.5 × 15.333 in ✎      │
│  │ ░┌──────┐░ │              ↓                       │
│  │ ░│▒▒▒▒▒▒│░ │   camera     measured 11 Dec 16:43   │
│  │ ░└──────┘░ │              ↓          holdout 0.09 │
│  └────────────┘   projection measured 11 Dec 16:44   │
│                              checked 9 Dec, ruler    │
│  45 % of this canvas is not measured                 │
│                                                      │
│  anchor 0/0 mm — assumed flush, never measured       │
│  thickness 0 mm — assumed, never measured            │
│                                       [ open ]       │
└──────────────────────────────────────────────────────┘
```

The graph is the point. It is the knowledge currently stored in shell-script
header comments, made executable: touch the board and everything below goes
amber; move the projector and only *projection* goes amber; move the camera and
both do. **Amber is never cleared by the app — only by redoing the step.**

Note what is on the card and will not come off it: the two numbers nothing can
ever measure. *Anchor, assumed flush, never measured. Thickness, assumed, never
measured.* These are permanently displayed with their provenance, in the same
view as the result they silently corrupt, because the only two UI constructs
that still work at month six are **a required input with no default** and **a
number rendered next to the thing it contradicts.** A tooltip is read once. An
info icon is read never.

---

## 7. SET UP

Three panels, each independently runnable, each stating what it invalidates.

### 7.1 The facts about the canvas

This panel is the `canvas-16x20.conf` witness statement turned into a form —
and it keeps being a witness statement.

```
  The canvas          16 × 20 in            [ 16 ] × [ 20 ]
  The sheet on it     12 × 16 board, rev 2  ▾
  Measured across its printed border lines:
                      [ 11.5 ] × [ 15.333 ] in     ⚠ required
                      → your cells are 24.33 mm, nominal 25.4, −4.2 %
                      → put a ruler on the board's 100 mm bar.
                        Does it read 100 mm?   ( yes ) ( no, it reads [    ] )

  Mounted flush to the bottom-right corner?   ( yes ) ( no — gaps: ... )
  The sheet sits above the canvas by          [ 0.0 ] mm  (paper + tape + card)
```

**`print_size` has no default.** This is non-negotiable and it is the single
most important rule in the document. A GUI's reflex is to default it to the
nominal board size, because that is what every GUI does — and the README is
explicit that a uniform print scale is absorbed *exactly* by the homography, so
no residual anywhere, ever, downstream, can detect it. A default here ships the
one value that is silently wrong in the normal case and that nothing can catch.
The CLI at least made you type it.

What the panel adds over the conf is the **consequence**, rendered in physical
units: *your cells are 24.33 mm*. A number the user can falsify with an object
from a drawer is the only honest display of an unverifiable parameter.

Anchor and thickness are asked here with pictures, not fields. "Not flush" draws
the two gaps and asks for two millimetre measurements. Thickness is a slider
with the yellow canvas-plane outline and the cyan ink outline both live: *slide
until the outline sits on the canvas, not on the paper.*

### 7.2 Camera

The existing `fieldcalib calibrate` window, as a panel, with **every number it
prints kept**. Marker count, span, holdout, the straight-line residual before
and after the lens fit. Nothing is replaced by a word; nothing is hidden behind
a progress bar; the hotkeys survive.

What the GUI adds:

- the canvas diagram filling in live as markers are accumulated — you *watch*
  the hatched region shrink as you move the camera, which is the single best
  possible explanation of why you should back the camera off;
- **holdout as the headline** (`Field.holdout`), because it is the only figure
  here that is not self-congratulatory;
- the previous calibration from history beside the current one, so "is this
  better than yesterday's?" is answerable;
- a live warning when the field's canvas size and the profile's canvas size
  disagree. **This is a safeguard the GUI must rebuild, not inherit:** today
  `load_field` warns about a canvas conflict *only when the user typed
  `--canvas-w-in`*, i.e. the safeguard is keyed on an act of typing. In a GUI
  there is always a widget holding a value, so either the warning fires forever
  and gets trained away, or it never fires and a 114 mm difference is swallowed.
  Redesign: the two canvas sizes are shown side by side, always, and
  disagreement is a blocking state.

### 7.3 Output — projector, easel monitor, or neither

The output is a **role**, chosen per canvas, over whatever screens exist:

| role | the map | needs calibration | what it shows |
|---|---|---|---|
| **Projector** | canvas mm → projector px | yes (`projfield`) | light on the canvas |
| **Easel monitor** | canvas mm → monitor px | no — just the screen's measured px/mm | a window onto the canvas |
| **This window** | canvas mm → widget px | no | fallback, and a train |

Making the role explicit is what structurally kills the `field` / `projfield`
confusion. And the no-second-display case is a **first-class mode, not an
error**: the projector features stay reachable (you can inspect a saved
projection without a projector attached), and anything that would *write* a
calibration is disabled with a stated reason.

Projector calibration is the existing `fieldproj calibrate`, panelised: the
lattice, `n`/`m` for cell size, the marker count to watch while pressing it,
the report in millimetres on the canvas. Plus two things the painter asked for
and the geometry can supply for free:

- **"Stand to the left of this line."** The keystone tells you which side the
  beam comes from. Nobody tells a painter this, and everybody learns it the hard
  way after an hour of tracing in their own shadow.
- **"Your projector's image is mirrored — turn it off in its menu."** A
  mirrored ArUco marker is not a codeword, so rear-projection mode detects
  nothing at all. Zero markers *plus* a lit frame is a diagnosable state, and
  currently it looks identical to "the room is too dark".

---

## 8. CHECK — the honesty room

This room exists because of the one thing this codebase is really about:
**every diagnostic reads green while the millimetres are wrong.** Mounting
offset, print scale, thickness, a stale nudge, the principal point — all of
them leave the snap residual at 0.04 mm and move the error somewhere nothing is
measuring. A status light is a machine for industrialising exactly this.

So the room enforces one definition:

> **"Checked" is an event, not a quality.** It means a human compared the
> model against a physical object on a specific date. Nothing a computation
> says about itself is a check.

Four checks, each a physical act, each logged with a date and who did it:

1. **Ruler on the projected 50 mm grid.** Is a square 50 mm? If not, the
   millimetre itself is wrong and the fix is at the printer.
2. **The lit rectangle on the canvas edge.** Is it flush on all four sides? If
   the grid is 50 mm and the rectangle misses, the canvas is not the size the
   model thinks.
3. **The drawn template on the printed ink.** `gen-template` over the live
   camera, `--adjust none` forced. The drawn markers must sit on the printed
   ones.
4. **The blank strip.** With a 12×16 sheet on a 16×20 canvas there should be
   114 mm of bare canvas down the left and 118 mm along the top. Measure it on
   the wall before believing anything else.

The card's status is **the oldest of the four**, phrased as what it is:
*"Projection checked 2 days ago — ruler."* / *"Camera view never checked."*

Check mode is one click, **forces every nudge to zero, and looks different** —
different window chrome, visibly not working mode. The scripts encode this
today as two files with opposite policy (`-check.sh` forces `--adjust none` and
says why; `-overlay.sh` deliberately keeps the nudge). A GUI with one overlay
view and a remembered nudge ships the `overlay_adjust.npz` disaster as its
default mode of operation: an 8 mm `dy` tuned for an older sheet, reapplied
invisibly, forever.

```
┌─ CHECK — 16 × 20 ───────────────────────────────────────────────────┐
│ ╔═══════════════════════════════════════════════════════════╗       │
│ ║  CHECK MODE — all nudges forced to zero                   ║       │
│ ║  on disk: overlay nudge dx 8.0 dy −2.0 mm (saved 9 Dec)    ║       │
│ ╚═══════════════════════════════════════════════════════════╝       │
│                                                                     │
│   [ live camera, template drawn over it, hatching over the          │
│     extrapolated 45 % ]                                             │
│                                                                     │
│   ruler on the 50 mm grid        checked 9 Dec  ✎ check again       │
│   lit rectangle on canvas edge   checked 9 Dec                      │
│   template on printed ink        LIVE — looking at it now           │
│   blank strip 114 / 118 mm       never checked                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 9. PAINT — the long-dwell room

Three hours are spent here. Two surfaces: the **control surface** (laptop, with
every number) and the **output surface** (projector or easel monitor, with
none).

```
┌─ PAINT ─────────────────────────────────────────────┐   OUTPUT (DP-2)
│  reference stack                                    │  ┌──────────────┐
│    abstraction  photo ─ squint ─ notan ─ 4tone ─ ◉contours          │
│    tone level   ◻◻◼◻  3 of 4                        │  │   only the   │
│                                                     │  │   drawing    │
│  reference strength  ────────●───  (overlay mode)   │  │              │
│  brightness          ──●───────── 35 %              │  │  no HUD      │
│  ◉ invert   ◻ mirror   ◻ fade what I've traced      │  │  no cursor   │
│                                                     │  │  no toast    │
│  ⏻ projection  ON   SPACE flash 2 s   k blank       │  └──────────────┘
│                                                     │
│  [ live camera view, same picture, for when your    │
│    own head is in the beam ]                        │
└─────────────────────────────────────────────────────┘
```

### 9.1 The output surface is sacred

It contains canvas-authored pixels and **nothing else**: no HUD, no cursor, no
focus ring, no tooltip, no "profile saved" toast, no notification from any other
application, no screensaver. This is an enforced invariant, not a discipline: a
frameless top-level window with **zero child widgets and exactly one paint
call**, cursor hidden, desktop notifications suppressed while it is mapped.

A HUD on the output is a HUD painted onto the painting. The two permitted
exceptions are both setup-time and both already right in the current tool: the
big arrow pointing at the corner being nudged (drawn on the canvas, because the
person nudging it is looking across the room at the canvas), and an optional
small level numeral in the corner you will paint last.

### 9.2 The blink

Tap SPACE: the projection shows for two seconds and goes dark. Hold it:
it stays. This is the most-used control in the app and it must work with the
keyboard unreachable and a brush in hand. It answers *"has my shoulder drifted"*
without interrupting anything, and — see 9.4 — it is also a measurement.

A second gesture, equally important: **projection fully off** for colour work.
You cannot judge a colour with a projector on the canvas.

### 9.3 The easel-monitor view

A window onto the canvas, in corrected proportions, reference composited in.
Multiply and overlay modes carry it, auto-selected by canvas darkness and named
where it can be overridden. Mirror flips both the reference *and* the live view
of the painter's own work — the classic error-finder, free because there is a
camera.

### 9.4 Fade what I have already traced (research — M4)

The worst part of projector tracing is not knowing which lines are graphite and
which are light. The delta-layer machinery already in `overlay` is most of the
answer: snapshot, per-channel difference, blur, open, grow. The obstruction is
that the camera sees the projected lines too, so graphite and light are not
separable — **unless the projector is dark at the moment of capture.**

Which it periodically is, because the painter is already asking for the blink.
So: the blink's dark tail is the sampling window. Capture one frame while the
projection is black, difference it against the snapshot taken before tracing
began, and subtract the result from what is projected. Each blink leaves the
projection a little emptier, and when it is empty, the tracing is done.

Honest about the risks: USB camera latency against a projector frame is not
synchronised, auto-exposure will hunt across a blackout, and a 60 Hz single-
frame blackout is almost certainly not enough — this likely needs a ~200 ms
dark window, which is exactly the blink the painter already wants. Locked
exposure is mandatory. **Prototype before promising.** It is the flagship
feature if it works and a footnote if it does not.

### 9.5 When something moves mid-session

The camera is watching anyway. The moment the canvas outline moves more than
~2 mm: **stop projecting**, flash red, offer **Re-lock**. Silently drifting
lines are worse than no lines; the painter would rather the app refuse to
project than lie by 8 mm.

And the distinction that saves an evening: *"the camera moved — the projection
is unaffected, the camera view needs re-aiming"* versus *"the projector moved —
re-measure, one minute."* Those are different sentences and the graph knows
which one applies.

---

## 10. REFERENCES

A session owns a **stack**, not a folder, on two axes — because that is how a
painter thinks:

- **abstraction**: photo → squint → notan → value study → posterized → contours
- **tone level**: dark to light, the `bw/` masks `make_refs.py` already writes

Up/down steps tone, left/right steps abstraction. The flat alphabetical `--ref` folder
is retired as the organising idea (but the folders stay on disk, unchanged,
readable by the scripts).

Filters, in ruthless priority order:

1. **Contour line art with one slider: simple ↔ busy.** Canny thresholds,
   hidden. This is what gets traced.
2. **Squint** — a blur slider. Used constantly, trivial, nobody ships it.
3. **Notan (2-value) and 3-value.**
4. **One tone mask at a time, projected alone.** *Project only shape 3,
   everything else dark; paint it; one key; next.* For posterized painting this is
   the best workflow a projector can offer and almost nothing has it.
   `make_refs.py` already produces exactly these masks.
5. **Mirror**, both the reference and the live view.
6. **Grid / sight-size overlay**, in inches or thirds, for painters who will
   not trace.
7. **Colour sampling**: eyedropper on the reference, beside the colour the
   camera sees at the same canvas millimetre. Offered with the honest caveat
   that it needs a grey-card step — not faked.

Never: sketch effects, "oil painting" filters, style transfer, anything that
invents picture content.

**The filter chain is a list, not a graph.** Pure `ndarray → ndarray` nodes with
a cached tail. No node editor. A plugin API written against one implementation
is always wrong, and there is currently one implementation (`make_refs.py`); the
API gets designed when there are three.

---

## 11. Hands — the keyboard, and nothing else

**Decided: no foot pedal, no phone remote, no gamepad, no voice.** A second
USB keyboard laid on the taboret beside the easel is the whole answer, and it
is a better one: it is already a keyboard, it needs no pairing, no battery, no
app, and no new vocabulary. A second keyboard is just more of the same
keyboard — the window with focus receives both.

Three consequences for the design, and they are not small:

1. **Every function in PAINT must have a single-key binding**, reachable
   without a modifier and without looking. The existing tools already have
   this vocabulary (`a/d/w/s`, `z/x`, `,/.`, `9/0`, `I`, arrows) and it is
   kept verbatim — it is muscle memory that already exists.
2. **Keyboard focus is a feature, not an accident.** The control window keeps
   focus; the output window accepts the same keys and forwards them, so it
   does not matter which one the window manager handed focus to. A keypress
   that goes nowhere because a panel stole focus is the failure mode here, so
   PAINT has no text fields at all.
3. **The physical blanking problem is already solved by the painter.** *"If I
   need the projector gone, I cover it with a sheet of paper. If I need the
   canvas clear and the projector on, same sheet."* So the app does not need a
   hardware blank, a shutter, or an instant-off gesture. `k` blacks the output
   and that is sufficient.

What this removes from §9: the blink is a keypress, not a pedal. What it
removes from §9.4: fade-what-I-traced loses its free sampling window and
becomes a plain research item, demoted accordingly.

### The shape of a start

The whole product, stated as one sequence: **open the app, press one key, go
and paint.** The app opens on the last canvas with the last reference and the
output already configured; one key starts projecting. Anything that stands
between launch and light on canvas is a defect.

---

## 12. What the painter never sees, and the five things they do

Never, in PAINT: `k1`, `k2`, `k3`, principal point, homography, TPS lambda,
extrapolation margin, snap residual, reprojection error, consensus quad, fit
mode, `ink_mm`, `board_rev`, `model_sig`, `DICT_4X4_1000`, marker count, Canny
thresholds, `lat-ppm`, `map-step`, px/mm, keystone in degrees, and above all
**any `.npz` filename**.

All of which remain visible, with their full precision and their hotkeys, in
SET UP and CHECK. This is not a dumbing-down; it is a room boundary. The person
is the same person, the activity is not.

The five things PAINT does show:

1. **"Projection checked 2 days ago — ruler."** An event with a date.
2. **The canvas diagram.** The measured region as a shape, never a percentage.
3. **"Projector detail: fine enough for 1.5 mm lines."** Not dots per
   millimetre.
4. **Which tone level, out of how many.** On the control screen, and
   optionally projected into the corner painted last.
5. **"This placement was nudged by hand on 9 Dec. Keep / Reset."** Loud, every
   session. Measured and hand-fudged must never look the same.

---

## 13. The honesty rules

Seven rules, written as tests. **Build these first and the app around them.
Build the app first and these never ship.**

1. **Nothing runs on a default for an unverifiable parameter.** `print_size`,
   `anchor_x/y`, `thickness`, `canvas_w/h` each carry a provenance tag —
   `typed` / `measured` / `inherited from <file> @ <mtime>` — displayed in the
   same view as the result. *Test: no code path constructs a model from a value
   whose provenance is `default`.*
2. **No status word without a measured quantity.** Every indicator is either a
   number with a unit, or an event with a date, or the literal word
   `unchecked`. The strings "OK", "calibrated" and a bare green tick do not
   appear in the codebase. *Test: grep.*
3. **The unmeasured region is drawn, not reported.** Every preview hatches the
   area outside the markers' hull plus `extrap`. *Test: a 12×16 sheet on a
   16×20 profile hatches ~45 % of the canvas diagram.*
4. **Check mode is one click, forces every nudge to zero, and looks
   different.** *Test: entering check mode with a non-zero nudge on disk
   produces a view byte-identical to `--adjust none`, and the chrome differs.*
5. **The output surface draws canvas pixels only.** *Test: the output widget
   has zero child widgets and exactly one paint call; notifications suppressed
   while mapped.*
6. **The output screen is verified, not requested.** Read the window geometry
   back and compare it to the screen's reported rect; refuse to proceed
   silently on mismatch, on a mirrored pair, or when the physical surface size
   is not exactly the projector size the calibration was made at.
7. **The CLI remains the ground truth.** Every GUI action logs a verbatim,
   copy-pasteable command line, and the existing `canvas-16x20-*.sh` scripts run
   unchanged against the same files after any GUI session. *Test: run the GUI,
   then every script; byte-compare the resulting `.npz` geometry.*

### Resolved disagreements

The three passes conflicted in three places. The resolutions:

- *Painter wants one status light; critic forbids green ticks.* → The light is
  allowed, but it reports **an event with a date**, never a quality. "Checked
  2 days ago — ruler" is a fact; "Calibrated ✓" is a lie waiting to happen.
- *Painter wants auto-chosen blend modes; critic forbids uninspectable auto.*
  → Auto is permitted when the choice is **named where it can be seen and
  overridden in one click**. Auto that cannot be inspected afterwards is a
  downgrade.
- *Painter wants no filenames ever; critic wants file identity always visible.*
  → File identity is permanent in SET UP, CHECK and the command-line echo, and
  absent from PAINT. The room boundary resolves it.

---

## 14. Architecture

### 14.1 The prerequisite: `core/`, and killing the global model

The codebase is already ~70 % headless: everything that computes is a free
function or a small class, and everything entangled lives in **six**
`while True:` loops (`fieldcalib.calibrate` / `overlay`, `fieldproj.calibrate` /
`project`, `artprojector.calibrate_grid` / `overlay`) — about 1,600 lines.

HighGUI is *not* the obstacle. **The obstacle is that the geometric model is
process-global.** Verified: 21 `global` statements in `artprojector.py`, and
`fieldcalib.load_field` / `fieldproj.load_projfield` write
`ap.CANVAS_W`, `ap.GRID_ANCHOR_X_MM`, `ap.GRID_PRINT_SX`, `ap.BOARD_REV` and
friends *as a side effect of reading a file*, each guarded by its own
`_EXPLICIT` / `_FROM_FILE` precedence flag. A GUI holding a 12×16 and a 16×20
canvas open at once — or previewing one field while projecting another — is
broken by construction, and broken in exactly the way this project fears: a
16×20 profile with the 12×16 print scale stuck in it, every residual green.

So M0 is unglamorous and comes first:

```
core/profile.py   CanvasProfile (frozen): canvas_w/h_mm, board, board_rev,
                  print_scale, anchor_xy, thickness, + provenance per field
core/field.py     TPS, Field, fit_field(...), load_field(path) -> (Field, meta)
                  # returns; never mutates anything
core/detect.py    detect_grid_cells, Accumulator, marker/cell models
core/lens.py      undistort, fit_lens, refine_homography
core/camera.py    Camera: open/read/modes/reopen, CAPTURE_MODES
core/projfield.py ProjMap, fit_projector_field, image_projection, canvas_*_image
core/render.py    world_map_raw/rect, cam_map_from_lattice, compose(...),
                  extract_edges, delta_mask, draw_auto_ink
core/display.py   list_screens() -> [ScreenSpec(name, model, serial, geom, dpr)]
core/awake.py     KeepAwake
core/store.py     profiles, paths, map cache
```

`compose()` is the find: the compositor inside `fieldcalib.overlay` (contours /
image / multiply / overlay + the delta `copyTo`) is a pure function of
`(frame, ref, maps, mode, alpha)` wearing a loop as a disguise. Extract it and
both the GUI and the CLI shrink.

Surgery: `CanvasProfile` as a frozen dataclass; every affected function takes
`profile=None` defaulting to a module-level `ACTIVE`; `artprojector.py` keeps
`ACTIVE` and re-exports the old names, so the six CLIs stay byte-compatible; a
thin `load_field_legacy()` preserves the global-mutating behaviour for them.
≈600 lines touched out of 11,400, no behaviour change, and `synthtest.py` is the
guard.

### 14.2 Toolkit: PySide6 + `opencv-python-headless`

Rejected and why:

- **HighGUI (status quo)** — the installed build is Qt5 with *"QT OpenGL
  support: NO"*, one modal `waitKey` loop, no widgets, and absolute
  `moveWindow` coordinates that only survive because we are on XWayland.
- **Web UI (FastAPI + browser)** — fails the hard requirement. A kiosk browser
  re-encodes every frame; colour and gamma stop being ours, which breaks
  `--gain`, `multiply`, and the overlay mode where the exact gray-118 ink split
  is load-bearing. Also 6.2 MB/frame through a socket for nothing. With the
  phone remote cut (§11) there is now no part of this design a web stack
  serves at all.
- **Dear PyGui / imgui** — weak multi-window-on-multi-monitor support, and it
  owns the event loop in a way that fights a four-hour camera session.

**PySide6** wins on the specific requirements: `QWindow.setScreen()` +
`showFullScreen()` is the portable way to put a surface on a chosen output and
the *only* thing that works under native Wayland; `QImage.Format_BGR888` wraps a
numpy frame with no copy; zoom/pan, trees, native dialogs are free; packaging for
one Linux user is `pip install pyside6`.

The one real cost: `opencv-python` bundles Qt5 and will fight PySide6's Qt6
plugin loading. Fix: install **`opencv-python-headless`**, which deletes
`cv2.imshow` and therefore breaks the CLIs — so keep them alive with
`core/guishim.py`, ~100 lines providing `imshow/waitKey/namedWindow/
setMouseCallback/destroyWindow` over one hidden `QApplication`. One toolkit per
process, CLIs unchanged, shim thrown away as each loop is ported.

*Verify this coexistence on day one of M1, before anything is built on it.*

### 14.3 Processes and threads

Four roles. **Capture**: own thread, `VideoCapture.read()` blocks and releases
the GIL (MJPG decode ~26 ms at 2592×1944, ~6 ms at 1280×960); single-slot
latest-frame mailbox — *drop, never queue*; a stale frame is worse than a
dropped one when you are holding a brush. **Compute**: worker thread with a
dirty flag. Per-frame work is cheap (`remap` 2.4 ms at full res, composite
9–20 ms), but the map rebuilds are not — `Field.cam_to_world_map` is **0.77 s**
at step 6, `world_lattice` **1.16 s** — and a slider that rebuilds
synchronously turns the app into a slideshow. OpenCV releases the GIL in
`remap`/`warpPerspective`/`multiply`, so Python threads are genuinely parallel
here. **GUI**: Qt only, receives finished `QImage`s via queued signals.
**Output**: in-process at first, as a second frameless `QWindow`.

Should the output be a separate process? Not at first, but design for it behind
`OutputSink.show(bgr) / .blank() / .screen(spec)`. What it buys is **crash
isolation across a four-hour session** — a V4L2 fault currently kills the
projection mid-stroke, where a sink process would hold the last good frame and
restart under the GUI. The cost is near zero: 6.2 MB/frame at 1920×1080 over
`shared_memory` is ~0.26 ms, and the projection is mostly *static* anyway (the
current `project` only recomposes on `dirty`). M3, not M0.

### 14.4 Display topology — and Wayland is a real blocker

This session is **KDE Plasma on Wayland** with XWayland, currently one output
(`DP-1 3440×1440`). That matters more than it looks:

- **A native-Wayland client cannot position its own window on a chosen output
  by coordinate** — the protocol has no client-side window placement. The
  current `xrandr --listmonitors` + `cv2.moveWindow` approach works *only*
  because an OpenCV window is an X11 window under XWayland.
- Qt's `setScreen()` + `showFullScreen()` is the correct replacement and works
  natively. **Fallback if KDE fights it: force `QT_QPA_PLATFORM=xcb`** for the
  output window and keep the xrandr path. Either way, **read the geometry back
  and compare** — rule 6.
- **Spike this in an afternoon before M2 starts.** It is the one unknown that
  could reshape the design.

Bind the output to **name + model + serial**, not to a `+x+y` position — which
also fixes the mirrored-pair ambiguity the README documents as undecidable.
Handle `screenAdded`/`screenRemoved`: on removal Qt reparents the window to the
primary screen, i.e. *your projection lands on top of the GUI*. Intercept,
blank, banner, and do **not** auto-restore on re-add — a re-added projector may
be a different projector.

**DPI is a silent-wrong trap.** Qt6 enables high-DPI scaling by default; a
1920×1080 projector at 125 % makes a fullscreen window report 1536×864 logical
px, so the projection is resampled down and back up — a silent blur plus a
silent 1.25× geometric error, with every residual still green. Mandatory:
`QT_SCALE_FACTOR_ROUNDING_POLICY=PassThrough`, render at
`size() × devicePixelRatio()`, and **assert** that the physical surface equals
the `proj_w × proj_h` the calibration was made at. Also: Night Colour and any
ICC profile on the projector output must be off — both rewrite gray levels under
`--gain`, `multiply` and the gray-118 split.

### 14.5 Render: stay on CPU, keep the door open

The decisive number: the TPS evaluates at **~4.7 µs/point**, so a per-pixel
spline over a 5 MP frame would be **23 seconds**. That is why `MAP_STEP = 6` and
the lattice + `_upsample` design exist, and **it does not change on a GPU** — a
400-control-point TPS is a 400-term sum per pixel. The lattice is the right
algorithm, not a workaround.

What remains per frame is one `remap` (2.4 ms full res, 0.8 ms for a 1080p
projector output) plus a composite, against a budget dominated by MJPG decode.
Moving the warp to OpenGL saves ~2 ms of 30. **Not worth it**, and the README's
own OpenCL measurement agrees. The migration path is free if ever needed: every
dense map is already an explicit `(h, w, 2) float32` array, which *is* a GL
`RG32F` texture, and `cv2.remap` *is* a shader texture fetch.

Do one thing now: **memory-map the dense-map cache**, keyed on a hash of
`(H, pts_mm, pts_px, lam, extrap, thickness, w, h, step)`, in
`~/.cache/artprojector/`. Switching canvases goes from a visible 2 s stall to a
page fault.

### 14.6 State on disk

Precious versus cache, because only one of them may ever be regenerated
silently.

```
~/.local/share/artprojector/
  canvases/16x20.toml                PRECIOUS  the profile + provenance per value
  canvases/16x20/field.npz           PRECIOUS  camera field   (format unchanged)
  canvases/16x20/projfield.npz       PRECIOUS  projector field (format unchanged)
  canvases/16x20/overlay_adjust.npz  PRECIOUS  nudge: picture in the camera view
  canvases/16x20/proj_adjust.npz     PRECIOUS  nudge: picture in the projection
  canvases/16x20/checks.jsonl        PRECIOUS  append-only log of physical checks
  canvases/16x20/history/field-2026-12-11T16-43.npz   PRECIOUS, append-only
  canvases/16x20/template.png        CACHE     gen-template output
  sessions/last.json                 CACHE     window placement, last ref, zoom
~/.cache/artprojector/maps/<hash>.npy   CACHE   ~40 MB dense maps
ref/                                    unchanged, make_refs.py output
```

Rules, all enforceable:

- A canvas is a **directory of the existing files under their existing names**.
  Not a database, not a bundle, not JSON-with-embedded-base64.
- The `.npz` formats stay **exactly** as `Field.save` and `save_projfield`
  write them. No migration. The GUI and the shell scripts read the same bytes.
- **The scripts must keep working, forever.** They are the escape hatch and the
  debugging tool, and the day they stop working is the day the GUI becomes
  unfalsifiable. `artprojector profile export-sh 16x20 > canvas-16x20.conf`
  emits the current shell verbatim, and at M0 the default paths are the existing
  flat filenames, so **nothing moves on disk**.
- No operation on canvas A may write a file in canvas B. *Test it.*
- Three nudges stay three files.
- History is 18 KB a go and buys "this calibration was better yesterday", with
  each one's holdout stored beside it.

---

## 15. Milestones

Each is independently useful. Each names the one risk that could sink it.

**M0 — `core/` extraction, no GUI. 2–3 days.**
Frozen `CanvasProfile` with provenance; `load_field` stops mutating globals;
`compose()` extracted; map cache. CLIs byte-compatible.
*Useful alone:* two canvases can finally be open in one process.
*Risk:* one `_EXPLICIT` / `_FROM_FILE` precedence rule silently changes — in
particular the canvas-conflict branch. *Mitigation:* golden-output tests (run
each CLI non-interactively over a recorded frame, diff the printed report) plus
`synthtest.py --n 12`.

**M0.5 — the conductor. 1–2 days.**
A window that owns canvases, draws the staleness graph with real timestamps,
and **shells out to the existing CLIs**, streaming stdout into a log pane and
showing the exact command line. The OpenCV windows it launches already give you
live preview, the existing hotkeys and the existing HUDs — for free, with zero
accuracy risk. *Use it for a week before porting anything.* It is also the
permanent implementation of rule 7.

**M1 — Qt shell and the PAINT room. 3–4 days.**
PySide6, headless cv2, `guishim` for the CLIs. Camera panel, canvas switcher,
the overlay view as a widget (raw/rectified, zoom/pan, render modes, reference
stepping, delta layer). Replaces `-overlay.sh` and `-check.sh`.
*Longest-dwell room first, deliberately.*
*Risk:* Qt5/Qt6 coexistence with cv2 — resolved by headless, but **verify on
day one**.

**M2 — the output surface. 3 days.**
`OutputSink`, frameless fullscreen via `setScreen`, screen bound to
name+serial, the DPI assertion, blank/grid/rectangle, hotplug, the
no-second-display path, and the projector-vs-easel-monitor role. Replaces
`-project.sh`.
*Risk:* Wayland fullscreen-on-chosen-screen under KDE. **Spike it before M2
starts.**

**M3 — calibration rooms + CHECK. 4–5 days.**
Camera field and projector field as panels with every number kept, holdout as
the headline, history comparison, the four physical checks with their log, the
provenance display. Replaces `calibrate`, `proj-calibrate`, `gentemplate`.
Subprocess output sink for crash isolation.
*Risk:* re-fitting on interaction — `_fit` + holdout is ~55 ms but the dense map
behind the preview is 0.77 s. Everything async with a visible *stale* state, or
the room feels broken.

**M4 — hands and filters. Ongoing.**
The two-axis reference stack, the filter chain as a list of pure nodes,
squint / notan / one-mask-at-a-time. Then the research item: **fade what I
have traced** — demoted, since without a pedal it has lost its free sampling
window (§9.4).
*Risk:* scope. The chain is a list. There is no node editor.

---

## 15b. Where this stands

Built and in use:

- **`core/`** — `profile` (a canvas, with provenance per value, and the single
  choke point that writes `artprojector`'s geometry globals), `fieldio`
  (loading the fields *without* those side effects), `staleness` (the
  dependency graph), `display` (screens by name, Qt first, macOS fallbacks),
  `camera` (one camera, opened once, latest-frame mailbox), `compose` (the
  overlay compositor out of its loop), `commands` (the command lines).
- **Canvases** — cards, the dependency graph, the canvas diagram with the
  unmeasured region hatched, the permanent `assumed, never measured` line.
- **Set up** — the facts as a witness statement, `print_size` with no default
  and its consequence in millimetres, and the four steps, each running the
  existing CLI with its command line shown.
- **Check** — the four physical checks with their log, and the live camera
  with the drawn model composited into it, nudges forced to zero and the
  ignored nudge named in the banner.
- **Overlay** — the main way to work with no projector: the live camera with
  the reference in it, zoom and pan folded into the warp, the reference set
  on the arrow keys, and **saved alignments** on `F1`..`F8`. One placement is
  not enough, because a photograph is not a projective image of a painting:
  the dress lines up and the face is two millimetres out. Each saved
  alignment carries the viewport it was found at, so recalling it puts you
  back where you were working.
- **Project** — projection on a named screen, the full key vocabulary, the
  flash, and the easel monitor showing the reference.

The easel monitor is one window with one owner at a time: the Overlay room
puts your canvas on it with the reference laid on, the Project room puts the
reference alone.

Measured on this machine: the dense maps cost 2.4 s once per canvas and are
shared between views; steady-state rendering is 15 ms/frame for contours in
the corrected view and 2–5 ms for the image modes, against a camera that
delivers 17 fps because MJPG decode of 2592×1944 is ~26 ms. The camera, not
the compositor, is the frame budget — exactly as the README predicted.

Not built yet, in the order it matters:

1. **The reference stack** (§10): two axes, squint, notan, one-mask-at-a-time.
   Today the reference is a file or a folder, as in the CLI.
2. **A perspective term in the overlay placement.** A saved alignment is
   currently five numbers — move, scale per axis, rotate — which is what
   `overlay` has always had. A photograph that needs a *keystone* to sit on
   the canvas cannot be expressed, and the obvious extension is the four
   corner offsets the projector mapping already uses. The alignment file
   stores the placement as a list, so it widens without a migration.
3. **macOS.** Written for it throughout — Qt screens, a `system_profiler`
   fallback, `KeepAwake` already uses `caffeinate` — but never run on one.
4. **Fade what I have traced** (§9.4), still research, and demoted since the
   pedal was cut.

Cut on request: the **delta layer** (the snapshot-and-difference third layer
that keeps the brush sharp). The machinery is in `artprojector` if it is ever
wanted.

## 16. Explicitly not doing

A plugin API before there are three filters. A node graph editor. A `.artproj`
bundle format. An embedded image editor. Undo history for nudges. Cloud
anything. A settings dialog with more than one screen. A modal wizard. Voice
control. AI that invents picture content. Replacing any HUD number with a word.

And the big one: **a rewrite.** "Wrapping" the three tools means
reimplementing 1,600 lines of interaction loop inside a Qt event loop, with a
real chance of regressing accuracy in ways `synthtest.py` cannot see, because
the bench covers geometry and not UI state. The loops get absorbed **one at a
time, longest-dwell first**, with the CLI alive underneath the whole way.

---

## 17. What I need from you

1. **Name.** `artprojector studio`? `easel`? Something else? It affects the
   module layout, so it is worth ten seconds now.
3. **Second screen reality.** When the projector is connected, is it a second
   output next to DP-1, or does it replace it? And is the easel monitor a
   *third* output or the same one in a different role?
4. **Camera.** `/dev/video0..3` — which one is the easel camera, and is it the
   GXI-IMX179 the README describes (1920×1080 MJPG only)?
5. **M0.5 or straight to M1?** The conductor is a week of use before any
   porting risk is taken. I recommend it; it is also the only version that is
   guaranteed not to make anything less accurate.
6. **The blink prototype.** Worth half a day early to find out whether
   fade-what-I-traced is real? It is the one feature here that nothing else has.
