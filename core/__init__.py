"""core - the headless half of artprojector, shared by the CLIs and the GUI.

Nothing in here opens a window. Nothing in here prints a report. The existing
command-line tools keep working exactly as they did; this package sits beside
them and exposes the same engine without the `while True:` loops, so a GUI can
drive it.

The one piece of global state in the project - the geometry model that lives
as module globals in `artprojector` - is not removed here (that would be
surgery on 11,000 lines of working code). It is instead given a single, loud
choke point: `core.profile.activate()`. Exactly one canvas is active in a
process at a time, `core.profile.ACTIVE` says which, and every render call
that depends on the model asserts against it.
"""

__all__ = ["profile", "fieldio", "staleness", "display", "commands", "store"]
