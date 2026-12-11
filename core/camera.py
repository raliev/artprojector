#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The camera, opened once and kept.

The single biggest thing an application buys over the shell scripts: today
`calibrate` exits and `overlay` reopens the device, which is why the README
has to warn that *the camera must not move between calibrate and overlay* - a
process boundary turned into a rule the human has to remember. One process
that opens the device once and never lets go removes the whole class.

`ap.open_camera` and `ap.read_frame` are used unchanged: they already carry
the retry-with-reopen behaviour that a board camera needs ("sometimes does not
stream on the first open"), and duplicating that here would mean two
behaviours to keep in step.

The thread hands on the LATEST frame and drops the rest. A queue would be
wrong: a stale frame is worse than a dropped one when someone is holding a
brush over the canvas it is a picture of.
"""

from __future__ import annotations

import threading
import time

import artprojector as ap


class Camera:
    """A capture thread with a one-slot mailbox."""

    def __init__(self, index=0, width=None, height=None):
        self.index = int(index)
        self.width, self.height = width, height
        self.cap = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._fps = 0.0
        self.error = ""
        # Who currently wants frames. A USB camera is held by exactly one
        # process at a time, so "stopped" has to mean the device is CLOSED,
        # not merely that one panel stopped looking - otherwise the next
        # thing that wants it (a calibration run, in another process) is told
        # the camera does not exist, and the message blames the index.
        self._users = set()

    # -- lifecycle ---------------------------------------------------------
    def open(self) -> bool:
        if self.cap is not None:
            return True
        try:
            # The requested capture mode is a module global that `_configure`
            # reads when the device opens - not an argument. Set it here and
            # only here, so the one caller that cares is the one that pays.
            if self.width:
                ap.REQ_WIDTH = int(self.width)
            if self.height:
                ap.REQ_HEIGHT = int(self.height)
            self.cap = ap.open_camera(self.index)
        except SystemExit as e:                 # ap exits on a dead device
            self.error = str(e)
            self.cap = None
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            self.cap = None
        if self.cap is None:
            self.error = self.error or (
                f"camera {self.index} did not open. Another application may "
                f"be holding it.")
            return False
        self.error = ""
        return True

    def start(self) -> bool:
        if self._thread is not None:
            return True
        if not self.open():
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name=f"camera{self.index}")
        self._thread.start()
        return True

    def stop(self):
        """Close the device. Unconditional - see `release` for the polite one."""
        self._users.clear()
        self._stop.set()
        t, self._thread = self._thread, None
        if t is not None:
            t.join(timeout=2.0)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        with self._lock:
            self._frame, self._seq = None, 0

    # -- sharing -----------------------------------------------------------
    def acquire(self, who) -> bool:
        """`who` wants frames. Opens the device if nobody had it."""
        if not self.start():
            return False
        self._users.add(id(who))
        return True

    def release(self, who):
        """`who` is done. The device closes when the last user lets go."""
        self._users.discard(id(who))
        if not self._users:
            self.stop()

    @property
    def users(self) -> int:
        return len(self._users)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- the loop ----------------------------------------------------------
    def _loop(self):
        misses, t_prev = 0, None
        while not self._stop.is_set():
            frame = None
            try:
                frame = ap.read_frame(self.cap)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
            if frame is None:
                misses += 1
                if misses > 60:
                    self.error = ("the camera stopped delivering frames. "
                                  "Unplugged, or taken by something else.")
                    break
                time.sleep(0.02)
                continue
            misses = 0
            now = time.time()
            if t_prev:
                self._fps = 0.9 * self._fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            with self._lock:
                self._frame = frame
                self._seq += 1

    # -- reading -----------------------------------------------------------
    def latest(self):
        """(frame, seq). `seq` lets a consumer skip work on an unchanged frame."""
        with self._lock:
            return self._frame, self._seq

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def size(self):
        with self._lock:
            f = self._frame
        return (f.shape[1], f.shape[0]) if f is not None else (0, 0)


def list_cameras(limit=8):
    """Which indices actually deliver a frame. Slow - call it once, in a menu."""
    import cv2
    found = []
    for i in range(limit):
        cap = cv2.VideoCapture(i)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    found.append((i, frame.shape[1], frame.shape[0]))
        finally:
            cap.release()
    return found
