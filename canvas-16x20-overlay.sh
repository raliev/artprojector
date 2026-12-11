#!/bin/sh
# Lay any image over the live CAMERA view of the 16x20 canvas, bent the way the
# camera field says the camera bends the world. Nothing is projected here.
#
#     ./canvas-16x20-overlay.sh                   # the template - the check
#     ./canvas-16x20-overlay.sh nadya-metro.jpg   # see where it would land
#
# Same image, same canvas, different question from canvas-16x20-project.sh:
# that one asks "which projector pixels light up this bit of canvas", this one
# asks "which camera pixels are looking at it". Hence --field $FIELD here and
# --field-proj $PROJFIELD there; they are not interchangeable even though the
# files look alike.
#
# Unlike canvas-16x20-check.sh this keeps a saved nudge, so the image can be
# placed by hand (a/d w/s move, z/x scale, , . rotate). For CHECKING the
# calibration use canvas-16x20-check.sh, which forces --adjust none: a nudge
# hides exactly what the check is looking for.
set -eu
. "$(dirname "$0")/canvas-16x20.conf"

if [ $# -gt 0 ]; then REF_ARG=$1; shift; else REF_ARG=$REF; fi

python fieldcalib.py overlay \
    --cam "$CAM" \
    --board "$BOARD" --print-size "$PRINT_SIZE" \
    $CANVAS $ANCHOR $THICKNESS \
    --field "$FIELD" \
    --adjust "$OVERLAY_ADJUST" \
    --ref "$REF_ARG" \
    "$@"
