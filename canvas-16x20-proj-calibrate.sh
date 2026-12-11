#!/bin/sh
# STEP 3. Measure the PROJECTOR through the camera field: canvas mm ->
# projector px. Reads $FIELD, writes $PROJFIELD.
#
# TAKE THE PRINTED SHEET OFF THE CANVAS FIRST, and do not move the camera.
# The camera field already maps pixels to millimetres whatever is hanging
# there; the sheet only swallows the projected markers (printed black reflects
# about a tenth of what paper does). Put it back on and press 'v' at the end -
# the projected template landing on the printed one is what closes the loop.
#
# A projected marker whose canvas position falls outside the part the CAMERA
# field actually measured is dropped. With the 12x16 sheet that is the
# bottom-right 292x389 mm plus the extrapolation margin, so aim the projector
# there, or accept that the top-left of the canvas is carried by the
# homography alone.
set -eu
. "$(dirname "$0")/canvas-16x20.conf"

python fieldproj.py calibrate \
    --cam "$CAM" --display "$PROJ_DISPLAY" \
    --board "$BOARD" \
    $CANVAS \
    --field "$FIELD" \
    --out "$PROJFIELD" \
    --verify-image "$REF"
