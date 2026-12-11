#!/bin/sh
# STEP 2b. Check the camera field: bend the drawn template the way the field
# says the camera bends the world, and lay it over the live frame. The drawn
# markers must sit on the printed ones.
#
# --adjust none on purpose: a manual nudge would hide exactly what is being
# looked for. Expect the fit to drift over the bare strip along the left and
# the top - there are no markers out there, so it is extrapolation, and with
# the 12x16 sheet that is a third of the canvas.
set -eu
. "$(dirname "$0")/canvas-16x20.conf"

python fieldcalib.py overlay \
    --cam "$CAM" \
    --board "$BOARD" --print-size "$PRINT_SIZE" \
    $CANVAS \
    --field "$FIELD" \
    --ref "$REF" \
    --adjust none
