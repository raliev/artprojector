#!/bin/sh
# STEP 2. Measure the CAMERA against the 16x20 canvas: where the printed grid
# really lands in the frame, memorised rather than modelled. Writes $FIELD and
# touches nothing the 12x16 setup uses.
#
# --print-size must be the sheet AS MEASURED on the wall. A uniform scale is
# absorbed exactly by the homography, so no residual printed here - or anywhere
# downstream - can ever notice it being wrong.
#
# Aim the camera so the WHOLE sheet is in frame. With the 12x16 sheet on a
# 16x20 canvas the sheet is all there is to aim at: the bare strip along the
# left and the top has no markers and is extrapolated, which the run says out
# loud. Leave the camera alone afterwards - step 3 measures through it.
set -eu
. "$(dirname "$0")/canvas-16x20.conf"

python fieldcalib.py calibrate \
    --cam "$CAM" \
    --board "$BOARD" --print-size "$PRINT_SIZE" \
    $CANVAS $ANCHOR $THICKNESS \
    --out "$FIELD"
