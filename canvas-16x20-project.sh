#!/bin/sh
# STEP 4. Project onto the 16x20 canvas. No camera needed: the mapping lives
# in $PROJFIELD and outlives both the camera and the printed sheet.
#
#     ./canvas-16x20-project.sh                     # the template - the check
#     ./canvas-16x20-project.sh nadya-metro.jpg     # any image
#     ./canvas-16x20-project.sh dev5/dev5-m/8/bw    # a folder: LEFT/RIGHT step
#     ./canvas-16x20-project.sh nadya-metro.jpg --fit contain --gain 1.3
#
# Anything after the image is passed straight to fieldproj.py project.
#
# This is the ONLY command that projects. `fieldcalib.py overlay` draws the
# same image over the live CAMERA view instead, and the two want different
# fields: $PROJFIELD is canvas mm -> projector px, $FIELD is canvas mm ->
# camera px. The files have the same shape, so handing one the other's field
# raises no error at all - it just projects nonsense. Use
# canvas-16x20-overlay.sh for the camera side.
set -eu
. "$(dirname "$0")/canvas-16x20.conf"

if [ $# -gt 0 ]; then REF_ARG=$1; shift; else REF_ARG=$REF; fi

python fieldproj.py project \
    --field-proj "$PROJFIELD" \
    --adjust "$PROJADJUST" \
    --ref "$REF_ARG" \
    --display "$PROJ_DISPLAY" --ctl-display "$CTL_DISPLAY" \
    "$@"
