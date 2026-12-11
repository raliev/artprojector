#!/bin/sh
# STEP 1. Draw the model of the 16x20 canvas: the printed sheet where the model
# thinks it is, on a canvas-sized sheet. This is what every later check is
# checked against, and it has to be regenerated whenever BOARD or PRINT_SIZE
# changes in canvas-16x20.conf.
#
# With the 12x16 sheet the picture is mostly blank: the board occupies the
# bottom-right 292x389 mm and the rest is bare canvas. That blank strip is the
# check - measure it on the wall (114 mm down the left, 118 mm along the top)
# before believing anything else.
set -eu
. "$(dirname "$0")/canvas-16x20.conf"

python artprojector.py gen-template \
    --board "$BOARD" --print-size "$PRINT_SIZE" \
    $CANVAS $ANCHOR \
    --out "$REF"
