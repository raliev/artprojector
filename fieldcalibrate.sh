# EXPERIMENTAL: the per-region calibration (fieldcalib.py), alongside the
# ordinary one in calibrate.sh. Writes field.npz, touches nothing else.
# --print-size must match calibrate.sh: the board is a scaled print, and
# nothing in the image can notice that for itself.
python fieldcalib.py calibrate --cam 0 --board 12x16 --grid-anchor-x 0 --grid-anchor-y 0 --thickness 0 --print-size 11.5x15.333
