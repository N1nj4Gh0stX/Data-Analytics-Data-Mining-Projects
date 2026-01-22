#!/bin/bash
# filter_do_mi_so.sh, D. Parson, 12/3/2022, for visualizing
# lagNote_0, lagNote_4, and lagNote_7 mapping to a major or
# minor scale, presumably based on the presence (major) or
# absence (minor) of lagNote_4 count > 0 (the major 3rd).
# This is limited to 3D for intelligible plotting in Processing.
# See genmidi.py Jython script in csc523 fall 2022 assn4, also
# data used ine csc458 assn4.

set -x
# Tonic, major 3rd, 5th, minor 7th, tmode
cut CSC458assn4_train_minlag_12.csv -d, -f1,5,8,11,13 | grep -v Chromatic | sed --regexp-extended -e 's/((Ionian)|(Lydian)|(Mixolydian))/J/' -e 's/((Aeolian)|(Dorian)|(Phrygian)|(Locrian))/N/' > train_do_mi_so_ti_lagged12.csv

# Minor 3rd, major 3rd, minor 7th, major 7th as the more distinguishing
# intervals, since the tonic & 5th appear in m ost major & minor scales.
cut CSC458assn4_train_minlag_12.csv -d, -f4,5,11,12,13 | grep -v Chromatic | sed --regexp-extended -e 's/((Ionian)|(Lydian)|(Mixolydian))/J/' -e 's/((Aeolian)|(Dorian)|(Phrygian)|(Locrian))/N/' > train_mi_MI_ti_TI_lagged12.csv

# Tonic, major 3rd, 5th, minor 7th, tmode
cut CSC458assn4_test_minlag_12.csv -d, -f1,5,8,11,13 | grep -v Chromatic | sed --regexp-extended -e 's/((Ionian)|(Lydian)|(Mixolydian))/J/' -e 's/((Aeolian)|(Dorian)|(Phrygian)|(Locrian))/N/' > test_do_mi_so_ti_lagged12.csv

# Minor 3rd, major 3rd, minor 7th, major 7th as the more distinguishing
# intervals, since the tonic & 5th appear in m ost major & minor scales.
cut CSC458assn4_test_minlag_12.csv -d, -f4,5,11,12,13 | grep -v Chromatic | sed --regexp-extended -e 's/((Ionian)|(Lydian)|(Mixolydian))/J/' -e 's/((Aeolian)|(Dorian)|(Phrygian)|(Locrian))/N/' > test_mi_MI_ti_TI_lagged12.csv
