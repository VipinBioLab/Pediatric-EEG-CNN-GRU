#!/usr/bin/env bash
# Unpack the CUK-IMHANS raw EDF files and write labels.csv.
#
#   bash prepare_data.sh /path/to/DataSet        # the folder containing RawData/Epileptic.zip, RawData/Healthy.zip
#
# Result: data/CUK-IMHANS/Epileptic/P1..P11.edf, data/CUK-IMHANS/Healthy/H1..H10.edf, data/CUK-IMHANS/labels.csv
set -euo pipefail
SRC=${1:?usage: bash prepare_data.sh /path/to/DataSet}
cd "$(dirname "$0")"
DEST=data/CUK-IMHANS
mkdir -p "$DEST"
for g in Epileptic Healthy; do
    z="$SRC/RawData/$g.zip"
    [ -f "$z" ] || { echo "missing $z"; exit 1; }
    unzip -o -q "$z" -d "$DEST"
done
rm -rf "$DEST/__MACOSX"
n_p=$(ls "$DEST"/Epileptic/*.edf | wc -l); n_h=$(ls "$DEST"/Healthy/*.edf | wc -l)
echo "Found $n_p epileptic and $n_h healthy EDF files"
[ "$n_p" -eq 11 ] && [ "$n_h" -eq 10 ] || echo "WARNING: expected 11 + 10 files"
cp labels_CUK-IMHANS.csv "$DEST/labels.csv"
source activate_env.sh 2>/dev/null || true
python data.py --summary "$DEST"
python data.py --summary "$DEST" --eeg-only > /dev/null
echo "Data ready in $DEST (preprocessed caches written next to the EDF files)."
