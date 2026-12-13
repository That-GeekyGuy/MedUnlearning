#!/usr/bin/env bash
# Purpose: fetch (or reuse), verify and unpack the ISIC 2020 training images and labels; idempotent, safe after a /scratch wipe.
# Inputs: optional env RAW (default /scratch/isic); the S3 files named in docs/method/M1-data.md M1.2; data/MANIFEST.sha256.
# Outputs: $RAW/ISIC_2020_Training_JPEG.zip, $RAW/gt_v2.csv, $RAW/jpeg/*.jpg, a stable copy data/gt_v2.csv; MANIFEST on first run.
# Claims: none (infrastructure).
# Spec: M1.2
set -euo pipefail

RAW="${RAW:-/scratch/isic}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO/data/MANIFEST.sha256"
BASE=https://isic-archive.s3.amazonaws.com/challenges/2020
ZIP="$RAW/ISIC_2020_Training_JPEG.zip"; ZIP_SIZE=24707698022
CSV="$RAW/gt_v2.csv"; N=33126
mkdir -p "$RAW" "$REPO/data"

fetch() {  # fetch <url> <path> [expected size]: resume with -c; skip when the file is complete
  local url=$1 path=$2 size=${3:-}
  if [ -f "$path" ] && [ ! -f "$path.aria2" ] && { [ -z "$size" ] || [ "$(stat -c%s "$path")" = "$size" ]; }; then
    echo "reuse $path"; return
  fi
  aria2c -c -x 16 -s 16 --auto-file-renaming=false -d "$(dirname "$path")" -o "$(basename "$path")" "$url"
}
fetch "$BASE/ISIC_2020_Training_JPEG.zip" "$ZIP" "$ZIP_SIZE"
fetch "$BASE/ISIC_2020_Training_GroundTruth_v2.csv" "$CSV"

[ "$(stat -c%s "$ZIP")" = "$ZIP_SIZE" ] || { echo "zip size $(stat -c%s "$ZIP") != $ZIP_SIZE" >&2; exit 1; }
rows=$(( $(wc -l < "$CSV") - 1 ))
[ "$rows" = "$N" ] || { echo "csv has $rows rows, expected $N" >&2; exit 1; }

echo "hashing (a few minutes)"
zip_sha=$(sha256sum "$ZIP" | cut -d' ' -f1); csv_sha=$(sha256sum "$CSV" | cut -d' ' -f1)
echo "zip $zip_sha"; echo "csv $csv_sha"
check_entry() {  # check_entry <name> <sha>: compare with this entry only; append it when the manifest lacks it
  local name=$1 sha=$2 line
  line=$(grep -F "  $name" "$MANIFEST" 2>/dev/null || true)
  if [ -z "$line" ]; then
    echo "$sha  $name" >> "$MANIFEST"; echo "first verified download of $name: appended to $MANIFEST (commit it)"
  elif [ "$line" = "$sha  $name" ]; then
    echo "$name hash matches manifest"
  else
    echo "$name hash differs from data/MANIFEST.sha256" >&2; exit 1
  fi
}
check_entry ISIC_2020_Training_JPEG.zip "$zip_sha"
check_entry gt_v2.csv "$csv_sha"

check_jpegs() {  # check_jpegs <dir>: exactly N jpegs whose stems equal the csv image_name set
  local n; n=$(find "$1" -name '*.jpg' | wc -l)
  [ "$n" = "$N" ] || { echo "$n jpegs in $1, expected $N" >&2; return 1; }
  diff <(cd "$1" && ls | sed 's/\.jpg$//' | sort) <(tail -n +2 "$CSV" | cut -d, -f1 | sort) >/dev/null     || { echo "jpeg stems in $1 differ from csv image_name" >&2; return 1; }
}
if [ ! -d "$RAW/jpeg" ]; then  # unzip beside, move into place only when complete (a kill leaves only jpeg.tmp)
  rm -rf "$RAW/jpeg.tmp"; mkdir -p "$RAW/jpeg.tmp"
  unzip -q -j -o "$ZIP" 'train/*.jpg' -d "$RAW/jpeg.tmp"
  check_jpegs "$RAW/jpeg.tmp"
  mv "$RAW/jpeg.tmp" "$RAW/jpeg"
fi
check_jpegs "$RAW/jpeg"
jpgs=$N
cp "$CSV" "$REPO/data/gt_v2.csv"
echo "OK: $jpgs jpegs, $rows csv rows, stems match; labels copied to $REPO/data/gt_v2.csv"
