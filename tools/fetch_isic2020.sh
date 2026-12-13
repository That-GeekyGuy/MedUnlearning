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
mkdir -p "$RAW/jpeg" "$REPO/data"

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
if [ -s "$MANIFEST" ]; then
  printf '%s  ISIC_2020_Training_JPEG.zip\n%s  gt_v2.csv\n' "$zip_sha" "$csv_sha" | diff - "$MANIFEST" \
    || { echo "hash differs from data/MANIFEST.sha256" >&2; exit 1; }
  echo "hashes match manifest"
else
  printf '%s  ISIC_2020_Training_JPEG.zip\n%s  gt_v2.csv\n' "$zip_sha" "$csv_sha" > "$MANIFEST"
  echo "first verified download: wrote $MANIFEST (commit it)"
fi

if [ "$(find "$RAW/jpeg" -name '*.jpg' | wc -l)" != "$N" ]; then
  rm -rf "$RAW/jpeg"; mkdir -p "$RAW/jpeg"
  unzip -q -j -o "$ZIP" 'train/*.jpg' -d "$RAW/jpeg"
fi
jpgs=$(find "$RAW/jpeg" -name '*.jpg' | wc -l)
[ "$jpgs" = "$N" ] || { echo "$jpgs jpegs, expected $N" >&2; exit 1; }
diff <(cd "$RAW/jpeg" && ls | sed 's/\.jpg$//' | sort) <(tail -n +2 "$CSV" | cut -d, -f1 | sort) \
  || { echo "jpeg stems differ from csv image_name" >&2; exit 1; }
cp "$CSV" "$REPO/data/gt_v2.csv"
echo "OK: $jpgs jpegs, $rows csv rows, stems match; labels copied to $REPO/data/gt_v2.csv"
