# data

Data are never committed, except the files named below. Raw ISIC 2020 files live on the server in `/scratch/isic`
(wiped on restart; `tools/fetch_isic2020.sh` rebuilds and re-verifies them). Derived data kept across restarts live in
this folder on the server (`/workspace/v2/data`).

| file | what it is |
|---|---|
| `MANIFEST.sha256` | sha256 of the ISIC zip and the labels csv, written on the first verified download; later runs verify against it |
| `gt_v2.csv` | server-only copy of the labels csv (git-ignored), the stable path the pipeline reads |
