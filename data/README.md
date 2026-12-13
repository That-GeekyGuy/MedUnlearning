# data

Data are never committed, except the files named below. Raw ISIC 2020 files live on the server in `/scratch/isic`
(wiped on restart; `tools/fetch_isic2020.sh` rebuilds and re-verifies them). Derived data kept across restarts live in
this folder on the server (`/workspace/v2/data`).

| file | what it is |
|---|---|
| `MANIFEST.sha256` | sha256 of the ISIC zip and the labels csv (written on the first verified download), the 256 px cache array and the recipe B features file; later runs verify against it |
| `gt_v2.csv` | server-only copy of the labels csv (git-ignored), the stable path the pipeline reads |
| `cache/` | server-only, git-ignored: the 256 px cache (M1.7). `images_256.u8` raw uint8 `(N,256,256,3)`, rows in ascending `image_name` order; `index.csv` (`image_name,row`); `kept.json` (the JPEG paths kept after M1.5); `done_256/` chunk markers and `COMPLETE_256` (resume state); `build.log`. Its sha256 is the `images_256.u8` line in `MANIFEST.sha256`. Build: `uv run python -m mu.data.cache --labels data/gt_v2.csv --jpeg /scratch/isic/jpeg --out data/cache` |
| `features/` | server-only, git-ignored: recipe B features (M8.1). `features_1280.f32` raw float32 little-endian `(N,1280)`, rows in ascending `image_name` order; `index.csv`; `params.json`, `done/` batch markers and `COMPLETE` (resume state); `meta.json` (file and tensor sha256, GPU, seconds of the last run); `extract.log`. Its sha256 is the `features_1280.f32` line in `MANIFEST.sha256`. Build: `uv run python -m mu.features --cache data/cache --out data/features` |
| `torch/` | server-only, git-ignored: `TORCH_HOME` for the torchvision ImageNet EfficientNet-B0 weights (`hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`, sha256 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`, checked by `mu.model` on every load); downloaded on first use |
