# M1. Data: conventions, raw files, labels, image decoding, duplicates, placement units

Spec ids in code headers cite the numbered subsections below (for example `Spec: M1.5`).
Lines marked `Builder's choice:` are decisions the allowed sources do not make; everything else is taken from them
(see `sources.md`).

## M1.1 Conventions used by every section

- **Base seed.** Every run has one integer base seed `seed` (default 0; experiments use 0, 1, 2, ...).
- **Derived seeds.** Every random stream is seeded from the base seed plus string labels, never from data:
  `derive_seed(seed, *labels) = int.from_bytes(sha256("|".join([str(seed)] + [str(l) for l in labels]).encode("utf-8")).digest()[:8], "big") & (2**63 - 1)`.
  Builder's choice: SHA-256 of the "|"-joined labels, first 8 bytes big-endian, top bit cleared. Reason: stable across processes and Python hash seeds, valid for both `torch.manual_seed` and NumPy.
- **NumPy generators** are `np.random.default_rng(derive_seed(...))` (PCG64). A "seeded permutation of a list" means:
  sort the list ascending, then index it with `rng.permutation(len(list))`.
- **Sort order** of strings is Python's default (code-point) order. Hospital ids are `H0`..`H5`; shard ids are
  `H{h}_S{s}`; "shard order" means ascending `(h, s)` as integers, not string order.
  Builder's choice: the id formats `H{h}` and `H{h}_S{s}`. Reason: the allowed sources do not fix an id format; these are short and sort by hospital.
- **Tensor hash.** `tensor_sha256(d)` for a dict of named tensors: SHA-256 over, for each name in sorted order, the
  UTF-8 name, a zero byte, the dtype string (`str(t.dtype).removeprefix("torch.")` for a torch tensor,
  `str(a.dtype)` for a NumPy array, e.g. `float64`), a zero byte, the shape as comma-separated decimal, a zero
  byte, and the raw little-endian bytes of the contiguous CPU tensor. File formats are free; hashes are defined on
  tensors, so the same tensors always give the same hash.
- **Determinism.** `PYTHONHASHSEED=0`, `torch.set_num_threads(1)`, seeded generators everywhere. On GPU additionally
  `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.benchmark = False` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
  Builder's choice: the three GPU determinism switches above. Reason: the sources require bit-identical shard retrains on GPU but do not name the switches.
  In any merge, divide by a tensor, never by a Python scalar (CUDA multiplies by the reciprocal for a Python scalar).
- **Never accuracy.** No section reports accuracy (predicting all-benign would score about 98%).

## M1.2 Raw files

- Images: `ISIC_2020_Training_JPEG.zip`, 24,707,698,022 bytes, from
  `https://isic-archive.s3.amazonaws.com/challenges/2020/ISIC_2020_Training_JPEG.zip`.
- Labels: `ISIC_2020_Training_GroundTruth_v2.csv`, 33,126 data rows, from the same folder.
- Verification: byte size first, then SHA-256 against `data/MANIFEST.sha256` (written on the first verified
  download and committed); after unzipping, exactly 33,126 JPEGs whose stem set equals the CSV's `image_name` set.
- Raw data live in `/scratch/isic` (wiped on server restart, so re-fetched and re-verified by hash); everything
  derived and kept lives under `/workspace/v2/data`.

## M1.3 Labels and the leakage split

- CSV columns: `image_name, patient_id, lesion_id, sex, age_approx, anatom_site_general_challenge, diagnosis,
  benign_malignant, target`.
- Checks (error on failure): `image_name` unique; `target` in {0, 1}; `benign_malignant == "malignant"` exactly when
  `target == 1`.
- The **model frame** holds only `image_name, patient_id, target`. Everything else (`sex`, `age_approx`, site,
  `diagnosis`, `lesion_id`) is the **aux frame**, used only for the non-IID partition (M2.4) and subgroup reporting.
  `diagnosis` is a perfect predictor of `target` and must never reach a model input; training code receives image
  names and a `{image_name: target}` dict, never a data frame.
- Missing metadata is never imputed: missing `sex` and `anatom_site_general_challenge` become the level `unknown`;
  missing `age_approx` becomes the age band `unknown` (M2.4).

## M1.4 Image decoding and the square resize rule

One rule, used for the 256 px cache (M1.7) and for the NCC pixels (M1.6):

1. Open with Pillow, no `draft` mode, convert to `RGB`. EXIF orientation is not applied.
   Builder's choice: ignore EXIF orientation. Reason: the stored pixels are what the archive publishes, and 90-degree rotations in training make orientation irrelevant.
2. Centre crop to a square: `side = min(W, H)`, `left = (W - side) // 2`, `top = (H - side) // 2`.
   Builder's choice: centre crop to square rather than squashing the aspect ratio. Reason: ISIC lesions are centred, and a square keeps rotations by 90 degrees shape-preserving.
3. Resize the square to `S x S` with `Image.Resampling.LANCZOS` (`reducing_gap=None`).
   Builder's choice: Lanczos filter. Reason: anti-aliased downscaling from large originals; deterministic in a pinned Pillow version.

The Pillow version is recorded in every provenance block.

## M1.5 Exact duplicates

- `sha256` of each JPEG's file bytes. Images sharing a `sha256` form a duplicate group.
- Keep the lexicographically first `image_name` of each group; drop the rest from every later stage.
- If a group has conflicting `target` values: stop with an error.
  Builder's choice: conflicting labels stop the run. Reason: no allowed source says which label wins, so the owner decides.
- If a group spans several patients, those patients are glued as if by a confirmed near-duplicate pair (M1.6).
  Builder's choice: a cross-patient exact duplicate glues patients. Reason: identical bytes are the strongest possible near-duplicate, so they must not straddle splits.

## M1.6 Near duplicates and placement units

Computed on the images left after M1.5.

1. **pHash (blocking filter).** 64-bit perceptual hash as defined by `imagehash.phash` with `hash_size=8`,
   `highfreq_factor=4`: decode (M1.4 step 1, no crop), convert to `L`, resize to 32 x 32 with LANCZOS, 2-D DCT-II
   (rows then columns, unnormalised), keep the top-left 8 x 8 block, bit = coefficient > median of those 64 values.
   Builder's choice: pHash of the whole decoded original image with the `imagehash` defaults. Reason: the sources say "64-bit pHash" without parameters; these are the library's standard ones.
2. **Candidates.** Every unordered pair of images with Hamming distance <= 4 between their pHashes (exhaustive search).
   Only pairs whose images belong to **different patients** go to step 3; same-patient pairs cannot change a unit.
   Builder's choice: skip NCC for same-patient pairs. Reason: they never glue anything, so checking them only costs time.
3. **NCC (confirmation).** Pixels: M1.4 steps 1-2, resize to 64 x 64 with LANCZOS, convert to `L` (Pillow's ITU-R
   601-2 luma), as float64. For arrays `a, b` of 4,096 pixels:
   `NCC = sum((a - mean a)(b - mean b)) / sqrt(sum((a - mean a)^2) * sum((b - mean b)^2))`;
   if either sum of squares is 0, NCC is 1 when `a == b` everywhere, else 0.
   Builder's choice: the 64 x 64 grayscale pixels come from the centre-cropped square of the original JPEG, Lanczos-resized. Reason: the sources fix "64x64 grayscale" but not how it is derived; this reuses the M1.4 rule.
   A pair is **confirmed** when `NCC >= 0.98`.
4. **Units.** Union-find over patients: every confirmed cross-patient pair (and every cross-patient exact-duplicate
   group, M1.5) joins its two patients. Each connected component of patients is one **placement unit**; a patient with
   no confirmed pair is a unit alone. `unit_id` = the lexicographically smallest `patient_id` in the unit.
5. A unit is indivisible: all its images go to one split, one hospital, one shard and one slice (M2).

Record in the fingerprint output: per image `image_name, sha256, phash`; the list of candidate pairs with Hamming
distance and NCC; and per image its `unit_id`.

## M1.7 The 256 px cache

- Every image kept after M1.5, decoded with M1.4 at `S = 256`, stored as `uint8` in one array of shape
  `(N, 256, 256, 3)` (memory-mapped), rows in ascending `image_name` order, plus `index.csv` (`image_name, row`).
- The cache is built once, hashed (SHA-256 of the array file), and the hash recorded in `data/MANIFEST.sha256`.
- Training, evaluation, Fisher and feature extraction read only this cache, never JPEGs.
