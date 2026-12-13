# M2. Partition: subsample, splits, hospitals, shards, slices, manifest

Input: the placement units of M1.6. For each unit: its patients, its images, `n_images`, `n_pos` (number of images with
`target == 1`), and `has_malignant = n_pos > 0`. All randomness comes from `derive_seed` (M1.1).

## M2.1 The deficit rule (used by M2.3 and M2.4)

Assign an ordered list of units to bins `0..B-1` with target proportions `p` (summing to 1), balancing **images**:
keep `a_b` (images in bin `b`) and `A` (images assigned so far), all starting at 0. For each unit `u` in order:
`d_b = p_b * (A + n_images(u)) - a_b`; put `u` in the bin with the largest `d_b` (ties: lowest bin index);
then `a_b += n_images(u)`, `A += n_images(u)`.
Builder's choice: greedy image-deficit assignment of whole units. Reason: units differ widely in image count, so splitting by unit count alone can miss the image fractions by more than 0.01.

## M2.2 Optional subsample (debug runs only)

If the config sets `subsample: n` (an integer): take the seeded permutation of all `unit_id`s with
`derive_seed(seed, "subsample")` and keep units in that order until the kept image count first reaches `n`. Whole
units only, so no patient is split. `subsample: null` keeps everything (all headline runs).

## M2.3 Split: train_pool / val / test = 0.7 / 0.1 / 0.2 (amended by controller Ruling 9)

Balances, per split, both the image count and the malignant-image count, never splitting a unit (so never a patient).
`rng = default_rng(derive_seed(seed, "split"))`; `p = (0.7, 0.1, 0.2)`; one state for the whole procedure:
`a_b` images and `pos_b` malignant images in split `b`, `A` and `P` their totals.

1. Malignant units (`n_pos > 0`): seeded permutation from `rng`, then stable sort by `-n_pos` (ties keep permutation
   order). Each unit goes to the split with the largest `p_b * (P + n_pos(u)) - pos_b` (ties: lowest index).
2. Other units: seeded permutation from the same `rng` (drawn after step 1). Each unit goes to the split with the
   largest `p_b * (A + n_images(u)) - a_b` (ties: lowest index). `a_b`/`A` already include the images of the malignant units.
3. Update `a_b, A, pos_b, P` after every unit.

Builder's choice (Ruling 9): malignant-heaviest units first on a malignant-image deficit, benign units then fix the image
counts. Reason: stratifying by has-malignant left the malignant-image share uneven (train 1.4% vs val 2.8% on real labels).
- Each seed therefore draws its own split.
- `val` and `test` images are never sharded; `val` is used only for selection (M8.5), `test` only for reporting (M7).

## M2.4 Hospitals: 6, IID or non-IID

Only `train_pool` units are assigned to hospitals `H0`..`H5`.

**IID.** Strata are `has_malignant` (`False`, `True`). `rng = default_rng(derive_seed(seed, "hospitals", "iid"))`;
per stratum, seeded permutation from `rng`, then the deficit rule with `p = (1/6, ..., 1/6)` (fresh state per stratum).

**Non-IID (Dirichlet alpha 0.5 over anatomical site x age band).**
- Each image has a site (`anatom_site_general_challenge`, or `unknown`) and an age band from `age_approx`:
  `00-34` (age < 35), `35-49`, `50-64`, `65+` (age >= 65), or `unknown` when missing.
  Builder's choice: four age bands with edges 35, 50, 65. Reason: the sources name "age band" without edges; these give bands of similar size around the dataset's middle ages.
- A unit's stratum is the most frequent `(site, band)` pair over its images; ties go to the pair that sorts first.
  Stratum key: `"{site}|{band}"`.
- Attempt counter `t = 0, 1, 2, ...`: `rng = default_rng(derive_seed(seed, "hospitals", "non_iid", t))`. For each
  non-empty stratum in sorted key order: draw `p = rng.dirichlet([0.5] * 6)`, then the seeded permutation of the
  stratum's units from the same `rng`, then the deficit rule with that `p` (fresh state per stratum).
- If any hospital ends with fewer than 1,000 images (one nominal shard), discard the attempt and retry with `t + 1`;
  after 100 failed attempts stop with an error. Record the accepted `t` in the manifest.
  Builder's choice: redraw until every hospital can hold one shard. Reason: with alpha 0.5 a hospital can get almost nothing, and a hospital with no shard cannot take part.

## M2.5 Shards: 1,000 images nominal, capacity slack 1.02

Per hospital `h` with `n_h` images:
- Number of shards `K_h = ceil(n_h / 1000)`; capacity `cap_h = floor(1.02 * n_h / K_h)` (computed from the mean bin,
  not the nominal size; with the nominal size leftovers pile into the last shard).
  Builder's choice: `K_h = ceil(n_h / 1000)`. Reason: it keeps every shard at or below 1,020 images; the sources fix the cap rule but not the shard count.
- Unit order: sort by `(-n_pos, -n_images, rank)`, where `rank` is the unit's position in the seeded permutation with
  `derive_seed(seed, "pack", f"H{h}")` (the label is the string hospital id, e.g. `"H0"`), so positive-heaviest first.
- Each unit goes into the shard with the fewest positive images among the shards that still have room
  (`images + n_images(u) <= cap_h`); ties: fewest images, then lowest shard index.
  Builder's choice: positive-heaviest units first, each into the least-positive shard with room. Reason: the allowed sources say only "greedy packing of whole units into bins, balancing positives under a size cap"; this is the plainest greedy rule that does it.
- If no shard has room, the unit goes to the shard with the fewest images (ties: lowest index) and the overflow is
  recorded in the manifest. A test checks overflow does not happen on the real data at the headline settings.

## M2.6 Slices: 5 per shard

Within each shard, units are put into slices `0..4` (training order) in the same unit order as M2.5:
- a unit with `n_pos > 0` goes to the slice with the fewest positives (ties: fewest images, then lowest index);
- a unit with `n_pos == 0` goes to the slice with the fewest images (ties: fewest positives, then lowest index).

There is no capacity limit on a slice (a single unit can exceed one fifth of a shard).
Builder's choice: balanced packing of whole units into slices, positives first. Reason: the sources fix 5 ordered slices of whole units but not the assignment; balancing positives keeps the per-slice class weight (M4.4) defined in every slice.

Inside a slice, images are listed in ascending `image_name` order. Every image of a unit is in the same slice, so every
patient's images lie in exactly one slice of one shard (this is what makes revocation exact, M6).

## M2.7 Manifest

One JSON file per `(seed, mode)`, written atomically:

```json
{
  "seed": 0, "mode": "iid", "non_iid_attempt": null, "subsample": null,
  "config": {"split": [0.7, 0.1, 0.2], "n_hospitals": 6, "dirichlet_alpha": 0.5,
             "shard_size": 1000, "capacity_slack": 1.02, "n_slices": 5},
  "units": {"<unit_id>": {"patients": ["..."], "images": ["..."], "n_pos": 0}},
  "splits": {"train_pool": ["<unit_id>", "..."], "val": ["..."], "test": ["..."]},
  "hospitals": {"H0": ["<unit_id>", "..."], "...": []},
  "shards": [{"id": "H0_S0", "hospital": "H0", "slices": [["<image_name>", "..."], [], [], [], []]}],
  "overflow": [],
  "partition_sha256": "<hex>",
  "provenance": {}
}
```

All id lists are sorted ascending; `shards` is in shard order (M1.1). `partition_sha256` is the SHA-256 of the
canonical JSON (`sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=True`) of the manifest without the keys
`partition_sha256` and `provenance`. Two runs with the same inputs, seed and mode must give the same
`partition_sha256`.
