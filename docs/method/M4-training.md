# M4. Shard training (recipe A): slices, checkpoints, ingredient, Fisher diagonal

Each shard is trained independently from theta0 (M3.2) on its own images, slice by slice. Shards never see each
other's updates. `exclude` is a set of image names left out (empty for normal training; a withdrawn patient's images
in M6).

## M4.1 Hyperparameters

| item | value |
|---|---|
| optimiser | AdamW, lr 1e-4, weight decay 1e-4, betas (0.9, 0.999), eps 1e-8, one parameter group of all trainable parameters |
| batch size | 64; the last, smaller batch of an epoch is kept |
| epochs | 4 per slice, slices 0..4 in order, so 20 epochs per shard |
| learning-rate schedule | none (constant) |
| loss | class-weighted binary cross-entropy on the logit (M4.4) |
| augmentation | flips and 90-degree rotations (M4.5) |
| precision | mixed precision on GPU (M4.6) |

Builder's choice: AdamW betas and eps at the PyTorch defaults, no schedule, last partial batch kept, weight decay on every trainable parameter. Reason: the sources fix only lr, weight decay, batch size and epochs.

## M4.2 Order of work for one shard

```
state = (theta0 trainable weights, fresh AdamW, fresh GradScaler)       # or a loaded checkpoint, see M6
for k in start_slice .. 4:
    images = sorted(slice_k \ exclude)
    if images is empty: save checkpoint k unchanged; continue          # an emptied slice is a no-op
    w_pos = class weight of `images` (M4.4)
    for e in 0..3:
        E = 4 * k + e                                                   # epoch index within the shard, 0..19
        torch.manual_seed(derive_seed(seed, "torch", shard_id, E))     # dropout and stochastic depth
        order = default_rng(derive_seed(seed, "order", shard_id, E)).permutation(len(images))
        for each batch of 64 in that order: augment (M4.5), forward, loss, backward, AdamW step
    save checkpoint k (M4.7)
Fisher pass over sorted(all shard images \ exclude) (M4.8)
```

## M4.3 Seeds

All randomness in a slice depends only on `(seed, shard_id, E)` and the slice's own image list, never on other slices
or on how many steps came before. So training slices `k..4` from checkpoint `k-1` performs exactly the same
computation as training them in a run that started at slice 0.
Builder's choice: reseed torch, batch order and augmentation at every epoch from `(seed, shard_id, epoch)`. Reason: the sources require exact resume (they restore RNG state from checkpoints); reseeding per epoch gives the same guarantee without depending on RNG state files.
Checkpoints still store the RNG states (M4.7), as the sources do.

## M4.4 Class weighting

For the image set the loss is computed over (here: the retained images of the current slice), with `n_pos` positive
and `n_neg` negative images: `w_pos = n_neg / n_pos`, or `w_pos = 1` when `n_pos == 0` or `n_neg == 0`. Loss per batch:
`mean_j c_j * (softplus(z_j) - y_j * z_j)`, with `c_j = w_pos` for positives and 1 for negatives, which is
`BCEWithLogitsLoss(pos_weight=w_pos, reduction="mean")`.
Builder's choice: positive weight `n_neg / n_pos` computed per slice. Reason: the sources say only "class-weighted"; computing it per slice means removing a patient never changes the weight of an earlier slice, which revocation exactness needs.

## M4.5 Augmentation: flips and 90-degree rotations

For image `name` at shard epoch `E`: `g = derive_seed(seed, "augment", name, E)`, `k = g % 4`, `flip = (g // 4) % 2`.
On the `uint8` image tensor `(3, 256, 256)`: if `flip`, reverse the width axis; then `torch.rot90(x, k, dims=(1, 2))`.
Normalisation (M3.1) comes after augmentation. Nothing else (no crops, colour or scale changes).
Builder's choice: one draw from the 8 flips-and-rotations, keyed on the image name and epoch. Reason: the sources fix flips plus 90-degree rotations keyed on the image name (not its storage row); uniform over the 8 symmetries of a square covers both.

## M4.6 Precision

On GPU the forward pass and loss run under `torch.autocast("cuda", dtype=torch.float16)` with a
`torch.amp.GradScaler("cuda")` at its default settings; weights and AdamW state stay float32. On CPU (tests) there is
no autocast and the scaler is disabled.
Builder's choice: float16 autocast with the default GradScaler. Reason: the sources checkpoint a GradScaler state, which implies mixed precision, but do not state the dtype.

## M4.7 Checkpoint after each slice

Checkpoint `k` (the state after slice `k`) holds: the trainable weights, the full AdamW state (step counts and both
moments), the GradScaler state, the torch CPU and CUDA RNG states, and `k`. Loading a checkpoint deep-copies it, so
resuming never mutates the stored one (loading AdamW state in place once changed a stored step counter).

## M4.8 Fisher diagonal

After slice 4, with the final weights, `model.eval()`, float32 parameters, cuDNN TF32 convolutions (PyTorch default), no autocast, no augmentation, over every retained
image of the shard in ascending `image_name` order:
`F = (1/n) * sum_j p_j (1 - p_j) * (dz_j / dtheta)^2`, where `z_j` is the logit of image `j`, `p_j = sigmoid(z_j)`,
`theta` the trainable parameters, the square elementwise, per-example gradients (batch of one, or an exactly
equivalent per-example method), accumulated in float64, divided by `n` as a float64 tensor.
Builder's choice: the exact expected Fisher of the Bernoulli output, unweighted by class. Reason: it is Matena and Raffel's definition (expectation over the model's own predictive distribution), computed in closed form for a binary output, so no label sampling and no random stream.
The Fisher pass always covers the whole shard, whatever slice a retrain resumed from.

## M4.9 Ingredient

The result of training one shard, stored and never overwritten (a revocation writes a new version):

| field | content |
|---|---|
| `shard` | shard id |
| `weights` | final trainable weights, float32, by name |
| `tau` | task vector `float64(weights) - float64(theta0 trainable)`, flat in M3.3 order |
| `fisher` | Fisher diagonal, float64, flat in the same order |
| `n` | number of retained training images |
| `checkpoints` | checkpoints 0..4 (M4.7) |
| `sha256` | `tensor_sha256` of `{"weights.<name>": ..., "fisher": ...}` |

Two trainings with the same theta0, shard, seed and `exclude` must give the same `sha256` on the same hardware class
and thread count.
