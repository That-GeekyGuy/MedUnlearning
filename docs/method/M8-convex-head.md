# M8. Recipe B: certified convex head

Recipe B replaces recipe A's trained last block and head by a convex problem on frozen features: per shard, an
L2-regularised logistic regression. Its optimum is unique, so a withdrawal can be checked on any hardware by a
certificate instead of a bit-exact replay. B uses the same data, splits, hospitals and shards as A (M1, M2); slices are
not used.

## M8.1 Features

- Backbone: EfficientNet-B0 with ImageNet weights (M3.1), **all layers in `eval()`**, nothing trained.
- Feature of an image: the 1280-d output of the global average pool (`model.avgpool`, flattened), before the
  classifier's dropout and linear layer.
- Input: the cached 256 px image (M1.7), ImageNet normalisation (M3.1), no augmentation.
- Computed once per image on GPU in float32 (batch 256), stored as float32 `(N, 1280)` in ascending `image_name`
  order, with the `tensor_sha256` (M1.1) of the array recorded. Features computed on different hardware are never
  mixed.
  Builder's choice: TF32 off for the extraction (cuDNN and matmul), deterministic algorithms on. Reason: "float32" means true float32, and PyTorch enables TF32 convolutions by default.
  Builder's choice: raw features, no standardisation. Reason: standardising with shard statistics would make a withdrawal change every row's input.

## M8.2 Objective (per shard)

For the shard's retained images `j = 1..n`: `x~_j = (x_j, 1)` in float64 (1281-d), labels `y_j`, parameters
`theta = (w, b)` (1281-d, bias last). Class weights as A (M4.4), computed over the shard's retained images:
`c_j = w_pos = n_neg / n_pos` for positives (1 if either count is 0), `c_j = 1` for negatives.

`f(theta) = (1/n) * sum_j c_j * (softplus(z_j) - y_j * z_j) + (lambda / 2) * ||theta||^2`, with `z_j = x~_j . theta`.

All 1281 coordinates are regularised, the bias included. This overrides plan Task 2 Step 2 ("bias unregularised") per
Controller Ruling 5.

- Gradient: `g = (1/n) * X~^T (c * (sigmoid(z) - y)) + lambda * theta`.
- Hessian: `H = (1/n) * X~^T diag(c * sigmoid(z) * (1 - sigmoid(z))) X~ + lambda * I`.

The loss term is convex and the penalty makes `f` lambda-strongly convex (`H >= lambda * I` everywhere), so `f` has
exactly one minimiser `theta*`, Newton's method converges to it even when a shard has no positive (or no negative)
image, and for any `theta`: `||theta - theta*||_2 <= ||g(theta)||_2 / lambda` for the full 1281-d vector.

## M8.3 Newton solver in float64

- Start at `theta = 0` (the head's theta0 is the zero vector).
- Repeat: compute `g`; stop when `||g||_2 < 1e-10`; solve `H d = g` (Cholesky); step `theta <- theta - t * d` with
  `t = 1` halved until `f(theta - t d) <= f(theta) - 1e-4 * t * g . d` (at most 50 halvings), except that the full
  step is taken without the test once `||g||_2 < 1e-6`.
  Builder's choice: Armijo backtracking (c = 1e-4) with full steps below gradient norm 1e-6. Reason: near the optimum float64 cannot resolve the Armijo decrease, while pure Newton converges there.
- At most 100 iterations; not reaching the tolerance is an error, never a silently returned head.
- All linear algebra runs in float64 on CPU with `torch.set_num_threads(1)` set inside the solver (the caller's
  setting is restored afterwards), so the same inputs give the same bytes whatever thread count the caller uses.
  Builder's choice: pin the solver to one thread internally. Reason: thread count changes floating-point reduction order on CPU.

## M8.4 Certificate

For a posted head `theta` and the shard's current retained data: `grad_norm = ||g(theta)||_2` (M8.2 with that data
and the run's lambda), and `certificate = grad_norm / lambda`. By M8.2 the certificate bounds the distance from
`theta` to the unique honest optimum on the retained data. Anyone holding the retained features can compute it on any
hardware. An honest retrain has `grad_norm < 1e-10`; a head still fitted to a withdrawn patient has a much larger
gradient on the retained data.

## M8.5 Lambda: one per run, chosen on validation only

Grid `lambda in {1e-4, 1e-3, 1e-2, 1e-1}`. For each lambda: fit every shard head (M8.3), merge them with TIES (M8.6;
TIES is the first primary merge of the headline settings), and compute the merged head's AUROC on `val`. The run
`(seed, mode)` uses the single lambda with the highest val AUROC; ties go to the smaller lambda. Every shard head,
certificate, merge method and revocation of that run uses this one lambda. The test split is never used.
(Controller ruling.)

## M8.6 Merges on the head weights only

Ingredient of shard `i`: `tau_i = theta_i - 0 = theta_i` (1281-d, float64), `n_i`, and the Fisher diagonal of the
logistic model `fisher_i = (1/n) * sum_j p_j (1 - p_j) * x~_j^2` (elementwise square, unweighted, as M4.8). The merges
are exactly M5 applied to these vectors (uniform, weighted, Fisher with floor 1e-12, TIES density 0.2, so
`k = ceil(0.2 * 1281) = 257`). The merged model is the frozen backbone plus the merged head
`theta = N / D` (or the TIES vector).

## M8.7 Revocation

The shard's `exclude` set is cumulative, as in M6.2: every image withdrawn from that shard so far. Remove those rows
from the shard, refit the head from `theta = 0` (M8.3) with the run's lambda on the current retained set, recompute
its `n` and Fisher, record its certificate on that retained set, and re-merge exactly as M6.3 (closed form for the
linear merges against the shard's current ingredient version, recomputation for TIES). For comparison, also record
the certificate of the previous head version (not unlearned) on the same retained set. `NotInTrainPool` rules are
those of M6.1.
A shard emptied by withdrawals has, as its exact minimiser, `theta = 0` (only the regulariser remains, gradient exactly 0): its ingredient is `tau = 0`, `n = 0`, Fisher 0 (the M5 floor applies at merge), certificate 0, and the previous version's certificate on the empty set is `||lambda * theta_prev|| / lambda = ||theta_prev||` (amended by controller Ruling 14).
