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
  Builder's choice: raw features, no standardisation. Reason: standardising with shard statistics would make a withdrawal change every row's input.

## M8.2 Objective (per shard)

For the shard's retained images `j = 1..n`: `x~_j = (x_j, 1)` in float64 (1281-d), labels `y_j`, parameters
`theta = (w, b)` (1281-d, bias last). Class weights as A (M4.4), computed over the shard's retained images:
`c_j = w_pos = n_neg / n_pos` for positives (1 if either count is 0), `c_j = 1` for negatives.

`f(theta) = (1/n) * sum_j c_j * (softplus(z_j) - y_j * z_j) + (lambda / 2) * ||w||^2`, with `z_j = x~_j . theta`.

The bias `b` is not regularised.

- Gradient: `g = (1/n) * X~^T (c * (sigmoid(z) - y)) + lambda * (w, 0)`.
- Hessian: `H = (1/n) * X~^T diag(c * sigmoid(z) * (1 - sigmoid(z))) X~ + lambda * diag(1, ..., 1, 0)`.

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

For a posted head `theta` and the shard's retained data: `grad_norm = ||g(theta)||_2` (M8.2 with that data and
`lambda`), and `certificate = grad_norm / lambda`. Anyone holding the retained features can compute it on any
hardware. An honest retrain has `grad_norm < 1e-10`; a head still fitted to a withdrawn patient has a much larger
gradient on the retained data.

Caveat: the bound "distance to the true optimum <= grad_norm / lambda" follows from lambda-strong convexity, which this
objective has in `w` only, because the bias is not regularised. For the full 1281-d vector the bound needs the bias
regularised too; with the bias unregularised it holds for `w` when `b` is first set to its optimum for that `w`. The
owner is asked to choose (see the Task 2 report); until then the certificate is computed exactly as defined above and
the caveat is reported next to it.

## M8.5 Lambda, chosen on validation only

Grid `lambda in {1e-4, 1e-3, 1e-2, 1e-1}`. For each lambda: fit every shard head (M8.3), merge (M8.6), and compute the
merged head's AUROC on `val`. Per merge method, choose the lambda with the highest val AUROC; ties go to the larger
lambda. The test split is never used. The chosen lambda is used for every later fit and revocation of that run.
Builder's choice: lambda chosen per merge method on the merged head's val AUROC, ties to the larger lambda. Reason: what is deployed is the merged head; a larger lambda gives a stronger certificate.

## M8.6 Merges on the head weights only

Ingredient of shard `i`: `tau_i = theta_i - 0 = theta_i` (1281-d, float64), `n_i`, and the Fisher diagonal of the
logistic model `fisher_i = (1/n) * sum_j p_j (1 - p_j) * x~_j^2` (elementwise square, unweighted, as M4.8). The merges
are exactly M5 applied to these vectors (uniform, weighted, Fisher with floor 1e-12, TIES density 0.2, so
`k = ceil(0.2 * 1281) = 257`). The merged model is the frozen backbone plus the merged head
`theta = N / D` (or the TIES vector).

## M8.7 Revocation

Remove the patient's rows from the affected shard, refit that shard's head from `theta = 0` (M8.3) with the chosen
lambda, recompute its `n` and Fisher, record its certificate on the retained data, and re-merge exactly as M6.3
(closed form for the linear merges, recomputation for TIES). For comparison, also record the certificate of the old
head (not unlearned) on the same retained data. `NotInTrainPool` rules are those of M6.1.
