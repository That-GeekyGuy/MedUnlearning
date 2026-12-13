# M3. Model (recipe A): EfficientNet-B0, theta0, trainable set, frozen BatchNorm

## M3.1 Architecture

- `torchvision.models.efficientnet_b0` with ImageNet weights (`EfficientNet_B0_Weights.IMAGENET1K_V1`).
- The classifier keeps its dropout (`classifier.0`, p = 0.2) and replaces `classifier.1` by `nn.Linear(1280, 1)`:
  one logit `z`; the predicted probability of malignant is `sigmoid(z)`.
  Builder's choice: a single logit with a sigmoid, not two classes. Reason: the task is binary, and a 1-output head gives exactly the trainable parameter count stated in the allowed sources (M3.3).
- Input: 256 x 256 RGB from the cache (M1.7), converted to float as `x / 255`, then normalised per channel with the
  ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
  Builder's choice: ImageNet normalisation. Reason: it is what the pretrained weights expect; the sources do not state it.

## M3.2 theta0, the shared starting weights

- Built once per base seed: call `torch.manual_seed(derive_seed(seed, "theta0"))` on CPU immediately before creating
  the new `nn.Linear(1280, 1)`, which keeps PyTorch's default initialisation.
  Builder's choice: default `nn.Linear` initialisation under a seed derived from the base seed. Reason: the sources say "a freshly initialised classifier head, seeded the same way every time" without naming the scheme.
- theta0 is saved once, its `tensor_sha256` (M1.1) is recorded, and every later stage loads it from disk and checks
  the hash. It is never rebuilt elsewhere: the seeded head initialisation depends on the CPU's vector instruction set,
  so a rebuild on another machine can give different bits.
- Every shard of a run starts from the same theta0, so all task vectors live in one coordinate system.

## M3.3 Trainable set

- Trainable = every parameter whose name starts with `features.7.`, `features.8.` or `classifier.` (the last
  MBConv block, the final 1x1 conv block, and the head), BatchNorm affine weights and biases inside them included.
  Every other parameter has `requires_grad = False`.
- The trainable names are listed in `model.named_parameters()` order; that order defines the flat vector used by
  merges (M5.1).
- Check: the trainable parameter count is 1,130,673 (717,232 in `features.7`, 412,160 in `features.8`, 1,281 in the
  head). A different count means the architecture or the trainable rule is wrong.

## M3.4 Module modes

- **Training (recipe A):** `model.train()`, then every `BatchNorm2d` module is put back in `eval()` mode. BatchNorm
  uses and keeps its ImageNet running statistics (never updated); dropout and stochastic depth stay active in every
  block, frozen blocks included. Frozen BatchNorm is what makes weight-space merges linear and removes any BatchNorm
  recalibration after a merge.
- **Evaluation, Fisher pass, feature extraction:** `model.eval()` (everything off).
- The random draws of dropout and stochastic depth are what make per-epoch seeding necessary (M4.3).
