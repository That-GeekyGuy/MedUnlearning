# M5. Merges: uniform, weighted, Fisher, TIES

A merge combines the shard ingredients in weight space; no training data is used. Primary merges: **TIES** (density
0.2) and **Fisher**. Comparison merges: **uniform** and **weighted** (by sample count). Greedy and learned soups need
central validation images; they are centralised references for project 2 and are not specified here.

## M5.1 Inputs and the merged model

- `tau_i` (float64, flat vector over the trainable parameters in M3.3 order), `fisher_i`, `n_i` for every shard `i`,
  taken in shard order (M1.1).
- Merged model: trainable parameters `theta0_trainable + Delta`, computed in float64 and cast to float32; every
  frozen parameter and every BatchNorm statistic is theta0's.
- Merges run on CPU in float64.
  Builder's choice: merge on CPU in float64. Reason: the sources keep task vectors in float64 for merge precision; CPU avoids the GPU's reciprocal division.

## M5.2 Linear merges and the running sum

Uniform, weighted and Fisher are one formula with different weights `w_i`:

`N = sum_i w_i * tau_i`, `D = sum_i w_i`, `Delta = N / D` (elementwise, `/` between tensors)

| merge | `w_i` |
|---|---|
| uniform | 1 (a scalar tensor) |
| weighted | `n_i` (a scalar tensor) |
| fisher | `max(fisher_i, 1e-12)` (a vector, elementwise) |

Builder's choice: Fisher floor 1e-12. Reason: it only prevents 0/0 for coordinates no shard's data moves, without flattening real per-coordinate weights.

`RunningSum` keeps `N` and `D` in float64, adding ingredients in shard order. `add(key, tau, w)` does
`N += w * tau; D += w`; `remove(key, tau, w)` does `N -= w * tau; D -= w`, with the exact `w` and `tau` stored for that
key. Removing a shard and adding its replacement is the closed-form re-merge (M6.3). The same `RunningSum` code
builds every merge, so a from-scratch merge and an updated one differ only by float64 association order.

## M5.3 TIES (Yadav et al. 2023), density 0.2

For the `K` task vectors `tau_1..tau_K` of length `P`:

1. **Trim.** `k = ceil(0.2 * P)`. For each `i`, keep the `k` entries of largest `|tau_i|` and set the rest to 0,
   giving `t_i`. Ties in magnitude are broken by the lower index (a stable descending sort of `|tau_i|`).
   Builder's choice: exactly `k = ceil(density * P)` entries kept, ties to the lower index. Reason: the paper keeps the "top-k%" without saying how ties at the threshold are handled.
2. **Elect sign.** `s = sign(sum_i t_i)` per coordinate, in {-1, 0, +1} (the sign of the larger total mass).
3. **Disjoint mean.** Per coordinate `p`, let `A_p = {i : t_i[p] != 0 and sign(t_i[p]) == s[p]}`.
   `Delta[p] = sum_{i in A_p} t_i[p] / |A_p|` if `A_p` is non-empty, else 0. Where `s[p] == 0`, `Delta[p] = 0`.
   Builder's choice: a coordinate whose trimmed values sum to exactly 0 gets 0. Reason: the paper leaves this case open; 0 is the neutral value of a task vector.
4. Scaling factor 1 (no extra lambda). TIES is not a sum, so it is recomputed from the stored task vectors after any
   change.

**Worked example** (`K = 3`, `P = 6`, density 0.5, so `k = 3`):

| | p0 | p1 | p2 | p3 | p4 | p5 |
|---|---|---|---|---|---|---|
| tau_1 | 0.5 | -0.1 | 0.3 | -0.4 | 0.0 | 0.3 |
| tau_2 | -0.2 | 0.6 | 0.1 | -0.25 | 0.3 | -0.7 |
| tau_3 | 0.4 | 0.2 | -0.6 | 0.1 | -0.3 | 0.2 |
| t_1 (p2 and p5 tie at 0.3; p2 kept) | 0.5 | 0 | 0.3 | -0.4 | 0 | 0 |
| t_2 | 0 | 0.6 | 0 | 0 | 0.3 | -0.7 |
| t_3 | 0.4 | 0 | -0.6 | 0 | -0.3 | 0 |
| sum | 0.9 | 0.6 | -0.3 | -0.4 | 0.0 | -0.7 |
| elected sign | + | + | - | - | 0 | - |
| Delta | 0.45 | 0.6 | -0.6 | -0.4 | 0 | -0.7 |

## M5.4 Required properties

- Merging `K` identical ingredients returns that ingredient. The identity holds for uniform, weighted and Fisher, and
  for TIES only at density 1.0 (amended by controller Ruling 11).
- `add` then `remove` of the same ingredient restores `N` and `D` (checked with exact equality on representable test
  values).
- The uniform merge computed on CPU and on GPU is bit-identical (division by a tensor).
- For the linear merges, adding the per-hospital sums `(N_h, D_h)` and then dividing equals the flat merge over all
  shards (two-level merging is the same merge).
  Builder's choice: test the two-level identity. Reason: it follows from the running-sum algebra (formal foundations Part A) and checks that per-hospital sums can be combined.
