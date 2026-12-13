"""Tests for mu.merge on small synthetic ingredients (no training).

Purpose: check the RunningSum algebra (and its duplicate-key and empty-sum guards), full_state composition, merge-of-identical, the TIES worked example, two-level merging and CPU/GPU bit identity.
Inputs: hand-made tau/fisher vectors and tiny theta0 dicts.
Outputs: pass/fail.
Claims: all (merges are the single aggregation step of every result).
Spec: M5.2, M5.3, M5.4, M6.3
"""
import pytest
import torch

from mu.merge import RunningSum, full_state, merge, running_sum, task_vector, ties_delta

METHODS = ["uniform", "weighted", "fisher", "ties"]


def _theta0():
    g = torch.Generator().manual_seed(0)
    return {"frozen": torch.randn(3, generator=g), "a": torch.randn(2, 3, generator=g), "b": torch.randn(4, generator=g)}


def _ing(theta0, shard, seed, n=10):
    g = torch.Generator().manual_seed(seed)
    w = {k: theta0[k] + 0.1 * torch.randn(theta0[k].shape, generator=g) for k in ("a", "b")}
    ing = {"shard": shard, "weights": w, "n": n, "fisher": torch.rand(10, generator=g, dtype=torch.float64)}
    ing["tau"] = task_vector(ing, theta0)
    return ing


def test_task_vector_is_flat_float64_difference_in_weight_order():
    t0 = _theta0()
    ing = _ing(t0, "s0", 1)
    assert ing["tau"].dtype == torch.float64 and ing["tau"].shape == (10,)
    assert torch.equal(ing["tau"][:6], (ing["weights"]["a"].double() - t0["a"].double()).flatten())


def test_add_then_remove_restores_sum_exactly():
    rs = RunningSum()
    rs.add("x", torch.tensor([0.5, -0.25, 2.0], dtype=torch.float64), torch.tensor(3.0, dtype=torch.float64))
    n0, d0 = rs.N.clone(), rs.D.clone()
    t, w = torch.tensor([0.125, 1.0, -4.0], dtype=torch.float64), torch.tensor(2.0, dtype=torch.float64)
    rs.add("y", t, w)
    rs.remove("y", t, w)
    assert torch.equal(rs.N, n0) and torch.equal(rs.D, d0)


@pytest.mark.parametrize("method", METHODS)
def test_merge_of_identical_ingredients_is_that_ingredient(method):
    t0 = _theta0()
    one = _ing(t0, "s0", 1)
    # TIES at density 0.2 trims by design, so identity holds there only at density 1.0 (M5.4 vs M5.3)
    out = merge([dict(one, shard=f"s{i}") for i in range(4)], t0, method, **({"density": 1.0} if method == "ties" else {}))
    assert list(out) == ["a", "b"]
    for k in out:
        assert out[k].dtype == torch.float32 and torch.equal(out[k], one["weights"][k])


def test_ties_matches_m5_worked_example():
    tau = torch.tensor([[0.5, -0.1, 0.3, -0.4, 0.0, 0.3],
                        [-0.2, 0.6, 0.1, -0.25, 0.3, -0.7],
                        [0.4, 0.2, -0.6, 0.1, -0.3, 0.2]], dtype=torch.float64)
    got = ties_delta(list(tau), 0.5)
    want = torch.tensor([0.45, 0.6, -0.6, -0.4, 0.0, -0.7], dtype=torch.float64)
    assert torch.allclose(got, want, rtol=0, atol=1e-12)


def test_remerge_by_remove_add_equals_from_scratch():
    t0 = _theta0()
    ings = [_ing(t0, f"s{i}", i) for i in range(3)]
    new = _ing(t0, "s1", 99, n=7)
    rs = RunningSum()
    for i in ings:
        rs.add(i["shard"], i["tau"], torch.tensor(float(i["n"]), dtype=torch.float64))
    rs.remove("s1", ings[1]["tau"], torch.tensor(10.0, dtype=torch.float64))
    rs.add("s1", new["tau"], torch.tensor(7.0, dtype=torch.float64))
    want = merge([ings[0], new, ings[2]], t0, "weighted")
    d = rs.delta()
    got = (torch.cat([t0["a"].double().flatten(), t0["b"].double().flatten()]) + d)
    assert torch.allclose(got[:6].float().reshape(2, 3), want["a"], atol=1e-6)


def test_running_sum_refuses_duplicate_key_and_empty_delta():
    """Carried finding (Task 8 review): a re-merge must never double-add, and removing every shard fails clearly."""
    t, w = torch.tensor([1.0, 2.0], dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    rs = RunningSum()
    with pytest.raises(ValueError, match="empty"):
        rs.delta()
    rs.add("x", t, w)
    with pytest.raises(ValueError, match="already"):
        rs.add("x", t, w)
    rs.remove("x", t, w)
    with pytest.raises(ValueError, match="empty"):
        rs.delta()
    with pytest.raises(ValueError, match="empty"):
        merge([], _theta0(), "uniform")


def test_full_state_composes_frozen_params_and_buffers():
    t0 = _theta0()
    one = _ing(t0, "s0", 1)
    st = full_state(t0, merge([one], t0, "uniform"))
    assert list(st) == list(t0) and torch.equal(st["frozen"], t0["frozen"]) and torch.equal(st["a"], one["weights"]["a"])


@pytest.mark.parametrize("method", ["uniform", "weighted", "fisher"])
def test_two_level_merge_equals_flat(method):
    t0 = _theta0()
    ings = [_ing(t0, f"s{i}", i, n=5 + i) for i in range(4)]
    flat = merge(ings, t0, method)
    h1, h2 = running_sum(ings[:2], method), running_sum(ings[2:], method)
    delta = (h1.N + h2.N) / (h1.D + h2.D)
    base = torch.cat([t0["a"].double().flatten(), t0["b"].double().flatten()])
    two = (base + delta)
    assert torch.equal(two[:6].float().reshape(2, 3), flat["a"]) or torch.allclose(two[:6].float().reshape(2, 3), flat["a"], atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_uniform_merge_cpu_equals_gpu_bit_for_bit():
    g = torch.Generator().manual_seed(3)
    taus = [torch.randn(5000, generator=g, dtype=torch.float64) for _ in range(3)]
    one = torch.tensor(1.0, dtype=torch.float64)

    def run(dev):
        rs = RunningSum()
        for i, t in enumerate(taus):
            rs.add(i, t.to(dev), one.to(dev))
        return rs.delta().cpu()

    assert torch.equal(run("cpu"), run("cuda"))
