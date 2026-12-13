import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, pytest
from fmg import grid, masking
from fmg.units import EmpiricalPattern, LabelFreeBaselines, _conf_recall, _strat_sub


def toy(n=3000, seed=0):
    r = np.random.RandomState(seed)
    X = pd.DataFrame({"age": r.normal(40, 10, n), "x1": r.normal(0, 1, n), "x2": r.exponential(1, n),
                      "x3": r.normal(0, 1, n), "c1": r.choice(list("abc"), n).astype(object)})
    return X


def test_grid_unique_paths_and_priority_order():
    us = grid.units()
    assert len({u.path for u in us}) == len(us)
    order = [u.priority for u in us]
    rank = {p: i for i, p in enumerate(["P1", "P2d", "P2e", "P2f", "P2g", "P2b", "P2c", "P2", "P3", "P4", "P5", "P6"])}  # P2b runs before P2
    assert [rank[p] for p in order] == sorted(rank[p] for p in order)
    assert len(grid.units(["P2b"])) == 3 * 6 * 10
    assert len(grid.units(["P1"])) == 5 * 6 * 10


def test_estimate_seconds_uses_ratios():
    recs = [{"status": "ok", "exp": "audit", "arm": "typeaware", "dataset": "A", "model": "LR", "seconds": 10},
            {"status": "ok", "exp": "audit", "arm": "typeaware", "dataset": "B", "model": "LR", "seconds": 20},
            {"status": "ok", "exp": "recovery", "arm": "typeaware", "dataset": "A", "model": "LR", "seconds": 50}]
    u = grid.Unit("P3", "recovery", "B", "typeaware", "LR", 0)
    assert grid.estimate_seconds(u, recs) == pytest.approx(100)
    assert grid.estimate_seconds(grid.Unit("P3", "recovery", "A", "typeaware", "LR", 1), recs) == pytest.approx(50)


def test_empirical_pattern_preserves_rates_and_blocks():
    X = toy(4000)
    spec = masking.MaskSpec(X, ["c1"], "age")
    M = masking.make_mask("BLOCK", X, spec, 0.3, np.random.RandomState(0), ["x1", "x2"])
    ep = EmpiricalPattern().fit(masking.apply_mask(X, M), M, ["age", "x1", "x2", "x3"])
    assert "age" in ep.obs and "x1" not in ep.obs
    S = ep.sample(toy(4000, 1), np.random.RandomState(1))
    j1, j2 = 1, 2
    assert S[:, j1].mean() == pytest.approx(0.3, abs=0.03)
    assert np.array_equal(S[:, j1], S[:, j2])  # co-missingness preserved
    assert not S[:, 0].any()


def test_empirical_pattern_tracks_mar_gradient():
    X = toy(6000)
    spec = masking.MaskSpec(X, ["c1"], "age")
    M = masking.make_mask("MAR", X, spec, 0.3, np.random.RandomState(2))
    ep = EmpiricalPattern().fit(masking.apply_mask(X, M), M, ["age", "x1", "x2", "x3"])
    Xc = toy(6000, 3)
    S = ep.sample(Xc, np.random.RandomState(4))
    old = (Xc.age > Xc.age.median()).to_numpy()
    true_hi = M[(X.age > X.age.median()).to_numpy()].mean() > M[~(X.age > X.age.median()).to_numpy()].mean()
    assert (S[old].mean() > S[~old].mean()) == true_hi


def test_baselines_zero_shift_when_test_equals_calibration():
    r = np.random.RandomState(0)
    s = r.rand(4000); g = r.randint(0, 2, 4000); y = (r.rand(4000) < s).astype(int)
    b = LabelFreeBaselines().fit(s, y, g)
    out = b.predict(s, g)
    assert out["DoC_dR_g0"] == pytest.approx(0, abs=1e-12) and out["DoC_dA"] == pytest.approx(0, abs=1e-12)
    assert abs(out["ATC_dR_g0"]) < 0.02 and abs(out["ATC_dA"]) < 0.02
    assert abs(out["AC_dR_g0"]) < 0.05  # calibrated scores -> AC unbiased


def test_conf_recall_bounds_and_strat_sub():
    s = np.array([0.9, 0.2, 0.7, 0.4]); g = np.zeros(4, int)
    assert 0 <= _conf_recall(s, g) <= 1
    y = np.r_[np.ones(500), np.zeros(1500)].astype(int); g = np.tile([0, 1], 1000)
    idx = _strat_sub(y, g, 400, 0)
    assert len(idx) == 400 and abs(y[idx].mean() - 0.25) < 0.01


def test_transform32_matches_dense_typeaware():
    from fmg import preprocess
    from fmg.units import transform32
    X = toy(9000)
    X.loc[::7, "x1"] = np.nan; X.loc[::5, "c1"] = np.nan
    dense = preprocess.typeaware(["age", "x1", "x2", "x3"], ["c1"]).fit(X)
    sp = preprocess.typeaware(["age", "x1", "x2", "x3"], ["c1"], sparse=True).fit(X)
    A = transform32(sp, X, chunk=1000)
    assert A.dtype == np.float32 and A.shape == dense.transform(X).shape
    assert np.allclose(A, dense.transform(X).astype(np.float32))


def test_hybrids_rules():
    from fmg.hybrid import add_hybrids
    df = pd.DataFrame({"est_dR_g0": [0.10, 0.02, 0.02], "ATC_dR_g0": [0.05, 0.05, 0.20],
                       "est_dA": [0.01, 0.01, 0.01], "ATC_dA": [0.03, 0.03, 0.05]})
    h = add_hybrids(df, margin=0.05)
    assert np.allclose(h.hyb_max_dR_g0, [0.10, 0.05, 0.20])
    assert np.allclose(h.hyb_gate_dR_g0, [0.10, 0.02, 0.20])  # only switches when ATC exceeds by > margin
    assert np.allclose(h.hyb_avg_dR_g0, [0.075, 0.035, 0.11])
    assert np.allclose(h.hyb_gate_FMG, h.hyb_gate_dR_g0 - h.hyb_gate_dA)


def _syn(n, rng):
    z = rng.randn(n)
    return pd.DataFrame(dict(z=z, a=0.5 * z + rng.randn(n), b=rng.randn(n), c=rng.choice(list("xyz"), n)))


def _apply(X, M):
    Xm = X.copy(); Xm["c"] = Xm["c"].astype(object)
    for j, col in enumerate(X.columns):
        Xm.loc[M[:, j], col] = np.nan
    return Xm


def test_replay_mnar_recovers_self_masking():
    from fmg.replay_mnar import ReplayMNAR
    rng = np.random.RandomState(7); n = 4000
    Xc, Xt = _syn(n, rng), _syn(n, rng)
    true_p = lambda X: 1 / (1 + np.exp(-(-1 + X["a"].to_numpy())))
    M = np.zeros((n, 4), bool); M[:, 1] = rng.rand(n) < true_p(Xt)
    rm = ReplayMNAR().fit(Xc, _apply(Xt, M), M, ["z", "a", "b"])
    assert rm.fired
    assert np.corrcoef(rm.p_matrix()[:, 1], true_p(Xc))[0, 1] > 0.9
    assert abs(rm.p_matrix()[:, 1].mean() - M[:, 1].mean()) < 1e-3


def test_replay_mnar_detector_fpr_mcar():
    from fmg.replay_mnar import ReplayMNAR
    fired = 0
    for rep in range(40):
        rng = np.random.RandomState(rep); n = 3000
        Xc, Xt = _syn(n, rng), _syn(n, rng)
        M = np.zeros((n, 4), bool); M[:, 1:] = rng.rand(n, 3) < 0.3
        fired += ReplayMNAR().fit(Xc, _apply(Xt, M), M, ["z", "a", "b"]).fired
    assert fired / 40 <= 0.15  # nominal family-wise level 0.05 (Holm); loose bound for 40 reps


def test_stress_masks_rates_and_shift():
    from fmg.stress import shift_indices, stress_mask
    rng = np.random.RandomState(0); n = 3000
    X = _syn(n, rng).rename(columns={"z": "age", "b": "priors_count"})
    spec = masking.MaskSpec(X, ["c"], "age")
    y = (rng.rand(n) < 0.4).astype(int)
    for scen in ("censor", "ushape", "latent", "covshift"):
        M = stress_mask(scen, X, spec, 0.3, np.random.RandomState(1), y=y)
        assert abs(M[:, spec.maskable].mean() - 0.3) < 0.02 and not M[:, ~spec.maskable].any()
    M = stress_mask("censor", X, spec, 0.3, np.random.RandomState(1))
    a = X["a"].to_numpy(); j = list(X.columns).index("a")
    assert a[M[:, j]].min() >= a[~M[:, j]].max()  # hard censoring above a quantile
    _, sh = shift_indices(X, n, np.random.RandomState(2))
    assert 0.35 < sh.mean() < 0.65


def test_guard_g1_shift_test():
    from fmg.guards import g1_shift_test
    rng = np.random.RandomState(0)
    a = rng.randn(2000, 1)
    assert g1_shift_test(a, rng.randn(2000, 1))[1] > 0.01
    assert g1_shift_test(a, rng.randn(2000, 1) + 0.3)[1] < 1e-4


def test_guard_g2_falsifies_shift_but_not_true_mnar():
    from fmg.guards import g2_falsify
    from fmg.replay_mnar import ReplayMNAR
    n = 4000
    rng = np.random.RandomState(3)
    Xc = _syn(n, rng)
    # true self-masking on `a` (correlated with z): model should not be falsified
    Xt = _syn(n, rng); pt = 1 / (1 + np.exp(-(-1 + 1.5 * Xt["a"].to_numpy())))
    M = np.zeros((n, 4), bool); M[:, 1] = rng.rand(n) < pt; M[:, 2] = rng.rand(n) < 0.2
    rm = ReplayMNAR().fit(Xc, _apply(Xt, M), M, ["z", "a", "b"])
    assert rm.fired and not g2_falsify(rm, Xc, _apply(Xt, M), M, ["z", "a", "b"])[0]
    # covariate shift on `a` alone (b observed, independent) + MCAR: a shifted, missingness independent
    Xs = _syn(n, rng); Xs["a"] = Xs["a"] + 0.8
    M = np.zeros((n, 4), bool); M[:, 1] = rng.rand(n) < 0.3; M[:, 2] = rng.rand(n) < 0.2
    Xs["b"] = 0.8 * Xs["a"] + 0.6 * rng.randn(n); Xc2 = Xc.copy(); Xc2["b"] = 0.8 * Xc2["a"] + 0.6 * rng.randn(n)
    rm = ReplayMNAR().fit(Xc2, _apply(Xs, M), M, ["z", "a", "b"])
    assert rm.fired and g2_falsify(rm, Xc2, _apply(Xs, M), M, ["z", "a", "b"])[0]


def test_g1_permutation_null_and_power():
    from fmg.guards import g1_perm_test
    rng = np.random.RandomState(1)
    assert g1_perm_test(rng.randn(400, 3), rng.randn(400, 3), 0, 30)[1] > 0.05
    assert g1_perm_test(rng.randn(400, 3), rng.randn(400, 3) + 0.5, 0, 30)[1] <= 1 / 31 + 1e-12


def test_conservative_policy():
    from fmg.guards import add_conservative
    df = pd.DataFrame({"g1_fired": [0, 1, 0], "g2_fired": [0, 0, 1], "est_dR_g0": [0.1, 0.02, 0.2],
                       "ATC_dR_g0": [0.3, 0.06, 0.1], "mnarG12_dR_g0": [0.05, 0.02, 0.2]})
    assert add_conservative(df).cons_dR_g0.tolist() == [0.05, 0.06, 0.2]


def test_final_policy_frozen_rules():
    from fmg.final_policy import final_policy
    rng = np.random.RandomState(5); n = 2000
    score = lambda X: 1 / (1 + np.exp(-(X["a"].astype(float).fillna(0).to_numpy() + 0.5 * X["z"].to_numpy())))

    def batch(shift=0.0):
        X = _syn(n, rng); X["z"] = X["z"] + shift
        y = (rng.rand(n) < score(X)).astype(int); g = (rng.rand(n) < 0.5).astype(int)
        return X, y, g
    Xc, yc, gc = batch()
    Xt, _, gt = batch()
    M = np.zeros((n, 4), bool); M[:, 1:] = rng.rand(n, 3) < 0.3          # MCAR, z always observed
    o = final_policy(score, Xc, yc, gc, _apply(Xt, M), M, gt, ["z", "a", "b"], seed=0)
    assert not o["detector"] and not o["flagged"] and o["dR"] == o["replay"] == o["core"]
    assert o["alarm"] == (o["dR"] >= 0.05)
    Xs, _, gs = batch(shift=0.6)                                          # shift on the always-observed z
    o = final_policy(score, Xc, yc, gc, _apply(Xs, M), M, gs, ["z", "a", "b"], seed=0)
    assert o["g1"] and o["flagged"] and o["dR"] == max(o["replay"], o["ATC"]) and o["flag"]
