import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd, pytest
from fmg import masking, metrics, protocol, recovery, stats
from fmg.data import Dataset


def toy(n=3000, seed=0):
    r = np.random.RandomState(seed)
    X = pd.DataFrame({"age": r.normal(40, 10, n), "x1": r.normal(0, 1, n), "x2": r.exponential(1, n),
                      "c1": r.choice(list("abcd"), n, p=[.5, .3, .15, .05]).astype(object)})
    y = (X.x1 + r.normal(0, 1, n) > 0).astype(int).to_numpy()
    g = r.randint(0, 2, n)
    return Dataset("toy", X, y, g, ["c1"], "age", {})


def test_decomposition_sums_exactly():
    r = np.random.RandomState(1)
    for _ in range(50):
        y, g = r.randint(0, 2, 500), r.randint(0, 2, 500)
        c = metrics.contrast(metrics.point(y, g, r.randint(0, 2, 500)), metrics.point(y, g, r.randint(0, 2, 500)))
        assert c["prevalence_term"] + c["subgroup_excess"] == pytest.approx(c["FMG"], abs=1e-12)
        assert c["FMG"] == pytest.approx(c["dR_g0"] - c["dA"], abs=1e-12)
        assert c["between_group"] == pytest.approx(c["dR_g0"] - c["dR_g1"], abs=1e-12)


def test_metric_identities():
    y = np.array([1, 1, 0, 0, 1, 0]); g = np.array([0, 0, 0, 1, 1, 1]); p = np.array([1, 0, 1, 0, 1, 1])
    m = metrics.point(y, g, p)
    assert m["acc"] == pytest.approx(3 / 6)
    assert m["rec_g0"] == pytest.approx(0.5) and m["rec_g1"] == pytest.approx(1.0)
    assert m["tpr_all"] == pytest.approx(2 / 3)
    assert m["fpr_g0"] == pytest.approx(1.0) and m["fpr_g1"] == pytest.approx(0.5)
    c = metrics.contrast(m, m)
    assert all(abs(v) < 1e-12 for v in c.values())


@pytest.mark.parametrize("mech", ["MCAR", "MAR", "MNAR"])
@pytest.mark.parametrize("rate", [0.1, 0.2, 0.3, 0.4])
def test_masking_rate_accuracy(mech, rate):
    ds = toy(4000)
    spec = masking.MaskSpec(ds.X, ds.categorical, ds.driver)
    M = masking.make_mask(mech, ds.X, spec, rate, np.random.RandomState(3))
    assert not M[:, ~spec.maskable].any()  # driver never masked
    assert M[:, spec.maskable].mean() == pytest.approx(rate, abs=0.02)


def test_block_rate():
    ds = toy(4000)
    spec = masking.MaskSpec(ds.X, ds.categorical, ds.driver)
    M = masking.make_mask("BLOCK", ds.X, spec, 0.3, np.random.RandomState(0), ["x1", "c1"])
    rows = M.any(1)
    assert rows.mean() == pytest.approx(0.3, abs=0.03)
    assert (M[rows][:, [1, 3]]).all()


def test_mar_never_depends_on_masked_values():
    ds = toy(3000)
    spec = masking.MaskSpec(ds.X, ds.categorical, ds.driver)
    X2 = ds.X.copy()
    X2[["x1", "x2"]] = np.random.RandomState(9).normal(size=(len(X2), 2)) * 100
    X2["c1"] = "zzz"
    M1 = masking.make_mask("MAR", ds.X, spec, 0.3, np.random.RandomState(5))
    M2 = masking.make_mask("MAR", X2, spec, 0.3, np.random.RandomState(5))
    assert np.array_equal(M1, M2)  # identical driver + rng -> identical mask regardless of masked values


def test_mnar_depends_on_own_value():
    ds = toy(6000)
    spec = masking.MaskSpec(ds.X, ds.categorical, ds.driver)
    M = masking.make_mask("MNAR", ds.X, spec, 0.3, np.random.RandomState(1))
    j = list(ds.X.columns).index("x1")
    hi = ds.X.x1 > ds.X.x1.median()
    assert M[hi.values, j].mean() > M[~hi.values, j].mean() + 0.1


def test_split_no_leakage_and_stratified():
    ds = toy(2000)
    tr, cal, te = protocol.split(ds, 0)
    assert len(set(tr) | set(cal) | set(te)) == 2000
    assert not (set(tr) & set(te) or set(cal) & set(te) or set(tr) & set(cal))
    assert abs(len(tr) / 2000 - 0.6) < 0.01 and abs(len(te) / 2000 - 0.2) < 0.01
    s = ds.y * 2 + ds.g
    for idx in (tr, cal, te):
        assert np.allclose(np.bincount(s[idx], minlength=4) / len(idx), np.bincount(s, minlength=4) / 2000, atol=0.01)


def test_preprocessing_fit_on_train_only():
    from fmg import preprocess
    ds = toy(2000); tr, _, te = protocol.split(ds, 0)
    Xtr, Xte = ds.X.iloc[tr], ds.X.iloc[te].copy()
    p = preprocess.typeaware(ds.numeric, ds.categorical).fit(Xtr)
    Xte["x1"] = 1e6
    p2 = preprocess.typeaware(ds.numeric, ds.categorical).fit(Xtr)
    assert np.allclose(p.transform(Xtr), p2.transform(Xtr))
    leg = preprocess.LegacyArm().fit(Xtr, ds.categorical)
    Z = leg.transform(Xte)
    assert np.isfinite(Z).all()


def test_mask_rng_deterministic_and_shared():
    a = protocol.mask_rng(3, "MAR", 0.2, 1).rand(5); b = protocol.mask_rng(3, "MAR", 0.2, 1).rand(5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, protocol.mask_rng(3, "MAR", 0.2, 2).rand(5))


def test_fars_uses_constraint():
    cal = {"a": {"acc": 0.85, "dR_g0": 0.10}, "b": {"acc": 0.845, "dR_g0": 0.02}, "c": {"acc": 0.80, "dR_g0": -0.1}}
    assert recovery.fars_select(cal, 0.01) == "b"
    assert recovery.fars_select(cal, 0.001) == "a"
    assert recovery.acc_select(cal) == "a"


def test_stats_helpers():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    t, p = stats.nb_ttest([0.1, 0.12, 0.09, 0.11, 0.1], 1 / 3)
    t0 = np.mean([0.1, 0.12, 0.09, 0.11, 0.1]) / np.sqrt(np.var([0.1, 0.12, 0.09, 0.11, 0.1], ddof=1) / 5)
    assert 0 < t < t0  # correction inflates variance
