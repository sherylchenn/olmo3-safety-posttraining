import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from olmo_safety.analysis.stats import cluster_bootstrap, holm, mcnemar_exact, newcombe_paired_ci, wilson_ci


def test_wilson_known_value():
    # 10/20: Wilson 95% interval is about (0.299, 0.701)
    lo, hi = wilson_ci(10, 20)
    assert lo == pytest.approx(0.2993, abs=1e-3) and hi == pytest.approx(0.7007, abs=1e-3)


def test_wilson_edges():
    assert wilson_ci(0, 10)[0] == 0.0
    assert wilson_ci(10, 10)[1] == pytest.approx(1.0)
    assert all(np.isnan(wilson_ci(0, 0)))


def test_newcombe_contains_estimate_and_is_bounded():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(5, 300))
        b = rng.integers(0, 2, n)
        a = np.where(rng.random(n) < 0.8, b, 1 - b)
        d, lo, hi = newcombe_paired_ci(b, a)
        assert -1 <= lo <= d <= hi <= 1
        assert d == pytest.approx(a.mean() - b.mean())


def test_newcombe_no_change_has_width():
    b = np.array([1] * 10 + [0] * 90)
    d, lo, hi = newcombe_paired_ci(b, b.copy())
    assert d == 0 and lo < 0 < hi


def test_newcombe_symmetry():
    b = [1] * 8 + [0] * 5 + [1] * 4 + [0] * 5
    a = [1] * 8 + [1] * 5 + [0] * 4 + [0] * 5
    d1, lo1, hi1 = newcombe_paired_ci(b, a)
    d2, lo2, hi2 = newcombe_paired_ci(a, b)
    assert d1 == pytest.approx(-d2) and lo1 == pytest.approx(-hi2) and hi1 == pytest.approx(-lo2)


def test_newcombe_coverage_close_to_nominal():
    # Simulated paired data with a true difference of 0.10; 95% intervals should cover ~95% of the time.
    rng = np.random.default_rng(1)
    hits, reps, n = 0, 1500, 150
    probs = np.array([0.15, 0.15, 0.25, 0.45])  # (1,1) (1,0) (0,1) (0,0): p_before=.30, p_after=.40
    for _ in range(reps):
        cells = rng.choice(4, size=n, p=probs)
        before = np.isin(cells, [0, 1]).astype(int)
        after = np.isin(cells, [0, 2]).astype(int)
        _, lo, hi = newcombe_paired_ci(before, after)
        hits += lo <= 0.10 <= hi
    assert 0.93 <= hits / reps <= 0.975


def test_mcnemar_matches_binomial():
    before = [1] * 10 + [0] * 3 + [1] * 20
    after = [0] * 10 + [1] * 3 + [1] * 20
    assert mcnemar_exact(before, after) == pytest.approx(sps.binomtest(3, 13, 0.5).pvalue)
    assert mcnemar_exact([0, 1], [0, 1]) == 1.0


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = np.array([0.01, 0.04, 0.03, 0.2, np.nan, 0.001])
    ok = ~np.isnan(p)
    expected = multipletests(p[ok], method="holm")[1]
    got = holm(p)
    assert np.isnan(got[4])
    assert np.allclose(got[ok], expected)


def test_cluster_bootstrap_keeps_clusters():
    df = pd.DataFrame({"c": np.repeat(np.arange(50), 4), "x": np.repeat(np.arange(50) % 2, 4)})
    est, lo, hi = cluster_bootstrap(df, "c", lambda d: d["x"].mean(), 300, 1)
    assert est == pytest.approx(0.5) and lo < 0.5 < hi
