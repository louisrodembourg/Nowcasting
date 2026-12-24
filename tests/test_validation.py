import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import LinearRegression

from src.correlation.validation import (
    circular_shift_pvalue, delta_ic_ci, forward_return, hac_pvalue, holm, ic_inference,
    long_short_sharpe, purged_walk_forward, walk_forward_predict,
)


def _persistent(rng, n, phi=0.97):
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.standard_normal()
    return x


def _overlapping_noise(rng, n, h):
    return np.convolve(rng.standard_normal(n + h - 1), np.ones(h), "valid")


@pytest.mark.parametrize("horizon", [5, 21])
def test_purge_keeps_every_training_label_out_of_the_test_block(horizon):
    for train, test in purged_walk_forward(1000, embargo=horizon):
        last_day_seen_in_training = (train.stop - 1) + horizon   # end of the last label
        assert last_day_seen_in_training < test.start


def test_without_purge_the_last_labels_overlap_the_test_block():
    train, test = next(purged_walk_forward(1000, embargo=0))
    assert (train.stop - 1) + 21 >= test.start


def test_test_blocks_cover_every_day_after_the_initial_window_once():
    covered = np.concatenate([np.arange(1000)[test] for _, test in purged_walk_forward(1000, embargo=10)])
    assert np.array_equal(covered, np.arange(252, 1000))


def test_predictions_do_not_depend_on_later_data():
    rng = np.random.default_rng(0)
    X, y, h = rng.standard_normal((500, 2)), rng.standard_normal(500), 10
    before = walk_forward_predict(X, y, LinearRegression, embargo=h)
    X_changed, y_changed = X.copy(), y.copy()
    X_changed[315:] += 100                # everything after the first test block (252-314)
    y_changed[252 - h:] += 100            # every label that ends on or after day 252
    after = walk_forward_predict(X_changed, y_changed, LinearRegression, embargo=h)
    assert np.allclose(before[252:315], after[252:315])


def test_predictions_stay_aligned_with_the_input_rows():
    X, y = np.arange(400.0)[:, None], 2 * np.arange(400.0)
    X[300] = np.nan
    pred = walk_forward_predict(X, y, LinearRegression, embargo=0)
    assert np.isnan(pred[:252]).all() and np.isnan(pred[300])
    assert np.allclose(np.delete(pred[252:], 48), np.delete(y[252:], 48))


def test_iid_pvalue_over_rejects_and_circular_shift_does_not():
    rng, h, n_sim = np.random.default_rng(0), 21, 200
    iid = shift = 0
    for _ in range(n_sim):
        signal, returns = _persistent(rng, 1000), _overlapping_noise(rng, 1000, h)
        iid += stats.spearmanr(signal, returns)[1] < 0.05
        shift += circular_shift_pvalue(signal, returns, 2 * h) < 0.05
    assert iid / n_sim > 0.40
    assert shift / n_sim < 0.12


def test_corrected_pvalues_still_detect_a_real_signal():
    rng, h = np.random.default_rng(0), 5
    signal = _persistent(rng, 1500, phi=0.8)
    returns = 2 * signal + _overlapping_noise(rng, 1500, h)
    assert circular_shift_pvalue(signal, returns, 2 * h) < 0.01
    assert hac_pvalue(signal, returns, 2 * h) < 0.01


def test_circular_shift_matches_the_brute_force_rotation():
    rng = np.random.default_rng(1)
    p, a, m = rng.standard_normal(60), rng.standard_normal(60), 5
    observed = abs(stats.spearmanr(p, a)[0])
    null = [abs(stats.spearmanr(np.roll(p, s), a)[0]) for s in range(m, 60 - m + 1)]
    expected = (1 + sum(ic >= observed - 1e-12 for ic in null)) / (1 + len(null))
    assert circular_shift_pvalue(p, a, m) == pytest.approx(expected)


def test_holm_adjustment():
    adjusted = holm(np.array([0.01, 0.04, 0.03, np.nan]))
    assert adjusted[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])


def test_delta_ic_of_identical_models_is_zero():
    rng = np.random.default_rng(0)
    p, a = rng.standard_normal(300), rng.standard_normal(300)
    assert delta_ic_ci(p, p, a, horizon=5, n_boot=50) == pytest.approx((0, 0, 0))


def test_sharpe_does_not_grow_with_the_overlap():
    # The same daily edge held for 1 or 21 days has the same annual Sharpe ratio.
    rng = np.random.default_rng(0)
    daily = 0.002 + 0.02 * rng.standard_normal(20_000)
    side = np.where(rng.random(20_000) > 0.5, 1.0, -1.0)
    one_day = long_short_sharpe(side, side * daily, 1)
    held = np.repeat(side[::21], 21)[:20_000 - 20]
    three_weeks = long_short_sharpe(held, held * np.convolve(daily, np.ones(21), "valid"), 21)
    assert three_weeks == pytest.approx(one_day, rel=0.35)


def test_ic_inference_reports_the_effective_sample():
    rng = np.random.default_rng(0)
    out = ic_inference(rng.standard_normal(630), rng.standard_normal(630), horizon=21, n_boot=50)
    assert out["n_oos"] == 630 and out["n_independent"] == 30
    assert out["ci_low"] <= out["IC_spearman"] <= out["ci_high"]


def test_forward_return_looks_forward():
    prices = pd.Series([100.0, 110.0, 121.0])
    assert forward_return(prices, 1).iloc[0] == pytest.approx(np.log(1.1))
    assert np.isnan(forward_return(prices, 1).iloc[-1])
