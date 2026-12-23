import numpy as np
import pandas as pd
import pytest

from src.correlation import market_data as md
from src.correlation.two_regime_model import build_feature_matrix, evaluate, predict_models
from src.correlation.validation import forward_return


@pytest.fixture
def gravity():
    rng = np.random.default_rng(0)
    days = pd.date_range("2017-01-01", "2020-12-31")
    level = np.convolve(rng.standard_normal(len(days) + 29), np.ones(30) / np.sqrt(30), "valid")
    return pd.DataFrame({
        "gravity_score": np.exp(8 + level),
        "waiting_vessels": np.maximum(0, 15 + 5 * level).round(),
        "total_capacity": 1e5 * np.exp(0.3 * level),
    }, index=days)


@pytest.fixture
def data(gravity):
    """Trading-day table with one PINN window, from 1 March to 29 May 2019."""
    rng = np.random.default_rng(1)
    window = pd.date_range("2019-03-01", periods=90)
    features = build_feature_matrix(gravity, pd.Series(rng.random(90), index=window))
    trading_days = pd.bdate_range("2017-01-01", "2020-12-31")
    prices = pd.Series(np.exp(np.cumsum(0.02 * rng.standard_normal(len(trading_days)))), index=trading_days)
    return md.align_with_returns(features, forward_return(prices, 5), lag_days=0)


def test_episode_metrics_use_the_episode_days(data):
    """
    Regression test. The episode flag used to be read from the first rows of the table
    while predictions start 252 rows later: the "episode" IC was measured on days about
    one year before the episodes.
    """
    pred = predict_models(data, embargo=5)
    y = data["fwd_ret"].to_numpy()
    in_window = data["pinn_window"].to_numpy() == 1
    pred["2Regime-PINN"] = np.where(in_window, y, -y)       # right on episode days only
    _, by_regime = evaluate(data, pred.where(pred["Baseline"].notna()), horizon=5)
    episode = next(r for r in by_regime if r["model"] == "2Regime-PINN" and r["regime"] == "episode")
    assert episode["IC_spearman"] == pytest.approx(1.0)
    assert episode["n_oos"] == in_window.sum()


def test_two_regime_models_equal_the_baseline_outside_episodes(data):
    pred = predict_models(data, embargo=5)
    for model, flag in (("2Regime-causal", "causal_episode"), ("2Regime-PINN", "pinn_window")):
        outside = data[flag].to_numpy() != 1
        pd.testing.assert_series_equal(pred[model][outside], pred["Baseline"][outside], check_names=False)


def test_ais_features_and_causal_episodes_ignore_the_future(gravity):
    cut = 800
    changed = gravity.copy()
    changed.iloc[cut:] *= 50
    a = build_feature_matrix(gravity, pd.Series(dtype=float)).loc[:gravity.index[cut - 1]]
    b = build_feature_matrix(changed, pd.Series(dtype=float)).loc[:gravity.index[cut - 1]]
    pd.testing.assert_frame_equal(a, b)
    assert a["causal_episode"].sum() > 0


def test_causal_episode_starts_after_three_days():
    zscore = pd.Series([0, 2, 2, 2, 2, 0, 2, 2, 0], dtype=float)
    assert md.causal_episodes(zscore).tolist() == [0, 0, 0, 1, 1, 0, 0, 0, 0]


def test_lagged_features_come_from_the_previous_calendar_day(gravity):
    features = md.build_ais_features(gravity)
    monday, sunday = pd.Timestamp("2018-06-04"), pd.Timestamp("2018-06-03")
    returns = pd.Series(0.0, index=pd.bdate_range("2018-01-01", "2018-12-31"))
    aligned = md.align_with_returns(features, returns, lag_days=1)
    assert aligned.loc[monday, "log_gravity"] == features.loc[sunday, "log_gravity"]
