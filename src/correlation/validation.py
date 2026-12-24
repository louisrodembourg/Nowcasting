"""
Out-of-sample validation for overlapping forward returns.

The Phase 4 targets are h-day forward returns sampled every day. Two consecutive
targets share h - 1 of their h days, which breaks two usual shortcuts:

1. Train/test split. The label of the last training day looks h days ahead, into the
   test block. `purged_walk_forward` drops those rows (Lopez de Prado, 2018, ch. 7).
2. p-value. scipy's Spearman p-value assumes independent pairs. With an autocorrelated
   signal and overlapping returns the effective sample is far smaller, so it rejects
   a true null much more often than 5 %. `ic_inference` replaces it.

`scripts/validate_inference.py` measures both effects on simulated data where the true
IC is zero.
"""
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


# ── Walk-forward ──────────────────────────────────────────────────────────────

def forward_return(prices: pd.Series, horizon: int) -> pd.Series:
    """Log return from the close of day t to the close of day t + horizon."""
    return np.log(prices.shift(-horizon) / prices)


def purged_walk_forward(
    n: int, embargo: int, init_train: int = 252, test_block: int = 63,
) -> Iterator[tuple[slice, slice]]:
    """
    Expanding-window (train, test) slices over n consecutive trading days.

    The last `embargo` rows before each test block are left out of training. With
    embargo = horizon, the last training label ends before the first test day.
    embargo = 0 is the original protocol, kept for comparison.
    """
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    for start in range(init_train, n, test_block):
        yield slice(0, max(start - embargo, 0)), slice(start, min(start + test_block, n))


def walk_forward_predict(
    X: np.ndarray,
    y: np.ndarray,
    make_model: Callable[[], object],
    embargo: int,
    init_train: int = 252,
    test_block: int = 63,
    min_train: int = 50,
) -> np.ndarray:
    """
    Out-of-sample predictions, aligned with the rows of X (NaN where there is none).

    Returning a full-length array, rather than the concatenated test blocks, keeps
    predictions, returns and regime flags on the same index.
    """
    pred = np.full(len(X), np.nan)
    usable = ~np.isnan(X).any(axis=1)
    for train, test in purged_walk_forward(len(X), embargo, init_train, test_block):
        fit = usable[train] & ~np.isnan(y[train])
        rows = np.flatnonzero(usable[test]) + test.start
        if fit.sum() < min_train or len(rows) == 0:
            continue
        model = make_model()
        model.fit(X[train][fit], y[train][fit])
        pred[rows] = model.predict(X[rows])
    return pred


# ── Inference on the information coefficient ──────────────────────────────────

def _standardised_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks along the last axis, scaled to mean 0 and variance 1."""
    ranks = stats.rankdata(x, axis=-1)
    ranks -= ranks.mean(axis=-1, keepdims=True)
    sd = ranks.std(axis=-1, keepdims=True)
    return np.divide(ranks, sd, out=np.zeros_like(ranks), where=sd > 0)


def _ic(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Spearman correlation along the last axis."""
    return np.mean(_standardised_ranks(pred) * _standardised_ranks(actual), axis=-1)


def hac_pvalue(pred: np.ndarray, actual: np.ndarray, max_lag: int) -> float:
    """Newey-West (Bartlett kernel) two-sided p-value of the Spearman IC."""
    z = _standardised_ranks(pred) * _standardised_ranks(actual)
    ic, e = z.mean(), z - z.mean()
    n = len(z)
    variance = e @ e / n
    for lag in range(1, min(max_lag, n - 1) + 1):
        variance += 2 * (1 - lag / (max_lag + 1)) * (e[lag:] @ e[:-lag]) / n
    if variance <= 0:
        return float("nan")
    return float(2 * stats.norm.sf(abs(ic) / np.sqrt(variance / n)))


def circular_shift_pvalue(pred: np.ndarray, actual: np.ndarray, min_shift: int) -> float:
    """
    Two-sided p-value from sliding the prediction series against the returns.

    Every rotation keeps the autocorrelation of both series and destroys their
    alignment, so the ICs of the rotated pairs show what chance alone produces.
    Rotations closer than `min_shift` days to the true alignment are left out.
    """
    u, v = _standardised_ranks(pred), _standardised_ranks(actual)
    n = len(u)
    if n <= 2 * min_shift:
        return float("nan")
    all_ics = np.fft.irfft(np.fft.rfft(u) * np.conj(np.fft.rfft(v)), n) / n
    null = np.abs(all_ics[min_shift:n - min_shift + 1])
    observed = abs(u @ v) / n
    return float((1 + (null >= observed - 1e-12).sum()) / (1 + len(null)))


def _block_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) row indices of moving-block bootstrap samples."""
    block = min(block, n)
    starts = np.random.default_rng(seed).integers(0, n - block + 1, size=(n_boot, -(-n // block)))
    return (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def _interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    low, high = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def block_bootstrap_ci(
    pred: np.ndarray, actual: np.ndarray, block: int,
    n_boot: int = 1000, level: float = 0.95, seed: int = 0,
) -> tuple[float, float]:
    """Percentile interval of the Spearman IC, resampling blocks of consecutive days."""
    i = _block_indices(len(pred), block, n_boot, seed)
    return _interval(_ic(pred[i], actual[i]), level)


def block_bootstrap_mean_ci(
    x: np.ndarray, block: int, n_boot: int = 1000, level: float = 0.95, seed: int = 0,
) -> tuple[float, float]:
    """Percentile interval of a mean, e.g. of the loss difference between two models."""
    x = np.asarray(x, dtype=float)
    return _interval(x[_block_indices(len(x), block, n_boot, seed)].mean(axis=1), level)


def delta_ic_ci(
    pred: np.ndarray, reference: np.ndarray, actual: np.ndarray, horizon: int,
    n_boot: int = 1000, level: float = 0.95, seed: int = 0,
) -> tuple[float, float, float]:
    """
    IC(pred) - IC(reference) on their common days, with a paired block-bootstrap interval.

    A model "improves" on the reference only if this interval excludes zero.
    """
    valid = ~(np.isnan(pred) | np.isnan(reference) | np.isnan(actual))
    p, r, a = pred[valid], reference[valid], actual[valid]
    i = _block_indices(len(a), 2 * horizon, n_boot, seed)
    return float(_ic(p, a) - _ic(r, a)), *_interval(_ic(p[i], a[i]) - _ic(r[i], a[i]), level)


def non_overlapping_ic(pred: np.ndarray, actual: np.ndarray, horizon: int) -> float:
    """Mean Spearman IC over the `horizon` sub-samples that keep one day in `horizon`."""
    ics = [stats.spearmanr(pred[k::horizon], actual[k::horizon])[0] for k in range(horizon)
           if len(pred[k::horizon]) >= 5]
    return float(np.nanmean(ics)) if ics else float("nan")


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm step-down adjustment (family-wise error rate); NaN stays NaN."""
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    order = valid[np.argsort(p[valid])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def long_short_sharpe(pred: np.ndarray, actual: np.ndarray, horizon: int) -> float:
    """
    Annualised Sharpe ratio of long/short positions held for `horizon` days, before costs.

    Long when the prediction is above the median of the *previous* predictions (the
    median of the whole sample is not known on day t). An h-day return is annualised
    with sqrt(252 / h), averaged over the h non-overlapping sub-samples.
    """
    past_median = pd.Series(pred).expanding(min_periods=20).median().shift(1).to_numpy()
    known = ~np.isnan(past_median)
    pnl = np.where(pred > past_median, actual, -actual)
    sharpes = []
    for k in range(horizon):
        sample = pnl[k::horizon][known[k::horizon]]
        if len(sample) >= 5 and sample.std() > 0:
            sharpes.append(sample.mean() / sample.std(ddof=1) * np.sqrt(TRADING_DAYS / horizon))
    return float(np.mean(sharpes)) if sharpes else float("nan")


def ic_inference(
    pred: np.ndarray, actual: np.ndarray, horizon: int, n_boot: int = 1000,
) -> dict:
    """
    Spearman IC with inference that accounts for overlapping returns.

    `p_iid` is the textbook p-value, reported for comparison only. `p_shift` is the one
    to read: it has the lowest false-positive rate in scripts/validate_inference.py.
    """
    valid = ~(np.isnan(pred) | np.isnan(actual))
    p, a = np.asarray(pred)[valid], np.asarray(actual)[valid]
    n = len(p)
    if n < max(30, 4 * horizon) or np.ptp(p) == 0:
        return {"n_oos": n, "note": "insufficient"}
    ic, p_iid = stats.spearmanr(p, a)
    low, high = block_bootstrap_ci(p, a, block=2 * horizon, n_boot=n_boot)
    return {
        "n_oos":          n,
        "n_independent":  n // horizon,
        "IC_spearman":    round(float(ic), 4),
        "ci_low":         round(low, 4),
        "ci_high":        round(high, 4),
        "p_iid":          round(float(p_iid), 4),
        "p_hac":          round(hac_pvalue(p, a, max_lag=2 * horizon), 4),
        "p_shift":        round(circular_shift_pvalue(p, a, min_shift=2 * horizon), 4),
        "IC_non_overlap": round(non_overlapping_ic(p, a, horizon), 4),
        "dir_acc":        round(float(np.mean(np.sign(p) == np.sign(a))), 4),
        "ls_sharpe":      round(long_short_sharpe(p, a, horizon), 4),
    }
