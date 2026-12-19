import math
from statistics import NormalDist

import numpy as np
import pandas as pd

MAX_CUTS = 40
MIN_HISTORY = 252


def run_strategy(strategy, prices):
    signals = strategy(prices)
    if not isinstance(signals, pd.Series) or not signals.index.equals(prices.index):
        raise ValueError("strategy must return a Series with the same index as its prices")
    return signals


def look_ahead(prices, signals, strategy):
    """Hide the bars after a date, run the strategy again, and compare that date's signal."""
    if strategy is None:
        return "NOT CHECKED", "pass strategy=<function> to run it"
    bars = len(prices)
    choices = np.arange(min(MIN_HISTORY, bars // 2), bars - 1)
    if len(choices) == 0:
        return "NOT CHECKED", "needs more bars"
    count = min(MAX_CUTS, len(choices))
    cuts = np.sort(np.random.default_rng(0).choice(choices, count, replace=False))

    full = _clean(signals)
    changed = [
        prices.index[cut]
        for cut in cuts
        if abs(_clean(run_strategy(strategy, prices.iloc[: cut + 1])).iloc[-1] - full.iloc[cut])
        > 1e-9
    ]
    if changed:
        found = f"{len(changed)} of {count} signals change when later data is hidden"
        return "FAIL", f"{found}, first on {changed[0]:%Y-%m-%d}"
    return "PASS", f"{count} signals stay the same when later data is hidden"


def overfitting(returns, n_trials):
    score = deflated_sharpe(returns, n_trials)
    if math.isnan(score):
        return "NOT CHECKED", "needs 10 days of returns that are not all equal"
    reason = f"Deflated Sharpe Ratio is {score:.3f}, needs over 0.95 (n_trials={n_trials})"
    if n_trials == 1:
        reason += "; set n_trials to the number of versions you tried"
    return "PASS" if score > 0.95 else "FAIL", reason


def deflated_sharpe(returns: pd.Series, n_trials: int = 1) -> float:
    """Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014).

    The probability that the true Sharpe ratio is above zero, after allowing for the luck of
    picking the best of ``n_trials`` versions, and for skew and fat tails in the returns.
    NaN with fewer than 10 returns, or if the returns do not vary.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be 1 or more")
    returns = returns.dropna()
    n = len(returns)
    if n < 10 or returns.std() < 1e-12:
        return math.nan
    sharpe = returns.mean() / returns.std()  # per period, not annual
    scores = (returns - returns.mean()) / returns.std(ddof=0)
    skew, kurtosis = (scores**3).mean(), (scores**4).mean()

    # ponytail: the spread between trials is taken from this strategy's own sampling error.
    # Accept the Sharpe ratio of every trial if the real spread is ever available.
    variance = (1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2) / (n - 1)
    benchmark = math.sqrt(variance) * _best_of(n_trials)
    return NormalDist().cdf((sharpe - benchmark) / math.sqrt(variance))


def _best_of(n_trials):
    """Expected highest of ``n_trials`` standard normal draws: what luck alone would give."""
    if n_trials == 1:
        return 0.0
    quantile = NormalDist().inv_cdf
    gamma = np.euler_gamma
    return (1 - gamma) * quantile(1 - 1 / n_trials) + gamma * quantile(1 - 1 / (n_trials * math.e))


def _clean(signals):
    return signals.astype(float).fillna(0)
