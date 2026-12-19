import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 252
MAX_CUTS = 40
WARM_UP_CUTS = 10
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
    start = min(MIN_HISTORY, bars // 2)
    choices = np.arange(start, bars - 1)
    if len(choices) == 0:
        return "NOT CHECKED", "needs more bars"
    # Close together at first: a leak in a warm-up covers only the first bars, such as 19 or 199.
    warm_up = np.unique(np.geomspace(2, max(start, 2), WARM_UP_CUTS).round().astype(int)) - 1
    size = min(MAX_CUTS, len(choices))
    later = np.sort(np.random.default_rng(0).choice(choices, size, replace=False))

    full = _clean(signals)
    count, changed = 0, []
    for cut in [*warm_up, *later]:
        try:
            signal = _clean(run_strategy(strategy, prices.iloc[: cut + 1])).iloc[-1]
        except Exception:
            if cut >= start:
                raise
            continue  # an honest strategy can need more bars than this
        count += 1
        if abs(signal - full.iloc[cut]) > 1e-9:
            changed.append(prices.index[cut])
    if changed:
        found = f"{len(changed)} of {count} signals change when later data is hidden"
        return "FAIL", f"{found}, first on {changed[0]:%Y-%m-%d}"
    return "PASS", f"{count} signals stay the same when later data is hidden"


def overfitting(returns, n_trials, trial_sharpes):
    score = deflated_sharpe(returns, n_trials, trial_sharpes)
    if math.isnan(score):
        return "NOT CHECKED", "needs 10 days of returns that are not all equal"
    tries = f"n_trials={n_trials}"
    if trial_sharpes is not None:
        tries = f"n_trials={max(n_trials, len(trial_sharpes))}, spread from trial_sharpes"
    reason = f"Deflated Sharpe Ratio is {score:.3f}, needs over 0.95 ({tries})"
    if n_trials == 1 and trial_sharpes is None:
        reason += "; set n_trials to the number of versions you tried"
    return "PASS" if score > 0.95 else "FAIL", reason


def deflated_sharpe(
    returns: pd.Series, n_trials: int = 1, trial_sharpes: Sequence[float] | None = None
) -> float:
    """Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014).

    The probability that the true Sharpe ratio is above zero, after allowing for the luck of
    picking the best of ``n_trials`` versions, and for skew and fat tails in the returns.
    ``trial_sharpes`` are the yearly Sharpe ratios of the versions you tried, this one included.
    Without them, the spread between versions is estimated from these returns alone.
    NaN with fewer than 10 returns, or if the returns do not vary.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be 1 or more")
    if trial_sharpes is not None:
        tries = np.asarray(trial_sharpes, dtype=float)
        known = tries[~np.isnan(tries)]  # a version that never traded has none
        if len(known) < 2 or np.isinf(known).any():
            raise ValueError("trial_sharpes needs at least two finite Sharpe ratios")
        n_trials = max(n_trials, len(tries))
    returns = returns.dropna()
    n = len(returns)
    if n < 10 or returns.std() < 1e-12:
        return math.nan
    sharpe = returns.mean() / returns.std()  # per period, not annual
    scores = (returns - returns.mean()) / returns.std(ddof=0)
    skew, kurtosis = (scores**3).mean(), (scores**4).mean()

    error = math.sqrt((1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2) / (n - 1))
    spread = error if trial_sharpes is None else known.std(ddof=1) / math.sqrt(DAYS_PER_YEAR)
    return NormalDist().cdf((sharpe - spread * _best_of(n_trials)) / error)


def _best_of(n_trials):
    """Expected highest of ``n_trials`` standard normal draws: what luck alone would give."""
    if n_trials == 1:
        return 0.0
    quantile = NormalDist().inv_cdf
    gamma = np.euler_gamma
    return (1 - gamma) * quantile(1 - 1 / n_trials) + gamma * quantile(1 - 1 / (n_trials * math.e))


def _clean(signals):
    return signals.astype(float).fillna(0)
