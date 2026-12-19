from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from strategy_audit._audit import _daily_returns, _sharpe, _validate
from strategy_audit._checks import run_strategy
from strategy_audit.costs import NSE_FUTURES, FuturesCosts


@dataclass
class WalkForward:
    """Out-of-sample signals, one row per fold, and the number of grid points tried."""

    signals: pd.Series
    folds: pd.DataFrame
    n_trials: int


def walk_forward(
    prices: pd.Series,
    make_strategy: Callable[..., Callable[[pd.Series], pd.Series]],
    grid: dict[str, list],
    train: int = 756,
    test: int = 252,
    costs: FuturesCosts = NSE_FUTURES,
    slippage: float = 0.0001,
) -> WalkForward:
    """Choose parameters on past bars, trade them on the next bars, then slide forward.

    make_strategy: takes one value for each name in ``grid`` and returns a strategy function.
    train, test: window lengths in bars. The last test window may be shorter.

    Signals are 0 before the first test window.
    """
    signals = pd.Series(0.0, prices.index)
    _validate(prices, signals, costs)
    points = [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]
    if not points:
        raise ValueError("every parameter in the grid needs at least one value")
    if len(prices) <= train:
        raise ValueError(f"prices must have more than {train} bars, to train and then test")

    def score(bars, positions):
        return _sharpe(_daily_returns(bars, positions, costs, slippage, 1))

    folds = []
    for start in range(train, len(prices), test):
        past = prices.iloc[start - train : start]
        window = prices.iloc[start - train : start + test]
        scores = pd.Series([score(past, run_strategy(make_strategy(**p), past)) for p in points])
        best = scores.fillna(-np.inf).idxmax()
        chosen = run_strategy(make_strategy(**points[best]), window).iloc[train:]
        signals.loc[chosen.index] = chosen.astype(float).fillna(0)
        folds.append(
            {
                "test_start": chosen.index[0],
                "test_end": chosen.index[-1],
                "params": points[best],
                "train_sharpe": scores[best],
                "test_sharpe": score(window.iloc[train:], chosen),
            }
        )
    return WalkForward(signals, pd.DataFrame(folds), len(points))
