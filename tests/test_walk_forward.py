from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from strategy_audit import NSE_FUTURES, FuturesCosts, audit, walk_forward

FREE = FuturesCosts(sell_tax=0, exchange_fee=0, stamp_duty=0, sebi_fee=0)


def random_walk(days):
    moves = np.random.default_rng(0).normal(0, 0.01, days)
    index = pd.date_range("2020-01-01", periods=days, freq="B")
    return pd.Series(100 * np.cumprod(1 + moves), index)


def crossover(fast, slow):
    return lambda p: np.sign(p.rolling(fast).mean() - p.rolling(slow).mean())


def hold(side):
    return lambda p: p * 0 + side


GRID = {"fast": [5, 10, 20], "slow": [50, 100]}


def test_tries_is_the_grid_size():
    assert walk_forward(random_walk(600), crossover, GRID, train=300, test=100).n_trials == 6


@pytest.mark.parametrize("days, folds", [(1000, 7), (1001, 8), (1099, 8)])
def test_fold_count_includes_a_short_last_fold(days, folds):
    result = walk_forward(random_walk(days), crossover, GRID, train=300, test=100)
    assert len(result.folds) == folds


def test_missing_roll_date_is_an_error():
    costs = replace(NSE_FUTURES, roll_dates=(date(2019, 12, 31),))
    with pytest.raises(ValueError, match="roll date"):
        walk_forward(random_walk(600), crossover, GRID, train=300, test=100, costs=costs)


def test_signals_start_at_the_first_test_bar():
    prices = random_walk(650)
    result = walk_forward(prices, hold, {"side": [1]}, train=300, test=100)
    assert (result.signals.iloc[:300] == 0).all()
    assert (result.signals.iloc[300:] == 1).all()
    assert list(result.folds["test_start"]) == list(prices.index[[300, 400, 500, 600]])
    assert list(result.folds["test_end"]) == list(prices.index[[399, 499, 599, 649]])


def test_best_parameters_come_from_the_train_bars_only():
    up, down = np.full(300, 0.001), np.full(100, -0.01)
    index = pd.date_range("2020-01-01", periods=400, freq="B")
    prices = pd.Series(100 * np.cumprod(1 + np.r_[up, down]), index)
    folds = walk_forward(prices, hold, {"side": [-1, 1]}, train=300, test=100).folds
    assert folds.loc[0, "params"] == {"side": 1}
    assert folds.loc[0, "train_sharpe"] > 0 > folds.loc[0, "test_sharpe"]


def test_parameters_are_scored_after_costs():
    # "flip" is right about every 0.05% move but trades daily. "hold" earns the small drift.
    moves = np.tile([0.0006, -0.0005], 200)
    index = pd.date_range("2020-01-01", periods=400, freq="B")
    prices = pd.Series(100 * np.cumprod(1 + moves), index)

    def make(kind):
        return hold(1) if kind == "hold" else lambda p: -np.sign(p.pct_change())

    def best(costs):
        result = walk_forward(prices, make, {"kind": ["flip", "hold"]}, 300, 100, costs, 0)
        return result.folds.loc[0, "params"]["kind"]

    assert best(FREE) == "flip"
    assert best(NSE_FUTURES) == "hold"


def test_hiding_later_bars_does_not_change_earlier_signals():
    prices = random_walk(1000)
    full = walk_forward(prices, crossover, GRID, train=300, test=100).signals
    cut = walk_forward(prices.iloc[:750], crossover, GRID, train=300, test=100).signals
    pd.testing.assert_series_equal(full.iloc[:750], cut, check_freq=False)


def test_result_can_be_audited():
    prices = random_walk(1000)
    result = walk_forward(prices, crossover, GRID, train=300, test=100)
    report = audit(prices, result.signals, n_trials=result.n_trials)
    assert "n_trials=6" in report.checks["Overfitting"][1]


def test_too_few_bars_is_rejected():
    with pytest.raises(ValueError, match="more than 756 bars"):
        walk_forward(random_walk(756), crossover, GRID)


def test_empty_grid_is_rejected():
    with pytest.raises(ValueError, match="grid"):
        walk_forward(random_walk(1000), crossover, {"fast": [], "slow": [50]})
