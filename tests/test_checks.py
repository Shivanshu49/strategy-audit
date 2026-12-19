import re

import numpy as np
import pandas as pd
import pytest

from backtest_audit import audit, deflated_sharpe


def random_walk(days=1000, seed=0):
    moves = np.random.default_rng(seed).normal(0, 0.01, days)
    index = pd.date_range("2020-01-01", periods=days, freq="B")
    return pd.Series(100 * np.cumprod(1 + moves), index)


def crossover(prices):
    fast, slow = prices.rolling(10).mean(), prices.rolling(50).mean()
    return np.sign(fast - slow)


def tomorrow(prices):
    return np.sign(prices.shift(-1) - prices)


def z_score(prices):
    return -(prices - prices.mean()) / prices.std()


def below_full_average(prices):
    return (prices < prices.mean()).astype(float)


def centered_window(prices):
    return (prices > prices.rolling(21, center=True).mean()).astype(float)


def friday_close_filled_back(prices):
    return np.sign(prices.where(prices.index.day_of_week == 4).bfill() - prices)


def check(name, prices, **kwargs):
    return audit(prices, **kwargs).checks[name]


@pytest.mark.parametrize("days", [60, 1000])  # at 60 days most signals are still NaN
def test_clean_strategy_passes_look_ahead(days):
    assert check("Look-ahead", random_walk(days), strategy=crossover)[0] == "PASS"


@pytest.mark.parametrize(
    "strategy",
    [tomorrow, z_score, below_full_average, centered_window, friday_close_filled_back],
)
def test_strategy_that_uses_the_future_fails_look_ahead(strategy):
    report = audit(random_walk(), strategy=strategy)
    assert report.checks["Look-ahead"][0] == "FAIL"
    assert not report.passed


def test_look_ahead_reason_gives_the_count_and_the_first_date():
    _, reason = check("Look-ahead", random_walk(), strategy=tomorrow)
    assert re.search(r"40 of 40 .* first on 202\d-\d\d-\d\d", reason)


def test_look_ahead_needs_the_strategy():
    prices = random_walk()
    status, reason = check("Look-ahead", prices, signals=crossover(prices))
    assert status == "NOT CHECKED"
    assert "strategy=" in reason


def test_leaked_signals_fail_even_next_to_a_clean_strategy():
    prices = random_walk()
    assert check("Look-ahead", prices, signals=tomorrow(prices), strategy=crossover)[0] == "FAIL"


@pytest.mark.parametrize("strategy", [lambda p: p.to_numpy(), lambda p: p.iloc[1:]])
def test_strategy_must_return_a_series_with_the_same_index(strategy):
    with pytest.raises(ValueError, match="same index"):
        audit(random_walk(), strategy=strategy)


def test_deflated_sharpe_matches_a_hand_calculation():
    # Two equally likely returns: mean 0.002, deviation 0.02, skew 0, kurtosis 1.
    # One try: Phi(0.1 * sqrt(0.99) * sqrt(99)) = Phi(0.99).
    # Two tries: the luck to beat is 0.5772 * Phi^-1(1 - 1/2e) = 0.5197, so Phi(0.4703).
    returns = pd.Series([0.022, -0.018] * 50)
    assert deflated_sharpe(returns) == pytest.approx(0.8389, abs=1e-4)
    assert deflated_sharpe(returns, n_trials=2) == pytest.approx(0.6809, abs=1e-4)


def test_deflated_sharpe_falls_as_tries_go_up():
    returns = random_walk(seed=3).pct_change() + 0.001
    scores = [deflated_sharpe(returns, n) for n in (1, 2, 10, 200)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.95 > scores[-1]


def test_random_walk_strategy_fails_overfitting():
    status, reason = check("Overfitting", random_walk(), strategy=crossover, n_trials=200)
    assert status == "FAIL"
    assert "n_trials=200" in reason


def test_one_try_is_asked_about():
    _, reason = check("Overfitting", random_walk(), strategy=crossover)
    assert "set n_trials" in reason


@pytest.mark.parametrize(
    "prices, strategy",
    [(random_walk(9), tomorrow), (random_walk(100), lambda p: p * 0)],
)
def test_overfitting_needs_ten_days_of_changing_returns(prices, strategy):
    assert check("Overfitting", prices, strategy=strategy)[0] == "NOT CHECKED"


def test_zero_tries_is_rejected():
    with pytest.raises(ValueError, match="n_trials"):
        audit(random_walk(), strategy=crossover, n_trials=0)


def test_overfitting_is_checked_after_costs():
    prices = random_walk()

    def lucky(slippage):
        return check("Overfitting", prices, signals=tomorrow(prices), slippage=slippage)[0]

    assert lucky(0) == "PASS"
    assert lucky(0.02) == "FAIL"
