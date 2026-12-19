from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from strategy_audit._checks import DAYS_PER_YEAR, look_ahead, overfitting, run_strategy
from strategy_audit.costs import NSE_FUTURES, FuturesCosts

COST_MULTIPLES = [0, 1, 2, 3, 5]


@dataclass
class Report:
    """Result of an audit. ``print(report)`` shows everything; the tables are DataFrames."""

    costs: pd.DataFrame
    years: pd.DataFrame
    regimes: pd.DataFrame
    checks: dict[str, tuple[str, str]]  # name -> (status, reason)
    rates: FuturesCosts
    equity: pd.Series  # growth of 1 after costs, one value per day

    @property
    def passed(self) -> bool:
        """True if no check failed. Checks that did not run are listed in ``checks``."""
        return all(status != "FAIL" for status, _ in self.checks.values())

    def __str__(self) -> str:
        skipped = sum(status == "NOT CHECKED" for status, _ in self.checks.values())
        lines = [f"RESULT: {'PASS' if self.passed else 'FAIL'} ({skipped} not checked)"]
        lines += [f"Costs: {self.rates}", ""]
        lines += [f"{status:<12} {name:<13} {why}" for name, (status, why) in self.checks.items()]
        for title, table in self._tables():
            # With a formatter, pandas leaves out the space it adds before text.
            lines += ["", title, table.to_string(formatters=[str] * len(table.columns))]
        return "\n".join(lines)

    def _tables(self) -> list[tuple[str, pd.DataFrame]]:
        """Title and display strings of each table, for every report format."""
        return [
            ("Costs and slippage multiplied", _format(self.costs.rename(index="{}x".format))),
            ("By year, after costs", _format(self.years)),
            ("By market regime, after costs", _format(self.regimes)),
        ]


def audit(
    prices: pd.Series,
    signals: pd.Series | None = None,
    costs: FuturesCosts = NSE_FUTURES,
    slippage: float = 0.0001,
    *,
    strategy: Callable[[pd.Series], pd.Series] | None = None,
    n_trials: int = 1,
    trial_sharpes: Sequence[float] | None = None,
) -> Report:
    """Audit a strategy from its prices and its signals, its function, or both.

    prices: closing price of each bar, daily or intraday, with a DatetimeIndex.
    signals: target position decided at each bar's close, as a multiple of capital
        (1 = long, -1 = short, 0 or NaN = flat). It earns returns from the next bar on.
        Left out, they come from ``strategy(prices)``.
    costs: charges per side.
    slippage: extra cost per side, as a fraction of traded value (0.0001 = 0.01%).
    strategy: function that takes prices and returns signals. Needed for the look-ahead check.
    n_trials: how many versions you tried before this one. Needed for an honest overfitting check.
    trial_sharpes: yearly Sharpe ratio after costs of each version you tried, this one included.
        It makes the overfitting check more exact, and counts as ``n_trials`` if that is lower.
    """
    if signals is None:
        if strategy is None:
            raise ValueError("pass signals or strategy")
        signals = run_strategy(strategy, prices)
    _validate(prices, signals, costs)
    if not 0 <= slippage < 1:
        raise ValueError("slippage must be a fraction of traded value: 0.0001 is 0.01%")
    daily = {m: _daily_returns(prices, signals, costs, slippage, m) for m in COST_MULTIPLES}
    cost_table = pd.DataFrame({m: _stats(r) for m, r in daily.items()}).T
    net = daily[1]

    by_year = net.groupby(net.index.year)
    years = pd.DataFrame({year: _stats(r) for year, r in by_year}).T.drop(columns="annual_return")

    by_regime = net.groupby(_regime(prices))
    regimes = pd.DataFrame(
        {
            "days": by_regime.size(),
            "annual_return": by_regime.mean() * DAYS_PER_YEAR,
            "sharpe": by_regime.apply(_sharpe),
        }
    ).reindex(["bull", "bear"])

    doubled = cost_table.loc[2, "total_return"]
    best = years["total_return"].idxmax()
    rest = (1 + years["total_return"].drop(best)).prod() - 1
    checks = {
        "Cost stress": (_status(doubled > 0), f"total return is {doubled:+.1%} at 2x costs"),
        "Year by year": (
            _status(rest > 0),
            f"total return is {rest:+.1%} without the best year ({best})",
        ),
        "Look-ahead": look_ahead(prices, signals, strategy),
        "Overfitting": overfitting(net, n_trials, trial_sharpes),
    }
    return Report(cost_table, years, regimes, checks, costs, (1 + net).cumprod())


def _validate(prices, signals, costs):
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must have a DatetimeIndex")
    if not prices.index.equals(signals.index):
        raise ValueError("prices and signals must have the same index")
    if not (prices.index.is_monotonic_increasing and prices.index.is_unique):
        raise ValueError("the index must be sorted, with no repeated times")
    if len(prices) < 2 or not (np.isfinite(prices) & (prices > 0)).all():
        raise ValueError("prices must be at least two positive numbers, with no gaps")
    if np.isinf(signals.astype(float)).any():
        raise ValueError("signals must be finite")
    if costs.roll_dates is not None:
        _validate_rolls(prices, costs)


def _validate_rolls(prices, costs):
    """A roll date that is not listed would make the costs too low, so it is an error."""
    if costs.roll_months < 1:
        raise ValueError("roll_dates needs roll_months, the number of months between rolls")
    if not costs.roll_dates:
        raise ValueError("roll_dates is empty. Leave it out to roll on the first bar of the month")
    rolls = pd.DatetimeIndex(sorted(costs.roll_dates))
    start, end = prices.index.tz_localize(None).normalize()[[0, -1]]
    if start < rolls[0]:
        raise ValueError(
            f"prices start on {start.date()}, before the first roll date ({rolls[0].date()}). "
            "Add the roll date before your first price"
        )
    # Monthly expiry dates are 28 to 35 days apart, and a holiday moves one by a day or two.
    # With one missing, the gap is at least 56 days. 45 is between the two.
    for before, after in pairwise(rolls):
        if (after - before).days > 45 * costs.roll_months:
            raise ValueError(
                f"a roll date is missing between {before.date()} and {after.date()}. "
                "If your contracts are that long, set roll_months"
            )
    if (end - rolls[-1]).days >= 26 * costs.roll_months:
        raise ValueError(
            f"prices end on {end.date()}, too long after the last roll date "
            f"({rolls[-1].date()}). Add the next roll date, even if it is after your last price"
        )


def _daily_returns(prices, signals, costs, slippage, multiple):
    position = signals.astype(float).fillna(0).shift(1, fill_value=0)
    previous = position.shift(1, fill_value=0)
    trade = position - previous
    buy, sell = costs.buy + slippage, costs.sell + slippage
    paid = trade.clip(lower=0) * buy + (-trade).clip(lower=0) * sell

    # Each bar's contract: it changes on the first bar on or after a roll date. Without dates,
    # that is the first bar of the month.
    if costs.roll_dates is not None or costs.roll_months:
        if costs.roll_dates is not None:
            days = prices.index.tz_localize(None).normalize()
            period = pd.DatetimeIndex(sorted(costs.roll_dates)).searchsorted(days, side="right")
        else:
            period = (prices.index.year * 12 + prices.index.month - 1) // costs.roll_months
        rolled = np.r_[False, period[1:] != period[:-1]]
        kept = np.minimum(position.abs(), previous.abs()).where(position * previous > 0, 0)
        paid += kept * rolled * (buy + sell)

    net = position * prices.pct_change().fillna(0) - multiple * paid
    growth = 1 + net.clip(lower=-1)  # you cannot lose more than everything
    return growth.groupby(prices.index.normalize()).prod() - 1


def _stats(returns):
    equity = (1 + returns).cumprod()
    total = equity.iloc[-1] - 1
    years = max((returns.index[-1] - returns.index[0]).days, 1) / 365.25
    return {
        "total_return": total,
        "annual_return": (1 + total) ** (1 / years) - 1,
        "sharpe": _sharpe(returns),
        "max_drawdown": (equity / equity.cummax().clip(lower=1) - 1).min(),
    }


def _sharpe(returns):
    deviation = returns.std()
    return returns.mean() / deviation * DAYS_PER_YEAR**0.5 if deviation > 0 else np.nan


def _regime(prices):
    """Bull or bear for each day: the previous close against its 200-day average."""
    close = prices.groupby(prices.index.normalize()).last()
    average = close.rolling(200).mean()
    label = pd.Series(np.where(close > average, "bull", "bear"), close.index, dtype=object)
    return label.where(average.notna()).shift(1)


def _status(ok):
    return "PASS" if ok else "FAIL"


def _format(table):
    formats = {"days": "{:.0f}", "sharpe": "{:.2f}"}

    def column(values):
        text = formats.get(values.name, "{:.1%}")
        return ["-" if pd.isna(value) else text.format(value) for value in values]

    return pd.DataFrame({name: column(table[name]) for name in table}, table.index)
