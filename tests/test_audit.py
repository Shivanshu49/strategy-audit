from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from strategy_audit import MCX_FUTURES, NSE_FUTURES, FuturesCosts, audit
from strategy_audit._audit import _regime, _validate

FREE = FuturesCosts(sell_tax=0, exchange_fee=0, stamp_duty=0, sebi_fee=0)


def series(values, start="2024-01-01", freq="B"):
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float
    )


def total(report, multiple=1):
    return report.costs.loc[multiple, "total_return"]


def test_signal_earns_from_the_next_bar():
    prices = series([100, 100, 110, 110])
    same_bar = series([0, 0, 1, 0])
    bar_before = series([0, 1, 0, 0])
    assert total(audit(prices, same_bar, FREE, slippage=0)) == pytest.approx(0)
    assert total(audit(prices, bar_before, FREE, slippage=0)) == pytest.approx(0.10)


def test_round_trip_pays_buy_and_sell_costs_plus_slippage():
    prices = series([100] * 5)
    report = audit(prices, series([0, 1, 1, 0, 0]), NSE_FUTURES, slippage=0.001)
    buy, sell = 0.000042774 + 0.001, 0.000522774 + 0.001
    assert total(report) == pytest.approx((1 - buy) * (1 - sell) - 1)
    assert total(report, 3) == pytest.approx((1 - 3 * buy) * (1 - 3 * sell) - 1)
    assert total(report, 0) == 0


def test_position_held_into_a_new_month_pays_a_roll():
    prices = series([100] * 4, start="2024-01-30")  # 30 Jan, 31 Jan, 1 Feb, 2 Feb
    report = audit(prices, pd.Series(1.0, prices.index), NSE_FUTURES, slippage=0)
    buy, sell = 0.000042774, 0.000522774
    assert total(report) == pytest.approx((1 - buy) * (1 - buy - sell) - 1)


def test_two_month_contract_skips_every_other_roll():
    prices = series([100] * 4, start="2024-01-30")
    two_month = FuturesCosts(sell_tax=0.0005, exchange_fee=0.0000183, roll_months=2)
    assert total(
        audit(prices, pd.Series(1.0, prices.index), two_month, slippage=0)
    ) == pytest.approx(-0.000042774)


@pytest.mark.parametrize(
    "expiry, rolls",
    [
        (date(2024, 1, 31), 1),  # and nothing on 1 February
        (date(2024, 2, 3), 1),  # a Saturday: the roll is on Monday
        (date(2024, 1, 29), 0),  # before the position was opened
        (date(2024, 2, 9), 0),  # after the last bar
    ],
)
@pytest.mark.parametrize("tz", [None, "Asia/Kolkata"])
def test_roll_dates_replace_the_monthly_roll(expiry, rolls, tz):
    prices = series([100] * 6, start="2024-01-29").tz_localize(tz)  # Monday to Monday
    costs = replace(NSE_FUTURES, roll_dates=(date(2024, 1, 5), expiry))
    report = audit(prices, pd.Series(1.0, prices.index), costs, slippage=0)
    buy, sell = 0.000042774, 0.000522774
    assert total(report) == pytest.approx((1 - buy) * (1 - rolls * (buy + sell)) - 1)


def test_roll_date_is_paid_once_on_intraday_bars():
    index = pd.date_range("2024-01-30 10:00", periods=72, freq="h")
    prices = pd.Series(100.0, index)
    costs = replace(NSE_FUTURES, roll_dates=(date(2024, 2, 1), date(2024, 1, 5), date(2024, 1, 31)))
    buy, sell = 0.000042774, 0.000522774
    assert total(audit(prices, prices * 0 + 1, costs, slippage=0)) == pytest.approx(
        (1 - buy) * (1 - buy - sell) ** 2 - 1
    )


def last_tuesdays(months):
    """Real NSE-style expiry dates, one every ``months`` months, around 2020 to 2024."""
    days = pd.date_range("2019-11-01", "2025-03-31", freq="W-TUE").to_series()
    return list(days.groupby(days.dt.to_period("M")).last())[1::months]


def check_rolls(prices, rolls, months=1):
    costs = replace(NSE_FUTURES, roll_dates=tuple(rolls), roll_months=months)
    _validate(prices, prices * 0, costs)


@pytest.mark.parametrize("months", [1, 2, 3])
def test_any_single_missing_roll_date_is_an_error(months):
    prices = series([100] * 1306, start="2020-01-01")  # to the end of 2024
    rolls = last_tuesdays(months)
    check_rolls(prices, rolls, months)
    needed = [roll for roll in rolls if roll <= prices.index[-1]]
    assert len(needed) > 60 // months
    for roll in needed:
        with pytest.raises(ValueError, match="roll date"):
            check_rolls(prices, [r for r in rolls if r != roll], months)


@pytest.mark.parametrize("months", [1, 2, 3])
def test_missing_last_roll_date_is_an_error_on_any_last_day(months):
    prices = series([100] * 1306, start="2020-01-01")
    rolls = last_tuesdays(months)
    for end in range(150, len(prices)):
        seen = prices.iloc[: end + 1]
        listed = [roll for roll in rolls if roll <= seen.index[-1]]
        check_rolls(seen, rolls[: len(listed) + 1], months)  # up to the next date: always enough
        with pytest.raises(ValueError, match="roll date"):
            check_rolls(seen, listed[:-1], months)


@pytest.mark.parametrize(
    "rolls, months, message",
    [
        # April is missing. That is 56 days, which is less than two months.
        (["2026-03-31", "2026-05-26"], 1, "missing between 2026-03-31 and 2026-05-26"),
        (["2026-04-28", "2026-05-26"], 1, "prices start on 2026-04-01, before the first roll date"),
        (["2026-03-31"], 1, "prices end on 2026-05-26, too long after the last roll date"),
        ([], 1, "roll_dates is empty"),
        (["2026-03-31", "2026-04-28", "2026-05-26"], 0, "roll_months"),
    ],
)
def test_roll_date_errors_say_what_is_missing(rolls, months, message):
    prices = series([100] * 40, start="2026-04-01")
    costs = replace(NSE_FUTURES, roll_dates=tuple(map(date.fromisoformat, rolls)))
    with pytest.raises(ValueError, match=message):
        audit(prices, prices * 0 + 1, replace(costs, roll_months=months))


def test_contracts_of_two_months_need_roll_months():
    prices = series([100] * 60, start="2026-04-01")
    gold = replace(MCX_FUTURES, roll_dates=(date(2026, 2, 5), date(2026, 4, 3), date(2026, 6, 5)))
    with pytest.raises(ValueError, match="set roll_months"):
        audit(prices, prices * 0 + 1, gold)
    audit(prices, prices * 0 + 1, replace(gold, roll_months=2))


def test_cost_check_fails_a_strategy_that_only_works_for_free():
    # Right about every move of 0.1%, but flips the whole position each day.
    moves = np.tile([0.001, -0.001], 400)
    prices = series(100 * np.cumprod(1 + moves))
    signals = series(-np.sign(moves))
    report = audit(prices, signals, NSE_FUTURES, slippage=0.0005)
    assert total(report, 0) > 0
    assert report.checks["Cost stress"][0] == "FAIL"
    assert not report.passed


def test_steady_strategy_passes_both_checks():
    prices = series(100 * 1.0005 ** np.arange(800))
    report = audit(prices, series([1] * 800))
    assert report.checks["Cost stress"][0] == "PASS"
    assert report.checks["Year by year"][0] == "PASS"
    assert report.passed


def test_year_check_fails_when_one_year_makes_all_the_profit():
    moves = np.r_[np.full(262, 0.002), np.full(522, -0.0002)]  # 2024 up, 2025-26 slowly down
    prices = series(100 * np.cumprod(1 + moves))
    report = audit(prices, series([1] * len(moves)), FREE, slippage=0)
    assert report.checks["Cost stress"][0] == "PASS"
    assert report.checks["Year by year"][0] == "FAIL"
    assert list(report.years.index) == [2024, 2025, 2026]


def test_unrun_checks_are_never_reported_as_passed():
    report = audit(series(100 * 1.0005 ** np.arange(800)), series([1] * 800))
    assert report.checks["Look-ahead"][0] == "NOT CHECKED"
    assert "1 not checked" in str(report)


@pytest.mark.parametrize(
    "costs, header",
    [
        (
            NSE_FUTURES,
            "Costs: NSE futures, rates as of 2026-12-20 (https://zerodha.com/charges/)",
        ),
        (
            replace(MCX_FUTURES, as_of=date(2027, 4, 1)),
            "Costs: MCX futures, rates as of 2027-04-01 (https://zerodha.com/charges/)",
        ),
        (FREE, "Costs: custom rates, no date given"),
    ],
)
def test_header_says_which_rates_were_used_and_how_old_they_are(costs, header):
    report = audit(series([100, 110]), series([1, 1]), costs)
    assert str(report).splitlines()[1] == header


def test_intraday_bars_give_the_same_sharpe_as_daily_bars():
    rng = np.random.default_rng(0)
    daily = series(100 * np.cumprod(1 + rng.normal(0.001, 0.01, 300)))
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in daily.index for h in (10, 12, 15)])
    intraday = pd.Series(np.repeat(daily.to_numpy(), 3), index=index)
    a = audit(daily, pd.Series(1.0, daily.index), FREE, slippage=0)
    b = audit(intraday, pd.Series(1.0, index), FREE, slippage=0)
    assert a.costs.loc[1, "sharpe"] == pytest.approx(b.costs.loc[1, "sharpe"])


def test_regime_label_uses_only_earlier_days():
    prices = series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 80, 300)])
    full = _regime(prices)
    assert full.iloc[:200].isna().all()
    assert full.iloc[250] == "bull"
    assert full.iloc[-1] == "bear"
    changed = prices.copy()
    changed.iloc[400:] = 1.0  # a crash from day 400 on must not change the label of day 400
    pd.testing.assert_series_equal(full.iloc[:401], _regime(changed).iloc[:401])


def test_regime_table_splits_bull_from_bear():
    prices = series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 80, 300)])
    report = audit(prices, series([1] * 600), FREE, slippage=0)
    assert (
        report.regimes.loc["bull", "annual_return"]
        > 0
        > report.regimes.loc["bear", "annual_return"]
    )


def test_losing_more_than_everything_stops_at_zero():
    prices = series([100, 100, 160, 100, 100])
    report = audit(prices, series([-2] * 5), FREE, slippage=0)
    assert total(report) == -1
    assert report.costs.loc[1, "max_drawdown"] == -1


@pytest.mark.parametrize(
    "prices, signals, message",
    [
        (series([100, 101]), series([1, 1], start="2024-02-01"), "same index"),
        (series([100, np.nan]), series([1, 1]), "prices"),
        (series([100, 0]), series([1, 1]), "prices"),
        (series([100, 101]), series([1, np.inf]), "signals"),
        (series([100, 101])[::-1], series([1, 1])[::-1], "sorted"),
        (pd.Series([100.0, 101.0]), pd.Series([1.0, 1.0]), "DatetimeIndex"),
    ],
)
def test_bad_input_is_rejected(prices, signals, message):
    with pytest.raises((TypeError, ValueError), match=message):
        audit(prices, signals)


def test_nan_signal_means_no_position():
    prices = series([100, 110, 121])
    assert total(audit(prices, series([np.nan, 1, 1]), FREE, slippage=0)) == pytest.approx(0.10)


def test_signals_can_come_from_the_strategy():
    prices = series([100, 110, 99, 120])
    report = audit(prices, costs=FREE, slippage=0, strategy=lambda p: p * 0 + 1)
    assert total(report) == pytest.approx(0.20)


def test_signals_or_strategy_is_required():
    with pytest.raises(ValueError, match="signals or strategy"):
        audit(series([100, 110]))


def test_equity_curve_ends_at_the_total_return_after_costs():
    prices = series([100, 110, 99, 120])
    report = audit(prices, series([1, 1, 1, 1]), NSE_FUTURES)
    assert list(report.equity.index) == list(prices.index)
    assert report.equity.iloc[-1] - 1 == pytest.approx(total(report))


@pytest.mark.parametrize("slippage", [-0.1, float("nan"), 1])
def test_slippage_must_be_a_fraction(slippage):
    with pytest.raises(ValueError, match="slippage"):
        audit(series([100, 110]), series([1, 1]), slippage=slippage)
