# backtest-audit

[![CI](https://github.com/Shivanshu49/backtest-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivanshu49/backtest-audit/actions/workflows/ci.yml)

A lint for trading backtests. Give it prices and signals, and it returns a pass/fail report.

Many backtests look good only because they ignore costs or depend on one lucky year. This tool checks for both, using real charges for NSE and MCX futures.

## Install

It needs Python 3.11 or later. The only dependency is pandas.

```
pip install git+https://github.com/Shivanshu49/backtest-audit
```

## Use

```python
import pandas as pd
from backtest_audit import audit

prices = pd.read_csv("nifty.csv", index_col="date", parse_dates=True)["close"]
signals = (prices.rolling(50).mean() > prices.rolling(200).mean()).astype(float)

report = audit(prices, signals)
print(report)
```

`signals` is the position you want at each bar's close: 1 is long, -1 is short and 0 is flat. Larger numbers mean leverage. Daily and intraday bars both work.

You can also use the results in code: `report.passed`, `report.checks`, `report.costs`, `report.years` and `report.regimes`. In a test suite, `assert report.passed` is enough.

## Sample report

The strategy here is "go long Nifty after an up day, short after a down day". It returns 506.4% without costs and 4.0% with them.

```
RESULT: FAIL (2 not checked)

FAIL         Cost stress   total return is -82.2% at 2x costs
FAIL         Year by year  total return is -28.8% without the best year (2022)
NOT CHECKED  Look-ahead    planned for v0.2
NOT CHECKED  Overfitting   planned for v0.3

Costs and slippage multiplied
   total_return annual_return sharpe max_drawdown
0x       506.4%         10.0%   0.58       -43.0%
1x         4.0%          0.2%   0.11       -55.0%
2x       -82.2%         -8.7%  -0.36       -85.0%
3x       -97.0%        -16.8%  -0.82       -97.4%
5x       -99.9%        -31.0%  -1.74       -99.9%

By year, after costs
     total_return sharpe max_drawdown
2008        -0.7%   0.20       -38.6%
2009       -14.0%  -0.28       -29.6%
2010       -21.0%  -1.37       -29.2%
2011        27.1%   1.29        -9.8%
2012        -7.9%  -0.47       -19.0%
2013         0.1%   0.10       -15.4%
2014        27.9%   2.09        -6.6%
2015        20.9%   1.29        -7.5%
2016       -11.5%  -0.75       -16.9%
2017         0.3%   0.08        -8.6%
2018        -2.9%  -0.17       -15.8%
2019        -8.5%  -0.59       -17.7%
2020       -28.6%  -0.92       -44.5%
2021        18.1%   1.16        -6.9%
2022        46.0%   2.34        -8.1%
2023        10.9%   1.13        -5.8%
2024       -11.6%  -0.82       -21.3%
2025         7.5%   0.68       -12.2%
2026       -16.8%  -1.22       -19.7%

By market regime, after costs
     days annual_return sharpe
bull 3222          8.6%   0.56
bear 1230        -12.8%  -0.49
```

The [example notebook](examples/nifty_audit.ipynb) has the code for this report and a second strategy that passes.

## Checks

| Check | Fails when | Status |
|---|---|---|
| Cost stress | The strategy loses money at 2x charges and slippage | v0.1 |
| Year by year | The profit disappears without the best calendar year | v0.1 |
| Look-ahead | Past signals change when future data is hidden | Planned for v0.2 |
| Overfitting | The Deflated Sharpe Ratio or the Probability of Backtest Overfitting is poor | Planned for v0.3 |

A check that has not run is shown as `NOT CHECKED`. It never counts as a pass.

The report also splits results into bull and bear markets. A day is "bull" if the previous close was above its 200-day average. This split is for information and does not affect the result.

## Indian futures costs

| Charge | NSE equity and index futures | MCX non-agricultural futures |
|---|---|---|
| STT or CTT, sell side | 0.05% | 0.01% |
| Exchange fee, both sides | 0.00183% | 0.0021% |
| SEBI fee, both sides | 0.0001% | 0.0001% |
| Stamp duty, buy side | 0.002% | 0.002% |
| GST on exchange and SEBI fees | 18% | 18% |
| **Total to buy Rs 10 lakh** | **Rs 42.77** | **Rs 45.96** |
| **Total to sell Rs 10 lakh** | **Rs 522.77** | **Rs 125.96** |

I checked these rates on 20 December 2026 against the [Zerodha](https://zerodha.com/charges/) and [FYERS](https://fyers.in/charges-list) charge lists.

NSE futures are the default. A position held into a new month also pays for one roll, which is a sell and a buy. To change the market, the slippage or the roll:

```python
from dataclasses import replace
from backtest_audit import MCX_FUTURES, FuturesCosts, audit

audit(prices, signals, costs=MCX_FUTURES, slippage=0.0002)

# Gold contracts run for two months
audit(prices, signals, costs=replace(MCX_FUTURES, roll_months=2))

# Your own rates, as fractions of traded value
audit(prices, signals, costs=FuturesCosts(sell_tax=0.0005, exchange_fee=0.00002))
```

## Limits

- **A pass does not mean the strategy is good.** It means these checks found no problem. In the notebook, a strategy that passes still earns less than holding Nifty.
- **It cannot see survivorship bias.** If your data leaves out delisted stocks, no check on prices and signals will show it.
- **Today's rates apply to every year.** The question is whether the strategy would survive now, not what it would have paid in 2015.
- **Broker fees are not included.** Add them to `slippage`, which is 0.01% per side by default.
- **Trades happen at the closing price** of the bar that gave the signal. Returns start from the next bar.
- **Interest on idle cash and the futures premium are not included.** Use futures prices if you have them.
- **One instrument at a time.** Portfolios are not supported yet.

## Development

```
uv run pytest
uv run ruff check .
```

The cost tests compare against amounts worked out by hand in rupees.

## License

MIT
