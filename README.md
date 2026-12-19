# strategy-audit

[![CI](https://github.com/Shivanshu49/strategy-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivanshu49/strategy-audit/actions/workflows/ci.yml)

A lint for trading backtests. Give it prices and signals, and it returns a pass/fail report.

Many backtests look good only because they use future data, ignore costs, depend on one lucky year, or are the best of many tries. This tool checks for all four, using real charges for NSE and MCX futures.

## Install

It needs Python 3.11 or later. The only dependency is pandas.

```
pip install strategy-audit
```

For the latest code from `main`:

```
pip install git+https://github.com/Shivanshu49/strategy-audit
```

## Use

```python
import pandas as pd
from strategy_audit import audit

prices = pd.read_csv("nifty.csv", index_col="date", parse_dates=True)["close"]


def crossover(prices):
    return (prices.rolling(50).mean() > prices.rolling(200).mean()).astype(float)


report = audit(prices, strategy=crossover, n_trials=3)
print(report)
```

- `strategy` is a function that takes prices and returns signals. A signal is the position you want at each bar's close: 1 is long, -1 is short and 0 is flat. Larger numbers mean leverage.
- `n_trials` is how many versions you tried before you chose this one. Be honest: the overfitting check depends on it.

If you have signals but no function, use `audit(prices, signals)`. The look-ahead check then shows `NOT CHECKED`, because it has to run the strategy again.

Daily and intraday bars both work. You can also use the results in code: `report.passed`, `report.checks`, `report.costs`, `report.years`, `report.regimes`, `report.rates` and `report.equity`. In a test suite, `assert report.passed` is enough.

## Command line

Do not run a strategy file that you do not trust. The command runs the file as Python code, so the file can do anything that you can do on your computer.

The repository has a sample strategy and sample prices, so you can try the command without your own files:

```
git clone https://github.com/Shivanshu49/strategy-audit
cd strategy-audit
pip install .
strategy-audit run examples/sample_strategy.py --data examples/sample_prices.csv --html report.html
```

This sample fails, and that is the correct result. `examples/make_sample_prices.py` made the prices with a random walk, so the strategy has no edge to find.

### Strategy file

A strategy file is a `.py` file that defines `strategy`. The other names are optional.

```python
import pandas as pd

N_TRIALS = 6  # how many versions you tried


def make_strategy(fast, slow):  # only for --walk-forward
    def crossover(prices):
        return (prices.rolling(fast).mean() > prices.rolling(slow).mean()).astype(float)

    return crossover


GRID = {"fast": [10, 20, 50], "slow": [100, 200]}  # only for --walk-forward


def strategy(prices: pd.Series) -> pd.Series:
    return make_strategy(fast=20, slow=100)(prices)
```

The data is a CSV file with one row for each bar, oldest first. It needs a `date` column and a `close` column.

### Flags

| Flag | Meaning |
|---|---|
| `--data FILE.csv` | The prices. Required. |
| `--date-col NAME`, `--price-col NAME` | Column names, if they are not `date` and `close` |
| `--costs nse`, `mcx` or `none` | Futures charges. The default is `nse`. Slippage still applies with `none`. |
| `--slippage FRACTION` | Extra cost per side. The default is `0.0001`, which is 0.01%. |
| `--n-trials N` | How many versions you tried. Overrides `N_TRIALS`. |
| `--walk-forward` | Choose the parameters from `GRID` on past prices only, then audit the [out-of-sample signals](#walk-forward) |
| `--html PATH`, `--json PATH`, `--markdown PATH` | Also write the report to a file |

With `--walk-forward`, the number of tries is the size of `GRID`, or `N_TRIALS` if that is larger. The look-ahead check then tests `make_strategy`.

The HTML report is one file with no scripts, and it loads nothing from the internet. It adds a chart of the equity curve.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Every check that ran passed |
| 1 | A check failed |
| 2 | The input was bad, or the strategy raised an error |

## GitHub Action

The action runs the same command on each push. It writes the report to the job summary and uploads the HTML report as an artifact.

```yaml
name: Audit
on: [push]

permissions:
  contents: read

jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: Shivanshu49/strategy-audit@v0.5.0
        with:
          strategy: my_strategy.py
          data: prices.csv
```

| Input | Default | Meaning |
|---|---|---|
| `strategy` | Required | The strategy file |
| `data` | Required | The CSV file, with `date` and `close` columns |
| `costs` | `nse` | `nse`, `mcx` or `none` |
| `n-trials` | `N_TRIALS` in the file, or 1 | How many versions you tried |
| `python-version` | `3.12` | 3.11 or later |
| `fail-on-fail` | `true` | With `false`, a failed check gives a warning and the job continues. An error still fails the job. |

If your strategy imports other packages, install them in an earlier step. Use `actions/setup-python` with the same Python version in that step.

Do not use the action with `pull_request_target`. That event can give your secrets to code from a stranger's pull request.

## Sample report

The strategy here is "go long Nifty after an up day, short after a down day". It returns 506.4% without costs and 4.0% with them.

```
RESULT: FAIL (0 not checked)
Costs: NSE futures, rates as of 2026-12-20 (https://zerodha.com/charges/)

FAIL         Cost stress   total return is -82.2% at 2x costs
FAIL         Year by year  total return is -28.8% without the best year (2022)
PASS         Look-ahead    50 signals stay the same when later data is hidden
FAIL         Overfitting   Deflated Sharpe Ratio is 0.355, needs over 0.95 (n_trials=3)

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

The [example notebook](https://github.com/Shivanshu49/strategy-audit/blob/main/examples/nifty_audit.ipynb) has the code for every result on this page.

## A strategy that cheats

This strategy has a common bug: `shift(-1)` uses tomorrow's price.

```python
def leaky(prices):
    return (prices.shift(-1) > prices.rolling(20).mean()).astype(float)
```

The prices here are a random walk, so no honest strategy has an edge. The bug still gives a high Sharpe ratio that survives 5x costs. Only the look-ahead check finds it. This is the first part of its report:

```
RESULT: FAIL (0 not checked)
Costs: NSE futures, rates as of 2026-12-20 (https://zerodha.com/charges/)

PASS         Cost stress   total return is +870.3% at 2x costs
PASS         Year by year  total return is +532.6% without the best year (2023)
FAIL         Look-ahead    19 of 50 signals change when later data is hidden, first on 2018-03-09
PASS         Overfitting   Deflated Sharpe Ratio is 1.000, needs over 0.95 (n_trials=1); set n_trials to the number of versions you tried

Costs and slippage multiplied
   total_return annual_return sharpe max_drawdown
0x      1117.0%         38.6%   3.10        -3.7%
1x       986.7%         36.6%   2.97        -3.8%
2x       870.3%         34.5%   2.83        -3.9%
3x       766.3%         32.6%   2.69        -3.9%
5x       590.3%         28.7%   2.40        -4.1%
```

## Bug gallery

The [bug gallery notebook](https://github.com/Shivanshu49/strategy-audit/blob/main/examples/bug_gallery.ipynb) has the buggy code, the fixed code and both audit results for each bug below. All of them use the same random walk with a small upward drift.

"Result" is for that walk, where every fixed version passes the same check. I chose the walk for that reason. The last column runs the same buggy code on 40 walks and counts how often the check fails it.

| Bug | Check that catches it | Result | Caught on 40 walks |
|---|---|---|---|
| `shift(-1)` | Look-ahead | Caught | 40 |
| Full-sample z-score | Look-ahead | Caught | 39 |
| Centered rolling window | Look-ahead | Caught | 40 |
| `bfill` of a weekly indicator | Look-ahead | Caught | 40 |
| `bfill` of an indicator's warm-up | Look-ahead | Caught | 40 |
| Ignoring costs on a high-turnover strategy | Cost stress | Caught | 35 |
| Best of 200 rules, with `n_trials=200` | Overfitting | Caught | 40 |
| One lucky year: a filter keeps only the best year | Year by year | Caught | 16 |
| Best of 200 rules, with `n_trials` left at 1 | None | **Not caught** | 15 |
| Only one year traded, then a good first day in January | None | **Not caught** | See the lucky year row |
| Survivorship bias | None | **Cannot be detected** | Not tested |

[Limits](#limits) explains the misses. `tests/test_gallery.py` runs the notebook's code, so these results are checked on every commit, except the 40-walk counts.

## Checks

| Check | Fails when | Since |
|---|---|---|
| Cost stress | The strategy loses money at 2x charges and slippage | v0.1 |
| Year by year | The profit disappears without the best calendar year | v0.1 |
| Look-ahead | A past signal changes when later data is hidden | v0.2 |
| Overfitting | The Deflated Sharpe Ratio is 0.95 or less | v0.2 |

A check that has not run is shown as `NOT CHECKED`. It never counts as a pass.

**Look-ahead** picks 50 dates: 10 in the first 252 bars and 40 after them. For each one it hides all later prices, runs the strategy again, and compares that date's signal with the original. If the strategy raises an error on one of the first 10 dates, the check skips that date, because the strategy can need more bars.

**Overfitting** uses the [Deflated Sharpe Ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551) of Bailey and Lopez de Prado (2014) on daily returns after costs. It is the probability that the true Sharpe ratio is above zero, after allowing for the number of tries, skew and fat tails. `deflated_sharpe(returns, n_trials)` gives the number alone.

If you still have the versions that you tried, give their Sharpe ratios too. The check then uses the real spread between your tries, and not an estimate from one strategy:

```python
tries = [make_crossover(fast, slow) for fast in (10, 20, 50) for slow in (100, 200)]
sharpes = [audit(prices, rule(prices)).costs.loc[1, "sharpe"] for rule in tries]
audit(prices, strategy=tries[0], trial_sharpes=sharpes)
```

The report also splits results into bull and bear markets. A day is "bull" if the previous close was above its 200-day average. This split is for information and does not affect the result.

## Walk-forward

`walk_forward` chooses parameters on past bars, trades them on the bars that follow, and slides forward. You then audit only the out-of-sample signals.

```python
from strategy_audit import walk_forward


def make_crossover(fast, slow):
    def crossover(prices):
        return (prices.rolling(fast).mean() > prices.rolling(slow).mean()).astype(float)

    return crossover


result = walk_forward(prices, make_crossover, {"fast": [10, 20, 50], "slow": [100, 200]})
print(result.folds)
print(audit(prices, result.signals, n_trials=result.n_trials))
```

By default it trains on 756 bars and tests on the next 252. The best parameters are those with the highest Sharpe ratio after costs. `result.folds` shows the choice and both Sharpe ratios for each window.

On Nifty this crossover fails, with a Deflated Sharpe Ratio of 0.656. From the first test day in 2011 it earned 4.3% a year, and holding Nifty earned 9.3%.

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
from datetime import date
from strategy_audit import MCX_FUTURES, NSE_FUTURES, FuturesCosts, audit

audit(prices, strategy=crossover, costs=MCX_FUTURES, slippage=0.0002)

# Gold contracts run for two months
audit(prices, strategy=crossover, costs=replace(MCX_FUTURES, roll_months=2))

# Real expiry dates, from the one before your first price to the one after your last price
expiries = (date(2026, 8, 25), date(2026, 9, 29), date(2026, 10, 27))  # and so on
audit(prices, strategy=crossover, costs=replace(NSE_FUTURES, roll_dates=expiries))

# Your own rates, as fractions of traded value
my_rates = FuturesCosts(
    sell_tax=0.0005,
    exchange_fee=0.00002,
    name="My broker",
    as_of=date(2026, 12, 20),
    source="https://example.com/charges",
)
audit(prices, strategy=crossover, costs=my_rates)
```

If a roll date is missing, `audit` raises an error, because the costs would be too low. It uses `roll_months` to know how far apart the dates must be.

The report shows the name, the date and the source of the rates, so you can see when they are old. If you change a rate with `replace`, change `as_of` and `source` too.

## Limits

- **A pass does not mean the strategy is good.** It means these checks found no problem. In the notebook, a 50/200-day crossover passes the cost and year checks, but earned 4.1% a year against 6.9% for holding Nifty.
- **The look-ahead check is a sample.** It tests 50 dates, so it can miss a rare leak. It also cannot see future data that the function gets from somewhere other than `prices`.
- **The overfitting check trusts `n_trials`.** If you try 200 rules and leave it at 1, the best rule usually passes: it did on 25 of 40 random walks. Without `trial_sharpes`, the check also estimates how much results vary between tries from this one strategy.
- **The year check asks only if the other years are above zero.** A strategy that trades in one year can pass on a single good day. Its last signal in December earns the first return of January. A filter that kept only the best year passed on 24 of 40 random walks, so read the yearly table too.
- **It cannot see survivorship bias.** If your data leaves out delisted stocks, no check on prices and signals will show it. You need point-in-time universe data: the stocks you could have traded on each past date.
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
