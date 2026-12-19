# Changelog

## 0.5.0 (not released yet)

**Behaviour change: the look-ahead check now also tests early bars, so some strategies that passed before may fail.**

- The look-ahead check tests 10 dates in the first 252 bars, and 40 dates after them as before. It now finds `bfill` on the first values of a moving average. If the strategy raises an error on an early date, the check skips that date.
- `audit` and `deflated_sharpe` accept `trial_sharpes`, the Sharpe ratios of the versions that you tried. The overfitting check then uses the real spread between them.
- `FuturesCosts` accepts `roll_dates`, the real expiry dates. If a date is missing, `audit` and `walk_forward` raise a `ValueError`.
- The bug gallery has eight bugs. The `bfill` warm-up bug moved from the missed bugs to the caught bugs.
- The GitHub Action has an icon and a color for the GitHub Marketplace.
- The README installs the package from PyPI.

## 0.4.0 (2026-12-20)

- New command: `strategy-audit run STRATEGY_FILE --data FILE.csv`. The exit code is 0 if every check that ran passed, 1 if a check failed, and 2 for an error.
- The command writes the report as HTML, JSON or Markdown. The HTML report is one file with a chart of the equity curve.
- `--walk-forward` audits out-of-sample signals.
- New GitHub Action that runs the command.
- New sample strategy and sample prices in `examples/`.
- `Report` has `equity`, the growth of 1 after costs.
- `audit` raises an error if `slippage` is below 0, or is 1 or more.

## 0.3.0 (2026-12-20)

First release on PyPI.

- The package name changed from `backtest-audit` to `strategy-audit`. The import is `strategy_audit`.
- `FuturesCosts` has `name`, `as_of` and `source`. The report shows them, so you can see when the rates are old.
- New bug gallery notebook, with the buggy code, the fixed code and the audit result for each bug.
