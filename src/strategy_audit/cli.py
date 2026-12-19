"""The ``strategy-audit`` command. It runs the strategy file as Python code."""

import argparse
import sys
import traceback
from pathlib import Path
from types import ModuleType

import pandas as pd

from strategy_audit._audit import Report, audit
from strategy_audit._render import to_html, to_json, to_markdown
from strategy_audit.costs import MCX_FUTURES, NSE_FUTURES, FuturesCosts
from strategy_audit.walk_forward import walk_forward

COSTS = {
    "nse": NSE_FUTURES,
    "mcx": MCX_FUTURES,
    "none": FuturesCosts(sell_tax=0, exchange_fee=0, stamp_duty=0, sebi_fee=0, name="Zero"),
}
TRAIN, TEST = 756, 252  # bars in each walk-forward window


class InputError(Exception):
    """Bad input, with a message that is enough to fix it."""


def main(argv: list[str] | None = None) -> int:
    """Exit code: 0 = every check that ran passed, 1 = a check failed, 2 = error."""
    args = _parser().parse_args(argv)
    try:
        report = _run(args)
        print(report)
        title = args.strategy.name + (", walk-forward" if args.walk_forward else "")
        for path, render in [
            (args.html, to_html),
            (args.json, to_json),
            (args.markdown, to_markdown),
        ]:
            if path:
                path.write_text(render(report, title), encoding="utf-8")
    # SystemExit too: a strategy file that calls sys.exit(0) must not look like a pass.
    except (Exception, SystemExit) as error:  # noqa: BLE001 - every error must exit with 2
        print(f"error: {_explain(error, args.strategy)}", file=sys.stderr)
        return 2
    return 0 if report.passed else 1


def _parser():
    parser = argparse.ArgumentParser(prog="strategy-audit", description="A lint for backtests.")
    run = parser.add_subparsers(required=True, metavar="COMMAND").add_parser(
        "run",
        help="audit a strategy file",
        description="Audit a strategy file. This runs the file as Python code, "
        "so only use files that you trust.",
        epilog="Exit codes: 0 = every check that ran passed, 1 = a check failed, "
        "2 = bad input, or the strategy raised an error.",
    )
    add = run.add_argument
    add("strategy", type=Path, metavar="STRATEGY_FILE", help=".py file with strategy(prices)")
    add("--data", type=Path, required=True, metavar="FILE.csv", help="prices, oldest first")
    add("--date-col", default="date", metavar="NAME", help="default: %(default)s")
    add("--price-col", default="close", metavar="NAME", help="default: %(default)s")
    add("--costs", choices=COSTS, default="nse", help="futures charges (default: %(default)s)")
    add(
        "--slippage",
        type=float,
        default=0.0001,
        metavar="FRACTION",
        help="cost per side on top of --costs, as a fraction of traded value (default: 0.0001)",
    )
    add("--n-trials", type=int, metavar="N", help="versions you tried (default: N_TRIALS, or 1)")
    add(
        "--walk-forward",
        action="store_true",
        help="choose parameters on past prices only; needs make_strategy and GRID",
    )
    for kind in ("html", "json", "markdown"):
        add(f"--{kind}", type=Path, metavar="PATH", help=f"also write the report as {kind}")
    return parser


def _run(args) -> Report:
    for path in (args.strategy, args.data):
        if not path.is_file():
            raise InputError(f"file not found: {path}")
    prices = _load_prices(args.data, args.date_col, args.price_col)
    file = _load_strategy(args.strategy)
    trials = getattr(file, "N_TRIALS", 1)
    if not isinstance(trials, int):
        raise InputError(f"N_TRIALS must be a whole number, not {trials!r}")

    signals, strategy = None, getattr(file, "strategy", None)
    if args.walk_forward:
        signals, strategy, tried = _walk_forward(file, prices, COSTS[args.costs], args.slippage)
        trials = max(trials, tried)
    elif not callable(strategy):
        raise InputError(f"{args.strategy} does not define strategy(prices)")
    if args.n_trials is not None:
        trials = args.n_trials
    return audit(
        prices, signals, COSTS[args.costs], args.slippage, strategy=strategy, n_trials=trials
    )


def _load_prices(path, date_col, price_col):
    try:
        # Dates as text, or pandas reads 20240101 as nanoseconds after 1970.
        table = pd.read_csv(path, dtype={date_col: str})
    except ValueError as error:  # every pandas parser error is one
        raise InputError(f"cannot read {path}: {error}") from error
    for name in (date_col, price_col):
        if name not in table:
            raise InputError(
                f"{path} has no column '{name}'. Its columns are: {', '.join(table)}. "
                "Use --date-col and --price-col to name them"
            )
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(table[date_col]), name=date_col)
    except ValueError as error:
        raise InputError(f"{path}, column '{date_col}': {error}") from error
    if dates.hasnans:
        raise InputError(f"{path}, column '{date_col}': a date is missing")
    try:
        values = pd.to_numeric(table[price_col]).astype(float)
    except ValueError as error:
        raise InputError(f"{path}, column '{price_col}': {error}") from error
    return pd.Series(values.to_numpy(), dates, name=price_col)


def _load_strategy(path):
    """Run the file the way ``python file.py`` does, so it can import the files beside it."""
    module = ModuleType("strategy_file")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module  # dataclasses and pickle look it up
    sys.path.insert(0, str(path.resolve().parent))
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # noqa: S102
    return module


def _walk_forward(file, prices, costs, slippage):
    """Out-of-sample signals, a function that makes them again, and the number of grid points."""
    make, grid = getattr(file, "make_strategy", None), getattr(file, "GRID", None)
    if not callable(make) or grid is None:
        raise InputError("--walk-forward needs make_strategy and GRID in the strategy file")
    if not isinstance(grid, dict) or not all(isinstance(v, list | tuple) for v in grid.values()):
        raise InputError('GRID must be a dict of lists, for example {"days": [10, 20]}')

    def result(bars):
        return walk_forward(bars, make, grid, TRAIN, TEST, costs, slippage)

    def again(bars):
        """For the look-ahead check. It reads the last signal, so the last window is enough."""
        if len(bars) <= TRAIN:
            return bars * 0
        start = (len(bars) - TRAIN - 1) // TEST * TEST
        return result(bars.iloc[start:]).signals.reindex(bars.index, fill_value=0)

    full = result(prices)
    return full.signals, again, full.n_trials


def _explain(error, strategy_file):
    """One line about the error. If the strategy raised it, its traceback is printed first."""
    reason = (str(error).splitlines() or [type(error).__name__])[0]  # pandas adds hints below
    frames = traceback.extract_tb(error.__traceback__)
    in_strategy = any(frame.filename == str(strategy_file) for frame in frames)
    if in_strategy or (isinstance(error, SyntaxError) and error.filename == str(strategy_file)):
        traceback.print_exception(error)
        return f"{strategy_file} raised {type(error).__name__}: {reason}"
    if not isinstance(error, InputError | ValueError | TypeError | OSError):
        traceback.print_exception(error)  # not expected: a bug here, not in the input
    return reason
