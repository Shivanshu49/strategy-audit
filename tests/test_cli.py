import json
import re
from importlib.metadata import entry_points, version
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

from strategy_audit import audit
from strategy_audit.cli import main

EXAMPLES = Path(__file__).parents[1] / "examples"
SAMPLE = [str(EXAMPLES / "sample_strategy.py"), "--data", str(EXAMPLES / "sample_prices.csv")]

HOLD = "def strategy(prices):\n    return prices * 0 + 1\n"
LEAKY_GRID = """
def make_strategy(days):
    return lambda prices: (prices.shift(-days) > prices).astype(float)

GRID = {"days": [1, 2]}
"""


@pytest.fixture
def run(tmp_path):
    """Runs the CLI on a strategy given as code, with prices that rise every day."""

    def run(code, *flags, csv=None):
        strategy, data = tmp_path / "my.py", tmp_path / "prices.csv"
        strategy.write_text(code, encoding="utf-8")
        if csv is None:
            days = pd.date_range("2020-01-01", periods=1200, freq="B", name="date")
            csv = pd.Series(100 * 1.0005 ** np.arange(1200), days, name="close").to_csv()
        data.write_text(csv, encoding="utf-8")
        return main(["run", str(strategy), "--data", str(data), *flags])

    return run


def test_sample_files_give_the_same_report_as_the_library(capsys):
    assert main(["run", *SAMPLE]) == 1  # a random walk has no edge to find
    prices = pd.read_csv(SAMPLE[2], index_col="date", parse_dates=True)["close"]

    def crossover(p):
        return (p.rolling(20).mean() > p.rolling(100).mean()).astype(float)

    assert capsys.readouterr().out == f"{audit(prices, strategy=crossover, n_trials=6)}\n"


def test_exit_code_is_0_when_every_check_passes(run, capsys):
    assert run(HOLD) == 0
    assert capsys.readouterr().out.startswith("RESULT: PASS (0 not checked)")


def test_console_script_is_registered():
    (script,) = entry_points(group="console_scripts", name="strategy-audit")
    assert script.load() is main


@pytest.mark.parametrize(
    "code, flags, message",
    [
        ("x = 1", [], "my.py does not define strategy(prices)"),
        ("strategy = 1", [], "my.py does not define strategy(prices)"),
        ("def strategy(p):\n    return p.iloc[5:]", [], "same index"),
        ("def strategy(p):\n    return p.to_numpy()", [], "same index"),
        ("def strategy(p):\n    return p['nope']", [], "my.py raised KeyError"),
        ("def strategy(p):\n    raise ValueError('boom')", [], "my.py raised ValueError: boom"),
        ("def strategy(p:", [], "my.py raised SyntaxError"),
        ("import not_a_module", [], "my.py raised ModuleNotFoundError"),
        # Must not look like a pass
        ("import sys\nsys.exit(0)", [], "my.py raised SystemExit"),
        ("def strategy(p):\n    raise SystemExit(0)", [], "my.py raised SystemExit"),
        (HOLD + "N_TRIALS = 2.5", [], "N_TRIALS must be a whole number"),
        (HOLD, ["--n-trials", "0"], "n_trials must be 1 or more"),
        (HOLD, ["--slippage", "-0.1"], "slippage"),
        (HOLD, ["--slippage", "nan"], "slippage"),
        (HOLD, ["--slippage", "5"], "slippage"),
        (HOLD, ["--walk-forward"], "--walk-forward needs make_strategy and GRID"),
        (LEAKY_GRID + "GRID = {'days': 1}", ["--walk-forward"], "GRID must be a dict of lists"),
        (HOLD, ["--price-col", "Close"], "no column 'Close'. Its columns are: date, close"),
        (HOLD, ["--date-col", "Date"], "no column 'Date'. Its columns are: date, close"),
        (HOLD, ["--html", "no/such/folder/report.html"], "no/such/folder"),
    ],
)
def test_bad_input_exits_with_2_and_says_why(run, capsys, code, flags, message):
    assert run(code, *flags) == 2
    last_line = capsys.readouterr().err.splitlines()[-1]
    assert last_line.startswith("error: ")
    assert message in last_line


@pytest.mark.parametrize(
    "csv, message",
    [
        ("", "cannot read"),
        ("date,close\n2024-01-01,100\nsoon,101\n", "column 'date'"),
        ("date,close\n2024-01-01,100\n,101\n", "column 'date'"),
        ('date,close\n2024-01-01,100\n2024-01-02,"1,0x"\n', "column 'close'"),
        ("date,close\n2024-01-02,100\n2024-01-01,101\n", "sorted"),
        ("date,close\n2024-01-01,100\n2024-01-02,\n", "no gaps"),
    ],
)
def test_bad_data_exits_with_2_and_says_why(run, capsys, csv, message):
    assert run(HOLD, csv=csv) == 2
    assert message in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("missing", [0, 2])
def test_missing_file_is_named(capsys, missing):
    args = list(SAMPLE)
    args[missing] = "nowhere.file"
    assert main(["run", *args]) == 2
    assert capsys.readouterr().err == "error: file not found: nowhere.file\n"


def test_strategy_error_shows_the_line_of_the_file(run, capsys):
    run("def strategy(p):\n    return p['nope']")
    assert re.search(r'my\.py", line 2, in strategy', capsys.readouterr().err)


def test_strategy_can_import_a_file_beside_it(run, tmp_path):
    (tmp_path / "beside_my_strategy.py").write_text("SIDE = 1")
    code = "from beside_my_strategy import SIDE\n\ndef strategy(p):\n    return p * 0 + SIDE"
    assert run(code) == 0


def test_column_flags_and_dates_without_dashes(run, capsys):
    csv = "Day,Price\n20240101,100\n20240102,110\n20250103,121\n"
    run(HOLD, "--date-col", "Day", "--price-col", "Price", csv=csv)
    assert re.search(r"^2024 .*\n2025 ", capsys.readouterr().out, re.MULTILINE)


@pytest.mark.parametrize(
    "code, flags, n_trials",
    [
        (HOLD, [], 1),
        (HOLD + "N_TRIALS = 7", [], 7),
        (HOLD + "N_TRIALS = 7", ["--n-trials", "3"], 3),
        (LEAKY_GRID, ["--walk-forward"], 2),
        (LEAKY_GRID + "N_TRIALS = 50", ["--walk-forward"], 50),
        (LEAKY_GRID + "N_TRIALS = 1", ["--walk-forward"], 2),
        (LEAKY_GRID, ["--walk-forward", "--n-trials", "9"], 9),
    ],
)
def test_number_of_trials(run, capsys, code, flags, n_trials):
    run(code, *flags)
    assert f"(n_trials={n_trials})" in capsys.readouterr().out


@pytest.mark.parametrize(
    "costs, header",
    [("nse", "NSE futures, rates as of"), ("mcx", "MCX futures, rates as of"), ("none", "Zero")],
)
def test_costs_flag(run, capsys, costs, header):
    run(HOLD, "--costs", costs, "--slippage", "0")
    out = capsys.readouterr().out
    assert f"Costs: {header}" in out
    free = re.search(r"^0x .*", out, re.MULTILINE)[0][2:]
    doubled = re.search(r"^2x .*", out, re.MULTILINE)[0][2:]
    assert (free == doubled) == (costs == "none")


def test_walk_forward_still_finds_look_ahead(tmp_path, capsys):
    strategy = tmp_path / "leaky.py"
    strategy.write_text(LEAKY_GRID)
    assert main(["run", str(strategy), *SAMPLE[1:], "--walk-forward"]) == 1
    assert re.search(r"^FAIL +Look-ahead", capsys.readouterr().out, re.MULTILINE)
    main(["run", *SAMPLE, "--walk-forward"])
    assert re.search(r"^PASS +Look-ahead", capsys.readouterr().out, re.MULTILINE)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("reports")
    strategy = folder / "a<b>&.py"
    strategy.write_text((EXAMPLES / "sample_strategy.py").read_text(encoding="utf-8"))
    paths = {kind: folder / f"report.{kind}" for kind in ("html", "json", "markdown")}
    flags = [text for kind, path in paths.items() for text in (f"--{kind}", str(path))]
    assert main(["run", str(strategy), *SAMPLE[1:], *flags]) == 1
    return {kind: path.read_text(encoding="utf-8") for kind, path in paths.items()}


def test_json_report(files):
    def no_nan(text):
        raise AssertionError(f"{text} is not valid JSON")

    report = json.loads(files["json"], parse_constant=no_nan)
    assert report["passed"] is False
    assert report["checks"]["Look-ahead"]["status"] == "PASS"
    assert list(report["costs"]) == ["0", "1", "2", "3", "5"]
    assert report["rates"]["as_of"] == "2026-12-20"
    assert report["version"] == version("strategy-audit")


def test_json_has_null_where_there_is_no_number(run, tmp_path):
    flat = "def strategy(p):\n    return p * 0"
    run(flat, "--json", str(tmp_path / "flat.json"))
    assert '"sharpe": null' in (tmp_path / "flat.json").read_text()


def test_markdown_report(files):
    lines = files["markdown"].splitlines()
    assert lines[0].startswith("## FAIL")
    assert "| Look-ahead | PASS | 40 signals stay the same when later data is hidden |" in lines
    assert any(line.startswith("| 2x |") for line in lines)
    assert any(line.startswith("| 2019 |") for line in lines)
    assert any(line.startswith("| bull |") for line in lines)


def test_html_report_is_complete(files):
    html = files["html"]
    for text in ["FAIL", "Cost stress", "Deflated Sharpe Ratio is", "2x", "2019", "bull"]:
        assert text in html
    assert "NSE futures" in html
    assert "2026-12-20" in html
    assert "https://zerodha.com/charges/" in html
    assert f"strategy-audit {version('strategy-audit')}" in html
    assert "prefers-color-scheme: dark" in html


def test_html_report_loads_nothing_and_escapes_names(files):
    html = files["html"]
    assert not re.search(r"<script|<link|<img|<iframe|\ssrc=|url\(|@import", html)
    assert "a&lt;b&gt;&amp;.py" in html
    assert "a<b>" not in html


def test_equity_curve_is_drawn_for_every_day(files):
    svg = ElementTree.fromstring(re.search(r"<svg.*?</svg>", files["html"], re.DOTALL)[0])
    points = next(line.get("points") for line in svg.iter() if line.get("class") == "curve")
    xy = np.array([point.split(",") for point in points.split()], dtype=float)
    assert len(xy) == 2500
    assert (np.diff(xy[:, 0]) >= 0).all()
    _, _, width, height = map(float, svg.get("viewBox").split())
    assert (xy >= 0).all() and (xy <= [width, height]).all()


def test_equity_curve_of_a_flat_strategy(run, tmp_path):
    """No range to scale the axis with, and only two days."""
    csv = "date,close\n2024-01-01,100\n2024-01-02,101\n"
    flat = "def strategy(p):\n    return p * 0"
    run(flat, "--html", str(tmp_path / "flat.html"), csv=csv)
    assert "nan" not in re.search(r"<svg.*?</svg>", (tmp_path / "flat.html").read_text(), 16)[0]
