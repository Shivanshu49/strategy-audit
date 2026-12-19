"""The report as JSON, Markdown and one HTML file."""

import json
import math
from dataclasses import asdict
from datetime import date
from html import escape
from importlib.metadata import version

import pandas as pd

ICONS = {"PASS": "✓", "FAIL": "✕", "NOT CHECKED": "–"}

CSS = """
:root {
  color-scheme: light dark;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --muted: #666666;
  --rule: #e7e7e7; --axis: #c2c2c2; --line: #257de0; --pass: #006c10; --fail: #c02b2c;
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --muted: #9c9c9c;
    --rule: #303030; --axis: #474747; --line: #338ced; --pass: #53c556; --fail: #f07f80;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0 auto; padding: 24px 16px 48px; max-width: 800px;
  background: var(--page); color: var(--ink);
  font: 16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
h1 { margin: 0; font-size: 28px; line-height: 1.2; }
h2 { margin: 0 0 8px; font-size: 18px; }
p { margin: 4px 0; overflow-wrap: anywhere; }
a { color: inherit; }
section {
  margin-top: 16px; padding: 16px; overflow-x: auto;
  background: var(--surface); border: 1px solid var(--rule); border-radius: 8px;
}
footer { margin-top: 16px; }
.muted { color: var(--muted); }
.pass { color: var(--pass); }
.fail { color: var(--fail); }
dl { margin: 0; }
dt { font-weight: 600; }
dt > span { margin-left: 8px; white-space: nowrap; }
dd { margin: 0 0 12px; overflow-wrap: anywhere; }
dd:last-child { margin-bottom: 0; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: 6px 8px; text-align: right; white-space: nowrap; }
thead th {
  color: var(--muted); font-size: 14px; font-weight: 400;
  white-space: normal; vertical-align: bottom;
}
tbody th { text-align: left; font-weight: 600; }
tbody tr { border-top: 1px solid var(--rule); }
svg { display: block; width: 100%; height: auto; }
svg text { fill: var(--muted); font-size: 13px; }
.grid { stroke: var(--rule); }
.zero { stroke: var(--axis); }
.curve { fill: none; stroke: var(--line); stroke-width: 2; stroke-linejoin: round; }
@media (max-width: 600px) {
  th, td { padding: 6px 4px; font-size: 14px; }
  svg text { font-size: 24px; }
  .curve { stroke-width: 3; }
}
"""


def to_json(report, title):
    def rows(table):
        return json.loads(table.to_json(orient="index"))  # writes NaN as null

    data = {
        "strategy": title,
        "passed": report.passed,
        "checks": {
            name: {"status": status, "reason": why} for name, (status, why) in report.checks.items()
        },
        "costs": rows(report.costs),
        "years": rows(report.years),
        "regimes": rows(report.regimes),
        "rates": asdict(report.rates),
        "version": version("strategy-audit"),
        "run_date": date.today(),
    }
    return json.dumps(data, indent=2, default=str) + "\n"


def to_markdown(report, title):
    def rows(header, align, body):
        return ["", *(f"| {' | '.join(cells)} |" for cells in [header, align, *body])]

    checks = [(name, status, why) for name, (status, why) in report.checks.items()]
    lines = [f"## {_result(report)}: `{title}`", "", _summary(report)]
    lines += rows(["Check", "Result", "Reason"], ["---"] * 3, checks)
    for heading, table in report._tables():
        header = ["", *map(_label, table.columns)]
        body = [(str(name), *cells) for name, *cells in table.itertuples()]
        lines += ["", f"### {heading}"]
        lines += rows(header, ["---"] + ["---:"] * len(table.columns), body)
    lines += ["", f"Costs: {report.rates}. {_made_by()}."]
    return "\n".join(lines) + "\n"


def to_html(report, title):
    checks = "".join(
        f"<dt>{escape(name)} {_badge(status)}</dt><dd>{escape(why)}</dd>"
        for name, (status, why) in report.checks.items()
    )
    tables = "".join(
        f"<section><h2>{escape(heading)}</h2>"
        f"{table.rename(columns=_label).to_html(border=0, justify='right')}</section>"
        for heading, table in report._tables()
    )
    at_1x = report.costs.loc[1]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_result(report)}: {escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
<header>
<h1>{_badge(_result(report))}</h1>
<p>{escape(title)}</p>
<p class="muted">{_summary(report)}</p>
</header>
<section><h2>Checks</h2><dl>{checks}</dl></section>
<section><h2>Equity curve at 1x costs</h2>
<p class="muted">Total return {at_1x["total_return"]:.1%}, \
max drawdown {at_1x["max_drawdown"]:.1%}</p>
{_equity_svg(report.equity)}</section>
{tables}
<section><h2>Cost model</h2>{_rates(report.rates)}</section>
<footer><p class="muted">{_made_by()}</p></footer>
</body>
</html>
"""


def _result(report):
    return "PASS" if report.passed else "FAIL"


def _summary(report):
    found = [status for status, _ in report.checks.values()]
    counts = [(found.count(status), status.lower()) for status in ("FAIL", "PASS", "NOT CHECKED")]
    words = {"fail": "failed", "pass": "passed", "not checked": "not checked"}
    return f"{len(found)} checks: " + ", ".join(f"{n} {words[status]}" for n, status in counts)


def _made_by():
    return f"strategy-audit {version('strategy-audit')}, run on {date.today()}"


def _label(column):
    return column.replace("_", " ").capitalize()


def _badge(status):
    kind = {"PASS": "pass", "FAIL": "fail"}.get(status, "muted")
    return f'<span class="{kind}"><span aria-hidden="true">{ICONS[status]}</span> {status}</span>'


def _rates(rates):
    source = escape(rates.source or "no source given")
    if source.startswith(("https://", "http://")):
        source = f'<a href="{source}">{source}</a>'
    return (
        f"<dl><dt>Name</dt><dd>{escape(rates.name)}</dd>"
        f"<dt>Rates as of</dt><dd>{rates.as_of or 'no date given'}</dd>"
        f"<dt>Source</dt><dd>{source}</dd></dl>"
    )


def _equity_svg(equity):
    """Total return over time. The labels are percentages, to match the tables."""
    returns = equity - 1
    low, high = min(returns.min(), 0), max(returns.max(), 0)
    step = _round_step((high - low) / 4 or 0.01)
    first, last = math.floor(low / step), max(math.ceil(high / step), 1)
    decimals = max(0, -math.floor(math.log10(step) + 1e-9) - 2)
    levels = [(i * step, f"{i * step:,.{decimals}%}") for i in range(first, last + 1)]

    width, height, top, bottom = 720, 320, 16, 48
    left = 16 + 13 * max(len(label) for _, label in levels)  # room for the larger mobile text
    right = 16
    start, end = equity.index[0], equity.index[-1]
    span = (end - start) / pd.Timedelta(days=1) or 1

    def x(day):
        return left + (day - start) / pd.Timedelta(days=1) / span * (width - left - right)

    def y(value):
        part = (value / step - first) / (last - first)
        return height - bottom - part * (height - top - bottom)

    years = pd.date_range(start, end, freq="YS")
    if len(years) > 1:
        years = years[:: len(years) // 6 + 1]
        days = [(x(day), "middle", f"{day:%Y}") for day in years]
    else:
        days = [(x(start), "start", f"{start:%Y-%m-%d}"), (x(end), "end", f"{end:%Y-%m-%d}")]

    grid = "".join(
        f'<line class="{"zero" if value == 0 else "grid"}" x1="{left}" x2="{width - right}" '
        f'y1="{y(value):.1f}" y2="{y(value):.1f}"/>'
        f'<text x="{left - 8}" y="{y(value):.1f}" dy="0.35em" text-anchor="end">{label}</text>'
        for value, label in levels
    )
    dates = "".join(
        f'<text x="{at:.1f}" y="{height - 8}" text-anchor="{anchor}">{label}</text>'
        for at, anchor, label in days
    )
    points = " ".join(f"{x(day):.1f},{y(value):.1f}" for day, value in returns.items())
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Total return after costs, '
        f'{start:%Y-%m-%d} to {end:%Y-%m-%d}, ending at {returns.iloc[-1]:.1%}">'
        f'{grid}{dates}<polyline class="curve" points="{points}"/></svg>'
    )


def _round_step(size):
    """The next 1, 2 or 5 times a power of ten."""
    power = 10 ** math.floor(math.log10(size))
    return next(power * n for n in (1, 2, 5, 10) if power * n >= size)
