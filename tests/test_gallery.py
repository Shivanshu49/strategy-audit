"""Runs the code in examples/bug_gallery.ipynb, so the notebook cannot drift from the tests."""

import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).parents[1] / "examples" / "bug_gallery.ipynb"


@pytest.fixture(scope="module")
def gallery():
    names = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code" and "slow" not in cell["metadata"].get("tags", []):
            exec("".join(cell["source"]), names)  # noqa: S102 - our own notebook
    return names


@pytest.mark.parametrize(
    "bug, check",
    [
        ("shift(-1)", "Look-ahead"),
        ("Full-sample z-score", "Look-ahead"),
        ("Centered rolling window", "Look-ahead"),
        ("bfill of a weekly indicator", "Look-ahead"),
        ("bfill of an indicator's warm-up", "Look-ahead"),
        ("Ignoring costs", "Cost stress"),
        ("Best of 200 rules", "Overfitting"),
        ("One lucky year", "Year by year"),
    ],
)
def test_check_fails_the_bug_and_passes_the_fix(gallery, bug, check):
    buggy, fixed = gallery["results"][bug]
    assert buggy.checks[check][0] == "FAIL"
    assert fixed.checks[check][0] == "PASS"


@pytest.mark.parametrize(
    "bug, check",
    [
        ("Best of 200 rules, reported as one try", "Overfitting"),
        ("Only one year traded, then a lucky bar", "Year by year"),
    ],
)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="known miss, see README limits")
def test_known_miss(gallery, bug, check):
    """If one of these starts to pass, the check got better: move it up and edit the README."""
    assert gallery["misses"][bug].checks[check][0] == "FAIL"
