"""Writes sample_prices.csv: made-up daily prices, from a random walk with no drift.

Nobody owns this data, and no honest strategy has an edge on it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DAYS = 2500

moves = np.random.default_rng(0).normal(0, 0.01, DAYS)
dates = pd.date_range("2016-01-01", periods=DAYS, freq="B", name="date")
prices = pd.Series(10_000 * np.cumprod(1 + moves), dates, name="close")
prices.round(2).to_csv(Path(__file__).with_name("sample_prices.csv"), lineterminator="\n")
