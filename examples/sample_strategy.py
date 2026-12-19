"""Long when the fast average is above the slow one, and flat when it is not."""

import pandas as pd

# How many versions you tried before this one. The overfitting check needs an honest number.
N_TRIALS = 6


def make_strategy(fast, slow):
    def crossover(prices):
        return (prices.rolling(fast).mean() > prices.rolling(slow).mean()).astype(float)

    return crossover


# For --walk-forward: every combination is tried on past prices, and the best one is traded.
GRID = {"fast": [10, 20, 50], "slow": [100, 200]}


def strategy(prices: pd.Series) -> pd.Series:
    return make_strategy(fast=20, slow=100)(prices)
