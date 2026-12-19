"""Expected values are worked out by hand, in rupees on a Rs 10 lakh trade."""

import pytest

from strategy_audit.costs import MCX_FUTURES, NSE_FUTURES

TRADE = 10_00_000


def test_nse_buy():
    # stamp 20.00 + exchange 18.30 + SEBI 1.00 + GST 18% of 19.30 = 3.474
    assert NSE_FUTURES.buy * TRADE == pytest.approx(42.774)


def test_nse_sell():
    # STT 500.00 + exchange 18.30 + SEBI 1.00 + GST 3.474
    assert NSE_FUTURES.sell * TRADE == pytest.approx(522.774)


def test_mcx_buy():
    # stamp 20.00 + exchange 21.00 + SEBI 1.00 + GST 18% of 22.00 = 3.96
    assert MCX_FUTURES.buy * TRADE == pytest.approx(45.96)


def test_mcx_sell():
    # CTT 100.00 + exchange 21.00 + SEBI 1.00 + GST 3.96
    assert MCX_FUTURES.sell * TRADE == pytest.approx(125.96)
