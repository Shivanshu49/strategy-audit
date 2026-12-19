"""Indian futures charges, as fractions of traded value per side.

Rates change: STT on futures went from 0.02% to 0.05% on 1 April 2026. ``as_of`` is the day the
rates were checked against ``source``. Broker fees are not included; add them to ``slippage`` in
``audit``.
"""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class FuturesCosts:
    sell_tax: float  # STT (NSE) or CTT (MCX), sell side only
    exchange_fee: float  # both sides
    stamp_duty: float = 0.00002  # buy side only
    sebi_fee: float = 0.000001  # Rs 10 per crore, both sides
    gst: float = 0.18  # on exchange and SEBI fees, not on taxes
    roll_months: int = 1  # an open position is rolled every this many months; 0 = never
    name: str = "custom"
    as_of: date | None = None  # day the rates were checked
    source: str | None = None  # URL of the rates
    # Real expiry dates, to use instead of the first bar of the month. Start with the one before
    # your first price. A missing date is an error; roll_months says how far apart they are.
    roll_dates: tuple[date, ...] | None = None

    def __str__(self) -> str:
        if self.as_of is None:
            text = f"{self.name} rates, no date given"
        else:
            text = f"{self.name}, rates as of {self.as_of}"
        return f"{text} ({self.source})" if self.source else text

    @property
    def _fees(self) -> float:
        return (self.exchange_fee + self.sebi_fee) * (1 + self.gst)

    @property
    def buy(self) -> float:
        return self.stamp_duty + self._fees

    @property
    def sell(self) -> float:
        return self.sell_tax + self._fees


# Equity and index futures. Exchange fee is Rs 183 per crore, including the Rs 0.01 IPFT.
NSE_FUTURES = FuturesCosts(
    sell_tax=0.0005,
    exchange_fee=0.0000183,
    name="NSE futures",
    as_of=date(2026, 12, 20),
    source="https://zerodha.com/charges/",
)

# Non-agricultural commodity futures. Use roll_months=2 for contracts such as gold.
MCX_FUTURES = FuturesCosts(
    sell_tax=0.0001,
    exchange_fee=0.000021,
    name="MCX futures",
    as_of=date(2026, 12, 20),
    source="https://zerodha.com/charges/",
)
