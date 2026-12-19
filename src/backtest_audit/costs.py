"""Indian futures charges, as fractions of traded value per side.

Rates checked on 20 December 2026. They change: STT on futures went from 0.02% to 0.05% on
1 April 2026. Broker fees are not included; add them to ``slippage`` in ``audit``.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FuturesCosts:
    sell_tax: float  # STT (NSE) or CTT (MCX), sell side only
    exchange_fee: float  # both sides
    stamp_duty: float = 0.00002  # buy side only
    sebi_fee: float = 0.000001  # Rs 10 per crore, both sides
    gst: float = 0.18  # on exchange and SEBI fees, not on taxes
    roll_months: int = 1  # an open position is rolled every this many months; 0 = never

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
NSE_FUTURES = FuturesCosts(sell_tax=0.0005, exchange_fee=0.0000183)

# Non-agricultural commodity futures. Use roll_months=2 for contracts such as gold.
MCX_FUTURES = FuturesCosts(sell_tax=0.0001, exchange_fee=0.000021)
