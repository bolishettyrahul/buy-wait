"""Currency conversion, isolated behind one interface.

The engine asks `convert(amount, frm, to, on)` and learns nothing about how the
rate was found - no table, no fallback ladder, no date arithmetic leaks out.

WHICH DATE
----------
A cash event has two dates: `event_date` (when it was initiated) and
`settlement_date` (when money actually moves). Conversion happens when the bank
credits or debits, so **settlement_date is the rate date**. The message corpus
states this directly: "the receiving bank will convert it using the rate applied
on the settlement date". In this dataset the two dates coincide for all 140
foreign events, so the choice is unobservable here - but it is still the correct
one, and callers must pass settlement_date.

For a fact derived from a message (e.g. "salary of USD 696 confirmed for
2025-05-15") the rate date is that stated settlement date. Evidence carrying no
date at all is under-determined: callers must not silently substitute today.

RESOLUTION LADDER (strict order - an earlier rule always wins)
-------------------------------------------------------------
  0. identity              frm == to
  1. exact direct          a row for (on, frm, to)
  2. exact reciprocal      a row for (on, to, frm), inverted
  3. prior direct          latest row on or before `on`
  4. prior reciprocal      latest inverse row on or before `on`
  5. constant pair         only when that pair never varies across the table
  6. FxUnavailable         raised, never guessed

Two properties this ordering buys:

* **Exact before fallback.** Checking a fallback first would silently mask a
  perfectly good exact rate.
* **Direct before reciprocal.** The table supplies USD->EUR = 0.92 AND
  EUR->USD = 1.09, and 1/1.09 = 0.917431, a 0.279% mismatch. Inverting the wrong
  direction when a direct rate exists is a real error, not a rounding artefact.

NO LOOK-AHEAD
-------------
Rule 3 searches strictly backwards. A forecast made on date R may not consult a
rate published after R, so callers forecasting forward pass `as_of=request_date`
and the table hides every later row. With constant rates this changes no number
in this dataset; it keeps the semantics honest if rates ever vary.

NOT IMPLEMENTED, DELIBERATELY
-----------------------------
Chained conversion (EUR->USD->INR) is absent because no case needs it: the five
pairs the dataset requires are exactly the five it supplies. An unsupported pair
raises rather than inventing a synthetic cross rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class FxUnavailable(LookupError):
    """No defensible rate exists. Never downgraded to a guess or to 1.0."""


@dataclass(frozen=True)
class Conversion:
    amount: float
    rate: float
    basis: str
    rate_date: pd.Timestamp | None


class FxTable:
    def __init__(self, rates: pd.DataFrame):
        self._rows: dict[tuple[str, str], pd.Series] = {}
        self._constant: dict[tuple[str, str], float] = {}
        for pair, group in rates.groupby(["from_currency", "to_currency"]):
            series = group.set_index("rate_date").rate.sort_index().astype(float)
            series = series[~series.index.duplicated(keep="last")]
            self._rows[pair] = series
            values = series.unique()
            if len(values) == 1:
                self._constant[pair] = float(values[0])

    # ---- public interface: the engine sees only these -----------------------

    def convert(
        self, amount: float, frm: str, to: str, on, as_of=None
    ) -> float:
        return self.explain(amount, frm, to, on, as_of).amount

    def explain(
        self, amount: float, frm: str, to: str, on, as_of=None
    ) -> Conversion:
        if frm == to:
            return Conversion(amount, 1.0, "identity", None)
        if on is None:
            raise FxUnavailable(
                f"{frm}->{to}: no rate date supplied; refusing to assume one"
            )

        day = pd.Timestamp(on).normalize()
        cap = pd.Timestamp(as_of).normalize() if as_of is not None else None
        # Never consult a rate published after the decision date.
        limit = min(day, cap) if cap is not None else day

        direct = self._visible((frm, to), cap)
        inverse = self._visible((to, frm), cap)

        if direct is not None and day in direct.index and (cap is None or day <= cap):
            return Conversion(amount * direct[day], float(direct[day]), "exact", day)

        if inverse is not None and day in inverse.index and (cap is None or day <= cap):
            rate = 1.0 / float(inverse[day])
            return Conversion(amount * rate, rate, "reciprocal_exact", day)

        prior = self._prior(direct, limit)
        if prior is not None:
            when, rate = prior
            return Conversion(amount * rate, rate, "prior", when)

        prior = self._prior(inverse, limit)
        if prior is not None:
            when, rate = prior
            return Conversion(amount / rate, 1.0 / rate, "reciprocal_prior", when)

        if (frm, to) in self._constant:
            rate = self._constant[(frm, to)]
            return Conversion(amount * rate, rate, "constant_pair", None)
        if (to, frm) in self._constant:
            rate = 1.0 / self._constant[(to, frm)]
            return Conversion(amount * rate, rate, "reciprocal_constant_pair", None)

        raise FxUnavailable(
            f"{frm}->{to} on {day.date()}: no exact rate, no earlier rate, "
            f"and the pair is not constant; chained conversion is not permitted"
        )

    # ---- internals ----------------------------------------------------------

    def _visible(self, pair: tuple[str, str], cap: pd.Timestamp | None) -> pd.Series | None:
        series = self._rows.get(pair)
        if series is None:
            return None
        return series if cap is None else series.loc[:cap]

    @staticmethod
    def _prior(series: pd.Series | None, limit: pd.Timestamp):
        if series is None or series.empty:
            return None
        earlier = series.loc[:limit]
        if earlier.empty:
            return None
        return earlier.index[-1], float(earlier.iloc[-1])
