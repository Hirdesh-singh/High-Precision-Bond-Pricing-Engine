"""High-precision bond pricing, YTM root-finding, and interest-rate elasticity metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args: object, **kwargs: object):  # type: ignore[no-redef]
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda func: func

from src.cashflow import BondTermSheet, CashFlow, CashFlowEngine
from src.conventions import DayCountCalculator


@dataclass(frozen=True)
class PriceMetrics:
    """Complete valuation and interest-rate sensitivity snapshot for a bond."""

    dirty_price: float
    clean_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


@njit(cache=True)
def _jit_dirty_price(
    cash_flows: NDArray[np.float64],
    periods: NDArray[np.float64],
    frequency: float,
    yield_rate: float,
) -> float:
    log_scale = math.log1p(yield_rate / frequency)
    total = 0.0
    for i in range(cash_flows.shape[0]):
        total += cash_flows[i] * math.exp(-periods[i] * log_scale)
    return total


@njit(cache=True)
def _jit_price_metrics(
    cash_flows: NDArray[np.float64],
    year_fractions: NDArray[np.float64],
    periods: NDArray[np.float64],
    frequency: float,
    yield_rate: float,
    accrued_interest: float,
) -> tuple[float, float, float, float, float, float]:
    scale = 1.0 + yield_rate / frequency
    log_scale = math.log1p(yield_rate / frequency)
    inv_freq = 1.0 / frequency

    dirty_price = 0.0
    weighted_t = 0.0
    weighted_t2 = 0.0

    for i in range(cash_flows.shape[0]):
        t = year_fractions[i]
        pv = cash_flows[i] * math.exp(-periods[i] * log_scale)
        dirty_price += pv
        weighted_t += t * pv
        weighted_t2 += t * (t + inv_freq) * pv

    clean_price = dirty_price - accrued_interest
    macaulay_duration = weighted_t / dirty_price
    modified_duration = macaulay_duration / scale
    convexity = weighted_t2 / (dirty_price * scale * scale)
    dv01 = modified_duration * dirty_price * 1e-4
    return (
        dirty_price,
        clean_price,
        macaulay_duration,
        modified_duration,
        convexity,
        dv01,
    )


class BondPricer:
    """High-precision fixed-rate bond pricer with vectorized and Numba JIT kernels."""

    def __init__(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        cash_flow_engine: CashFlowEngine | None = None,
    ) -> None:
        self._term_sheet = term_sheet
        self._settlement_date = settlement_date
        self._engine = (
            cash_flow_engine if cash_flow_engine is not None else CashFlowEngine(term_sheet)
        )
        if self._engine.term_sheet != term_sheet:
            raise ValueError("cash_flow_engine term_sheet does not match provided term_sheet")

        # Validate settlement_date < maturity_date since pricing requires future cash flows.
        self._engine.get_active_period(settlement_date)
        self._accrued_interest: float = self._engine.calculate_accrued_interest(settlement_date)

        future_flows = self._engine.get_future_cash_flows(settlement_date)
        self._future_flows: tuple[CashFlow, ...] = tuple(future_flows)
        self._frequency: int = term_sheet.coupon_frequency

        self._cash_flows, self._year_fractions, self._periods = self._precompute_vectors(
            future_flows
        )

    @property
    def term_sheet(self) -> BondTermSheet:
        """Return the bond term sheet."""
        return self._term_sheet

    @property
    def settlement_date(self) -> date:
        """Return the valuation settlement date."""
        return self._settlement_date

    @property
    def accrued_interest(self) -> float:
        """Return accrued interest from the last coupon date to ``settlement_date``."""
        return self._accrued_interest

    @property
    def future_cash_flows(self) -> tuple[CashFlow, ...]:
        """Return all cash flows strictly after ``settlement_date``."""
        return self._future_flows

    def calculate_dirty_price(self, yield_rate: float) -> float:
        """Compute dirty (full) price by discounting future cash flows with fractional compounding."""
        pv = self._discounted_cash_flows(yield_rate)
        return float(np.sum(pv))

    def calculate_dirty_price_jit(self, yield_rate: float) -> float:
        """Compute dirty (full) price using the Numba JIT-compiled kernel."""
        self._validate_yield(yield_rate)
        return float(
            _jit_dirty_price(
                self._cash_flows,
                self._periods,
                float(self._frequency),
                float(yield_rate),
            )
        )

    def calculate_clean_price(self, yield_rate: float) -> float:
        """Compute clean (flat) price as ``dirty_price - accrued_interest``."""
        return self.calculate_dirty_price(yield_rate) - self._accrued_interest

    def calculate_macaulay_duration(self, yield_rate: float) -> float:
        """Compute Macaulay duration in years."""
        return self.calculate_price_metrics(yield_rate).macaulay_duration

    def calculate_modified_duration(self, yield_rate: float) -> float:
        """Compute Modified duration in years."""
        return self.calculate_price_metrics(yield_rate).modified_duration

    def calculate_convexity(self, yield_rate: float) -> float:
        """Compute analytical bond convexity in years squared."""
        return self.calculate_price_metrics(yield_rate).convexity

    def calculate_dv01(self, yield_rate: float) -> float:
        """Compute DV01 (positive dollar price sensitivity per 1bp yield shift: -dP/dy * 1e-4)."""
        return self.calculate_price_metrics(yield_rate).dv01

    def calculate_price_metrics(self, yield_rate: float) -> PriceMetrics:
        """Compute price, accrued interest, durations, convexity, and DV01 in one pass."""
        pv = self._discounted_cash_flows(yield_rate)
        dirty_price = float(np.sum(pv))
        clean_price = dirty_price - self._accrued_interest

        scale = 1.0 + yield_rate / self._frequency
        macaulay_duration = float(np.dot(self._year_fractions, pv) / dirty_price)
        modified_duration = macaulay_duration / scale

        second_order_weights = self._year_fractions * (
            self._year_fractions + 1.0 / self._frequency
        )
        convexity = float(
            np.dot(second_order_weights, pv) / (dirty_price * scale * scale)
        )
        dv01 = modified_duration * dirty_price * 1e-4

        return PriceMetrics(
            dirty_price=dirty_price,
            clean_price=clean_price,
            accrued_interest=self._accrued_interest,
            macaulay_duration=macaulay_duration,
            modified_duration=modified_duration,
            convexity=convexity,
            dv01=dv01,
        )

    def calculate_price_metrics_jit(self, yield_rate: float) -> PriceMetrics:
        """Compute full valuation and risk metrics via the Numba JIT-compiled kernel."""
        self._validate_yield(yield_rate)
        dirty, clean, mac_dur, mod_dur, conv, dv01 = _jit_price_metrics(
            self._cash_flows,
            self._year_fractions,
            self._periods,
            float(self._frequency),
            float(yield_rate),
            float(self._accrued_interest),
        )
        return PriceMetrics(
            dirty_price=float(dirty),
            clean_price=float(clean),
            accrued_interest=self._accrued_interest,
            macaulay_duration=float(mac_dur),
            modified_duration=float(mod_dur),
            convexity=float(conv),
            dv01=float(dv01),
        )

    def solve_ytm(
        self,
        target_dirty_price: float,
        *,
        tol: float = 1e-12,
        max_iter: int = 50,
        yield_bounds: tuple[float, float] = (-0.05, 2.05),
    ) -> float:
        """Solve for annualized Yield-to-Maturity given ``target_dirty_price``.

        Uses bracket-safeguarded Newton-Raphson for quadratic convergence with
        Brent's method fallback across extreme yield ranges (e.g. -0.05 to 2.00+).
        """
        if not math.isfinite(target_dirty_price) or target_dirty_price <= 0.0:
            raise ValueError(
                f"target_dirty_price must be finite and > 0, got {target_dirty_price}"
            )
        if tol <= 0.0 or not math.isfinite(tol):
            raise ValueError(f"tol must be finite and > 0, got {tol}")

        low, high = self._establish_bracket(target_dirty_price, yield_bounds, tol)
        price_tol = tol * target_dirty_price

        f_low = self.calculate_dirty_price(low) - target_dirty_price
        if abs(f_low) <= price_tol:
            return float(low)
        f_high = self.calculate_dirty_price(high) - target_dirty_price
        if abs(f_high) <= price_tol:
            return float(high)

        y = self._initial_yield_guess(target_dirty_price, low, high)
        prev_abs_err = float("inf")

        for iteration in range(max_iter):
            price, d_price = self._price_and_derivative(y)
            err = price - target_dirty_price
            abs_err = abs(err)

            if abs_err <= price_tol:
                return float(y)

            # Price is strictly decreasing in yield, so err > 0 implies root > y.
            if err > 0.0:
                low = y
            else:
                high = y

            if d_price == 0.0 or not math.isfinite(d_price):
                break

            y_next = y - err / d_price
            if not (low < y_next < high):
                break

            if abs(y_next - y) <= tol * max(1.0, abs(y_next)) and abs_err <= 1e-9 * target_dirty_price:
                return float(y_next)

            if iteration >= 10 and abs_err > 0.9 * prev_abs_err:
                break

            prev_abs_err = abs_err
            y = y_next

        # Guaranteed convergence fallback on the tightened monotonic bracket [low, high].
        root = brentq(
            lambda r: self.calculate_dirty_price(r) - target_dirty_price,
            low,
            high,
            xtol=min(tol, 1e-13),
            rtol=min(tol, 1e-13),
            maxiter=200,
        )
        return float(root)

    def _precompute_vectors(
        self,
        future_flows: list[CashFlow],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        amounts = np.array([cf.total_amount for cf in future_flows], dtype=np.float64)
        year_fractions = np.empty(len(future_flows), dtype=np.float64)

        conv = self._term_sheet.day_count_convention
        freq = self._frequency

        first_cf = future_flows[0]
        cum_t = DayCountCalculator.year_fraction(
            start_date=self._settlement_date,
            end_date=first_cf.payment_date,
            convention=conv,
            ref_start=first_cf.quasi_start,
            ref_end=first_cf.quasi_end,
            frequency=freq,
        )
        year_fractions[0] = cum_t

        prev_date = first_cf.payment_date
        for idx in range(1, len(future_flows)):
            cf = future_flows[idx]
            dt = DayCountCalculator.year_fraction(
                start_date=prev_date,
                end_date=cf.payment_date,
                convention=conv,
                ref_start=cf.quasi_start,
                ref_end=cf.quasi_end,
                frequency=freq,
            )
            cum_t += dt
            year_fractions[idx] = cum_t
            prev_date = cf.payment_date

        periods = year_fractions * float(freq)
        return amounts, year_fractions, periods

    def _validate_yield(self, yield_rate: float) -> None:
        if not math.isfinite(yield_rate):
            raise ValueError(f"yield_rate must be finite, got {yield_rate}")
        if yield_rate <= -float(self._frequency):
            raise ValueError(
                f"yield_rate ({yield_rate}) must be strictly greater than "
                f"-coupon_frequency ({-self._frequency})"
            )

    def _discounted_cash_flows(self, yield_rate: float) -> NDArray[np.float64]:
        self._validate_yield(yield_rate)
        log_discount = -self._periods * np.log1p(yield_rate / self._frequency)
        return self._cash_flows * np.exp(log_discount)

    def _price_and_derivative(self, yield_rate: float) -> tuple[float, float]:
        pv = self._discounted_cash_flows(yield_rate)
        dirty_price = float(np.sum(pv))
        scale = 1.0 + yield_rate / self._frequency
        d_price = -float(np.dot(self._year_fractions, pv) / scale)
        return dirty_price, d_price

    def _establish_bracket(
        self,
        target_dirty_price: float,
        yield_bounds: tuple[float, float],
        tol: float,
    ) -> tuple[float, float]:
        low, high = yield_bounds
        if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
            raise ValueError(f"Invalid yield_bounds {yield_bounds}: expected low < high")
        if low <= -float(self._frequency):
            raise ValueError(
                f"Lower yield bound ({low}) must exceed -coupon_frequency ({-self._frequency})"
            )

        price_tol = tol * target_dirty_price

        # Expand lower bound if target price exceeds P(low)
        min_domain = -float(self._frequency) + 1e-6
        if self.calculate_dirty_price(low) - target_dirty_price < -price_tol:
            for candidate in (-0.20, -0.50, -0.80, -0.95, min_domain):
                if candidate >= low or candidate <= -float(self._frequency):
                    continue
                low = candidate
                if self.calculate_dirty_price(low) - target_dirty_price >= -price_tol:
                    break

        # Expand upper bound if target price is below P(high)
        if self.calculate_dirty_price(high) - target_dirty_price > price_tol:
            for candidate in (3.0, 5.0, 10.0, 25.0, 100.0):
                if candidate <= high:
                    continue
                high = candidate
                if self.calculate_dirty_price(high) - target_dirty_price <= price_tol:
                    break

        f_low = self.calculate_dirty_price(low) - target_dirty_price
        f_high = self.calculate_dirty_price(high) - target_dirty_price
        if f_low < -price_tol or f_high > price_tol:
            raise ValueError(
                f"target_dirty_price={target_dirty_price} cannot be bracketed within "
                f"yield range [{low}, {high}]"
            )
        return low, high

    def _initial_yield_guess(
        self,
        target_dirty_price: float,
        low: float,
        high: float,
    ) -> float:
        ts = self._term_sheet
        clean_approx = max(target_dirty_price - self._accrued_interest, 1e-6)
        years_to_mat = max(float(self._year_fractions[-1]), 1e-3)
        annual_coupon = ts.coupon_rate * ts.face_value
        capital_gain_per_year = (ts.face_value - clean_approx) / years_to_mat
        avg_capital = 0.5 * (ts.face_value + clean_approx)
        guess = (annual_coupon + capital_gain_per_year) / avg_capital

        if low < guess < high:
            return float(guess)
        return 0.5 * (low + high)
