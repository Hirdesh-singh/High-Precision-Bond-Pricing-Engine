"""Comprehensive mathematical and financial invariant tests for the bond pricing engine."""

from __future__ import annotations

import random
from datetime import date, timedelta

import pytest

from src.cashflow import BondTermSheet, CashFlowEngine
from src.conventions import DayCountConvention
from src.pricer import BondPricer

CONVENTIONS = (
    DayCountConvention.THIRTY_360_US_ISDA,
    DayCountConvention.ACTUAL_ACTUAL_ICMA,
    DayCountConvention.ACTUAL_360,
)
FREQUENCIES = (1, 2, 4, 12)


def _sample_bond(
    rng: random.Random,
    *,
    convention: DayCountConvention | None = None,
    frequency: int | None = None,
    coupon_rate: float | None = None,
) -> tuple[BondTermSheet, date]:
    """Generate a deterministic pseudo-random valid bond term sheet and settlement date."""
    issue_year = rng.randint(2020, 2025)
    issue_month = rng.randint(1, 12)
    issue_day = rng.randint(1, 28)
    issue_date = date(issue_year, issue_month, issue_day)

    tenor_years = rng.randint(2, 20)
    maturity_date = date(issue_year + tenor_years, issue_month, issue_day)

    total_days = (maturity_date - issue_date).days
    settlement_offset = rng.randint(0, total_days - 1)
    settlement_date = issue_date + timedelta(days=settlement_offset)

    ts = BondTermSheet(
        face_value=rng.choice([100.0, 1000.0, 10_000.0]),
        coupon_rate=(
            coupon_rate
            if coupon_rate is not None
            else round(rng.uniform(0.01, 0.12), 4)
        ),
        coupon_frequency=frequency if frequency is not None else rng.choice(FREQUENCIES),
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count_convention=(
            convention if convention is not None else rng.choice(CONVENTIONS)
        ),
    )
    return ts, settlement_date


class TestInvariant1AccountingIdentity:
    """Invariant 1: Dirty Price == Clean Price + Accrued Interest."""

    @pytest.mark.parametrize("convention", CONVENTIONS)
    @pytest.mark.parametrize("frequency", FREQUENCIES)
    def test_accounting_identity_across_conventions_and_frequencies(
        self,
        convention: DayCountConvention,
        frequency: int,
    ) -> None:
        rng = random.Random(101 + frequency)
        for _ in range(15):
            ts, settlement_date = _sample_bond(
                rng, convention=convention, frequency=frequency
            )
            pricer = BondPricer(ts, settlement_date)
            for yield_rate in (-0.03, 0.0, 0.05, 0.25, 1.20):
                dirty = pricer.calculate_dirty_price(yield_rate)
                clean = pricer.calculate_clean_price(yield_rate)
                accrued = pricer.accrued_interest
                assert dirty == pytest.approx(clean + accrued, rel=1e-12, abs=1e-12)

    def test_accounting_identity_on_coupon_dates_has_zero_accrued(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2030, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        engine = CashFlowEngine(ts)
        coupon_dates = [ts.issue_date] + engine.get_cash_flow_dates()[:-1]
        for settle in coupon_dates:
            pricer = BondPricer(ts, settle)
            assert pricer.accrued_interest == 0.0
            assert pricer.calculate_dirty_price(0.06) == pytest.approx(
                pricer.calculate_clean_price(0.06), abs=1e-12
            )


class TestInvariant2Monotonicity:
    """Invariant 2: dP/dY < 0 (Dirty price strictly decreasing with respect to YTM)."""

    @pytest.mark.parametrize("convention", CONVENTIONS)
    def test_strictly_decreasing_price_across_yield_grid(
        self,
        convention: DayCountConvention,
    ) -> None:
        rng = random.Random(202)
        yield_grid = [-0.05, -0.02, 0.0, 0.02, 0.05, 0.15, 0.50, 1.00, 1.50]

        for _ in range(10):
            ts, settlement_date = _sample_bond(rng, convention=convention)
            pricer = BondPricer(ts, settlement_date)
            prices = [pricer.calculate_dirty_price(y) for y in yield_grid]
            for p_low_y, p_high_y in zip(prices[:-1], prices[1:], strict=True):
                assert p_low_y > p_high_y

            for y in yield_grid:
                metrics = pricer.calculate_price_metrics(y)
                dp_dy = -metrics.modified_duration * metrics.dirty_price
                assert dp_dy < 0.0


class TestInvariant3ConvexityPositivity:
    """Invariant 3: Convexity > 0 (d^2P/dY^2 > 0) for standard fixed-coupon bonds."""

    @pytest.mark.parametrize("convention", CONVENTIONS)
    @pytest.mark.parametrize("frequency", FREQUENCIES)
    def test_positive_analytical_and_discrete_convexity(
        self,
        convention: DayCountConvention,
        frequency: int,
    ) -> None:
        rng = random.Random(303 + frequency)
        h = 1e-4
        for _ in range(10):
            ts, settlement_date = _sample_bond(
                rng, convention=convention, frequency=frequency
            )
            pricer = BondPricer(ts, settlement_date)
            for y in (-0.04, 0.0, 0.05, 0.40, 1.20):
                convexity = pricer.calculate_convexity(y)
                assert convexity > 0.0

                p_mid = pricer.calculate_dirty_price(y)
                p_up = pricer.calculate_dirty_price(y + h)
                p_down = pricer.calculate_dirty_price(y - h)
                assert p_up + p_down - 2.0 * p_mid > 0.0


class TestInvariant4YTMRoundTripRecovery:
    """Invariant 4: solve_ytm(calculate_dirty_price(Y)) == Y within 1e-7 for Y in [0.001, 0.50]."""

    def test_randomized_ytm_round_trip_recovery(self) -> None:
        rng = random.Random(404)
        for _ in range(100):
            ts, settlement_date = _sample_bond(rng)
            pricer = BondPricer(ts, settlement_date)
            target_y = rng.uniform(0.001, 0.50)

            dirty_price = pricer.calculate_dirty_price(target_y)
            recovered_y = pricer.solve_ytm(dirty_price)

            assert recovered_y == pytest.approx(target_y, abs=1e-7)


class TestInvariant5BoundaryHandling:
    """Invariant 5: Zero-coupon, same-day settlement, maturity-day settlement, and 100% coupon."""

    def test_zero_coupon_bond_boundary(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.0,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            day_count_convention=DayCountConvention.THIRTY_360_US_ISDA,
        )
        pricer = BondPricer(ts, date(2026, 7, 15))
        assert pricer.accrued_interest == 0.0

        for y in (-0.03, 0.0, 0.06, 0.80):
            dirty = pricer.calculate_dirty_price(y)
            clean = pricer.calculate_clean_price(y)
            assert dirty == pytest.approx(clean, abs=1e-12)
            assert pricer.solve_ytm(dirty) == pytest.approx(y, abs=1e-9)
            assert pricer.calculate_macaulay_duration(y) == pytest.approx(7.5, abs=1e-12)
            assert pricer.calculate_convexity(y) > 0.0

    def test_same_day_issue_settlement(self) -> None:
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=date(2025, 6, 15),
            maturity_date=date(2030, 6, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        pricer = BondPricer(ts, ts.issue_date)
        assert pricer.accrued_interest == 0.0
        assert pricer.calculate_dirty_price(0.05) == pytest.approx(100.0, abs=1e-12)
        assert pricer.calculate_clean_price(0.05) == pytest.approx(100.0, abs=1e-12)
        assert pricer.solve_ytm(100.0) == pytest.approx(0.05, abs=1e-10)

    def test_maturity_day_settlement_boundary(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.06,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        engine = CashFlowEngine(ts)

        # At maturity, accrued interest is 0 and no future cash flows remain.
        assert engine.calculate_accrued_interest(ts.maturity_date) == 0.0
        assert engine.get_future_cash_flows(ts.maturity_date) == []
        assert engine.get_last_coupon_date(ts.maturity_date) == ts.maturity_date

        # BondPricer rejects maturity-day settlement since YTM/discounting requires >0 future flows.
        with pytest.raises(ValueError, match="must precede maturity_date"):
            BondPricer(ts, ts.maturity_date)

        # T-1 day before maturity remains fully priceable and solvable.
        t_minus_1 = ts.maturity_date - timedelta(days=1)
        pricer = BondPricer(ts, t_minus_1)
        dirty = pricer.calculate_dirty_price(0.05)
        assert dirty > ts.face_value
        assert pricer.solve_ytm(dirty) == pytest.approx(0.05, abs=1e-8)

    def test_high_interest_100_percent_coupon_environment(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=1.00,  # 100% annual coupon
            coupon_frequency=4,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_360,
        )
        pricer = BondPricer(ts, date(2025, 3, 1))
        for y in (0.05, 0.50, 1.00, 1.45):
            metrics = pricer.calculate_price_metrics(y)
            assert metrics.dirty_price > 0.0
            assert metrics.dirty_price == pytest.approx(
                metrics.clean_price + metrics.accrued_interest, rel=1e-12
            )
            assert metrics.modified_duration > 0.0
            assert metrics.convexity > 0.0
            assert metrics.dv01 > 0.0
            assert pricer.solve_ytm(metrics.dirty_price) == pytest.approx(y, abs=1e-9)
