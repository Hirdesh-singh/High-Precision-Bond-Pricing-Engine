"""Unit and numerical verification tests for BondPricer."""

from datetime import date

import pytest

from src.cashflow import BondTermSheet
from src.conventions import DayCountConvention
from src.pricer import BondPricer


class TestBondPricingCore:
    @pytest.mark.parametrize("freq", [1, 2, 4, 12])
    @pytest.mark.parametrize(
        "conv",
        [
            DayCountConvention.THIRTY_360_US_ISDA,
            DayCountConvention.ACTUAL_ACTUAL_ICMA,
        ],
    )
    def test_par_bond_prices_at_face_value_on_coupon_date(
        self,
        freq: int,
        conv: DayCountConvention,
    ) -> None:
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.06,
            coupon_frequency=freq,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count_convention=conv,
        )
        pricer = BondPricer(ts, settlement_date=date(2025, 1, 15))
        assert pricer.accrued_interest == 0.0
        assert pricer.calculate_dirty_price(0.06) == pytest.approx(100.0, abs=1e-12)
        assert pricer.calculate_clean_price(0.06) == pytest.approx(100.0, abs=1e-12)

    def test_eom_leap_february_ytm_round_trip(self) -> None:
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.04,
            coupon_frequency=2,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
            day_count_convention=DayCountConvention.THIRTY_360_US_ISDA,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 2, 29))
        for y in (-0.03, 0.04, 0.12):
            dirty = pricer.calculate_dirty_price(y)
            assert pricer.solve_ytm(dirty) == pytest.approx(y, abs=1e-11)

    def test_fractional_compounding_mid_period_exact(self) -> None:
        # 1-year remaining semi-annual bond settled exactly halfway through first period
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.08,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2025, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        # 2024-01-15 to 2024-07-15 has 182 days; 2024-04-15 is exact midpoint (91/182 = 0.5 period)
        pricer = BondPricer(ts, settlement_date=date(2024, 4, 15))
        y = 0.06
        r = 1.0 + y / 2.0
        expected_dirty = 40.0 * (r ** -0.5) + 1040.0 * (r ** -1.5)
        expected_accrued = 40.0 * 0.5

        assert pricer.accrued_interest == pytest.approx(expected_accrued, abs=1e-12)
        assert pricer.calculate_dirty_price(y) == pytest.approx(expected_dirty, abs=1e-11)
        assert pricer.calculate_clean_price(y) == pytest.approx(
            expected_dirty - expected_accrued, abs=1e-11
        )


class TestYTMSolver:
    @pytest.mark.parametrize(
        "target_yield",
        [-0.05, -0.049, -0.01, 0.0, 1e-6, 0.05, 0.25, 0.75, 1.25, 1.49, 1.50],
    )
    def test_solve_ytm_across_extreme_yield_range(self, target_yield: float) -> None:
        # Long-dated 30-year semi-annual bond settled mid-period (high convexity stress test)
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.055,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2054, 1, 15),
            day_count_convention=DayCountConvention.THIRTY_360_US_ISDA,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 3, 10))
        target_dirty = pricer.calculate_dirty_price(target_yield)
        solved_ytm = pricer.solve_ytm(target_dirty)

        assert solved_ytm == pytest.approx(target_yield, abs=1e-10)
        assert pricer.calculate_dirty_price(solved_ytm) == pytest.approx(
            target_dirty, rel=1e-11, abs=1e-11
        )

    def test_solve_ytm_zero_coupon_and_actual_360(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.0,
            coupon_frequency=1,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2034, 1, 1),
            day_count_convention=DayCountConvention.ACTUAL_360,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 6, 15))
        for y in (-0.04, 0.0, 0.075, 1.40):
            dirty = pricer.calculate_dirty_price(y)
            assert pricer.solve_ytm(dirty) == pytest.approx(y, abs=1e-10)

    def test_solve_ytm_brent_fallback_when_max_iter_zero(self) -> None:
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.04,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 5, 1))
        for y in (-0.045, 0.04, 1.35):
            dirty = pricer.calculate_dirty_price(y)
            # max_iter=0 forces pure Brent fallback path
            solved = pricer.solve_ytm(dirty, max_iter=0)
            assert solved == pytest.approx(y, abs=1e-11)

    def test_solve_ytm_invalid_inputs(self) -> None:
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count_convention=DayCountConvention.THIRTY_360_US_ISDA,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 4, 15))
        with pytest.raises(ValueError, match="> 0"):
            pricer.solve_ytm(0.0)
        with pytest.raises(ValueError, match="> 0"):
            pricer.solve_ytm(-50.0)


class TestPriceElasticityMetrics:
    @pytest.mark.parametrize("yield_rate", [-0.02, 0.0, 0.05, 0.20])
    @pytest.mark.parametrize(
        "conv",
        [
            DayCountConvention.THIRTY_360_US_ISDA,
            DayCountConvention.ACTUAL_ACTUAL_ICMA,
            DayCountConvention.ACTUAL_360,
        ],
    )
    def test_metrics_match_finite_differences(
        self,
        yield_rate: float,
        conv: DayCountConvention,
    ) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2031, 1, 15),
            day_count_convention=conv,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 4, 10))
        metrics = pricer.calculate_price_metrics(yield_rate)

        h = 1e-5
        p0 = pricer.calculate_dirty_price(yield_rate)
        p_up = pricer.calculate_dirty_price(yield_rate + h)
        p_down = pricer.calculate_dirty_price(yield_rate - h)

        fd_mod_dur = -(p_up - p_down) / (2.0 * h * p0)
        fd_convexity = (p_up + p_down - 2.0 * p0) / (h * h * p0)
        fd_dv01 = -(p_up - p_down) / (2.0 * h) * 1e-4

        assert metrics.dirty_price == pytest.approx(p0, rel=1e-12)
        assert metrics.modified_duration == pytest.approx(fd_mod_dur, rel=1e-6)
        assert metrics.macaulay_duration == pytest.approx(
            metrics.modified_duration * (1.0 + yield_rate / 2.0), rel=1e-12
        )
        assert metrics.convexity == pytest.approx(fd_convexity, rel=1e-4)
        assert metrics.dv01 == pytest.approx(fd_dv01, rel=1e-6)

        # Individual metric methods match PriceMetrics snapshot
        assert pricer.calculate_macaulay_duration(yield_rate) == pytest.approx(
            metrics.macaulay_duration
        )
        assert pricer.calculate_modified_duration(yield_rate) == pytest.approx(
            metrics.modified_duration
        )
        assert pricer.calculate_convexity(yield_rate) == pytest.approx(metrics.convexity)
        assert pricer.calculate_dv01(yield_rate) == pytest.approx(metrics.dv01)

    def test_zero_coupon_duration_and_convexity_closed_form(self) -> None:
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.0,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count_convention=DayCountConvention.THIRTY_360_US_ISDA,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 1, 15))
        y = 0.05
        metrics = pricer.calculate_price_metrics(y)

        assert metrics.macaulay_duration == pytest.approx(5.0, abs=1e-12)
        assert metrics.modified_duration == pytest.approx(5.0 / 1.025, abs=1e-12)
        assert metrics.convexity == pytest.approx(5.0 * 5.5 / (1.025 ** 2), abs=1e-12)

    def test_taylor_second_order_price_approximation(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.06,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        pricer = BondPricer(ts, settlement_date=date(2024, 7, 15))
        y = 0.05
        dy = 0.005  # +50 bps parallel shift

        m = pricer.calculate_price_metrics(y)
        actual_dp = pricer.calculate_dirty_price(y + dy) - m.dirty_price
        taylor_dp = (-m.dv01 * (dy / 1e-4)) + 0.5 * m.convexity * m.dirty_price * (dy ** 2)

        assert actual_dp == pytest.approx(taylor_dp, rel=5e-3)
