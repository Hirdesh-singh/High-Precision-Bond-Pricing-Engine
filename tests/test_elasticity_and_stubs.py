"""Unit tests for PriceElasticityEngine, Short/Long First stub periods, and Numba JIT parity."""

from datetime import date

import pytest

from src.cashflow import BondTermSheet, CashFlowEngine
from src.conventions import DayCountConvention
from src.elasticity import PriceElasticityEngine
from src.pricer import BondPricer


class TestPriceElasticityEngine:
    def test_arc_demand_elasticity(self) -> None:
        # Price rises from 100 to 105, demand falls from 1000 to 900
        # %dQ = -100 / 950, %dP = 5 / 102.5 -> ratio = (-100 * 102.5) / (950 * 5)
        elasticity = PriceElasticityEngine.calculate_arc_elasticity(
            price_base=100.0,
            price_shifted=105.0,
            demand_base=1000.0,
            demand_shifted=900.0,
        )
        expected = (-100.0 / 950.0) / (5.0 / 102.5)
        assert elasticity == pytest.approx(expected, rel=1e-12)
        assert elasticity < 0.0
        assert PriceElasticityEngine.calculate_demand_elasticity(
            100.0, 105.0, 1000.0, 900.0
        ) == pytest.approx(expected, rel=1e-12)

    def test_market_impact_square_root_law(self) -> None:
        impact = PriceElasticityEngine.estimate_market_impact(
            order_size=25_000_000.0,
            adv=100_000_000.0,
            volatility=0.012,
            kyle_lambda=0.1,
        )
        # 0.1 * 0.012 * sqrt(0.25) = 0.0006 (6 bps)
        assert impact == pytest.approx(0.0006, rel=1e-12)

    def test_compute_clearing_price(self) -> None:
        # Larger issue size relative to reference demand lowers clearing price
        p_clear = PriceElasticityEngine.calculate_clearing_price(
            target_face_amount=1_200_000_000.0,
            clean_price=100.0,
            elasticity_coeff=-2.5,
            reference_demand=1_000_000_000.0,
        )
        expected = 100.0 * (1.2 ** (-1.0 / 2.5))
        assert p_clear == pytest.approx(expected, rel=1e-12)
        assert p_clear < 100.0

        # Explicit aggregate_demand_curve root solve: Q(P) = 1e9 * (100 / P)^2.5
        p_curve = PriceElasticityEngine.calculate_clearing_price(
            target_face_amount=1_200_000_000.0,
            clean_price=100.0,
            elasticity_coeff=-2.5,
            aggregate_demand_curve=lambda p: 1_000_000_000.0 * ((100.0 / p) ** 2.5),
        )
        assert p_curve == pytest.approx(expected, rel=1e-10)

        # Equal supply and reference demand leaves price unchanged
        assert PriceElasticityEngine.compute_clearing_price(
            target_issue_size=1.0,
            base_clean_price=99.5,
            elasticity_coefficient=-2.0,
        ) == pytest.approx(99.5, rel=1e-12)

    def test_elasticity_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="differ"):
            PriceElasticityEngine.calculate_arc_elasticity(100.0, 100.0, 1000.0, 900.0)
        with pytest.raises(ValueError, match="adv must be > 0"):
            PriceElasticityEngine.estimate_market_impact(100.0, 0.0, 0.01)
        with pytest.raises(ValueError, match="non-zero"):
            PriceElasticityEngine.calculate_clearing_price(1.1, 100.0, 0.0)


class TestStubPeriodSupport:
    def test_short_first_stub_icma_rule_251(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.06,
            coupon_frequency=2,
            issue_date=date(2025, 4, 1),
            maturity_date=date(2027, 7, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
            first_coupon_date=date(2025, 7, 15),
            interest_accrual_date=date(2025, 4, 1),
        )
        engine = CashFlowEngine(ts)
        assert engine.first_stub_type == "SHORT_FIRST"
        flows = engine.generate_cash_flows()
        assert flows[0].payment_date == date(2025, 7, 15)
        assert flows[0].quasi_start == date(2025, 1, 15)
        assert flows[0].quasi_end == date(2025, 7, 15)

        # 2025-04-01 to 2025-07-15 = 105 days; quasi period 2025-01-15 to 2025-07-15 = 181 days
        expected_first_coupon = 1000.0 * 0.06 * (105.0 / (2.0 * 181.0))
        assert flows[0].coupon_amount == pytest.approx(expected_first_coupon, rel=1e-12)

        # Accrued interest on 2025-05-15 (44 days into short stub)
        accrued = engine.calculate_accrued_interest(date(2025, 5, 15))
        assert accrued == pytest.approx(1000.0 * 0.06 * (44.0 / (2.0 * 181.0)), rel=1e-12)

    def test_long_first_stub_icma_rule_251(self) -> None:
        # 9.5-month Long First stub: accrual 2024-10-01 -> first coupon 2025-07-15
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.06,
            coupon_frequency=2,
            issue_date=date(2024, 10, 1),
            maturity_date=date(2027, 7, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
            first_coupon_date=date(2025, 7, 15),
            interest_accrual_date=date(2024, 10, 1),
        )
        engine = CashFlowEngine(ts)
        assert engine.first_stub_type == "LONG_FIRST"
        flows = engine.generate_cash_flows()

        # Quasi-periods anchored at 2025-07-15:
        # Q1: [2024-07-15, 2025-01-15] (184 days), partial [2024-10-01, 2025-01-15] = 106 days
        # Q2: [2025-01-15, 2025-07-15] (181 days), full = 181 days -> 0.5
        expected_yf = (106.0 / (2.0 * 184.0)) + 0.5
        assert flows[0].coupon_amount == pytest.approx(1000.0 * 0.06 * expected_yf, rel=1e-12)

        # Settlement in second half of long stub (2025-03-15): accrued = partial Q1 + 59/362
        accrued = engine.calculate_accrued_interest(date(2025, 3, 15))
        expected_accrued_yf = (106.0 / (2.0 * 184.0)) + (59.0 / (2.0 * 181.0))
        assert accrued == pytest.approx(1000.0 * 0.06 * expected_accrued_yf, rel=1e-12)

        # Verify YTM round-trip inside Long First stub
        pricer = BondPricer(ts, date(2025, 3, 15), cash_flow_engine=engine)
        dirty = pricer.calculate_dirty_price(0.055)
        assert pricer.solve_ytm(dirty) == pytest.approx(0.055, abs=1e-10)

    def test_forward_dated_interest_accrual(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=date(2025, 1, 2),
            maturity_date=date(2027, 7, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
            first_coupon_date=date(2025, 7, 15),
            interest_accrual_date=date(2025, 1, 15),
        )
        engine = CashFlowEngine(ts)
        # Before interest_accrual_date, accrued interest is zero
        assert engine.calculate_accrued_interest(date(2025, 1, 10)) == 0.0
        pricer = BondPricer(ts, date(2025, 1, 10), cash_flow_engine=engine)
        assert pricer.accrued_interest == 0.0
        assert pricer.calculate_dirty_price(0.05) == pytest.approx(
            pricer.calculate_clean_price(0.05)
        )

    def test_optional_issue_date_defaults_to_interest_accrual_date(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=None,
            maturity_date=date(2027, 7, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
            first_coupon_date=date(2026, 1, 15),
            interest_accrual_date=date(2025, 10, 1),
        )
        assert ts.issue_date == date(2025, 10, 1)
        engine = CashFlowEngine(ts)
        assert engine.first_stub_type == "SHORT_FIRST"


class TestNumbaJITParity:
    def test_jit_matches_numpy_reference(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.0525,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2034, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        pricer = BondPricer(ts, date(2026, 4, 20))
        for y in (-0.02, 0.0, 0.0525, 1.50):
            ref = pricer.calculate_price_metrics(y)
            jit = pricer.calculate_price_metrics_jit(y)
            assert jit.dirty_price == pytest.approx(ref.dirty_price, rel=1e-13)
            assert jit.clean_price == pytest.approx(ref.clean_price, rel=1e-13)
            assert jit.macaulay_duration == pytest.approx(ref.macaulay_duration, rel=1e-13)
            assert jit.modified_duration == pytest.approx(ref.modified_duration, rel=1e-13)
            assert jit.convexity == pytest.approx(ref.convexity, rel=1e-13)
            assert jit.dv01 == pytest.approx(ref.dv01, rel=1e-13)
            assert pricer.calculate_dirty_price_jit(y) == pytest.approx(
                ref.dirty_price, rel=1e-13
            )
