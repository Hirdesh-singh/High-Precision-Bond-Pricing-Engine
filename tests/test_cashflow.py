"""Unit tests for BondTermSheet and CashFlowEngine."""

from datetime import date, datetime

import pytest

from src.cashflow import BondTermSheet, CashFlowEngine
from src.conventions import DayCountConvention


class TestBondTermSheetValidation:
    def test_valid_term_sheet_normalizes_convention(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029, 1, 15),
            day_count_convention="30/360 US (ISDA)",
        )
        assert ts.day_count_convention is DayCountConvention.THIRTY_360_US_ISDA

    @pytest.mark.parametrize(
        ("kwargs", "err_match"),
        [
            ({"face_value": 0.0}, "face_value"),
            ({"face_value": -100.0}, "face_value"),
            ({"coupon_rate": -0.01}, "coupon_rate"),
            ({"coupon_frequency": 3}, "coupon_frequency"),
            ({"coupon_frequency": 6}, "coupon_frequency"),
            (
                {"issue_date": date(2026, 1, 1), "maturity_date": date(2026, 1, 1)},
                "maturity_date",
            ),
            (
                {"issue_date": date(2027, 1, 1), "maturity_date": date(2026, 1, 1)},
                "maturity_date",
            ),
        ],
    )
    def test_invalid_term_sheet_raises(self, kwargs: dict, err_match: str) -> None:
        base = {
            "face_value": 100.0,
            "coupon_rate": 0.05,
            "coupon_frequency": 2,
            "issue_date": date(2024, 1, 1),
            "maturity_date": date(2026, 1, 1),
            "day_count_convention": DayCountConvention.ACTUAL_ACTUAL_ICMA,
        }
        base.update(kwargs)
        with pytest.raises(ValueError, match=err_match):
            BondTermSheet(**base)

    def test_datetime_rejected(self) -> None:
        with pytest.raises(TypeError, match="datetime.date"):
            BondTermSheet(
                face_value=100.0,
                coupon_rate=0.05,
                coupon_frequency=2,
                issue_date=datetime(2024, 1, 1),
                maturity_date=date(2026, 1, 1),
                day_count_convention=DayCountConvention.ACTUAL_360,
            )


class TestCashFlowScheduleAndAccrued:
    @pytest.mark.parametrize("freq,expected_count", [(1, 2), (2, 4), (4, 8), (12, 24)])
    def test_regular_schedule_counts_and_amounts(self, freq: int, expected_count: int) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.06,
            coupon_frequency=freq,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2026, 1, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        engine = CashFlowEngine(ts)
        flows = engine.generate_cash_flows()

        assert len(flows) == expected_count
        expected_coupon = 1000.0 * 0.06 / freq
        for cf in flows[:-1]:
            assert cf.coupon_amount == pytest.approx(expected_coupon)
            assert cf.principal_amount == 0.0
            assert cf.total_amount == pytest.approx(expected_coupon)

        last_cf = flows[-1]
        assert last_cf.payment_date == date(2026, 1, 15)
        assert last_cf.coupon_amount == pytest.approx(expected_coupon)
        assert last_cf.principal_amount == pytest.approx(1000.0)
        assert last_cf.total_amount == pytest.approx(1000.0 + expected_coupon)

    def test_eom_schedule_across_leap_february(self) -> None:
        ts = BondTermSheet(
            face_value=100.0,
            coupon_rate=0.04,
            coupon_frequency=2,
            issue_date=date(2024, 2, 29),
            maturity_date=date(2026, 2, 28),
            day_count_convention=DayCountConvention.THIRTY_360_US_ISDA,
        )
        engine = CashFlowEngine(ts)
        dates = engine.get_cash_flow_dates()
        assert dates == [
            date(2024, 8, 31),
            date(2025, 2, 28),
            date(2025, 8, 31),
            date(2026, 2, 28),
        ]
        # Under 30/360 US (ISDA) with EOM:
        # Feb 28/29 -> Aug 31 adjusts Feb EOM d1=30 and Aug d2=31->30 (180/360 -> 2.0),
        # whereas Aug 31 -> Feb 28 keeps d2=28 (178/360 -> 1.977777...)
        expected_coupons = [
            2.0,
            100.0 * 0.04 * (178.0 / 360.0),
            2.0,
            100.0 * 0.04 * (178.0 / 360.0),
        ]
        for cf, expected in zip(engine.schedule, expected_coupons, strict=True):
            assert cf.coupon_amount == pytest.approx(expected)

    def test_short_first_stub_icma(self) -> None:
        ts = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.05,
            coupon_frequency=2,
            issue_date=date(2024, 3, 1),
            maturity_date=date(2025, 7, 15),
            day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        engine = CashFlowEngine(ts)
        flows = engine.generate_cash_flows()
        assert [cf.payment_date for cf in flows] == [
            date(2024, 7, 15),
            date(2025, 1, 15),
            date(2025, 7, 15),
        ]

        first = flows[0]
        assert first.accrual_start == date(2024, 3, 1)
        assert first.quasi_start == date(2024, 1, 15)
        assert first.quasi_end == date(2024, 7, 15)
        # 2024-03-01 to 2024-07-15 = 136 days; quasi period 2024-01-15 to 2024-07-15 = 182 days
        assert first.coupon_amount == pytest.approx(1000.0 * 0.05 * (136.0 / (2.0 * 182.0)))

        # Accrued interest mid-stub on 2024-05-01 (61 days from 2024-03-01)
        accrued = engine.calculate_accrued_interest(date(2024, 5, 1))
        assert accrued == pytest.approx(1000.0 * 0.05 * (61.0 / (2.0 * 182.0)))

    def test_accrued_interest_boundaries_and_conventions(self) -> None:
        ts_act360 = BondTermSheet(
            face_value=1000.0,
            coupon_rate=0.045,
            coupon_frequency=4,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
            day_count_convention=DayCountConvention.ACTUAL_360,
        )
        engine = CashFlowEngine(ts_act360)

        # On issue date and on coupon dates -> 0.0 accrued
        assert engine.calculate_accrued_interest(date(2024, 1, 1)) == 0.0
        assert engine.calculate_accrued_interest(date(2024, 4, 1)) == 0.0
        assert engine.calculate_accrued_interest(date(2025, 1, 1)) == 0.0

        # 31 days into Q1 2024 (2024-01-01 to 2024-02-01)
        assert engine.calculate_accrued_interest(date(2024, 2, 1)) == pytest.approx(
            1000.0 * 0.045 * (31.0 / 360.0)
        )

        with pytest.raises(ValueError, match="cannot precede issue_date"):
            engine.calculate_accrued_interest(date(2023, 12, 31))
        with pytest.raises(ValueError, match="cannot exceed maturity_date"):
            engine.calculate_accrued_interest(date(2025, 1, 2))
