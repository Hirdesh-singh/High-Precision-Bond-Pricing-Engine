"""Unit tests for day-count conventions, leap years, and month-end adjustments."""

from datetime import date

import pytest

from src.conventions import (
    DayCountCalculator,
    DayCountConvention,
    add_months,
    is_end_of_month,
    is_leap_year,
)


class TestDayCountConventionParsing:
    def test_valid_aliases(self) -> None:
        assert DayCountConvention.from_str("30/360 US (ISDA)") is DayCountConvention.THIRTY_360_US_ISDA
        assert DayCountConvention.from_str("  act/act (icma) ") is DayCountConvention.ACTUAL_ACTUAL_ICMA
        assert DayCountConvention.from_str("Actual/360") is DayCountConvention.ACTUAL_360

    def test_invalid_convention_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported day-count convention"):
            DayCountConvention.from_str("ACT/365F")


class TestCalendarUtilities:
    def test_leap_year_detection(self) -> None:
        assert is_leap_year(2024) is True
        assert is_leap_year(2000) is True
        assert is_leap_year(1900) is False
        assert is_leap_year(2023) is False

    def test_end_of_month_and_add_months(self) -> None:
        assert is_end_of_month(date(2024, 2, 29)) is True
        assert is_end_of_month(date(2024, 2, 28)) is False
        assert is_end_of_month(date(2025, 2, 28)) is True

        # Preserve month-end across leap and non-leap February without day drift
        assert add_months(date(2024, 2, 29), -6, preserve_eom=True) == date(2023, 8, 31)
        assert add_months(date(2025, 2, 28), -12, preserve_eom=True) == date(2024, 2, 29)
        assert add_months(date(2026, 8, 31), -6, preserve_eom=True) == date(2026, 2, 28)
        assert add_months(date(2026, 8, 31), -6, preserve_eom=False) == date(2026, 2, 28)
        assert add_months(date(2026, 8, 31), -12, preserve_eom=False) == date(2025, 8, 31)


class TestThirty360USISDA:
    def test_same_date_returns_zero(self) -> None:
        d = date(2025, 5, 15)
        assert DayCountCalculator.year_fraction(d, d, DayCountConvention.THIRTY_360_US_ISDA) == 0.0
        assert DayCountCalculator.day_count(d, d, DayCountConvention.THIRTY_360_US_ISDA) == 0

    def test_month_end_thirty_one_rules(self) -> None:
        # Both 31st -> both become 30
        assert DayCountCalculator.day_count(
            date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_360_US_ISDA
        ) == 60
        # d1=30, d2=31 -> d2 becomes 30
        assert DayCountCalculator.day_count(
            date(2025, 1, 30), date(2025, 3, 31), DayCountConvention.THIRTY_360_US_ISDA
        ) == 60
        # d1=15, d2=31 -> d2 stays 31
        assert DayCountCalculator.day_count(
            date(2025, 1, 15), date(2025, 3, 31), DayCountConvention.THIRTY_360_US_ISDA
        ) == 76

    def test_february_eom_and_leap_year_rules(self) -> None:
        # Leap Feb 29 to non-leap Feb 28: both are Feb EOM -> both become 30 -> 360 days (1.0 yr)
        assert DayCountCalculator.year_fraction(
            date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US_ISDA
        ) == pytest.approx(1.0)

        # Leap Feb 28 is NOT Feb EOM: d1=28, d2=28 -> 360 days
        assert DayCountCalculator.day_count(
            date(2024, 2, 28), date(2025, 2, 28), DayCountConvention.THIRTY_360_US_ISDA
        ) == 360

        # Leap Feb 29 (Feb EOM) to Mar 31 -> d1=30, d2=30 -> 30 days
        assert DayCountCalculator.day_count(
            date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US_ISDA
        ) == 30

        # Leap Feb 28 (NOT Feb EOM) to Mar 31 -> d1=28, d2=31 -> 33 days
        assert DayCountCalculator.day_count(
            date(2024, 2, 28), date(2024, 3, 31), DayCountConvention.THIRTY_360_US_ISDA
        ) == 33

        # Non-leap Feb 28 (Feb EOM) to Mar 31 -> d1=30, d2=30 -> 30 days
        assert DayCountCalculator.day_count(
            date(2023, 2, 28), date(2023, 3, 31), DayCountConvention.THIRTY_360_US_ISDA
        ) == 30

        # Jan 31 to Feb 29 (d1 not Feb EOM, d2 stays 29) -> 29 days
        assert DayCountCalculator.day_count(
            date(2024, 1, 31), date(2024, 2, 29), DayCountConvention.THIRTY_360_US_ISDA
        ) == 29


class TestActualActualICMA:
    def test_regular_semiannual_periods_leap_and_non_leap(self) -> None:
        # 2024-01-15 to 2024-07-15 has 182 days (includes Feb 29)
        yf_leap = DayCountCalculator.year_fraction(
            date(2024, 1, 15),
            date(2024, 7, 15),
            DayCountConvention.ACTUAL_ACTUAL_ICMA,
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
            frequency=2,
        )
        assert yf_leap == pytest.approx(0.5)

        # Partial accrual inside leap period: 91 / (2 * 182) = 0.25
        yf_partial = DayCountCalculator.year_fraction(
            date(2024, 1, 15),
            date(2024, 4, 15),
            DayCountConvention.ACTUAL_ACTUAL_ICMA,
            ref_start=date(2024, 1, 15),
            ref_end=date(2024, 7, 15),
            frequency=2,
        )
        assert yf_partial == pytest.approx(91.0 / (2.0 * 182.0))

    def test_multi_period_span_and_standalone_fallback(self) -> None:
        # Multi-year span across leap boundary without explicit ref dates
        yf_two_years = DayCountCalculator.year_fraction(
            date(2023, 7, 1),
            date(2025, 7, 1),
            DayCountConvention.ACTUAL_ACTUAL_ICMA,
            frequency=1,
        )
        assert yf_two_years == pytest.approx(2.0)

        # Standalone half-year inside leap year (2024-01-01 to 2024-07-01: 182 / 366)
        yf_half_leap = DayCountCalculator.year_fraction(
            date(2024, 1, 1),
            date(2024, 7, 1),
            DayCountConvention.ACTUAL_ACTUAL_ICMA,
        )
        assert yf_half_leap == pytest.approx(182.0 / 366.0)

    def test_invalid_icma_arguments(self) -> None:
        with pytest.raises(ValueError, match="both be provided"):
            DayCountCalculator.year_fraction(
                date(2024, 1, 1),
                date(2024, 6, 1),
                DayCountConvention.ACTUAL_ACTUAL_ICMA,
                ref_start=date(2024, 1, 1),
            )
        with pytest.raises(ValueError, match="frequency must be one of"):
            DayCountCalculator.year_fraction(
                date(2024, 1, 1),
                date(2024, 6, 1),
                DayCountConvention.ACTUAL_ACTUAL_ICMA,
                frequency=3,
            )


class TestActual360:
    def test_actual_360_leap_and_non_leap(self) -> None:
        assert DayCountCalculator.year_fraction(
            date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACTUAL_360
        ) == pytest.approx(366.0 / 360.0)
        assert DayCountCalculator.year_fraction(
            date(2023, 1, 1), date(2024, 1, 1), DayCountConvention.ACTUAL_360
        ) == pytest.approx(365.0 / 360.0)

    def test_end_before_start_raises(self) -> None:
        with pytest.raises(ValueError, match="must not precede"):
            DayCountCalculator.year_fraction(
                date(2024, 5, 1), date(2024, 4, 1), DayCountConvention.ACTUAL_360
            )
