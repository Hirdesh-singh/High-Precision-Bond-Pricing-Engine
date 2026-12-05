"""Day-count conventions and calendar arithmetic for fixed-income pricing."""

from __future__ import annotations

import calendar
from datetime import date
from enum import Enum
from typing import Final

VALID_FREQUENCIES: Final[frozenset[int]] = frozenset({1, 2, 4, 12})


class DayCountConvention(str, Enum):
    """Supported institutional fixed-income day-count conventions."""

    THIRTY_360_US_ISDA = "30/360 US (ISDA)"
    ACTUAL_ACTUAL_ICMA = "Actual/Actual (ICMA)"
    ACTUAL_360 = "Actual/360"

    @classmethod
    def from_str(cls, value: str | DayCountConvention) -> DayCountConvention:
        """Parse a convention enum or standard alias string into a DayCountConvention."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"Expected str or DayCountConvention, got {type(value).__name__}")

        normalized = " ".join(value.strip().lower().split())
        aliases: dict[str, DayCountConvention] = {
            "30/360 us (isda)": cls.THIRTY_360_US_ISDA,
            "30/360 us": cls.THIRTY_360_US_ISDA,
            "30u/360": cls.THIRTY_360_US_ISDA,
            "30/360": cls.THIRTY_360_US_ISDA,
            "30_360_us_isda": cls.THIRTY_360_US_ISDA,
            "actual/actual (icma)": cls.ACTUAL_ACTUAL_ICMA,
            "act/act (icma)": cls.ACTUAL_ACTUAL_ICMA,
            "actual/actual icma": cls.ACTUAL_ACTUAL_ICMA,
            "act/act icma": cls.ACTUAL_ACTUAL_ICMA,
            "actual/actual": cls.ACTUAL_ACTUAL_ICMA,
            "act/act": cls.ACTUAL_ACTUAL_ICMA,
            "icma": cls.ACTUAL_ACTUAL_ICMA,
            "actual/360": cls.ACTUAL_360,
            "act/360": cls.ACTUAL_360,
        }
        if normalized not in aliases:
            supported = ", ".join(c.value for c in cls)
            raise ValueError(
                f"Unsupported day-count convention {value!r}. Supported: {supported}"
            )
        return aliases[normalized]


def is_leap_year(year: int) -> bool:
    """Return True if ``year`` is a Gregorian leap year."""
    return calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    """Return the number of calendar days in ``(year, month)``."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if ``d`` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(anchor: date, months: int, preserve_eom: bool = True) -> date:
    """Shift ``anchor`` by ``months`` calendar months without day-of-month drift.

    When ``preserve_eom`` is True and ``anchor`` falls on the last day of its month,
    the returned date is pinned to the last day of the target month (e.g., Feb 28/29
    to Aug 31, or Aug 31 to Feb 28/29). Otherwise, the day is clamped to the target
    month's length.
    """
    total_months = anchor.year * 12 + (anchor.month - 1) + months
    target_year, month_idx = divmod(total_months, 12)
    target_month = month_idx + 1
    max_day = days_in_month(target_year, target_month)

    if preserve_eom and is_end_of_month(anchor):
        target_day = max_day
    else:
        target_day = min(anchor.day, max_day)

    return date(target_year, target_month, target_day)


class DayCountCalculator:
    """Stateless calculator for day counts and accrual year fractions."""

    @staticmethod
    def day_count(
        start_date: date,
        end_date: date,
        convention: DayCountConvention | str,
    ) -> int:
        """Return the convention-adjusted day count between ``start_date`` and ``end_date``."""
        _validate_date_order(start_date, end_date)
        if start_date == end_date:
            return 0

        conv = DayCountConvention.from_str(convention)
        if conv is DayCountConvention.THIRTY_360_US_ISDA:
            return _thirty_360_us_days(start_date, end_date)
        return (end_date - start_date).days

    @staticmethod
    def year_fraction(
        start_date: date,
        end_date: date,
        convention: DayCountConvention | str,
        *,
        ref_start: date | None = None,
        ref_end: date | None = None,
        frequency: int | None = None,
    ) -> float:
        """Calculate the accrual year fraction from ``start_date`` to ``end_date``.

        Args:
            start_date: Start of the accrual interval (inclusive).
            end_date: End of the accrual interval (exclusive).
            convention: Day-count convention identifier.
            ref_start: Quasi-coupon period start date (used by Actual/Actual ICMA).
            ref_end: Quasi-coupon period end date (used by Actual/Actual ICMA).
            frequency: Coupon payments per year in ``{1, 2, 4, 12}`` (used by
                Actual/Actual ICMA).

        Returns:
            Non-negative year fraction as a float.
        """
        _validate_date_order(start_date, end_date)
        if start_date == end_date:
            return 0.0

        conv = DayCountConvention.from_str(convention)
        if conv is DayCountConvention.THIRTY_360_US_ISDA:
            return _thirty_360_us_days(start_date, end_date) / 360.0
        if conv is DayCountConvention.ACTUAL_360:
            return (end_date - start_date).days / 360.0
        if conv is DayCountConvention.ACTUAL_ACTUAL_ICMA:
            return _actual_actual_icma_fraction(
                start_date=start_date,
                end_date=end_date,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=frequency,
            )
        raise ValueError(f"Unhandled day-count convention: {conv}")


def _validate_date_order(start_date: date, end_date: date) -> None:
    if end_date < start_date:
        raise ValueError(
            f"end_date ({end_date.isoformat()}) must not precede "
            f"start_date ({start_date.isoformat()})"
        )


def _thirty_360_us_days(start_date: date, end_date: date) -> int:
    """Compute day count under 30/360 US (ISDA / SIA Bond Basis with Feb EOM)."""
    d1, m1, y1 = start_date.day, start_date.month, start_date.year
    d2, m2, y2 = end_date.day, end_date.month, end_date.year

    d1_is_feb_eom = m1 == 2 and d1 == days_in_month(y1, 2)
    d2_is_feb_eom = m2 == 2 and d2 == days_in_month(y2, 2)

    if d1_is_feb_eom and d2_is_feb_eom:
        d2 = 30
    if d1_is_feb_eom:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def _infer_frequency_from_ref_period(ref_start: date, ref_end: date) -> int:
    """Infer coupon frequency from a standard reference coupon period."""
    months = (ref_end.year - ref_start.year) * 12 + (ref_end.month - ref_start.month)
    if months in {12, 6, 3, 1}:
        freq = 12 // months
        if freq in VALID_FREQUENCIES:
            return freq
    raise ValueError(
        "frequency must be explicitly provided for non-standard ICMA reference periods "
        f"({ref_start.isoformat()} to {ref_end.isoformat()})"
    )


def _actual_actual_icma_fraction(
    start_date: date,
    end_date: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int | None,
) -> float:
    """Compute Actual/Actual (ICMA Rule 251) year fraction.

    Supports both single-period calculations (with ``ref_start``/``ref_end``) and
    multi-period spans (such as irregular long stubs or standalone intervals) by
    summing proportional actual-day fractions across quasi-coupon periods.
    """
    if (ref_start is None) != (ref_end is None):
        raise ValueError("ref_start and ref_end must either both be provided or both be None")

    if frequency is not None and frequency not in VALID_FREQUENCIES:
        raise ValueError(
            f"frequency must be one of {sorted(VALID_FREQUENCIES)}, got {frequency}"
        )

    if ref_start is not None and ref_end is not None:
        if ref_end <= ref_start:
            raise ValueError(
                f"ref_end ({ref_end.isoformat()}) must be strictly after "
                f"ref_start ({ref_start.isoformat()})"
            )
        freq = frequency if frequency is not None else _infer_frequency_from_ref_period(
            ref_start, ref_end
        )

        # Fast path: interval lies inside a single quasi-coupon period.
        if start_date >= ref_start and end_date <= ref_end:
            return (end_date - start_date).days / (freq * (ref_end - ref_start).days)

        # Multi-period path anchored at ref_end.
        return _sum_icma_quasi_periods(
            start_date=start_date,
            end_date=end_date,
            anchor=ref_end,
            frequency=freq,
        )

    # Standalone call without explicit reference dates: build notional periods from start_date.
    freq = frequency if frequency is not None else 1
    return _sum_icma_quasi_periods(
        start_date=start_date,
        end_date=end_date,
        anchor=start_date,
        frequency=freq,
    )


def _sum_icma_quasi_periods(
    start_date: date,
    end_date: date,
    anchor: date,
    frequency: int,
) -> float:
    """Partition ``[start_date, end_date]`` over quasi-coupon periods anchored at ``anchor``."""
    step_months = 12 // frequency
    preserve_eom = is_end_of_month(anchor)

    # Find step index k such that period_start(k) <= start_date < period_end(k).
    approx_months = (start_date.year - anchor.year) * 12 + (start_date.month - anchor.month)
    k = approx_months // step_months
    while add_months(anchor, k * step_months, preserve_eom=preserve_eom) > start_date:
        k -= 1
    while add_months(anchor, (k + 1) * step_months, preserve_eom=preserve_eom) <= start_date:
        k += 1

    total_fraction = 0.0
    p_start = add_months(anchor, k * step_months, preserve_eom=preserve_eom)
    while p_start < end_date:
        k += 1
        p_end = add_months(anchor, k * step_months, preserve_eom=preserve_eom)
        overlap_start = max(start_date, p_start)
        overlap_end = min(end_date, p_end)
        if overlap_end > overlap_start:
            period_days = (p_end - p_start).days
            total_fraction += (overlap_end - overlap_start).days / (frequency * period_days)
        p_start = p_end

    return total_fraction
