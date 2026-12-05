"""Deterministic fixed-income schedule generation and accrued interest calculation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime

from src.conventions import (
    VALID_FREQUENCIES,
    DayCountCalculator,
    DayCountConvention,
    add_months,
    is_end_of_month,
)


def _validate_pure_date(value: date, field_name: str) -> None:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise TypeError(f"{field_name} must be a datetime.date instance, got {type(value).__name__}")


@dataclass(frozen=True)
class BondTermSheet:
    """Immutable contractual specification of a fixed-rate bullet bond."""

    face_value: float
    coupon_rate: float
    coupon_frequency: int
    issue_date: date
    maturity_date: date
    day_count_convention: DayCountConvention | str
    end_of_month_rule: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.face_value) or self.face_value <= 0.0:
            raise ValueError(f"face_value must be finite and > 0, got {self.face_value}")
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0.0:
            raise ValueError(f"coupon_rate must be finite and >= 0, got {self.coupon_rate}")
        if self.coupon_frequency not in VALID_FREQUENCIES:
            raise ValueError(
                f"coupon_frequency must be one of {sorted(VALID_FREQUENCIES)}, "
                f"got {self.coupon_frequency}"
            )

        _validate_pure_date(self.issue_date, "issue_date")
        _validate_pure_date(self.maturity_date, "maturity_date")
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date.isoformat()}) must be strictly after "
                f"issue_date ({self.issue_date.isoformat()})"
            )

        normalized_conv = DayCountConvention.from_str(self.day_count_convention)
        object.__setattr__(self, "day_count_convention", normalized_conv)


@dataclass(frozen=True)
class CashFlow:
    """Single deterministic bond cash flow with accrual and quasi-coupon period bounds."""

    payment_date: date
    accrual_start: date
    accrual_end: date
    quasi_start: date
    quasi_end: date
    coupon_amount: float
    principal_amount: float

    @property
    def total_amount(self) -> float:
        """Total cash flow (coupon + principal) payable on ``payment_date``."""
        return self.coupon_amount + self.principal_amount


class CashFlowEngine:
    """Generates deterministic cash flow schedules and accrued interest for a bond."""

    def __init__(self, term_sheet: BondTermSheet) -> None:
        self._term_sheet = term_sheet
        self._schedule: tuple[CashFlow, ...] = tuple(self._build_schedule())

    @property
    def term_sheet(self) -> BondTermSheet:
        """Return the underlying bond term sheet."""
        return self._term_sheet

    @property
    def schedule(self) -> tuple[CashFlow, ...]:
        """Return the full immutable cash flow schedule in chronological order."""
        return self._schedule

    def generate_cash_flows(self) -> list[CashFlow]:
        """Return the deterministic chronological list of bond cash flows."""
        return list(self._schedule)

    def get_cash_flow_dates(self) -> list[date]:
        """Return all scheduled cash flow payment dates in ascending order."""
        return [cf.payment_date for cf in self._schedule]

    def get_cash_flow_amounts(self) -> list[float]:
        """Return all scheduled total cash flow amounts in ascending date order."""
        return [cf.total_amount for cf in self._schedule]

    def get_future_cash_flows(self, settlement_date: date) -> list[CashFlow]:
        """Return cash flows with ``payment_date > settlement_date``."""
        self._validate_settlement_date(settlement_date, allow_maturity=True)
        return [cf for cf in self._schedule if cf.payment_date > settlement_date]

    def get_active_period(self, settlement_date: date) -> CashFlow:
        """Return the coupon period containing ``settlement_date``.

        Raises:
            ValueError: If ``settlement_date`` is outside ``[issue_date, maturity_date)``.
        """
        self._validate_settlement_date(settlement_date, allow_maturity=False)
        for cf in self._schedule:
            if cf.accrual_start <= settlement_date < cf.accrual_end:
                return cf
        raise RuntimeError(
            f"Failed to locate active coupon period for settlement_date={settlement_date.isoformat()}"
        )

    def get_last_coupon_date(self, settlement_date: date) -> date:
        """Return the accrual start date (last coupon or issue date) for ``settlement_date``."""
        if settlement_date == self._term_sheet.maturity_date:
            return self._term_sheet.maturity_date
        return self.get_active_period(settlement_date).accrual_start

    def calculate_accrued_interest(self, settlement_date: date) -> float:
        """Calculate accrued interest from the last coupon date to ``settlement_date``."""
        self._validate_settlement_date(settlement_date, allow_maturity=True)
        if settlement_date == self._term_sheet.maturity_date:
            return 0.0

        active_cf = self.get_active_period(settlement_date)
        if settlement_date == active_cf.accrual_start or self._term_sheet.coupon_rate == 0.0:
            return 0.0

        accrual_fraction = DayCountCalculator.year_fraction(
            start_date=active_cf.accrual_start,
            end_date=settlement_date,
            convention=self._term_sheet.day_count_convention,
            ref_start=active_cf.quasi_start,
            ref_end=active_cf.quasi_end,
            frequency=self._term_sheet.coupon_frequency,
        )
        return self._term_sheet.face_value * self._term_sheet.coupon_rate * accrual_fraction

    def _validate_settlement_date(
        self,
        settlement_date: date,
        *,
        allow_maturity: bool,
    ) -> None:
        _validate_pure_date(settlement_date, "settlement_date")
        if settlement_date < self._term_sheet.issue_date:
            raise ValueError(
                f"settlement_date ({settlement_date.isoformat()}) cannot precede "
                f"issue_date ({self._term_sheet.issue_date.isoformat()})"
            )
        if allow_maturity:
            if settlement_date > self._term_sheet.maturity_date:
                raise ValueError(
                    f"settlement_date ({settlement_date.isoformat()}) cannot exceed "
                    f"maturity_date ({self._term_sheet.maturity_date.isoformat()})"
                )
        else:
            if settlement_date >= self._term_sheet.maturity_date:
                raise ValueError(
                    f"settlement_date ({settlement_date.isoformat()}) must precede "
                    f"maturity_date ({self._term_sheet.maturity_date.isoformat()})"
                )

    def _build_schedule(self) -> list[CashFlow]:
        """Construct backward-aligned periods from maturity_date to issue_date."""
        ts = self._term_sheet
        step_months = 12 // ts.coupon_frequency
        preserve_eom = ts.end_of_month_rule and is_end_of_month(ts.maturity_date)

        periods: list[tuple[date, date, date, date]] = []
        period_end = ts.maturity_date
        step_idx = 1

        while True:
            quasi_start = add_months(
                ts.maturity_date,
                -step_idx * step_months,
                preserve_eom=preserve_eom,
            )
            accrual_start = max(quasi_start, ts.issue_date)
            periods.append((accrual_start, period_end, quasi_start, period_end))

            if quasi_start <= ts.issue_date:
                break

            period_end = quasi_start
            step_idx += 1

        periods.reverse()

        cash_flows: list[CashFlow] = []
        for accrual_start, accrual_end, quasi_start, quasi_end in periods:
            yf = DayCountCalculator.year_fraction(
                start_date=accrual_start,
                end_date=accrual_end,
                convention=ts.day_count_convention,
                ref_start=quasi_start,
                ref_end=quasi_end,
                frequency=ts.coupon_frequency,
            )
            coupon_amount = ts.face_value * ts.coupon_rate * yf
            principal_amount = ts.face_value if accrual_end == ts.maturity_date else 0.0
            cash_flows.append(
                CashFlow(
                    payment_date=accrual_end,
                    accrual_start=accrual_start,
                    accrual_end=accrual_end,
                    quasi_start=quasi_start,
                    quasi_end=quasi_end,
                    coupon_amount=coupon_amount,
                    principal_amount=principal_amount,
                )
            )

        return cash_flows
