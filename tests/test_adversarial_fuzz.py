"""Property-based adversarial fuzz tests using Hypothesis."""

from __future__ import annotations

import math
from datetime import date, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from src.cashflow import BondTermSheet, CashFlowEngine
from src.conventions import DayCountConvention, add_months
from src.pricer import BondPricer

CONVENTIONS = (
    DayCountConvention.THIRTY_360_US_ISDA,
    DayCountConvention.ACTUAL_ACTUAL_ICMA,
    DayCountConvention.ACTUAL_360,
)
FREQUENCIES = (1, 2, 4, 12)
LEAP_DATES = (
    date(2000, 2, 29),
    date(2004, 2, 29),
    date(2012, 2, 29),
    date(2020, 2, 29),
    date(2024, 2, 29),
)


def _assert_finite_metrics(metrics) -> None:
    values = (
        metrics.dirty_price,
        metrics.clean_price,
        metrics.accrued_interest,
        metrics.macaulay_duration,
        metrics.modified_duration,
        metrics.convexity,
        metrics.dv01,
    )
    for val in values:
        assert math.isfinite(val), f"Non-finite metric value detected: {val}"
        assert not math.isnan(val), f"NaN metric value detected: {val}"


@settings(max_examples=50, deadline=None)
@given(
    coupon_rate=st.floats(
        min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False
    ),
    frequency=st.sampled_from(FREQUENCIES),
    convention=st.sampled_from(CONVENTIONS),
    face_value=st.sampled_from([100.0, 1000.0]),
    issue_date=st.dates(min_value=date(1995, 1, 1), max_value=date(2025, 12, 31)),
    tenor_months=st.integers(min_value=3, max_value=360),
    settle_ratio=st.floats(
        min_value=0.0, max_value=0.995, allow_nan=False, allow_infinity=False
    ),
    yield_rate=st.floats(
        min_value=-0.02, max_value=0.50, allow_nan=False, allow_infinity=False
    ),
)
def test_fuzz_accounting_identity_under_random_schedules(
    coupon_rate: float,
    frequency: int,
    convention: DayCountConvention,
    face_value: float,
    issue_date: date,
    tenor_months: int,
    settle_ratio: float,
    yield_rate: float,
) -> None:
    """Assert |dirty_price - (clean_price + accrued_interest)| < 1e-7 for random schedules."""
    maturity_date = add_months(issue_date, tenor_months, preserve_eom=True)
    total_days = (maturity_date - issue_date).days
    offset_days = min(total_days - 1, int(total_days * settle_ratio))
    settlement_date = issue_date + timedelta(days=offset_days)

    ts = BondTermSheet(
        face_value=face_value,
        coupon_rate=coupon_rate,
        coupon_frequency=frequency,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count_convention=convention,
    )
    pricer = BondPricer(ts, settlement_date)
    dirty_price = pricer.calculate_dirty_price(yield_rate)
    clean_price = pricer.calculate_clean_price(yield_rate)
    accrued = pricer.accrued_interest

    assert math.isfinite(dirty_price)
    assert math.isfinite(clean_price)
    assert abs(dirty_price - (clean_price + accrued)) < 1e-7


@settings(max_examples=50, deadline=None)
@given(
    y1=st.floats(min_value=-0.02, max_value=1.45, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=1e-4, max_value=0.50, allow_nan=False, allow_infinity=False),
    coupon_rate=st.floats(
        min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False
    ),
    frequency=st.sampled_from(FREQUENCIES),
    convention=st.sampled_from(CONVENTIONS),
    issue_date=st.dates(min_value=date(2015, 1, 1), max_value=date(2025, 12, 31)),
    tenor_years=st.integers(min_value=1, max_value=30),
    settle_ratio=st.floats(
        min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False
    ),
)
def test_fuzz_monotonicity_across_extreme_yield_curves(
    y1: float,
    dy: float,
    coupon_rate: float,
    frequency: int,
    convention: DayCountConvention,
    issue_date: date,
    tenor_years: int,
    settle_ratio: float,
) -> None:
    """Assert price(y1) > price(y2) whenever y1 < y2 across [-0.02, 1.50]."""
    y2 = min(1.50, y1 + dy)
    if y2 <= y1:
        y1 = -0.02
        y2 = 1.50

    maturity_date = add_months(issue_date, tenor_years * 12, preserve_eom=True)
    total_days = (maturity_date - issue_date).days
    settlement_date = issue_date + timedelta(days=min(total_days - 1, int(total_days * settle_ratio)))

    ts = BondTermSheet(
        face_value=1000.0,
        coupon_rate=coupon_rate,
        coupon_frequency=frequency,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count_convention=convention,
    )
    pricer = BondPricer(ts, settlement_date)
    p1 = pricer.calculate_dirty_price(y1)
    p2 = pricer.calculate_dirty_price(y2)

    assert math.isfinite(p1) and math.isfinite(p2)
    assert p1 > p2


@settings(max_examples=50, deadline=None)
@given(
    original_yield=st.floats(
        min_value=0.005, max_value=0.40, allow_nan=False, allow_infinity=False
    ),
    coupon_rate=st.floats(
        min_value=0.0, max_value=0.20, allow_nan=False, allow_infinity=False
    ),
    frequency=st.sampled_from(FREQUENCIES),
    convention=st.sampled_from(CONVENTIONS),
    issue_date=st.dates(min_value=date(2005, 1, 1), max_value=date(2025, 12, 31)),
    tenor_years=st.integers(min_value=1, max_value=40),
    settle_ratio=st.floats(
        min_value=0.0, max_value=0.98, allow_nan=False, allow_infinity=False
    ),
)
def test_fuzz_ytm_root_recovery(
    original_yield: float,
    coupon_rate: float,
    frequency: int,
    convention: DayCountConvention,
    issue_date: date,
    tenor_years: int,
    settle_ratio: float,
) -> None:
    """Assert |solve_ytm(calculate_dirty_price(y)) - y| < 1e-6 for y in [0.005, 0.40]."""
    maturity_date = add_months(issue_date, tenor_years * 12, preserve_eom=True)
    total_days = (maturity_date - issue_date).days
    settlement_date = issue_date + timedelta(days=min(total_days - 1, int(total_days * settle_ratio)))

    ts = BondTermSheet(
        face_value=1000.0,
        coupon_rate=coupon_rate,
        coupon_frequency=frequency,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count_convention=convention,
    )
    pricer = BondPricer(ts, settlement_date)
    dirty = pricer.calculate_dirty_price(original_yield)
    recovered_ytm = pricer.solve_ytm(dirty)

    assert math.isfinite(recovered_ytm)
    assert abs(recovered_ytm - original_yield) < 1e-6


@settings(max_examples=50, deadline=None)
@given(
    issue_date=st.dates(min_value=date(2010, 1, 1), max_value=date(2025, 12, 31)),
    stub_days=st.integers(min_value=15, max_value=540),
    regular_periods=st.integers(min_value=1, max_value=20),
    frequency=st.sampled_from(FREQUENCIES),
    convention=st.sampled_from(CONVENTIONS),
    coupon_rate=st.floats(
        min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False
    ),
    yield_rate=st.floats(
        min_value=-0.02, max_value=2.00, allow_nan=False, allow_infinity=False
    ),
    settle_ratio=st.floats(
        min_value=0.0, max_value=0.98, allow_nan=False, allow_infinity=False
    ),
)
def test_fuzz_stub_period_resilience(
    issue_date: date,
    stub_days: int,
    regular_periods: int,
    frequency: int,
    convention: DayCountConvention,
    coupon_rate: float,
    yield_rate: float,
    settle_ratio: float,
) -> None:
    """Fuzz Short and Long First stubs; assert zero exceptions, zero NaNs, zero Infs."""
    first_coupon_date = issue_date + timedelta(days=stub_days)
    step_months = 12 // frequency
    maturity_date = add_months(
        first_coupon_date, regular_periods * step_months, preserve_eom=True
    )

    total_days = (maturity_date - issue_date).days
    settlement_date = issue_date + timedelta(days=min(total_days - 1, int(total_days * settle_ratio)))

    ts = BondTermSheet(
        face_value=1000.0,
        coupon_rate=coupon_rate,
        coupon_frequency=frequency,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count_convention=convention,
        first_coupon_date=first_coupon_date,
        interest_accrual_date=issue_date,
    )
    engine = CashFlowEngine(ts)
    assert len(engine.schedule) >= 1
    for cf in engine.schedule:
        assert math.isfinite(cf.coupon_amount)
        assert math.isfinite(cf.total_amount)
        assert cf.coupon_amount >= 0.0

    pricer = BondPricer(ts, settlement_date, cash_flow_engine=engine)
    metrics = pricer.calculate_price_metrics(yield_rate)
    jit_metrics = pricer.calculate_price_metrics_jit(yield_rate)
    _assert_finite_metrics(metrics)
    _assert_finite_metrics(jit_metrics)


@settings(max_examples=50, deadline=None)
@given(
    yield_rate=st.floats(
        min_value=-0.02, max_value=2.00, allow_nan=False, allow_infinity=False
    ),
    coupon_rate=st.floats(
        min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False
    ),
    frequency=st.sampled_from(FREQUENCIES),
    convention=st.sampled_from(CONVENTIONS),
    face_value=st.sampled_from([100.0, 1000.0]),
    issue_date=st.dates(min_value=date(1995, 1, 1), max_value=date(2025, 12, 31)),
    tenor_months=st.integers(min_value=1, max_value=1200),
    settle_ratio=st.floats(
        min_value=0.0, max_value=0.995, allow_nan=False, allow_infinity=False
    ),
)
def test_fuzz_ytm_convergence_and_metrics_across_extreme_regimes(
    yield_rate: float,
    coupon_rate: float,
    frequency: int,
    convention: DayCountConvention,
    face_value: float,
    issue_date: date,
    tenor_months: int,
    settle_ratio: float,
) -> None:
    """Fuzz YTM convergence from -2% to +200% across 1-month to 100-year maturities."""
    maturity_date = add_months(issue_date, tenor_months, preserve_eom=True)
    total_days = (maturity_date - issue_date).days
    offset_days = min(total_days - 1, int(total_days * settle_ratio))
    settlement_date = issue_date + timedelta(days=offset_days)

    ts = BondTermSheet(
        face_value=face_value,
        coupon_rate=coupon_rate,
        coupon_frequency=frequency,
        issue_date=issue_date,
        maturity_date=maturity_date,
        day_count_convention=convention,
    )
    pricer = BondPricer(ts, settlement_date)

    metrics = pricer.calculate_price_metrics(yield_rate)
    jit_metrics = pricer.calculate_price_metrics_jit(yield_rate)
    _assert_finite_metrics(metrics)
    _assert_finite_metrics(jit_metrics)

    assert metrics.dirty_price > 0.0
    assert math.isclose(
        metrics.dirty_price, jit_metrics.dirty_price, rel_tol=1e-11, abs_tol=1e-12
    )

    solved_ytm = pricer.solve_ytm(metrics.dirty_price)
    assert math.isfinite(solved_ytm)
    assert not math.isnan(solved_ytm)
    assert math.isclose(solved_ytm, yield_rate, rel_tol=1e-6, abs_tol=1e-6)


@settings(max_examples=50, deadline=None)
@given(
    leap_issue=st.sampled_from(LEAP_DATES),
    tenor_years=st.integers(min_value=1, max_value=20),
    frequency=st.sampled_from(FREQUENCIES),
    convention=st.sampled_from(CONVENTIONS),
    yield_rate=st.floats(
        min_value=-0.02, max_value=2.00, allow_nan=False, allow_infinity=False
    ),
    data=st.data(),
)
def test_fuzz_leap_days_coupon_dates_and_weekend_roll_boundaries(
    leap_issue: date,
    tenor_years: int,
    frequency: int,
    convention: DayCountConvention,
    yield_rate: float,
    data: st.DataObject,
) -> None:
    """Fuzz settlement on Feb 29 leap days, exact coupon dates, and weekend boundaries."""
    maturity_date = add_months(leap_issue, tenor_years * 12, preserve_eom=True)
    ts = BondTermSheet(
        face_value=100.0,
        coupon_rate=0.05,
        coupon_frequency=frequency,
        issue_date=leap_issue,
        maturity_date=maturity_date,
        day_count_convention=convention,
    )
    engine = CashFlowEngine(ts)

    candidates: list[date] = [leap_issue]
    candidates.extend(cf.payment_date for cf in engine.schedule[:-1])

    probe = leap_issue + timedelta(days=1)
    while probe < maturity_date and probe.weekday() not in (5, 6):
        probe += timedelta(days=1)
    if probe < maturity_date:
        candidates.append(probe)

    for year in range(leap_issue.year + 4, maturity_date.year, 4):
        if (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0):
            feb29 = date(year, 2, 29)
            if leap_issue <= feb29 < maturity_date:
                candidates.append(feb29)
                break

    settlement_date = data.draw(st.sampled_from(candidates))
    pricer = BondPricer(ts, settlement_date, cash_flow_engine=engine)
    metrics = pricer.calculate_price_metrics(yield_rate)
    _assert_finite_metrics(metrics)

    assert metrics.dirty_price > 0.0
    assert math.isclose(
        metrics.dirty_price,
        metrics.clean_price + metrics.accrued_interest,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    solved = pricer.solve_ytm(metrics.dirty_price)
    assert math.isfinite(solved)
    assert math.isclose(solved, yield_rate, rel_tol=1e-6, abs_tol=1e-6)
