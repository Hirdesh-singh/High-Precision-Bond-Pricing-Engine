"""One-command CLI entrypoint for bond evaluation and performance benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.benchmark import format_benchmark_report, run_benchmark
from src.cashflow import BondTermSheet, CashFlowEngine
from src.conventions import DayCountCalculator, DayCountConvention
from src.pricer import BondPricer


@dataclass(frozen=True)
class BondSampleProfile:
    """Sample institutional bond scenario for end-to-end evaluation."""

    name: str
    term_sheet: BondTermSheet
    settlement_date: date
    yield_rate: float


def _sample_profiles() -> tuple[BondSampleProfile, ...]:
    return (
        BondSampleProfile(
            name="Bullet 10Y Treasury",
            term_sheet=BondTermSheet(
                face_value=1000.0,
                coupon_rate=0.0425,
                coupon_frequency=2,
                issue_date=date(2024, 5, 15),
                maturity_date=date(2034, 5, 15),
                day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
            ),
            settlement_date=date(2026, 8, 17),
            yield_rate=0.0435,
        ),
        BondSampleProfile(
            name="Corporate Semi-Annual",
            term_sheet=BondTermSheet(
                face_value=1000.0,
                coupon_rate=0.0550,
                coupon_frequency=2,
                issue_date=date(2023, 3, 1),
                maturity_date=date(2030, 3, 1),
                day_count_convention=DayCountConvention.THIRTY_360_US_ISDA,
            ),
            settlement_date=date(2026, 6, 15),
            yield_rate=0.0525,
        ),
        BondSampleProfile(
            name="High-Yield Quarterly",
            term_sheet=BondTermSheet(
                face_value=1000.0,
                coupon_rate=0.0925,
                coupon_frequency=4,
                issue_date=date(2024, 1, 15),
                maturity_date=date(2029, 1, 15),
                day_count_convention=DayCountConvention.ACTUAL_360,
            ),
            settlement_date=date(2026, 5, 20),
            yield_rate=0.1050,
        ),
    )


def evaluate_profiles() -> None:
    """Evaluate sample bond profiles and print structured valuation and risk tables."""
    print("=" * 88)
    print("HIGH-PRECISION BOND PRICING ENGINE - SAMPLE PROFILE EVALUATIONS")
    print("=" * 88)

    for profile in _sample_profiles():
        ts = profile.term_sheet
        engine = CashFlowEngine(ts)
        pricer = BondPricer(ts, profile.settlement_date, cash_flow_engine=engine)
        metrics = pricer.calculate_price_metrics(profile.yield_rate)
        solved_ytm = pricer.solve_ytm(metrics.dirty_price)
        ytm_err = abs(solved_ytm - profile.yield_rate)

        active_period = engine.get_active_period(profile.settlement_date)
        accrual_days = DayCountCalculator.day_count(
            active_period.accrual_start,
            profile.settlement_date,
            ts.day_count_convention,
        )
        accrual_yf = DayCountCalculator.year_fraction(
            active_period.accrual_start,
            profile.settlement_date,
            ts.day_count_convention,
            ref_start=active_period.quasi_start,
            ref_end=active_period.quasi_end,
            frequency=ts.coupon_frequency,
        )

        print(f"\n[{profile.name}]")
        print("-" * 88)
        print(
            f"  Day-Count Convention : {ts.day_count_convention.value:<24} "
            f"Freq: {ts.coupon_frequency}x/yr  Coupon: {ts.coupon_rate * 100:.2f}%"
        )
        print(
            f"  Issue -> Maturity    : {ts.issue_date.isoformat()} -> "
            f"{ts.maturity_date.isoformat()}   Settlement: {profile.settlement_date.isoformat()}"
        )
        print(
            f"  Active Coupon Period : {active_period.accrual_start.isoformat()} -> "
            f"{active_period.accrual_end.isoformat()}   "
            f"Accrual: {accrual_days} days (yf={accrual_yf:.6f})"
        )
        print(
            f"  Dirty Price          : {metrics.dirty_price:12.6f}   "
            f"Clean Price: {metrics.clean_price:12.6f}   "
            f"Accrued: {metrics.accrued_interest:10.6f}"
        )
        print(
            f"  Macaulay Duration    : {metrics.macaulay_duration:10.6f} yr  "
            f"Modified Dur: {metrics.modified_duration:10.6f} yr"
        )
        print(
            f"  Convexity            : {metrics.convexity:10.6f}      "
            f"DV01        : {metrics.dv01:10.6f}"
        )
        print(
            f"  Target YTM           : {profile.yield_rate * 100:8.4f}%     "
            f"Solved YTM  : {solved_ytm * 100:8.4f}%   (|err|={ytm_err:.2e})"
        )

    print("\n" + "=" * 88)


def main() -> int:
    """Run sample bond evaluations followed by the 50,000-iteration benchmark suite."""
    evaluate_profiles()
    print()
    benchmark_result = run_benchmark(iterations=50_000, seed=42)
    print(format_benchmark_report(benchmark_result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
