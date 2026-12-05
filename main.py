"""One-command CLI entrypoint for bond evaluation, stub/elasticity demos, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.benchmark import format_benchmark_report, run_benchmark, run_jit_benchmark
from src.cashflow import BondTermSheet, CashFlowEngine
from src.conventions import DayCountCalculator, DayCountConvention
from src.elasticity import PriceElasticityEngine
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


def demonstrate_stub_and_elasticity() -> None:
    """Demonstrate Short First Stub scheduling and microstructural liquidity analytics."""
    print("\n" + "=" * 88)
    print("INSTITUTIONAL STUB SCHEDULE & MICROSTRUCTURAL ELASTICITY ANALYTICS")
    print("=" * 88)

    # 1. Corporate Bond with Short First Coupon Stub under ICMA Rule 251
    stub_ts = BondTermSheet(
        face_value=1000.0,
        coupon_rate=0.0575,
        coupon_frequency=2,
        issue_date=date(2025, 10, 15),
        maturity_date=date(2028, 1, 15),
        day_count_convention=DayCountConvention.ACTUAL_ACTUAL_ICMA,
        first_coupon_date=date(2026, 1, 15),
        interest_accrual_date=date(2025, 10, 15),
    )
    stub_engine = CashFlowEngine(stub_ts)
    stub_settle = date(2025, 12, 1)
    stub_yield = 0.0540
    stub_pricer = BondPricer(stub_ts, stub_settle, cash_flow_engine=stub_engine)
    stub_metrics = stub_pricer.calculate_price_metrics(stub_yield)
    stub_solved_ytm = stub_pricer.solve_ytm(stub_metrics.dirty_price)

    print(f"\n[Corporate Bond Stub Schedule ({stub_engine.first_stub_type}) - ICMA Rule 251]")
    print("-" * 88)
    print(
        f"  Issue/Accrual Origin : {stub_ts.effective_accrual_start.isoformat()}  "
        f"First Coupon: {stub_ts.first_coupon_date.isoformat()}  "
        f"Maturity: {stub_ts.maturity_date.isoformat()}"
    )
    print(
        f"  Settlement           : {stub_settle.isoformat()}   "
        f"Clean: {stub_metrics.clean_price:10.6f}   "
        f"Dirty: {stub_metrics.dirty_price:10.6f}   "
        f"Accrued: {stub_metrics.accrued_interest:9.6f}"
    )
    print(
        f"  Solved YTM           : {stub_solved_ytm * 100:.4f}% "
        f"(|err|={abs(stub_solved_ytm - stub_yield):.2e})"
    )
    print("  Cash Flow Schedule   :")
    for idx, cf in enumerate(stub_engine.schedule, start=1):
        print(
            f"    #{idx:<2} Pay={cf.payment_date.isoformat()}  "
            f"Accrual=[{cf.accrual_start.isoformat()}..{cf.accrual_end.isoformat()}]  "
            f"Coupon={cf.coupon_amount:8.4f}  Principal={cf.principal_amount:9.2f}"
        )

    # 2. Microstructural Price Elasticity & Liquidity Market Impact ($10M order vs $50M ADV, 15% vol)
    base_clean = stub_metrics.clean_price
    arc_elasticity = PriceElasticityEngine.calculate_arc_elasticity(
        price_base=base_clean,
        price_shifted=base_clean * 0.99,
        demand_base=250_000_000.0,
        demand_shifted=256_250_000.0,
    )
    block_order = 10_000_000.0
    adv = 50_000_000.0
    volatility = 0.15
    kyle_lambda = 0.10
    rel_impact = PriceElasticityEngine.estimate_market_impact(
        order_size=block_order,
        adv=adv,
        volatility=volatility,
        kyle_lambda=kyle_lambda,
    )
    impacted_exec_price = base_clean * (1.0 - rel_impact)
    clearing_price = PriceElasticityEngine.calculate_clearing_price(
        target_face_amount=500_000_000.0,
        clean_price=base_clean,
        elasticity_coeff=arc_elasticity,
        reference_demand=450_000_000.0,
    )

    print("\n[Microstructural Block Trade: Price Elasticity & Liquidity Impact]")
    print("-" * 88)
    print(
        f"  Block Order / ADV    : ${block_order:,.0f} / ${adv:,.0f} "
        f"(Participation={block_order / adv * 100:.1f}%)"
    )
    print(
        f"  Arc Demand Elasticity: {arc_elasticity:8.4f}   "
        f"Kyle Lambda: {kyle_lambda:.2f}   Volatility: {volatility * 100:.1f}%"
    )
    print(
        f"  Kyle Sqrt Impact     : {rel_impact * 10_000:8.3f} bps  "
        f"Base Clean: {base_clean:10.4f} -> Exec Price: {impacted_exec_price:10.4f}"
    )
    print(
        f"  Auction Clearing Px  : {clearing_price:10.4f} "
        f"(Target Issue $500M vs Ref Demand $450M)"
    )
    print("=" * 88)


def main() -> int:
    """Run evaluations, stub/elasticity demos, and 50,000-iteration benchmarks."""
    evaluate_profiles()
    demonstrate_stub_and_elasticity()
    print()
    std_result = run_benchmark(iterations=50_000, seed=42)
    print(format_benchmark_report(std_result))
    print()
    jit_result = run_jit_benchmark(iterations=50_000, seed=42)
    print(
        format_benchmark_report(
            jit_result,
            title="BOND PRICING ENGINE JIT-ACCELERATED BENCHMARK REPORT",
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
