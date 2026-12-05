"""Institutional price elasticity of demand and liquidity market-impact analytics."""

from __future__ import annotations

import math
from typing import Callable

from scipy.optimize import brentq


def _validate_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


class PriceElasticityEngine:
    """Stateless engine for institutional demand elasticity, liquidity impact, and auction clearing."""

    @staticmethod
    def calculate_arc_elasticity(
        price_base: float,
        price_shifted: float,
        demand_base: float,
        demand_shifted: float,
    ) -> float:
        """Compute midpoint arc price elasticity of demand.

        Formula:
            ((Q2 - Q1) / ((Q1 + Q2) / 2)) / ((P2 - P1) / ((P1 + P2) / 2))
        """
        _validate_finite(price_base, "price_base")
        _validate_finite(price_shifted, "price_shifted")
        _validate_finite(demand_base, "demand_base")
        _validate_finite(demand_shifted, "demand_shifted")

        if price_base <= 0.0 or price_shifted <= 0.0:
            raise ValueError("price_base and price_shifted must be strictly positive")
        if demand_base < 0.0 or demand_shifted < 0.0:
            raise ValueError("demand_base and demand_shifted must be non-negative")

        avg_demand = 0.5 * (demand_base + demand_shifted)
        if avg_demand <= 0.0:
            raise ValueError("Midpoint demand ((Q1 + Q2) / 2) must be strictly positive")

        price_diff = price_shifted - price_base
        if price_diff == 0.0:
            raise ValueError("price_shifted must differ from price_base to compute elasticity")

        avg_price = 0.5 * (price_base + price_shifted)
        pct_demand_change = (demand_shifted - demand_base) / avg_demand
        pct_price_change = price_diff / avg_price
        return pct_demand_change / pct_price_change

    @classmethod
    def calculate_demand_elasticity(
        cls,
        price_base: float,
        price_shifted: float,
        demand_base: float,
        demand_shifted: float,
    ) -> float:
        """Alias for ``calculate_arc_elasticity``."""
        return cls.calculate_arc_elasticity(
            price_base=price_base,
            price_shifted=price_shifted,
            demand_base=demand_base,
            demand_shifted=demand_shifted,
        )

    @staticmethod
    def estimate_market_impact(
        order_size: float,
        adv: float | None = None,
        volatility: float = 0.0,
        kyle_lambda: float = 0.1,
        *,
        average_daily_volume: float | None = None,
    ) -> float:
        """Estimate fractional liquidity price impact via Kyle's square-root law.

        Formula:
            delta_p_pct = kyle_lambda * volatility * sqrt(order_size / adv)
        """
        effective_adv = adv if adv is not None else average_daily_volume
        if effective_adv is None:
            raise ValueError("adv (or average_daily_volume) must be provided")

        _validate_finite(order_size, "order_size")
        _validate_finite(effective_adv, "adv")
        _validate_finite(volatility, "volatility")
        _validate_finite(kyle_lambda, "kyle_lambda")

        if order_size < 0.0:
            raise ValueError(f"order_size must be >= 0, got {order_size}")
        if effective_adv <= 0.0:
            raise ValueError(f"adv must be > 0, got {effective_adv}")
        if volatility < 0.0:
            raise ValueError(f"volatility must be >= 0, got {volatility}")
        if kyle_lambda < 0.0:
            raise ValueError(f"kyle_lambda must be >= 0, got {kyle_lambda}")

        return kyle_lambda * volatility * math.sqrt(order_size / effective_adv)

    @staticmethod
    def calculate_clearing_price(
        target_face_amount: float,
        clean_price: float,
        elasticity_coeff: float,
        aggregate_demand_curve: Callable[[float], float] | None = None,
        *,
        reference_demand: float = 1.0,
    ) -> float:
        """Solve for primary auction or block-trade clearing price given demand elasticity.

        When ``aggregate_demand_curve`` is provided (mapping candidate price -> aggregate
        face-amount demand), solves ``aggregate_demand_curve(P) == target_face_amount``
        via Brent's method. Otherwise applies the isoelastic inverse-demand response:
        ``clean_price * (target_face_amount / reference_demand) ** (-1 / |elasticity_coeff|)``.
        """
        _validate_finite(target_face_amount, "target_face_amount")
        _validate_finite(clean_price, "clean_price")
        _validate_finite(elasticity_coeff, "elasticity_coeff")
        _validate_finite(reference_demand, "reference_demand")

        if target_face_amount <= 0.0:
            raise ValueError(
                f"target_face_amount must be > 0, got {target_face_amount}"
            )
        if clean_price <= 0.0:
            raise ValueError(f"clean_price must be > 0, got {clean_price}")
        if reference_demand <= 0.0:
            raise ValueError(f"reference_demand must be > 0, got {reference_demand}")
        if elasticity_coeff == 0.0:
            raise ValueError("elasticity_coeff must be non-zero")

        if aggregate_demand_curve is not None:
            def excess_demand(price: float) -> float:
                return float(aggregate_demand_curve(price)) - target_face_amount

            low = clean_price * 0.5
            high = clean_price * 1.5
            for _ in range(20):
                if excess_demand(low) >= 0.0:
                    break
                low *= 0.5
            for _ in range(20):
                if excess_demand(high) <= 0.0:
                    break
                high *= 1.5

            if excess_demand(low) * excess_demand(high) > 0.0:
                raise ValueError(
                    "aggregate_demand_curve could not bracket target_face_amount"
                )
            return float(brentq(excess_demand, low, high, xtol=1e-12, rtol=1e-12))

        supply_ratio = target_face_amount / reference_demand
        exponent = -1.0 / abs(elasticity_coeff)
        return clean_price * (supply_ratio ** exponent)

    @classmethod
    def compute_clearing_price(
        cls,
        target_issue_size: float,
        base_clean_price: float,
        elasticity_coefficient: float,
        *,
        reference_demand: float = 1.0,
    ) -> float:
        """Alias for ``calculate_clearing_price``."""
        return cls.calculate_clearing_price(
            target_face_amount=target_issue_size,
            clean_price=base_clean_price,
            elasticity_coeff=elasticity_coefficient,
            reference_demand=reference_demand,
        )
