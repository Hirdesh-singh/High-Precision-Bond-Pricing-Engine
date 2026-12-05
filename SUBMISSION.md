# Submission Header: Problem 1 - High-Precision Bond Pricing Engine
- **Candidate Name:** Hirdesh Singh
- **Institution & Roll Identifier:** VIT Bhopal | 23BCE10272
- **GitHub Repository Link:** https://github.com/Hirdesh-singh/High-Precision-Bond-Pricing-Engine.git
- **Target Commit Hash:** `8ecabfd08da0a78cde179966d8b1c5de62837199`

## 1. Problem Definition
Institutional fixed-income platforms require absolute numerical determinism across international market conventions. Variations in day-count fractions, fractional compounding, and stub periods compound into material balance-sheet errors. This engine provides a deterministic, high-throughput fixed-income pricing framework supporting global day-count conventions (`Actual/Actual (ICMA)`, `30/360 US (ISDA)`, `Actual/360`), irregular stub cash flow generation, dynamic price elasticity of demand analytics, first- and second-order risk metrics (Duration, Convexity, DV01), and a safeguarded YTM root solver.

## 2. Solution Approach with Usecase
1. Ingestion of bond term sheets (`BondTermSheet`) with regular or irregular stub schedules (ICMA Rule 251).
2. Deterministic schedule generation (`CashFlowEngine`) and exact accrued interest calculations.
3. Valuation (`BondPricer`), analytical price elasticity and Kyle's square-root market impact modeling (`PriceElasticityEngine`), and hybrid YTM root-solving.

**Trade-offs:** Vectorized NumPy calculations with optional Numba `@njit` kernels (and a pure-Python fallback decorator) for sub-2 µs discounting; analytical derivatives over finite-difference perturbations to prevent discretization drift.

## 3. User Interface Design
Not applicable (Headless, deterministic quant library and CLI evaluation engine).

## 4. System Architecture & Technical Approach
- **Conventions & Cashflows (`src/conventions.py`, `src/cashflow.py`):** Day-count fraction engines and fractional Short/Long First stub interpolation.
- **Valuation Engine (`src/pricer.py`):**
  - Dirty Price: $P_{\text{dirty}} = \sum_{i=1}^n \frac{CF_i}{(1 + y/k)^{k \cdot t_i}}$
  - Clean Price: $P_{\text{clean}} = P_{\text{dirty}} - \text{Accrued Interest}$
  - Risk: Macaulay/Modified Duration, Convexity, DV01 ($-\frac{dP}{dy} \times 0.0001$).
  - Root Solver: Newton-Raphson safeguarded with `scipy.optimize.brentq`:
    $$y_{n+1} = y_n - \frac{P(y_n) - P_{\text{target}}}{P'(y_n)}$$
    utilizing analytical first derivatives.
- **Microstructural Liquidity (`src/elasticity.py`):** Kyle's square-root market impact $\Delta P / P = \lambda \cdot \sigma \cdot \sqrt{\text{Order Size} / \text{ADV}}$, midpoint arc elasticity, and auction clearing price solving.

## 5. Invariants, Concurrency & Edge Conditions
Six core system invariants verified through unit, invariant, and Hypothesis property tests:
1. **Accounting Invariant:** $P_{\text{dirty}} \equiv P_{\text{clean}} + AI$ holds globally.
2. **Monotonicity:** $\frac{\partial P}{\partial y} < 0$ strictly holds for all standard coupon bonds.
3. **Convexity Positivity:** $\frac{\partial^2 P}{\partial y^2} > 0$ strictly preserved.
4. **Bijective YTM Recovery:** Sample recovery error $|y_{\text{solved}} - y_{\text{true}}| \le 1.94 \times 10^{-15}$ (and `< 1e-6` under Hypothesis fuzzing).
5. **Boundary Invariance:** Robust handling of zero-coupons, leap days, Short/Long stubs, and coupon/maturity settlement boundaries.
6. **Adversarial Fuzz Stability:** Zero runtime exceptions, NaNs, or infinities under negative rates (`-200 bps`) to hyperinflation (`+200%`).

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Windows x86_64 (`Python 3.13.3`; containerized on `python:3.11-slim`):
- **Test Invariant Coverage:** `114 passed in 4.98s` (`python -m pytest tests/ -v`), covering deterministic invariants and Hypothesis property fuzz suites.
- **Standard NumPy (50,000 iterations):** `116,666.16 bonds/sec` | Mean `8.31 µs` | p50 `7.80 µs` | p90 `8.70 µs` | p99 `16.50 µs` | p99.9 `79.40 µs` | Peak `tracemalloc` delta `8.77 KiB`.
- **Numba JIT (50,000 iterations):** `464,821.39 bonds/sec` | Mean `1.93 µs` | p50 `1.70 µs` | p90 `2.30 µs` | p99 `3.20 µs` | p99.9 `27.00 µs` | Peak `tracemalloc` delta `1.77 KiB`.

## 7. Trade-Off Analysis & Scalability Limits
- **Precision vs. Speed:** IEEE 754 `float64` yields >20x throughput advantage over `decimal.Decimal` while bounding recovery drift under $10^{-15}$.
- **Bottlenecks:** Serial CPU-bound YTM solving under burst order flow.
- **Remediation:** SIMD vectorization via Rust `PyO3` bindings or GPU CUDA kernels to price multi-asset portfolios concurrently.

## 8. AI Assistance Audit Log
- **Tools Utilized:** Antigravity AI.
- **Diagnosis & Fix:** During `30/360 US (ISDA)` verification across `Aug 31 -> Feb 28`, ISDA 2006 Rule 4.16(f) requires $D_2$ not to convert to `30` when $D_1$ is not February EOM (`178/360` vs `180/360`), and `solve_ytm` tolerance required relative scaling (`tol * target_dirty_price`) for 100-year zero-coupon bonds at `+200%` yield. Corrected conditional EOM expectations and relative solver tolerances, and added a no-op `njit` fallback.
