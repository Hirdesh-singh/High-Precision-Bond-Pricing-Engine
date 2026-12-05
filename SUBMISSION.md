# Submission Header: Problem 1 - High-Precision Bond Pricing Engine
- **Candidate Name:** Hirdesh Singh
- **Institution & Roll Identifier:** [Your College Name | Your Roll Number]
- **GitHub Repository Link:** https://github.com/Hirdesh-singh/High-Precision-Bond-Pricing-Engine.git
- **Target Commit Hash:** `b6400bc7aeaf8e3ecdf1aacf40e7316eb119c073`

## 1. Problem Definition
Bond pricing engines require absolute numerical determinism across international market conventions. Subtle discrepancies in day-count fractions, fractional period compounding, or day-count roll conventions create compounded balance-sheet mispricings. The objective is to design a high-throughput, deterministic fixed-income pricing engine supporting international day-count standards (`Actual/Actual (ICMA)`, `30/360 US (ISDA)`, `Actual/360`), precise coupon generation, elasticity risk metrics (Macaulay Duration, Modified Duration, Convexity, DV01), and a guaranteed-convergence Yield-To-Maturity (YTM) solver.

## 2. Solution Approach with Usecase
From a quant trading or risk platform perspective:
1. The engine ingests a standardized bond term sheet (`BondTermSheet`: settlement date, maturity, coupon, frequency, convention).
2. `CashFlowEngine` generates deterministic cash flow schedules and exact accrued interest as of the settlement date.
3. `BondPricer` calculates dirty and clean prices, computes first- and second-order price sensitivity metrics (Modified Duration, Convexity, DV01), and solves target yields via root-finding.

Trade-offs: Analytical differentiation over numerical perturbation to eliminate discretization errors; vectorized NumPy arrays over pure Python loops for sub-10 microsecond latency.

## 3. User Interface Design
Not applicable (Headless, ultra-low-latency deterministic valuation CLI and library engine).

## 4. System Architecture & Technical Approach
Modular architecture across three layers:
- **Conventions** (`src/conventions.py`): Pure functional day-count fraction calculations (`DayCountCalculator`).
- **Cash Flow Engine** (`src/cashflow.py`): Backward-aligned coupon schedule generation and accrued interest relative to settlement date.
- **Valuation Engine** (`src/pricer.py`):
  - Dirty Price: $P_{\text{dirty}} = \sum CF_i \cdot (1 + y/k)^{-k \cdot t_i}$
  - Clean Price: $P_{\text{clean}} = P_{\text{dirty}} - \text{Accrued Interest}$
  - Risk: Macaulay Duration, Modified Duration, Convexity ($\frac{1}{P}\frac{d^2P}{dy^2}$), DV01
  - YTM Solver: Hybrid Newton-Raphson safeguarded with Brent's method (`scipy.optimize.brentq`):
    $$y_{n+1} = y_n - \frac{P(y_n) - P_{\text{target}}}{P'(y_n)}$$
    where $P'(y)$ is evaluated via the exact analytical cash-flow derivative.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed system invariants verified by automated test suites:
- **Invariant 1 (Accounting Identity):** $P_{\text{dirty}} = P_{\text{clean}} + \text{Accrued Interest}$ holds across all settlement dates and conventions.
- **Invariant 2 (Monotonicity):** $\frac{dP}{dy} < 0$ strictly across all positive cash-flow structures.
- **Invariant 3 (Convexity Positivity):** $\frac{d^2P}{dy^2} > 0$ for standard fixed-coupon bullet instruments.
- **Invariant 4 (YTM Bijectivity):** Round-trip recovery error $|y_{\text{solved}} - y| \le 1.94 \times 10^{-15}$ on benchmarked sample profiles (and $\le 10^{-7}$ asserted across 100 randomized bonds in `[0.001, 0.50]`).
- **Invariant 5 (Boundary Handling):** Explicit support for zero-coupon bonds, leap-year transitions (Feb 29), same-day/maturity-day settlement boundaries, and 100% coupon environments.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Windows x86_64 (Python 3.13.3; containerized on `python:3.11-slim`):
- **Automated Invariant Coverage:** `33 passed in 1.24s` (`python -m pytest tests/test_invariants.py`); full suite `99 passed in 1.82s`.
- **Throughput:** `113,084.66 bonds/sec` across `50,000` randomized iterations (`0.4421 s`).
- **Latency (Analytics & Pricer):**
  - Mean: `8.60 µs` | p50: `7.80 µs` | p90: `8.80 µs` | p99: `17.60 µs` | p99.9: `136.10 µs`
- **YTM Precision:** `|err| <= 1.94e-15` across Treasury, Corporate, and High-Yield sample profiles.
- **Memory (`tracemalloc`):** Current `1.25 KiB`, Peak `8.77 KiB`.

## 7. Trade-Off Analysis & Scalability Limits
- **Precision vs. Throughput:** IEEE 754 64-bit float (`np.log1p` / `np.exp`) chosen over `decimal.Decimal`, yielding ~20x+ higher throughput while staying within `1e-15` precision bounds.
- **Scalability Bottleneck:** Serial CPU-bound per-bond Python dispatch under high burst portfolio volume.
- **Mitigation:** Batch SIMD matrix execution via Rust `PyO3` bindings or GPU CUDA kernels for concurrent portfolio revaluation.

## 8. AI Assistance Audit Log
- **Tools:** Antigravity AI.
- **Flawed Logic Diagnosed:** Initial EOM schedule test expectations assumed uniform `180/360` coupons across leap-February boundaries under `30/360 US (ISDA)`, whereas ISDA Rule 4.16(f) keeps `D2 = 28` for `Aug 31 -> Feb 28` (`178/360`) because `D1` is not February EOM. Additionally, `zip(prices, prices[1:], strict=True)` in `tests/test_invariants.py` raised a length-mismatch `ValueError`.
- **Technical Fix:** Verified ISDA 4.16(f) conditional branching in `_thirty_360_us_days`, aligned `test_eom_schedule_across_leap_february` expectations to `178/360`, and fixed the monotonicity slice to `zip(prices[:-1], prices[1:], strict=True)`.
