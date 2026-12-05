# High-Precision Bond Pricing Engine (Yubi Engineering Campus Challenge)

Deterministic, high-throughput fixed-income bond pricing engine supporting institutional day-count conventions (`30/360 US (ISDA)`, `Actual/Actual (ICMA)`, `Actual/360`), fractional compounding, accrued interest calculation, analytical price-elasticity metrics (Macaulay Duration, Modified Duration, Convexity, DV01), and a Brent-safeguarded Newton-Raphson Yield-to-Maturity (YTM) solver.

---

## Single-Command Execution

### Local Run
```bash
python -m pip install -r requirements.txt
python main.py
```

### Invariant & Unit Tests
```bash
python -m pytest tests/test_invariants.py -v
```

Run the full test suite (`99` tests):
```bash
python -m pytest
```

### Docker Execution
```bash
docker build -t yubi-bond-engine .
docker run --rm yubi-bond-engine
```

---

## Directory Layout

```text
yubi-challenge-bond-engine/
├── main.py                     # One-command sample valuation & 50,000-iteration benchmark CLI
├── Dockerfile                  # Production python:3.11-slim container
├── .dockerignore               # Container build exclusions
├── requirements.txt            # Pinned minimum dependencies (numpy, scipy, pytest)
├── pytest.ini                  # Pytest configuration and pythonpath
├── README.md                   # Project overview, execution commands, and output preview
├── SUBMISSION.md               # 8-section Yubi engineering challenge submission report
├── src/
│   ├── __init__.py             # Public package exports
│   ├── conventions.py          # DayCountConvention & DayCountCalculator
│   ├── cashflow.py             # BondTermSheet, CashFlow, & CashFlowEngine
│   ├── pricer.py               # BondPricer, PriceMetrics, & Newton-Brent YTM solver
│   └── benchmark.py            # Throughput, latency percentile, & tracemalloc suite
└── tests/
    ├── test_conventions.py     # Day-count rules, leap years, and EOM adjustments
    ├── test_cashflow.py        # Schedule generation, short stubs, and accrued interest
    ├── test_pricer.py          # Fractional compounding, extreme YTM (-0.05..1.50), sensitivities
    └── test_invariants.py      # 5 core mathematical & accounting invariants (33 tests)
```

---

## Output Preview (`python main.py`)

```text
========================================================================================
HIGH-PRECISION BOND PRICING ENGINE - SAMPLE PROFILE EVALUATIONS
========================================================================================

[Bullet 10Y Treasury]
----------------------------------------------------------------------------------------
  Day-Count Convention : Actual/Actual (ICMA)     Freq: 2x/yr  Coupon: 4.25%
  Issue -> Maturity    : 2024-05-15 -> 2034-05-15   Settlement: 2026-08-17
  Active Coupon Period : 2026-05-15 -> 2026-11-15   Accrual: 94 days (yf=0.255435)
  Dirty Price          :  1004.283250   Clean Price:   993.427272   Accrued:  10.855978
  Macaulay Duration    :   6.604882 yr  Modified Dur:   6.464284 yr
  Convexity            :  49.498229      DV01        :   0.649197
  Target YTM           :   4.3500%     Solved YTM  :   4.3500%   (|err|=6.94e-18)

[Corporate Semi-Annual]
----------------------------------------------------------------------------------------
  Day-Count Convention : 30/360 US (ISDA)         Freq: 2x/yr  Coupon: 5.50%
  Issue -> Maturity    : 2023-03-01 -> 2030-03-01   Settlement: 2026-06-15
  Active Coupon Period : 2026-03-01 -> 2026-09-01   Accrual: 104 days (yf=0.288889)
  Dirty Price          :  1024.133213   Clean Price:  1008.244324   Accrued:  15.888889
  Macaulay Duration    :   3.357700 yr  Modified Dur:   3.271815 yr
  Convexity            :  13.032022      DV01        :   0.335077
  Target YTM           :   5.2500%     Solved YTM  :   5.2500%   (|err|=1.32e-16)

[High-Yield Quarterly]
----------------------------------------------------------------------------------------
  Day-Count Convention : Actual/360               Freq: 4x/yr  Coupon: 9.25%
  Issue -> Maturity    : 2024-01-15 -> 2029-01-15   Settlement: 2026-05-20
  Active Coupon Period : 2026-04-15 -> 2026-07-15   Accrual: 35 days (yf=0.097222)
  Dirty Price          :   979.841772   Clean Price:   970.848716   Accrued:   8.993056
  Macaulay Duration    :   2.391948 yr  Modified Dur:   2.330765 yr
  Convexity            :   6.438696      DV01        :   0.228378
  Target YTM           :  10.5000%     Solved YTM  :  10.5000%   (|err|=1.94e-15)

========================================================================================

================================================================
BOND PRICING ENGINE BENCHMARK REPORT
================================================================
Iterations                    : 50,000
Total Elapsed Time            : 0.4421 s
Throughput                    : 113,084.66 bonds/sec
----------------------------------------------------------------
Latency Percentiles (microseconds)
  Mean                        :     8.60 us
  p50                         :     7.80 us
  p90                         :     8.80 us
  p99                         :    17.60 us
  p99.9                       :   136.10 us
----------------------------------------------------------------
Memory Footprint Delta (tracemalloc)
  Current Delta               :     1.25 KiB
  Peak Delta                  :     8.77 KiB
================================================================
```
