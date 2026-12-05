# High-Precision Bond Pricing Engine (Yubi Engineering Campus Challenge)

Deterministic, institutional-grade fixed-income valuation, irregular stub scheduling (ICMA Rule 251), microstructural price elasticity of demand modeling, and Brent-safeguarded Newton-Raphson YTM solving powered by vectorized NumPy and optional Numba JIT kernels.

---

## One-Command Execution

### Local Run
```bash
python main.py
```

### Invariant & Fuzz Test Run
```bash
python -m pytest tests/ -v
```

### Docker Build & Run
```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

---

## Directory Schema

```text
yubi-challenge-bond-engine/
├── main.py                              # Sample valuation, Short First stub, elasticity & 50k benchmark CLI
├── Dockerfile                           # Production python:3.11-slim container
├── .dockerignore                        # Container build exclusions
├── .gitignore                           # Repository ignore rules
├── requirements.txt                     # Pinned floor dependencies (numpy, scipy, pytest, hypothesis, numba)
├── pytest.ini                           # Pytest configuration and pythonpath
├── README.md                            # Project overview, execution commands, and verified metrics
├── SUBMISSION.md                        # 8-section Yubi engineering challenge submission writeup
├── src/
│   ├── __init__.py                      # Public package exports
│   ├── conventions.py                   # DayCountConvention & DayCountCalculator (30/360 US ISDA, ACT/ACT ICMA, ACT/360)
│   ├── cashflow.py                      # BondTermSheet & CashFlowEngine (regular + Short/Long First stubs)
│   ├── elasticity.py                    # PriceElasticityEngine (arc elasticity, Kyle sqrt impact, clearing price)
│   ├── pricer.py                        # BondPricer, PriceMetrics, Numba JIT (w/ fallback), & Newton-Brent solver
│   └── benchmark.py                     # Standard & JIT 50,000-iteration throughput, latency, & tracemalloc suite
└── tests/
    ├── test_conventions.py              # Day-count rules, leap years, and EOM adjustments
    ├── test_cashflow.py                 # Schedule generation, short stubs, and accrued interest
    ├── test_pricer.py                   # Fractional compounding, extreme YTM (-0.05..1.50), sensitivities
    ├── test_invariants.py               # Core mathematical & accounting invariants (33 tests)
    ├── test_elasticity_and_stubs.py     # PriceElasticityEngine, ICMA Rule 251 stubs, & JIT parity
    └── test_adversarial_fuzz.py         # Hypothesis fuzzing (-2%..+200%, 1m..100y, stubs, leap/weekend rolls)
```

---

## Empirical Benchmark Summary (50,000 Iterations)

Measured on Windows x86_64 (`Python 3.13.3`) via `python main.py`:

| Engine Mode | Throughput (bonds/sec) | Mean (µs) | p50 (µs) | p90 (µs) | p99 (µs) | p99.9 (µs) | Peak Memory Delta |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Vectorized NumPy** | 116,666.16 | 8.31 | 7.80 | 8.70 | 16.50 | 79.40 | 8.77 KiB |
| **Numba JIT (`@njit`)** | 464,821.39 | 1.93 | 1.70 | 2.30 | 3.20 | 27.00 | 1.77 KiB |

- **Automated Verification (`python -m pytest tests/ -v`):** `114 passed in 4.98s` (deterministic unit, invariant, stub, elasticity, and Hypothesis fuzz tests).
- **YTM Recovery Precision:** `|err| <= 1.94e-15` across Bullet 10Y Treasury, Corporate Semi-Annual, High-Yield Quarterly, and Short First Stub profiles.
