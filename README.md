# Pristine-RKHS — Kernel Models on CME Futures

**Traders@SMU · Quantitative Strategies · Spring and Fall 2026**

Archive of the Quant Strategies RKHS project. In Spring 2026 it was a
walk-forward backtest of a multi-kernel model on crude oil futures. In Fall
2026 it became a test of where, if anywhere, that kind of model works: eight
futures (CL, NG, HG, GC, ZC, ZT, ES, BTC), July 2023 – December 2024, with
order-book depth for four of them (CL, NG, HG, ZC).

All results are historical tests.

---

## What we found

**Next-day forecasts failed their controls. The information in order-book
data is real, but it lasts seconds to minutes and is mostly about
volatility.**

Numbers in brackets are entries in the
[decision log](docs/architecture_decisions.md). IC is the rank correlation
between forecast and outcome.

| Question | Answer | Entry |
|---|---|---|
| Can the kernels predict the next day? | No. Pooled over eight contracts, daily IC is −0.044 for both targets tried, about 1.3 standard errors *below* the shuffled control. Linear ridge on the same features finds nothing either. | 11, 18 |
| Can they forecast daily volatility? | Not beyond trailing volatility. | 16, 17 |
| Does 14 years of daily history help? | Some rankings passed t ≥ 2, but none held up as a timing signal. Six-month momentum (t 2.4) is mostly 2018–24; one-day reversal is explained by contracts settling at different times of day; fixed tilts are allocations, not forecasts. | 22 |
| Does the order book predict the next price move? | Yes, briefly. Book imbalance has an IC of 0.12–0.18 at one second and 0.06–0.24 at one minute. By 30 minutes it is 0.00–0.02 on crude, gas and copper, and 0.06 on corn. | 19 |
| Is that tradeable? | Not by crossing the spread. The strongest readings earn at most 0.3 ticks over 18 months of data, against a one-tick spread. | 19, 27 |
| Can it make other trades cheaper? | A little. Waiting up to a minute when the book leans against an order saves 4–11% of the half-spread. Measured on three sample months. | 21 |
| Can short-term volatility be forecast? | Yes. Order flow adds to the standard benchmark (HAR) at 1 and 5 minutes on all four depth contracts. | 23, 27 |
| Does volatility spread between markets? | Yes, for six of eight contracts, most often led by the S&P 500 future. Gas and corn mostly stand apart. | 25 |
| Does the options market already know? | For crude's next day, yes. Over five days order flow still adds something. | 26 |
| Does the kernel beat a linear model? | By a small, measured amount: volatility IC +0.003 to +0.007 (corn +0.019 at one minute), and one-second direction on three of four contracts (not corn). | 29, 34 |
| Would a market maker use it? | Pulling quotes when the forecast is high cuts losses by 71–85% against always quoting (44–47% if quotes are pulled at random). No policy was profitable under the pessimistic fill rule. Under the optimistic one corn made money quoting, most without the forecast; crude, gas and copper still lost with every policy. | 30, 31 |
| Was it one lucky stretch? | Not inside this window. The book signal, volatility forecast and quote-pulling result keep their sign in every quarter (weakest t 4.6). This says nothing about a different regime. | 33 |

### Limits

- One order-book snapshot per second, and no view of queue position. The
  backtest shows both matter.
- One 18-month window for the tick data.
- The market-making test holds at most one contract, with a $1-a-side fee
  assumed.
- Some early depth results (entries 21 and 23) include a few contract-expiry
  sessions that later tests drop (entry 24).

### Corrections to the decision log

Past entries are not rewritten, so read these with the log:

- **Entry 19** is three sample months. Over the full 18 months the largest
  edge is 0.31 ticks (the log says 0.4), and corn's IC at 30 minutes is 0.06
  (t 4.7), not close to zero.
- **Entry 24**: the 9.6× inventory-report spike is in *variance*, which is
  about 3× in volatility. The 1.5–2× echo is also variance.
- **Entry 26**: the 360 sessions are the data available; the scores come
  from 215 (next day) and 211 (five days).

---

## Spring 2026 results are withdrawn

**The headline result, Sharpe 1.56, was not real, and neither is any number
in the Runs 1–25 history.**

Five bugs were found after the semester. Four were time alignment: features
from different months were lined up by row number, and the out-of-sample
target was identically zero. The fifth leaked the future through full-sample
normalisation.

Fixing them exposed a larger problem: **Sharpe cannot tell skill from luck
here.** On the fixed pipeline, a control with a shuffled target scored 1.15
and one with random features scored 1.18, against 0.28 for the real strategy
(three seeds). That is why the fall work scores forecasts directly, against
controls and pass marks set in advance.

`results_table.txt`, `next_steps.txt`, `run_configs.txt` and `pipeline.txt`
hold that run history. Every result in them is invalid, and each carries a
banner saying so. They are kept for the reasoning. See
[`POSTMORTEM.md`](POSTMORTEM.md).

---

## Where to read

| Document | What's in it |
|---|---|
| [`docs/architecture_decisions.md`](docs/architecture_decisions.md) | The decision log: 34 entries with method, evidence and limits |
| [`docs/literature.md`](docs/literature.md) | Published work that bears on the project |
| [`docs/ingestion_format.md`](docs/ingestion_format.md), [`docs/data_cleaning_standard.md`](docs/data_cleaning_standard.md) | How raw data becomes the cleaned format all eight contracts share |
| [`POSTMORTEM.md`](POSTMORTEM.md) | The Spring 2026 bugs and what they invalidated |
| [`FALL_2026_TASKS.md`](FALL_2026_TASKS.md), [`TODO.md`](TODO.md) | Work lists as they stood during the fall |
| [`CLAUDE.md`](CLAUDE.md), [`HANDOFF.md`](HANDOFF.md) | Setup, pipeline architecture, and rules not to break. Written before the fall work: the contract-switch bug they list as open is fixed (entry 8) |

---

## Quick start

Requires Python 3.14 (3.12+ should work). Market data is not in git; the
tests that need none are all `test_*.py`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# unit tests: 181 tests in 25 files, no market data needed
for t in test_*.py; do .venv/bin/python "$t" || echo "FAILED $t"; done

# with data: book imbalance by horizon, the kernel against ridge, market making
.venv/bin/python horizon_check.py
.venv/bin/python kernel_fair.py
.venv/bin/python mm_backtest.py

# with data: the pipeline's falsification suite
.venv/bin/python validate_pipeline.py
```

Run `validate_pipeline.py` after any change to feature construction,
alignment or the walk-forward engine. It reruns the pipeline with the
information it claims to use destroyed, and checks what survives.

---

## Layout

```
Data
  ingest.py, ingest_csv.py    Raw Databento downloads to one parquet layout
  clean.py, check_cleaned.py  Cleaning, and the checks on the cleaned files
  depth_seconds.py            Order-book depth to one row per second
  roll_gaps.py                Takes contract-switch gaps out of price changes
  data_loader.py              Cleaned data to kernel inputs

Daily pipeline
  run_backtest.py             Walk-forward pipeline, any of the eight contracts
  feature_alignment.py        All time handling: wall-clock joins, causal scaling
  kernels/, backtesting/      Kernel layers; purged walk-forward engine
  scoring.py                  Scores that read forecasts, not trading profit
  validate_pipeline.py        Falsification suite
  compare_targets.py, vol_compare.py, ridge_check.py, f1.py, f1_long.py

Seconds to minutes
  horizon_check.py, minute_check.py, seconds_check.py
  kernel_retest.py, kernel_paired.py, kernel_fair.py
  vol_ripples.py, spillover.py, implied_vol.py, vol_vs_implied.py
  stability_check.py, timing_check.py

Trading tests
  exec_timing.py              Waiting out an adverse book
  mm_backtest.py, mm_latency.py, mm_scorecard.py, mm_suite_check.py

analytics/, reporting/        Monte Carlo, stress tests, chart theme
```

---

## Deviations from `AI.md`

The Spring code was written before the org's `AI.md` conventions, and the
fall work kept its layout. Where it diverges:

| Convention | This repo | Note |
|---|---|---|
| Approved packages only | Uses `scikit-learn`, `matplotlib`, `pyarrow`, `tqdm`, `torch`, `gpytorch`, `transformers`, `yfinance`, and `databento` for ingestion | The Spring packages were not on `approved-packages.md` when this was written; `databento` was added in the fall. Check the current list before reusing. |
| UV + `pyproject.toml` | `venv` + `requirements.txt` | |
| Settings in `config.json` | Environment variables and command-line flags | |
| No docstrings | Docstrings throughout | Deliberate: many explain which bug a function exists to prevent. |
| TDD, at least one test per feature | 181 tests in 25 files | The original pipeline itself is still lightly tested. |
| Feature branch + PR | Branches, but not every merge went through a PR | |

Anyone continuing this work in a new repo should start from the conventions,
not from this layout.
