# Transit Pulse methods

This document defines the exact analytical contract used by `engine/`. Reproducible
headline numbers for the checked-in snapshot are generated into
[results.md](results.md) by `python -m engine.build`; the data snapshot is MTA subway
delayed-train counts from January 2020 through November 2026.

## 1. Data source, provenance and licensing

| Item | Value |
|---|---|
| Dataset | MTA Subway Trains Delayed: Beginning 2020 (Socrata id `9zbp-wz3y`) |
| Publisher / attribution | Metropolitan Transportation Authority (NY Open Data) |
| Landing page | <https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y> |
| CSV export URL | <https://data.ny.gov/resource/9zbp-wz3y.csv?$limit=500000> |
| Metadata URL | <https://data.ny.gov/api/views/9zbp-wz3y.json> |
| Source type | Public NY Open Data Socrata CSV export |
| Metadata rows updated | 2026-12-11T19:57:57+00:00 (UTC) |
| Checked-in snapshot span | 2020-01 through 2026-11, 83 consecutive months |
| Checked-in snapshot size | 19,794 reported cells; 2,965,441 delayed trains; 0 explicit zero rows |
| License | The Socrata metadata `license` field is unset (`None`). The data is public with attribution to the Metropolitan Transportation Authority. Consult NY Open Data terms of use before redistribution. |

Columns in the raw CSV are `month, division, line, day_type, reporting_category, delays`.
`day_type` is `1` for weekday and `2` for weekend. There are 23 lines (1–7, A, B, C, D,
E, F, G, JZ, L, M, N, Q, R, S 42nd, S Fkln, S Rock), two divisions (A DIVISION and
B DIVISION), and six reporting categories (Crew Availability, External Factors,
Infrastructure & Equipment, Operating Conditions, Planned ROW Work, Police & Medical).
The unit is **delayed trains per month**, never trips, minutes or trip running times.

The raw CSV is cached at `data/raw/mta.csv`, which is ignored by git. The committed
`artifacts/backtest.json.gz` contains only the compact validated cell table (month,
line, day type, category, delay count) plus precomputed predictions, and is sufficient
for `catalog()` and `analyze()` to run offline. No credentials, private rows or
environments are committed.

## 2. Ingestion, validation, missing versus zero

`engine.ingest.fetch_raw_csv` writes to a `.part` sibling, validates the downloaded
payload before an atomic replacement, and uses an `httpx` client with a 60 s timeout by
default, four attempts and exponential backoff. Retryable failures are transport errors,
timeouts, HTTP 408/425/429/5xx and invalid payloads. If a refresh fails while a valid
previous cache exists, the cache is recovered and the build reports `recovered_cache`;
without any valid cache the build fails. `--offline` never touches the network.

`parse_source_csv` rejects an empty file, wrong header, wrong field count, malformed or
non-month-start timestamps, unknown lines/divisions/day types/categories, inconsistent
line-to-division mapping, non-integer or negative delays, duplicate
`(month, line, day_type, category)` keys, non-contiguous months, and missing schema
dimensions. Explicit zero-delay rows are valid observed zeros.

For a scope `s` (line × category × period), let `E_s` be the number of expected cells:
`(# selected lines) × (# selected day types) × (# selected categories)`. For month `m`:

- `y_s(m)` = sum of `delays` over reported cells matching the scope, or `null` when zero
  cells match. **An absent month is missing, never zero.** A month containing only
  explicit zero cells would have `y_s(m) = 0` and a positive reported-cell count.
- `cells_s(m)` = number of reported matching cells (0..`E_s`); partial months keep the
  sum of their reported cells and expose coverage `cells_s(m) / E_s`.
- The prior category-mix matrix `C_s(m, c)` sums delays for every category `c` for the
  selected line(s) and day type(s), regardless of the selected category filter, over
  reported cells only.

The source grid has `83 × 23 × 2 × 6 = 22,908` possible cells; 19,794 are reported
(86.41%) and 3,114 are absent. Nine line-months have no rows at all (B 2020-04/05,
C 2020-04, 42 St Shuttle 2020-04 through 2020-07, 2025-04 and 2026-10); B has no weekend
rows in the whole snapshot, and two 42 St Shuttle weekend category scopes also have no
rows. Those scopes are supported empty results, not zeros.

## 3. Time index and features

Months are indexed from `0 = 2020-01`, so `month_index("YYYY-MM") = 12*(year-2020) + (month-1)`.
Let the target index be `t`, with `values[j]` for `j ≥ 0`. Every feature for target `t`
uses only indices `j < t`. Define `upper = min(t, n_months)` and:

| # | Feature | Definition |
|---:|---|---|
| 1 | `last_observed` (L) | `y[j*]` where `j*` is the largest `j < t` with observed `y[j]` |
| 2 | `lag12` (S) | `y[t-12]` if observed; otherwise the latest observed `y[j]` with `j ≤ t-12`; otherwise L |
| 3 | `roll3` (M3) | mean of observed `y[j]` for `max(0, t-3) ≤ j ≤ t-1`; L if none observed |
| 4 | `roll12` (M12) | mean of observed `y[j]` for `max(0, t-12) ≤ j ≤ t-1`; L if none observed |
| 5 | `sin_month` | `sin(2π·(t mod 12)/12)` |
| 6 | `cos_month` | `cos(2π·(t mod 12)/12)` |
| 7–11 | category shares | for `p* = max{p < t : Σ_c C_s(p,c) > 0}`, `C_s(p*,c) / Σ_c' C_s(p*,c')` for External Factors, Infrastructure & Equipment, Operating Conditions, Planned ROW Work, Police & Medical; all zero if no prior category data. Crew Availability is the omitted reference category. |
| 12 | `coverage_previous` | `cells_s(j*) / E_s` at the last observed month `j*` |

If no prior observation exists before `t`, the feature vector is `undefined` and the
prediction is `null` (`estimator = "none"`). Training rows for target `t` are
`r ∈ [12, min(t, n_months) - 1]` with observed `y[r]`, and their targets are
`z_r = ln(1 + y[r])`. Training therefore starts in 2021-01, giving at least 24 training
rows for the first holdout target (2024-01) on dense scopes.

## 4. Models, intervals and fallback

### Seasonal naive baseline

For target `t`, `ŷ_naive(t)` is `y[t-12]` when observed; otherwise the most recent
observed `y[j]` with `j ≤ t-12`; otherwise the most recent observed `y[j]` with `j < t`;
otherwise `null`. It is a real count from the history, not a fitted or invented value.

### Ridge count model (`ridge_log1p`)

Let `X ∈ R^{n×12}` be the training feature rows and `z ∈ R^n` their `ln(1+y)` targets.
Standardize each feature using training mean `μ_j` and population standard deviation
`σ_j` (if `σ_j ≤ 1e-12`, use `1`): `Z = (X-μ)/σ`. Build `D = [1, Z]` (intercept first)
and penalty matrix `P = α·diag(0, 1, …, 1)` (the intercept is not penalized). Then

```
β = (DᵀD + P)⁻¹ Dᵀz
```

with `α` selected from `{0.1, 0.3, 1, 3, 10}` on validation months 2023-01 through
2023-12 over the fixed eight-scope panel `A|all|1`, `1|all|1`, `all|all|1`, `A|all|2`,
`N|all|1`, `7|Infrastructure & Equipment|1`, `F|all|1`, `6|all|2`. Each validation
target is predicted by a fit that uses only months before that target; the lowest
validation MAE wins, with ties going to the smaller `α`. The selected value is recorded
in `artifacts/model_selection.json` and embedded in the artifact (current snapshot:
`α = 10.0`, validation MAE 588.84 across 96 scoreable scope-months). The default holdout
window starts in 2024-01, after all model-selection targets.

Ridge is fit for a target only when at least `MIN_TRAIN = 12` training rows exist.
Otherwise, if a prior observation exists, the prediction is the seasonal naive value
rounded to two decimals with no interval (`estimator = "naive-fallback"`); the row and
note expose this fallback. This affects sparse shuttle/category scopes only.

### Prediction intervals

Let `H = D(DᵀD + P)⁻¹Dᵀ`, `df = trace(H)`, residual variance
`s² = Σ(z_i - ẑ_i)² / max(n - df, 1)`, and for the standardized new row `d_0 = [1, z_0]`
let `se = sqrt(s²·(1 + d_0ᵀ(DᵀD + P)⁻¹d_0))`. With `κ = 0.5` (log-normal variance
correction) and `z = 1.96` (95% normal band):

```
η       = d_0ᵀβ + κ·se²
forecast = max(0, exp(η) - 1)
lower    = max(0, exp(η - 1.96·se) - 1)
upper    = exp(η + 1.96·se) - 1
```

Predictions, bounds and errors are stored rounded to two decimals; the lower bound is
clamped at zero and the interval is guaranteed to bracket the point. Residual variance
comes only from the training window before `t`, so intervals do not use target-month
outcomes. They are a normal log-residual approximation, not conformally calibrated.

### Walk-forward protocol and no per-request training

For every scope, target months are `2024-01` through `2026-11` (holdout) plus
`2026-12` (next-month forecast, using data through 2026-11). Each target `t` is
predicted with only months `< t`; the build stores all predictions in
`artifacts/backtest.json.gz`. `engine.analyze(params)` only filters and scores that
artifact: it never fetches the network and never fits a model. The artifact covers all
495 non-empty line × category × period scopes (24 line options × 7 category options ×
3 period options; 9 scopes have no source rows and return supported empty results).

## 5. Evaluation, thresholds and interface

Given a control window `[start, end]` (calendar months, inclusive) with at least 12
months, `analyze` evaluates months `start..end` and appends exactly one
`next-month forecast` point for `end+1`. That forecast uses only data through `end`;
when `end+1` is already observed in the snapshot its measured value is shown, otherwise
its measured value is `null` and it is labeled pending.

Let `T` be the threshold (delayed trains/month) and `S` the scored months in the window
with both measured `y_t` and a finite forecast `ŷ_t`:

- **Forecast MAE (Ridge model):** `mean(|y_t - ŷ_t|)` over `S`. Detail compares it with
  seasonal naive MAE and states the percentage difference and scored-month count.
- **Seasonal naive MAE:** `mean(|y_t - ŷ_naive,t|)` over `S`.
- **95% interval coverage (%):** `100 × covered / |S_I|`, where `S_I ⊆ S` are scored
  months with a finite interval and `covered` counts `lower_t ≤ y_t ≤ upper_t`. Detail
  compares with 95% nominal and gives mean interval width; fallback months are excluded
  from the denominator and disclosed.
- **Missed alerts (months):** count of `t ∈ S` with `y_t ≥ T` and `ŷ_t < T`. Detail
  reports caught alerts, false alarms (`y_t < T ≤ ŷ_t`), measured alert months and
  seasonal naive missed alerts.

Undefined metrics use `null` values with explanatory `detail`. Values are JSON-safe
finite numbers or `null`; percentages use the 0–100 scale. A month with no reported
cells is never treated as zero and is never added to `S`. Missing observations appear
as `null` in chart points and as `no observation` rows. Supported empty cases return
`metrics` with `null` values, `chart.points = []` (scope absent from the artifact) or
forecast-only points with `null` measured values (non-empty scope with no measured month
in the window), `rows` consistent with the same state, and a reason in `note` and
`extra.empty_reason`.

### Controls (6)

| Key | Type | Default | Values / bounds |
|---|---|---|---|
| `line` | select | `A` | `all` (All lines) or one of the 23 line codes |
| `category` | select | `all` | `all` (All categories) or one of the 6 categories |
| `period` | select | `1` | `1` Weekday, `2` Weekend, `all` All days |
| `threshold` | range | `1800` | 100 to 50000, step 100, unit `delayed trains/month` |
| `start` | date | `2024-01-01` | 2024-01-01 to 2025-12-01 (first of month; any day in the month normalizes to that month) |
| `end` | date | `2026-11-01` | 2024-12-01 to the last observed month (2026-11-01 for this snapshot) |

Controls change measured outcomes: line/category/period/window change the scope and
months scored, while `threshold` changes missed alerts, caught alerts and false alarms.
`analyze` merges missing keys from defaults, rejects unknown keys, wrong types,
non-finite or out-of-range numbers, invalid options/dates, and windows shorter than 12
months or outside the bounds with `ValueError`.

### Return schema

- `metrics`: exactly four `{label, value, unit, detail}` objects.
- `chart`: `{title, unit, a, b, points}` with `a = "Measured"`, `b = "Forecast"`, both
  in delayed trains per month. Each point is `{x, a, b}` plus `lo, hi` when an interval
  exists; `x` is `YYYY-MM`. Default chart has 36 points; valid windows yield 13–36.
- `rows`: one flat dict per window month plus the next-month forecast, with keys
  `month, kind, measured_delays, predicted_delays, naive_delays, interval_low_delays,
  interval_high_delays, error_delays, reported_cells, expected_cells, coverage_pct,
  estimator, action, outcome`. Actions are `alert confirmed`, `missed alert`,
  `false alarm`, `no alert`, `no observation`, `no forecast` or `forecast only`.
- `note`: plain-text units, exclusions, missing-cell disclosure and forecast-origin
  statement.
- `extra`: structured scope, threshold, window, forecast, evaluation counts, model
  configuration, coverage and empty-result metadata. See `engine/core.py`.

There are no extra FastAPI routes (`custom_routes` is not exported); `service.py` is
owned by the integration lead and is intentionally absent from this branch.

## 6. Rebuild and verification

Prerequisites: Python 3.11 and `uv`. From the repository root:

```powershell
uv sync --python 3.11
uv run --locked python -m engine.build          # reuse valid data/raw cache, else download
uv run --locked python -m engine.build --refresh  # force a public re-download
uv run --locked python -m engine.build --offline  # require the cache, no network
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

`python -m engine.build` performs: ingestion/validation → scripted EDA (`artifacts/eda.json`)
→ 2023 validation model selection (`artifacts/model_selection.json`) → deterministic
walk-forward backtest artifact (`artifacts/backtest.json.gz`, gzip with `mtime=0`, sorted
compact JSON) → default and reference scenario metrics (`artifacts/metrics.json`) →
provenance manifest (`artifacts/manifest.json`) → generated `docs/results.md`. Rebuilding
from the same raw bytes produces identical artifact bytes and SHA-256. The raw cache can
be repopulated with:

```powershell
curl.exe -L "https://data.ny.gov/resource/9zbp-wz3y.csv?`$limit=500000" -o data/raw/mta.csv
```

## 7. Known limitations

- The source counts delayed trains per month by line, day type and reporting category;
  it has no trip timings, passenger counts, scheduled trips or un-delayed totals. The
  product therefore never models or reports trip times, only delayed-train counts.
- Absent cells are ambiguous between "no delays" and "not reported". They are treated
  as missing; aggregate months sum reported cells only and carry coverage, so partial
  months can be lower bounds rather than complete totals.
- The series starts in 2020-01 with the pandemic shock, so early history is structurally
  different from recent years; only 35 holdout months (2024-01 to 2026-11) plus one
  forecast month are evaluated by default.
- Ridge is linear in the log1p features and shrinkage pulls extremes toward the mean,
  so large spikes can be under-predicted; missed-alert counts are reported honestly
  against the seasonal naive baseline.
- `α` was selected on 2023 validation months; windows starting in 2024-01 are held out
  from both fitting and model selection. The date control minimum is 2024-01.
- Sparse shuttle/category scopes (for example 42 St Shuttle weekend categories) have
  few reported months and use the explicit seasonal naive fallback without intervals
  until 12 training rows exist; some 12-month windows have no measured cells at all and
  return supported empty metrics.
- Intervals and coverage use a normal log-residual approximation with one global
  `z = 1.96`, not per-scope conformal quantiles.
- The snapshot is fixed at source metadata update 2026-12-11; a public source refresh
  can change totals, selected `α`, metrics and the forecast. Re-run the build (and
  update schema snapshot constants if source metadata changes) before claiming newer
  numbers.
