# Transit Pulse

## Decision and scope

Transit delay prediction. Real New York MTA subway delayed trains counts per line, month, peak period, category https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y via https://data.ny.gov/resource/9zbp-wz3y.csv?$limit=500000 . Forecast next monthly delayed-train counts with lag, calendar and prior incident features. Compare seasonal naive vs regularized or boosted count predictor, walk forward test months, MAE and intervals. Validate totals and missing vs zero. Line, period, threshold and date controls. Service planner inspects measured vs predicted history and missed alerts. Count delays, never invent trip times.

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.

## Module log

The design is approved. The analytical branch owns the next entry.

### 2026-12-27 - Analytical core handoff (`feat/analytics`)

Delivered the complete Python analytical backend on `feat/analytics`: root package `engine/`
exporting `catalog()` and `analyze(params)`, repeatable `python -m engine.build`, pytest suite,
`pyproject.toml` + `uv.lock`, docs, checked-in compact derived artifacts and generated results.
No `service.py`, no `custom_routes`, no UI, no publishing, no edits outside this repository.

**Data and provenance**
- Source: MTA Subway Trains Delayed: Beginning 2020, Socrata `9zbp-wz3y`, public CSV export
  `https://data.ny.gov/resource/9zbp-wz3y.csv?$limit=500000` (metadata `https://data.ny.gov/api/views/9zbp-wz3y.json`, page `https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y`).
- Snapshot dates: monthly span **2020-01 to 2026-11** (83 consecutive months); source metadata
  `rowsUpdatedAt` 2026-12-11T19:57:57+00:00; snapshot date 2026-12-11.
- Snapshot facts: 19,794 reported cells vs 22,908 full grid (86.41% coverage, 3,114 absent),
  2,965,441 delayed trains, 0 explicit zero rows, 23 lines, 2 day types (1 Weekday, 2 Weekend),
  6 categories, 2 divisions. Nine line-month gaps (B 2020-04/05; C 2020-04; S 42nd
  2020-04..07, 2025-04, 2026-10); B has no weekend rows; S 42nd weekend External Factors and
  Planned ROW Work are empty scopes. Absent cells are `null` missing, never zero.
- License/attribution: NY Open Data metadata `license` field is unset (`None`); attribution is
  Metropolitan Transportation Authority; consult NY Open Data terms of use before redistribution.
- Raw cache is `data/raw/mta.csv` (ignored, 1,472,965 bytes, SHA-256
  `a6280b900a9e7e740ac0ec3e8904175559144678f83791d47e31383ec15aa0bd`). `data/raw/meta.json` is
  also ignored. No credentials or private rows are used.

**Modules and schemas**
- `engine/__init__.py` exports `catalog`, `analyze`. `engine/core.py` implements the contract:
  6 controls (`line` select default `A` with `all` + 23 lines; `category` select default `all` +
  6 categories; `period` select default `1` with `1`/`2`/`all`; `threshold` range min 100 max
  50000 step 100 default 1800 unit `delayed trains/month`; `start` date min 2024-01-01 max
  2025-12-01 default 2024-01-01; `end` date min 2024-12-01 max 2026-11-01 default 2026-11-01;
  window must cover at least 12 months; any day inside a month normalizes to that month).
  `analyze` merges defaults (also accepts `None`), validates with `ValueError` (unknown keys,
  wrong types, non-finite/out-of-range numbers, invalid options/dates, unknown `line`/`category`/`period`),
  and only filters/scores the precomputed artifact: no network, no fitting per request.
- `engine/schema.py`: constants, source metadata, canonical line/category order, model config.
- `engine/ingest.py`: `fetch_raw_csv` (httpx client timeout 60 s default, 4 attempts,
  exponential backoff, retry on transport/timeout/408/425/429/5xx/invalid payloads, `.part` file
  validated then atomically replaced, valid-cache reuse, `--offline`, recovery to
  `recovered_cache` when refresh fails and a valid cache exists), `parse_source_csv`
  (header, row width, month-start timestamps, known lines/divisions/day types/categories,
  line-division consistency, non-negative integer delays <= 10,000,000, duplicate keys,
  contiguous months from 2020-01, required dimensions, explicit zeros retained),
  `ParsedSource`, `IngestionError`.
- `engine/series.py`: `ScopeSeries(values, cells, expected, category_matrix)`,
  `aggregate_scope`, `aggregate_scope_by_key`.
- `engine/model.py`: 12 features (`last_observed`, `lag12`, `roll3`, `roll12`, `sin_month`,
  `cos_month`, 5 category shares with Crew Availability omitted, `coverage_previous`); Ridge on
  `log1p(y)` with standardized features, unpenalized intercept, `alpha` grid
  `[0.1, 0.3, 1.0, 3.0, 10.0]`, `kappa=0.5`, `z=1.96`, `MIN_TRAIN=12`; seasonal naive baseline
  (same month prior year, searching earlier observed same-month lags, else latest prior
  observation); explicit `naive-fallback` without interval when fewer than 12 training rows;
  `none` when no prior observation; `select_alpha` on 2023 validation months over the fixed
  8-scope panel (`A|all|1`, `1|all|1`, `all|all|1`, `A|all|2`, `N|all|1`,
  `7|Infrastructure & Equipment|1`, `F|all|1`, `6|all|2`) with ties to smaller alpha.
- `engine/backtest.py`: deterministic walk-forward document; every target month is predicted
  only from months strictly before it. Prediction targets are 2024-01..2026-11 (35 holdout
  months) plus 2026-12 next-month forecast = 36 prediction months. Artifact stores all 19,794
  cells and predictions for all 495 non-empty scopes (504 combinations minus 9 empty scopes).
- `engine/artifact.py`: deterministic compact sorted JSON gzip (`mtime=0`, fixed flags),
  `validate_artifact`, cached `load_artifact`, `dataset_from_artifact`, atomic writes.
- `engine/eda.py`: scripted EDA/integrity checks (`artifacts/eda.json`).
- `engine/build.py`: `run_build` / `main` pipeline writing `artifacts/backtest.json.gz`,
  `artifacts/eda.json`, `artifacts/model_selection.json`, `artifacts/metrics.json`,
  `artifacts/manifest.json` and generated `docs/results.md`.

**API contract details for the lead**
- `catalog()` keys exactly `{title, description, source, source_url, snapshot, methods, controls}`;
  `source_url` is the absolute public CSV URL; controls follow the exact select/range/date shapes.
- `analyze(params)` returns exactly `{metrics, chart, rows, note, extra}`; 4 metrics labelled
  `Forecast MAE (Ridge model)` (`delayed trains/month`), `Seasonal naive MAE`
  (`delayed trains/month`), `95% interval coverage` (`%`, 0-100), `Missed alerts` (`months`).
  Chart `a="Measured"`, `b="Forecast"`, unit `delayed trains/month`; points `{x, a, b}` plus
  `lo, hi` when an interval exists; window months + one next-month forecast point (13-36 points;
  0 points for scope-absent supported empty). Rows are flat dicts with keys `month, kind,
  measured_delays, predicted_delays, naive_delays, interval_low_delays, interval_high_delays,
  error_delays, reported_cells, expected_cells, coverage_pct, estimator, action, outcome`;
  `kind` is `backtest` or `next-month forecast`; actions are `alert confirmed`, `missed alert`,
  `false alarm`, `no alert`, `no observation`, `no forecast`, `forecast only`.
  A missed alert is measured >= threshold with forecast < threshold over scored months.
  Final forecast point for `end+1` uses data through `end`; if `end+1` is already observed its
  measured value is shown and status is `observed after forecast origin`, else `measured_delays`
  is null and status `pending`.
- Supported empty: scope absent from artifact (e.g. `B` weekend any category; `S 42nd` weekend
  External Factors / Planned ROW Work) -> null metrics, `points=[]`, `rows=[]`,
  `extra.empty=true`, `extra.empty_reason="scope_no_observations"`, reason in `note`.
  Non-empty scope with no measured month in window -> null metrics, window + forecast points
  with `a=null`, `rows` marked `no observation`, `extra.empty=false`, reason in `note`.
- Extra fields in `extra`: `scope`, `threshold`, `window`, `forecast`, `evaluation`, `model`,
  `coverage`, `empty`, `empty_reason`, `scope_text`. No `custom_routes` is exported; `service.py`
  is owned by the integration lead and intentionally absent.

**Verified results (checked-in snapshot)**
- Model selection: alpha **10.0**, validation MAE **588.84** over 96 scored scope-months
  (candidates 0.1: 700.93, 0.3: 690.96, 1.0: 678.56, 3.0: 647.50, 10.0: 588.84).
- Default scenario (`A`, `all`, weekday, threshold 1800, 2024-01..2026-11): Ridge MAE
  **202.10** vs seasonal naive **416.34** delayed trains/month (51.5% lower, 35 scored months);
  95% interval coverage **91.43%** (32 of 35, mean width 918.35); missed alerts **5** (caught 7
  of 12 measured alert months, false alarms 3; seasonal naive missed 3 of 12). Next-month
  forecast 2026-12: **1623.59** (95% interval 1227.79..2146.87, naive 1720, status pending).
- Reference scenarios: network weekday threshold 33000 MAE 2736.85 vs 3922.17, coverage 100%,
  missed 9; A weekend threshold 1000 MAE 159.86 vs 263.69, coverage 88.57%, missed 4;
  A weekday Infrastructure & Equipment threshold 700 MAE 143.08 vs 178.86, coverage 91.43%,
  missed 5; A weekday threshold 1500 MAE 202.10 vs 416.34, missed 6; A latest 12 months
  threshold 1800 MAE 211.53 vs 383.67, coverage 91.67%, missed 3 (13 points); B weekend
  supported empty; S 42nd weekday External Factors in 2024 empty window (13 forecast-only points).
- Derived artifacts: `artifacts/backtest.json.gz` 267,949 bytes SHA-256
  `0379633d39c827676902a9efa018311a0f91571bd7096ff879124579a36956b1`; `artifacts/metrics.json`
  SHA-256 `e013ee6004dd16b14eedf7e8550bb0603ce24dc5a1231a2e0231db5941d32a7c`;
  `artifacts/manifest.json` SHA-256 `ef514e9e93bb7614c6d1b67c69abe0f7cf0c889c3a562da554b046008eff1bf1`;
  `artifacts/eda.json` SHA-256 `0194ed755ff412adcae2cc128cb79325657764a0687e42dfb27e7d199d2afec6`;
  `artifacts/model_selection.json` SHA-256 `ca443cdf74a3c1c5be626ca2ab0d6c4c63947329ef97e34314de71aaafbee98a`;
  `docs/results.md` SHA-256 `cea5182ca0f1c48f4c3a267608163a1ac996f9ec2d55b1626ef6334f646b4cc9`.
- Docs: `docs/methods.md` (exact math, data URL, licensing, rebuild, limitations),
  `docs/results.md` (generated), `README.md`.

**Refresh / rebuild commands**
```powershell
uv sync --python 3.11
uv run --locked python -m engine.build            # reuse valid data/raw cache, else fetch public CSV
uv run --locked python -m engine.build --refresh  # force re-download with timeout/retry/validation/recovery
uv run --locked python -m engine.build --offline  # require data/raw/mta.csv; fail cleanly if absent/invalid
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```
Rebuilding from the same raw bytes produces byte-identical artifacts. If the public source
changes, re-run the build and update the `SOURCE_ROWS_UPDATED_AT` / `SOURCE_SNAPSHOT_DATE`
constants in `engine/schema.py` if metadata changes; checked-in snapshot stays at 2026-11 until
then.

**Tests**
- 158 passed (`uv run --locked pytest -q`, ~24 s, offline using the checked-in artifact):
  `tests/test_catalog.py` 10, `tests/test_integrity.py` 6, `tests/test_analyze.py` 63,
  `tests/test_model.py` 13, `tests/test_ingest.py` 56, `tests/test_build.py` 10.
- Coverage includes: catalog shape/types/URL/snapshot/controls; artifact integrity and totals;
  missing-vs-zero and explicit zero cell tests; parameter validation and all 504 scope combos;
  metric cross-checks from artifact; parametrized invalid controls and boundary cases; feature
  formula and strict no-leakage invariance; independent NumPy Ridge/interval
  reference; walk-forward invariance when future months are altered; alpha selection
  reproducibility and tie-breaking; sparse fallback/none states; ingest parsing rejection cases;
  httpx MockTransport retry/backoff/429/5xx/timeouts/non-retryable/recovery/atomic cache tests;
  two full offline rebuilds byte-identical and matching checked-in analytical content,
  metrics.json and model_selection.json; network refresh integration and recovery build.
- Required checks all passed: `uv sync --python 3.11`, `uv run --locked pytest -q`,
  `uv run --locked ruff check .`, `uv run --locked ruff format --check .`.

**Limitations**
- Counts delayed trains per month only; no trip times, scheduled trips, passenger loads or
  causes beyond the reporting category. It never invents trip times.
- Absent source cells are missing, not zero; partial months sum reported cells only and expose
  coverage, so partial months can be lower bounds.
- 83 months total but default holdout is 35 months (2024-01..2026-11) plus one forecast month;
  early 2020 pandemic history is structurally different and only 2023 is used for alpha
  selection. Sparse shuttle/category scopes use explicit naive fallback without intervals
  (15 scopes have fallback-scored months; `S Fkln|Operating Conditions|2` has a single observed
  month and no scoreable window month).
- Ridge is linear in log1p features with one global alpha; intervals use a global normal
  log-residual approximation (`z=1.96`, `kappa=0.5`), not conformal calibration. Missed-alert
  counts depend on the selected threshold; at default A weekday 1800 the model beat naive MAE
  but missed more alert months than naive (5 vs 3).
- Source metadata license field is unset; attribution is MTA. Snapshot is fixed at source
  update 2026-12-11 until rebuilt from a fresh public download.

## Service integration

Verified ed5071f with the FastAPI service on 27 December 2026. The 171 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. `Experience.tsx` implements the subway delays view. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 171 Python tests and 4 browser tests, including all 6 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
