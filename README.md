# Transit Pulse

Monthly MTA subway **delayed-train count** forecasting for service planners: walk-forward
Ridge forecasts with seasonal naive baselines, 95% intervals, measured-versus-predicted
history and configurable missed-alert thresholds. Counts delays only; never invents
trip times.

- Source: [MTA Subway Trains Delayed: Beginning 2020](https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y) (Socrata `9zbp-wz3y`), public CSV export.
- Snapshot: 19,794 reported cells, 2020-01 through 2026-11 (83 months), 2,965,441 delayed trains.
- Contract: [CONTEXT.md](CONTEXT.md); architecture: [ARCHITECTURE.md](ARCHITECTURE.md).
- Methods and limitations: [docs/methods.md](docs/methods.md).
- Generated results for the checked-in snapshot: [docs/results.md](docs/results.md).

## Engine contract

```python
import engine

catalog = engine.catalog()  # title, description, source, source_url, snapshot, methods, controls
result = engine.analyze({})  # metrics, chart, rows, note, extra (catalog defaults merged)
```

`engine.analyze(params)` accepts the six catalog controls (`line`, `category`, `period`,
`threshold`, `start`, `end`), merges missing defaults, validates values and raises
`ValueError` for invalid combinations. `catalog()` and `analyze()` read only the
checked-in compact artifact (`artifacts/backtest.json.gz`): no network access and no model
training at request time.

## Quickstart (Python 3.11 + uv)

```powershell
uv sync --python 3.11
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -c "import engine; print(engine.catalog()['title']); print(engine.analyze({})['metrics'])"
```

## Rebuild data and artifacts

```powershell
uv run --locked python -m engine.build            # reuse valid data/raw cache, else fetch public CSV
uv run --locked python -m engine.build --refresh  # force re-download with timeout/retry/validation/recovery
uv run --locked python -m engine.build --offline  # require data/raw/mta.csv, no network
```

Raw CSV is cached under ignored `data/raw/mta.csv`. The build validates it, runs the
scripted EDA (`artifacts/eda.json`), selects Ridge `alpha` on 2023 validation months
(`artifacts/model_selection.json`), precomputes walk-forward predictions
(`artifacts/backtest.json.gz`), writes scenario metrics (`artifacts/metrics.json`) and
provenance (`artifacts/manifest.json`), and regenerates [docs/results.md](docs/results.md).
Rebuilds from identical raw bytes produce byte-identical artifacts.

## Layout

```text
engine/__init__.py   exports catalog(), analyze()
engine/core.py       catalog and analysis contract
engine/ingest.py     public CSV fetch, validation, atomic cache, retry/recovery
engine/series.py     scope aggregation and missing-versus-zero series
engine/model.py      features, Ridge model, intervals, seasonal naive, alpha selection
engine/backtest.py   deterministic walk-forward backtest document builder
engine/artifact.py   deterministic gzip JSON, artifact validation/loading
engine/eda.py        scripted EDA and integrity checks
engine/build.py      python -m engine.build pipeline
artifacts/           compact derived backtest, EDA, selection, metrics, manifest
docs/                methods.md and generated results.md
tests/               pytest contract, integrity, leakage, model, metrics, build tests
```

The FastAPI/uvicorn service layer, UI and publishing are owned by the integration lead;
this branch intentionally contains no `service.py` and no `custom_routes`.
