# Transit Pulse

**Monthly subway delays and alert thresholds**

Assess a monthly delayed-train threshold by line, day type and delay category. The calendar separates correct warnings from missed alerts and false alarms. Use the final month to inspect a pending forecast.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Results](docs/results.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md) · [Engine guide](docs/engine.md)

![Transit Pulse dashboard showing subway delays for the default scenario](docs/desktop.png)

## What the default run shows

The default A-line weekday forecast has lower absolute error than seasonal persistence, yet misses five threshold breaches. Inspect the missed months alongside the interval before choosing a threshold.

| Measure | Result |
| --- | ---: |
| Forecast MAE (Ridge model) | 202.1 delayed trains/month |
| Seasonal naive MAE | 416.34 delayed trains/month |
| 95% interval coverage | 91.43% |
| Missed alerts | 5 months |

`line=A` · `category=all` · `period=1` · `threshold=1800` · `start=2024-01-01` · `end=2026-11-01`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/transit-pulse.git
cd transit-pulse
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t transit-pulse .
docker run --rm -p 127.0.0.1:8000:8000 transit-pulse
```

## Method and scope

A rolling ridge model uses lagged log(1 + count), recent averages and seasonal information. Predictions are compared with already reported counts and a prior-year reference. Mean absolute error averages |forecast − measured| over scored months. A missing reported cell and an observed zero have different meanings.

**Data** · [MTA Subway Trains Delayed, Beginning 2020, NY Open Data 9zbp-wz3y](https://data.ny.gov/resource/9zbp-wz3y.csv?$limit=500000)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

## How the pieces connect

```mermaid
flowchart LR
    A["MTA · New York"] --> B["Validate and prepare"]
    B --> C["Subway delays"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **171 Python tests** and **4 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
