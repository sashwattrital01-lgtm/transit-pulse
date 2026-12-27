# Transit Pulse architecture

## Decision

Transit delay prediction. Real New York MTA subway delayed trains counts per line, month, peak period, category https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y via https://data.ny.gov/resource/9zbp-wz3y.csv?$limit=500000 . Forecast next monthly delayed-train counts with lag, calendar and prior incident features. Compare seasonal naive vs regularized or boosted count predictor, walk forward test months, MAE and intervals. Validate totals and missing vs zero. Line, period, threshold and date controls. Service planner inspects measured vs predicted history and missed alerts. Count delays, never invent trip times.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
