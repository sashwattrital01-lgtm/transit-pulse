"""Static source, schema, control and model configuration for Transit Pulse."""

from __future__ import annotations

import calendar
import re
from datetime import UTC, date, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "backtest.json.gz"
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "manifest.json"
EDA_PATH = PROJECT_ROOT / "artifacts" / "eda.json"
MODEL_SELECTION_PATH = PROJECT_ROOT / "artifacts" / "model_selection.json"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"
RESULTS_DOC_PATH = PROJECT_ROOT / "docs" / "results.md"

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_CSV_PATH = RAW_DIR / "mta.csv"
RAW_META_PATH = RAW_DIR / "meta.json"

TITLE = "Transit Pulse"
SUBTITLE = (
    "Monthly MTA subway delayed-train count forecasting with walk-forward backtesting, "
    "alert thresholds and measured-versus-predicted evidence."
)

DATASET_ID = "9zbp-wz3y"
SOURCE_NAME = "MTA Subway Trains Delayed: Beginning 2020"
SOURCE_CSV_URL = "https://data.ny.gov/resource/9zbp-wz3y.csv?$limit=500000"
SOURCE_PAGE_URL = (
    "https://data.ny.gov/Transportation/MTA-Subway-Trains-Delayed-Beginning-2020/9zbp-wz3y"
)
SOURCE_METADATA_URL = "https://data.ny.gov/api/views/9zbp-wz3y.json"
SOURCE_ATTRIBUTION = "Metropolitan Transportation Authority"
SOURCE_LICENSE = (
    "NY Open Data metadata lists no license field for this public dataset "
    "(attribution: Metropolitan Transportation Authority). Consult NY Open Data "
    "terms of use before redistribution."
)
SOURCE_TYPE = "public NY Open Data Socrata CSV export"
SOURCE_ROWS_UPDATED_AT = "2026-12-11T19:57:57+00:00"
SOURCE_SNAPSHOT_DATE = "2026-12-11"

CSV_COLUMNS = ["month", "division", "line", "day_type", "reporting_category", "delays"]

# Canonical ordering used in the catalog, artifacts and tests.
LINES = [
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "JZ",
    "L",
    "M",
    "N",
    "Q",
    "R",
    "S 42nd",
    "S Fkln",
    "S Rock",
]

LINE_DIVISIONS = {
    "1": "A DIVISION",
    "2": "A DIVISION",
    "3": "A DIVISION",
    "4": "A DIVISION",
    "5": "A DIVISION",
    "6": "A DIVISION",
    "7": "A DIVISION",
    "A": "B DIVISION",
    "B": "B DIVISION",
    "C": "B DIVISION",
    "D": "B DIVISION",
    "E": "B DIVISION",
    "F": "B DIVISION",
    "G": "B DIVISION",
    "JZ": "B DIVISION",
    "L": "B DIVISION",
    "M": "B DIVISION",
    "N": "B DIVISION",
    "Q": "B DIVISION",
    "R": "B DIVISION",
    "S 42nd": "B DIVISION",
    "S Fkln": "B DIVISION",
    "S Rock": "B DIVISION",
}

LINE_LABELS = {
    **{line: f"{line} line" for line in LINES if not line.startswith("S ")},
    "S 42nd": "42 St Shuttle (S 42nd)",
    "S Fkln": "Franklin Av Shuttle (S Fkln)",
    "S Rock": "Rockaway Park Shuttle (S Rock)",
}

DAY_TYPES = ["1", "2"]
DAY_TYPE_LABELS = {"1": "Weekday", "2": "Weekend"}

CATEGORIES = [
    "Crew Availability",
    "External Factors",
    "Infrastructure & Equipment",
    "Operating Conditions",
    "Planned ROW Work",
    "Police & Medical",
]

DIVISIONS = ["A DIVISION", "B DIVISION"]

# Scope option values.
LINE_ALL = "all"
CATEGORY_ALL = "all"
PERIOD_ALL = "all"

SCOPE_LINE_OPTIONS = [LINE_ALL, *LINES]
SCOPE_CATEGORY_OPTIONS = [CATEGORY_ALL, *CATEGORIES]
SCOPE_PERIOD_OPTIONS = ["1", "2", PERIOD_ALL]

PERIOD_LABELS = {"1": "Weekday", "2": "Weekend", "all": "All days"}

# Month index 0 is 2020-01 (the first month of the source series).
OBSERVED_START_MONTH = "2020-01"
HOLDOUT_START_MONTH = "2024-01"
MIN_WINDOW_MONTHS = 12
# Feature rows need a full prior year for the seasonal lag.
FEATURE_START_MONTH_INDEX = 12
VALIDATION_MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]

# Model configuration.
MODEL_NAME = "ridge_log1p"
MODEL_ALPHA_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
MODEL_KAPPA = 0.5
MODEL_INTERVAL_Z = 1.96
MODEL_MIN_TRAIN = 12
ESTIMATOR_RIDGE = "ridge"
ESTIMATOR_FALLBACK = "naive-fallback"
ESTIMATOR_NONE = "none"
VALIDATION_PANEL = [
    ("A", "all", "1"),
    ("1", "all", "1"),
    ("all", "all", "1"),
    ("A", "all", "2"),
    ("N", "all", "1"),
    ("7", "Infrastructure & Equipment", "1"),
    ("F", "all", "1"),
    ("6", "all", "2"),
]

FEATURE_NAMES = [
    "last_observed",
    "lag12",
    "roll3",
    "roll12",
    "sin_month",
    "cos_month",
    "share_external_factors",
    "share_infrastructure_equipment",
    "share_operating_conditions",
    "share_planned_row_work",
    "share_police_medical",
    "coverage_previous",
]

# Prior category-mix features; Crew Availability is the omitted reference category.
SHARE_CATEGORIES = CATEGORIES[1:]

# Controls.
THRESHOLD_MIN = 100
THRESHOLD_MAX = 50000
THRESHOLD_STEP = 100
THRESHOLD_DEFAULT = 1800

DEFAULT_LINE = "A"
DEFAULT_CATEGORY = CATEGORY_ALL
DEFAULT_PERIOD = "1"
DEFAULT_START_MONTH = HOLDOUT_START_MONTH

CONTROL_KEYS = ("line", "category", "period", "threshold", "start", "end")

MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MODEL_METHODS = [
    (
        "Scope: monthly delayed-train counts are the sum of reported line x day-type x "
        "category cells for the selected line, delay category and service period. Absent "
        "cells are missing, never zero; coverage is reported cells divided by expected cells."
    ),
    (
        "Forecast: Ridge regression on log1p monthly counts with last observed value, "
        "same-month prior-year value, 3- and 12-month rolling means, annual sin/cos terms, "
        "prior-month category-mix shares and prior coverage. Each test month is predicted "
        "by a model fit only on earlier months (walk-forward)."
    ),
    (
        "Baseline: seasonal naive repeats the same month one year earlier, searching earlier "
        "observed same-month lags if that month is missing, and otherwise falling back to the "
        "most recent prior observation."
    ),
    (
        "Evaluation: rolling-origin MAE, 95% log-normal prediction intervals, and alert "
        "decisions compared at the chosen threshold. A missed alert is a measured month at "
        "or above the threshold whose forecast is below it."
    ),
    (
        "All predictions are precomputed in the checked-in deterministic backtest artifact; "
        "analyze() performs no network access and no model training."
    ),
]


class SourceValidationError(ValueError):
    """Raised when source data fail schema or integrity validation."""


def month_index(label: str) -> int:
    """Convert ``YYYY-MM`` to months since 2020-01."""
    match = MONTH_RE.match(label)
    if not match:
        raise ValueError(f"invalid month label: {label!r}")
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        raise ValueError(f"invalid month label: {label!r}")
    index = (year - 2020) * 12 + (month - 1)
    if index < 0:
        raise ValueError(f"month precedes the 2020-01 series start: {label!r}")
    return index


def month_label(index: int) -> str:
    """Convert months since 2020-01 to ``YYYY-MM``."""
    if index < 0:
        raise ValueError(f"month index must be non-negative: {index}")
    year, month0 = divmod(index, 12)
    return f"{2020 + year:04d}-{month0 + 1:02d}"


def label_to_date(label: str) -> str:
    """Return the first day of a ``YYYY-MM`` month as an ISO date."""
    return f"{label}-01"


def parse_iso_date(value: object, name: str) -> date:
    """Parse a strict ``YYYY-MM-DD`` date string."""
    if not isinstance(value, str) or not ISO_DATE_RE.match(value):
        raise ValueError(f"{name} must be an ISO date string in YYYY-MM-DD format")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid calendar date: {value!r}") from exc


def date_to_month_label(value: date) -> str:
    """Truncate a date to its calendar month label."""
    return f"{value.year:04d}-{value.month:02d}"


def scope_key(line: str, category: str, period: str) -> str:
    """Stable key for a line/category/period scope."""
    return f"{line}|{category}|{period}"


def scope_key_parts(key: str) -> tuple[str, str, str]:
    """Split a scope key into line, category and period."""
    parts = key.split("|")
    if len(parts) != 3:
        raise ValueError(f"invalid scope key: {key!r}")
    return parts[0], parts[1], parts[2]


def line_label(line: str) -> str:
    """Human-readable line label."""
    if line == LINE_ALL:
        return "All lines"
    return LINE_LABELS.get(line, line)


def category_label(category: str) -> str:
    """Human-readable category label."""
    return "All categories" if category == CATEGORY_ALL else category


def period_label(period: str) -> str:
    """Human-readable period label."""
    return PERIOD_LABELS.get(period, period)


def month_days(label: str) -> int:
    """Days in a month (kept for completeness of date handling in docs/tests)."""
    year, month = (int(part) for part in label.split("-"))
    return calendar.monthrange(year, month)[1]


def format_iso_datetime(timestamp: float) -> str:
    """Format a UNIX timestamp as UTC ISO-8601."""

    return datetime.fromtimestamp(timestamp, UTC).isoformat()
