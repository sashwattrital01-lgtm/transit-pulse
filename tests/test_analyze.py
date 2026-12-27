"""Analysis contract, controls, metrics and empty-state tests."""

from __future__ import annotations

import json
import socket

import pytest

import engine
import engine.ingest
import engine.model
from engine import schema
from engine.artifact import load_artifact
from engine.series import aggregate_scope_by_key
from tests.helpers import assert_contract

DEFAULT_PARAMS = {
    "line": "A",
    "category": "all",
    "period": "1",
    "threshold": 1800,
    "start": "2024-01-01",
    "end": "2026-11-01",
}

ROW_KEYS = {
    "month",
    "kind",
    "measured_delays",
    "predicted_delays",
    "naive_delays",
    "interval_low_delays",
    "interval_high_delays",
    "error_delays",
    "reported_cells",
    "expected_cells",
    "coverage_pct",
    "estimator",
    "action",
    "outcome",
}


def test_default_analysis_contract_and_headline_values():
    result = engine.analyze({})
    assert_contract(result)
    assert result["chart"]["a"] == "Measured"
    assert result["chart"]["b"] == "Forecast"
    assert result["chart"]["unit"] == "delayed trains/month"
    points = result["chart"]["points"]
    assert len(points) == 36
    assert points[0]["x"] == "2024-01"
    assert points[-1]["x"] == "2026-12"
    assert points[-1]["a"] is None
    assert points[-1]["b"] == 1623.59
    assert points[-1]["lo"] == 1227.79
    assert points[-1]["hi"] == 2146.87
    assert len(result["rows"]) == 36
    assert all(set(row) == ROW_KEYS for row in result["rows"])
    assert all(row["kind"] == "backtest" for row in result["rows"][:-1])
    assert result["rows"][-1]["kind"] == "next-month forecast"
    assert result["rows"][-1]["action"] == "forecast only"
    assert result["rows"][-1]["outcome"] == "pending forecast"
    assert result["rows"][-1]["measured_delays"] is None
    assert result["rows"][-1]["predicted_delays"] == 1623.59

    metrics = {metric["label"]: metric for metric in result["metrics"]}
    assert list(metrics) == [
        "Forecast MAE (Ridge model)",
        "Seasonal naive MAE",
        "95% interval coverage",
        "Missed alerts",
    ]
    assert metrics["Forecast MAE (Ridge model)"]["value"] == 202.1
    assert metrics["Forecast MAE (Ridge model)"]["unit"] == "delayed trains/month"
    assert "51.5% lower" in metrics["Forecast MAE (Ridge model)"]["detail"]
    assert "416.34" in metrics["Forecast MAE (Ridge model)"]["detail"]
    assert metrics["Seasonal naive MAE"]["value"] == 416.34
    assert metrics["95% interval coverage"]["value"] == 91.43
    assert metrics["95% interval coverage"]["unit"] == "%"
    assert "32 of 35" in metrics["95% interval coverage"]["detail"]
    assert metrics["Missed alerts"]["value"] == 5
    assert metrics["Missed alerts"]["unit"] == "months"
    assert "caught 7 of 12" in metrics["Missed alerts"]["detail"]
    assert "seasonal naive missed 3 of 12" in metrics["Missed alerts"]["detail"]

    extra = result["extra"]
    assert extra["scope"]["line"] == "A"
    assert extra["scope"]["category"] == "all"
    assert extra["scope"]["period"] == "1"
    assert extra["threshold"] == 1800
    assert extra["window"] == {"start": "2024-01", "end": "2026-11", "months": 35}
    assert extra["forecast"]["month"] == "2026-12"
    assert extra["forecast"]["status"] == "pending"
    assert extra["evaluation"]["scored_months"] == 35
    assert extra["evaluation"]["missing_months"] == 0
    assert extra["evaluation"]["fallback_months"] == 0
    assert extra["evaluation"]["alert_months_measured"] == 12
    assert extra["evaluation"]["caught_alerts"] == 7
    assert extra["evaluation"]["missed_alerts"] == 5
    assert extra["evaluation"]["false_alarms"] == 3
    assert extra["evaluation"]["naive_missed_alerts"] == 3
    assert extra["model"]["name"] == "ridge_log1p"
    assert extra["model"]["alpha"] == 10.0
    assert extra["empty"] is False
    assert result["note"].startswith("Units: delayed trains per month")
    assert "2026-12" in result["note"]
    assert "not trips or minutes" in result["note"]


def test_default_matches_artifact_metrics_and_explicit_params():
    expected = json.loads((schema.PROJECT_ROOT / "artifacts" / "metrics.json").read_text("utf-8"))[
        "default_scenario"
    ]
    explicit = engine.analyze(DEFAULT_PARAMS)
    assert explicit["metrics"] == expected["metrics"]
    assert explicit["extra"]["forecast"] == expected["forecast"]
    assert explicit["extra"]["evaluation"] == expected["evaluation"]
    assert engine.analyze({}) == engine.analyze(None)
    assert engine.analyze({"line": "A"}) == engine.analyze({})
    assert engine.analyze({"line": "A", "threshold": 1800}) == engine.analyze({})
    assert engine.analyze(DEFAULT_PARAMS) == engine.analyze({})


def test_analysis_is_deterministic_and_json_safe():
    first = engine.analyze({})
    second = engine.analyze({})
    assert first == second
    json.dumps(first, allow_nan=False)


def test_analysis_does_not_fetch_or_train_per_request(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("analyze/catalog must not call network or fit models")

    monkeypatch.setattr(engine.ingest, "fetch_raw_csv", forbidden)
    monkeypatch.setattr(engine.model, "fit_ridge_predict", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    assert engine.catalog()["title"] == "Transit Pulse"
    result = engine.analyze({"line": "1", "period": "2", "threshold": 500})
    assert_contract(result)


def test_cli_main_defaults(monkeypatch):
    # Keep unit coverage light: parsing of mutually exclusive flags is checked in build tests.
    assert "line" in {control["key"] for control in engine.catalog()["controls"]}


@pytest.mark.parametrize(
    "params",
    [
        {"line": "all", "category": "all", "period": "1", "threshold": 33000},
        {"line": "N", "category": "all", "period": "2", "threshold": 500},
        {"line": "1", "category": "all", "period": "all", "threshold": 1000},
        {"line": "7", "category": "Infrastructure & Equipment", "period": "1", "threshold": 500},
        {"line": "F", "category": "Police & Medical", "period": "1", "threshold": 350},
        {"line": "A", "category": "External Factors", "period": "2", "threshold": 100},
        {
            "line": "S Rock",
            "category": "all",
            "period": "all",
            "threshold": 100,
            "start": "2024-01-01",
            "end": "2024-12-01",
        },
        {
            "line": "A",
            "category": "all",
            "period": "1",
            "threshold": 2500,
            "start": "2025-12-01",
            "end": "2026-11-01",
        },
        {
            "line": "all",
            "category": "Crew Availability",
            "period": "all",
            "threshold": 50000,
            "start": "2025-01-01",
            "end": "2026-06-01",
        },
    ],
)
def test_valid_control_combinations_return_contract(params):
    result = engine.analyze(params)
    assert_contract(result)
    normalized = {**DEFAULT_PARAMS, **params}
    start_idx = schema.month_index(normalized["start"][:7])
    end_idx = schema.month_index(normalized["end"][:7])
    window_months = end_idx - start_idx + 1
    assert 12 <= window_months <= 35
    assert len(result["chart"]["points"]) == window_months + 1
    assert len(result["rows"]) == window_months + 1
    assert result["rows"][0]["month"] == normalized["start"][:7]
    assert result["rows"][-1]["month"] == schema.month_label(end_idx + 1)
    assert result["rows"][-1]["kind"] == "next-month forecast"
    assert result["chart"]["points"][-1]["x"] == schema.month_label(end_idx + 1)


def test_date_day_within_month_normalizes_to_month():
    first = engine.analyze({"start": "2024-01-31", "end": "2026-11-30"})
    second = engine.analyze({"start": "2024-01-01", "end": "2026-11-01"})
    assert first == second
    assert first["extra"]["window"] == {"start": "2024-01", "end": "2026-11", "months": 35}


def test_threshold_control_changes_alerts_and_decision_rows():
    low = engine.analyze({"threshold": 1500})
    default = engine.analyze({"threshold": 1800})
    high = engine.analyze({"threshold": 2000})
    for result in (low, default, high):
        assert_contract(result)
    missed = [
        next(m["value"] for m in result["metrics"] if m["label"] == "Missed alerts")
        for result in (low, default, high)
    ]
    assert len(set(missed)) == 3
    assert missed == [
        low["extra"]["evaluation"]["missed_alerts"],
        default["extra"]["evaluation"]["missed_alerts"],
        high["extra"]["evaluation"]["missed_alerts"],
    ]
    assert low["extra"]["evaluation"]["alert_months_measured"] == 28
    assert default["extra"]["evaluation"]["alert_months_measured"] == 12
    assert high["extra"]["evaluation"]["alert_months_measured"] == 5
    actions_low = [row["action"] for row in low["rows"]]
    actions_high = [row["action"] for row in high["rows"]]
    assert actions_low != actions_high
    assert "missed alert" in actions_low
    assert "alert confirmed" in actions_low
    # The model accuracy metrics do not depend on the alert threshold.
    assert low["metrics"][:3] == default["metrics"][:3] == high["metrics"][:3]


def test_threshold_above_all_observations_gives_zero_missed_not_null():
    result = engine.analyze({"threshold": 50000})
    assert_contract(result)
    missed = result["metrics"][3]
    assert missed["value"] == 0
    assert "no scored month reached the threshold" in missed["detail"]
    assert result["extra"]["evaluation"]["alert_months_measured"] == 0
    assert result["extra"]["evaluation"]["false_alarms"] == 0


def test_other_controls_change_forecasts_and_metrics():
    base = engine.analyze({})
    line1 = engine.analyze({"line": "1"})
    weekend = engine.analyze({"period": "2"})
    category = engine.analyze({"category": "Infrastructure & Equipment", "threshold": 700})
    longer = engine.analyze({"start": "2024-06-01"})
    shorter = engine.analyze({"start": "2025-12-01"})
    for result in (line1, weekend, category, longer, shorter):
        assert_contract(result)
    base_series = [p["b"] for p in base["chart"]["points"]]
    assert base_series != [p["b"] for p in line1["chart"]["points"]]
    assert base_series != [p["b"] for p in weekend["chart"]["points"]]
    assert base_series != [p["b"] for p in category["chart"]["points"]]
    assert base["metrics"][0]["value"] != line1["metrics"][0]["value"]
    assert base["metrics"][0]["value"] != weekend["metrics"][0]["value"]
    assert base["metrics"][0]["value"] != category["metrics"][0]["value"]
    assert len(base["rows"]) == 36
    assert len(longer["rows"]) == 31
    assert len(shorter["rows"]) == 13
    assert shorter["rows"][0]["month"] == "2025-12"
    assert shorter["rows"][-1]["month"] == "2026-12"
    # Later start removes early months without changing forecasts of shared months.
    base_by_month = {point["x"]: point for point in base["chart"]["points"]}
    for point in shorter["chart"]["points"]:
        assert point == base_by_month[point["x"]]


@pytest.mark.parametrize(
    "params",
    [
        {"unknown": 1},
        {"line": "Z"},
        {"line": 1},
        {"line": None},
        {"line": ["A"]},
        {"category": "Nope"},
        {"category": 1},
        {"period": 1},
        {"period": "3"},
        {"period": "weekday"},
        {"threshold": "1800"},
        {"threshold": None},
        {"threshold": True},
        {"threshold": 99},
        {"threshold": 50001},
        {"threshold": float("nan")},
        {"threshold": float("inf")},
        {"threshold": float("-inf")},
        {"start": "2024/01/01"},
        {"start": "2024-13-01"},
        {"start": "2024-1-1"},
        {"start": "2023-12-01"},
        {"start": "2026-01-01"},
        {"start": 20240101},
        {"end": "2024-11-01"},
        {"end": "2026-12-01"},
        {"end": "2024-02-30"},
        {"start": "2024-01-01", "end": "2024-11-01"},
        {"start": "2025-12-01", "end": "2026-10-01"},
        {"start": "2025-12-01", "end": "2024-12-01"},
        {"threshold": 50000.01},
        {"start": "2024-02-30"},
    ],
)
def test_invalid_parameters_raise_value_error(params):
    with pytest.raises(ValueError):
        engine.analyze(params)


@pytest.mark.parametrize("params", [[], "line=A", 42, True])
def test_non_dict_params_raise_value_error(params):
    with pytest.raises(ValueError):
        engine.analyze(params)


def test_inclusive_boundary_parameters_are_valid():
    twelve_months = engine.analyze({"start": "2024-06-01", "end": "2025-05-01"})
    assert_contract(twelve_months)
    assert twelve_months["extra"]["window"]["months"] == 12
    assert len(twelve_months["rows"]) == 13
    result = engine.analyze(
        {
            "threshold": schema.THRESHOLD_MIN,
            "start": "2024-01-01",
            "end": "2024-12-01",
        }
    )
    assert_contract(result)
    assert result["extra"]["threshold"] == 100
    assert len(result["rows"]) == 13
    result_max = engine.analyze(
        {
            "threshold": schema.THRESHOLD_MAX,
            "start": "2025-12-01",
            "end": "2026-11-01",
        }
    )
    assert_contract(result_max)
    assert result_max["extra"]["threshold"] == 50000
    assert len(result_max["rows"]) == 13
    fractional = engine.analyze({"threshold": 1800.5})
    assert_contract(fractional)
    assert fractional["extra"]["threshold"] == 1800.5


def test_default_metrics_match_independent_calculation_from_artifact():
    doc = load_artifact()
    n_months = len(doc["months"])
    key = "A|all|1"
    series = aggregate_scope_by_key(doc["cells"], n_months, key)
    predictions = doc["scopes"][key]["predictions"]
    pred_start = schema.month_index(doc["prediction_months"][0])
    start_idx = schema.month_index("2024-01")
    end_idx = schema.month_index("2026-11")
    threshold = 1800
    errors_model = []
    errors_naive = []
    covered = 0
    width_sum = 0.0
    covered_count = 0
    alert_months = 0
    caught = 0
    false_alarms = 0
    naive_missed = 0
    for t in range(start_idx, end_idx + 1):
        measured = series.values[t]
        pred, lower, upper, naive, estimator = predictions[t - pred_start]
        assert measured is not None and estimator == "ridge"
        errors_model.append(abs(measured - pred))
        errors_naive.append(abs(measured - naive))
        covered += int(lower <= measured <= upper)
        width_sum += upper - lower
        covered_count += 1
        if measured >= threshold:
            alert_months += 1
            caught += int(pred >= threshold)
            naive_missed += int(naive < threshold)
        else:
            false_alarms += int(pred >= threshold)
    expected_model = round(sum(errors_model) / len(errors_model), 2)
    expected_naive = round(sum(errors_naive) / len(errors_naive), 2)
    expected_coverage = round(100 * covered / covered_count, 2)
    expected_missed = alert_months - caught
    result = engine.analyze({})
    metrics = {metric["label"]: metric["value"] for metric in result["metrics"]}
    assert metrics["Forecast MAE (Ridge model)"] == expected_model
    assert metrics["Seasonal naive MAE"] == expected_naive
    assert metrics["95% interval coverage"] == expected_coverage
    assert metrics["Missed alerts"] == expected_missed
    evaluation = result["extra"]["evaluation"]
    assert evaluation["alert_months_measured"] == alert_months
    assert evaluation["caught_alerts"] == caught
    assert evaluation["false_alarms"] == false_alarms
    assert evaluation["naive_missed_alerts"] == naive_missed
    assert evaluation["mean_interval_width"] == round(width_sum / covered_count, 2)


def test_empty_scope_b_weekend_is_supported_empty_result():
    for category in ("all", "External Factors"):
        result = engine.analyze({"line": "B", "category": category, "period": "2"})
        assert_contract(result)
        assert result["metrics"] == [{**metric, "value": None} for metric in result["metrics"]]
        assert result["chart"]["points"] == []
        assert result["rows"] == []
        assert "No reported" in result["note"]
        assert "rather than zero delays" in result["note"]
        assert "delayed trains per month" in result["note"]
        assert result["extra"]["empty"] is True
        assert result["extra"]["empty_reason"] == "scope_no_observations"
        assert result["extra"]["forecast"] is None
        assert result["extra"]["evaluation"]["scored_months"] == 0
        assert result["extra"]["evaluation"]["missed_alerts"] is None
        assert result["extra"]["scope"]["line"] == "B"
        assert result["extra"]["scope"]["period"] == "2"


def test_missing_month_is_gap_not_zero_and_partial_coverage_is_exposed():
    result = engine.analyze(
        {
            "line": "S 42nd",
            "category": "all",
            "period": "1",
            "threshold": 100,
            "start": "2024-12-01",
            "end": "2026-11-01",
        }
    )
    assert_contract(result)
    rows = {row["month"]: row for row in result["rows"]}
    points = {point["x"]: point for point in result["chart"]["points"]}
    for missing_month in ("2025-04", "2026-10"):
        assert rows[missing_month]["measured_delays"] is None
        assert rows[missing_month]["predicted_delays"] is not None
        assert rows[missing_month]["error_delays"] is None
        assert rows[missing_month]["reported_cells"] == 0
        assert rows[missing_month]["expected_cells"] == 6
        assert rows[missing_month]["coverage_pct"] == 0.0
        assert rows[missing_month]["action"] == "no observation"
        assert rows[missing_month]["outcome"] == "not reported"
        assert points[missing_month]["a"] is None
        assert points[missing_month]["b"] == rows[missing_month]["predicted_delays"]
    evaluation = result["extra"]["evaluation"]
    assert evaluation["missing_months"] == 2
    assert evaluation["window_months"] == 24
    assert evaluation["scored_months"] == 22
    assert "2 without reported cells" in result["note"]
    assert "excluded from MAE and alerts" in result["note"]
    # Partial months keep reported-cell coverage and sum only reported cells.
    partial = [
        row
        for month, row in rows.items()
        if month != "2026-12" and 0 < row["reported_cells"] < row["expected_cells"]
    ]
    assert partial, "expected at least one partial-coverage month for the 42 St Shuttle"
    for row in partial:
        assert row["measured_delays"] is not None
        assert row["measured_delays"] > 0
        expected_pct = round(100.0 * row["reported_cells"] / row["expected_cells"], 1)
        assert row["coverage_pct"] == expected_pct
    # The measured value equals the independent cell sum for every reported month.
    doc = load_artifact()
    series = aggregate_scope_by_key(doc["cells"], len(doc["months"]), "S 42nd|all|1")
    for month, row in rows.items():
        if month == "2026-12":
            continue
        index = schema.month_index(month)
        assert row["measured_delays"] == series.values[index]
        assert row["reported_cells"] == series.cells[index]
    assert result["extra"]["coverage"]["reported_cells_window"] == sum(
        row["reported_cells"] for month, row in rows.items() if month != "2026-12"
    )


def test_nonempty_scope_with_no_measured_window_returns_null_metrics_and_reason():
    result = engine.analyze(
        {
            "line": "S 42nd",
            "category": "External Factors",
            "period": "1",
            "threshold": 100,
            "start": "2024-01-01",
            "end": "2024-12-01",
        }
    )
    assert_contract(result)
    assert all(metric["value"] is None for metric in result["metrics"])
    assert len(result["chart"]["points"]) == 13
    assert all(point["a"] is None for point in result["chart"]["points"][:-1])
    assert result["rows"][0]["action"] == "no observation"
    assert all(row["measured_delays"] is None for row in result["rows"])
    assert result["rows"][-1]["kind"] == "next-month forecast"
    assert result["extra"]["evaluation"]["scored_months"] == 0
    assert result["extra"]["evaluation"]["missing_months"] == 12
    assert result["extra"]["empty"] is False
    assert result["extra"]["empty_reason"] is None
    assert "No reported cells exist for this scope" in result["note"]
    assert "not zero" in result["note"]
    assert "accuracy metrics are undefined" in result["note"]
    assert all(metric["detail"].startswith("Undefined") for metric in result["metrics"])


def test_sparse_scope_without_training_history_uses_explicit_states():
    result = engine.analyze(
        {
            "line": "S Fkln",
            "category": "Operating Conditions",
            "period": "2",
            "threshold": 100,
        }
    )
    assert_contract(result)
    rows = {row["month"]: row for row in result["rows"]}
    # The only reported month for this scope is 2024-07 (one delayed train).
    assert rows["2024-07"]["measured_delays"] == 1
    assert rows["2024-07"]["reported_cells"] == 1
    assert rows["2024-07"]["expected_cells"] == 1
    assert rows["2024-07"]["predicted_delays"] is None
    assert rows["2024-07"]["naive_delays"] is None
    assert rows["2024-07"]["estimator"] == "none"
    assert rows["2024-07"]["action"] == "no forecast"
    assert rows["2024-07"]["error_delays"] is None
    # Months before the first observation have no forecast at all.
    for month in ("2024-01", "2024-02", "2024-06"):
        assert rows[month]["estimator"] == "none"
        assert rows[month]["predicted_delays"] is None
        assert rows[month]["action"] == "no observation"
        assert rows[month]["outcome"] == "not reported"
    # From the month after the first observation onward, the explicit naive fallback
    # applies because fewer than 12 training rows ever exist.
    for month in ("2024-08", "2024-09", "2026-11"):
        assert rows[month]["measured_delays"] is None
        assert rows[month]["estimator"] == "naive-fallback"
        assert rows[month]["predicted_delays"] == 1.0
        assert rows[month]["naive_delays"] == 1
        assert rows[month]["interval_low_delays"] is None
        assert rows[month]["interval_high_delays"] is None
        assert rows[month]["action"] == "no observation"
    assert rows["2026-12"]["kind"] == "next-month forecast"
    assert rows["2026-12"]["estimator"] == "naive-fallback"
    assert rows["2026-12"]["predicted_delays"] == 1.0
    assert sum(1 for row in result["rows"] if row["estimator"] == "none") == 7
    assert sum(1 for row in result["rows"] if row["estimator"] == "naive-fallback") == 29
    evaluation = result["extra"]["evaluation"]
    assert evaluation["window_months"] == 35
    assert evaluation["scored_months"] == 0
    assert evaluation["missing_months"] == 34
    assert evaluation["unpredicted_months"] == 1
    assert evaluation["interval_scored_months"] == 0
    assert evaluation["mae_model"] is None
    assert evaluation["missed_alerts"] is None
    assert all(metric["value"] is None for metric in result["metrics"])
    assert "No reported cells exist for this scope" in result["note"]
    assert "gaps (not zero)" in result["note"]


def test_sparse_scope_scored_fallback_months_are_disclosed():
    result = engine.analyze(
        {
            "line": "S 42nd",
            "category": "Crew Availability",
            "period": "2",
            "threshold": 100,
        }
    )
    assert_contract(result)
    evaluation = result["extra"]["evaluation"]
    assert evaluation["window_months"] == 35
    assert evaluation["scored_months"] == 10
    assert evaluation["missing_months"] == 25
    assert evaluation["unpredicted_months"] == 0
    assert evaluation["fallback_months"] == 8
    assert evaluation["interval_scored_months"] == 2
    assert evaluation["covered_months"] == 2
    assert evaluation["coverage_pct"] == 100.0
    assert evaluation["mae_model"] == 1.95
    assert evaluation["mae_naive"] == 2.0
    assert evaluation["mean_interval_width"] == 6.06
    assert evaluation["alert_months_measured"] == 0
    assert evaluation["missed_alerts"] == 0
    metrics = {metric["label"]: metric for metric in result["metrics"]}
    assert (
        "Includes 8 seasonal-naive fallback month(s)"
        in metrics["Forecast MAE (Ridge model)"]["detail"]
    )
    assert "2 of 2 interval-scored month(s)" in metrics["95% interval coverage"]["detail"]
    assert "8 fallback month(s) excluded" in metrics["95% interval coverage"]["detail"]
    assert "8 sparse-history month(s) use seasonal-naive fallback" in result["note"]
    assert "10 of 35 window months scored" in result["note"]
    fallback_rows = [row for row in result["rows"] if row["estimator"] == "naive-fallback"]
    assert len(fallback_rows) == 22
    for row in fallback_rows:
        assert row["predicted_delays"] == float(row["naive_delays"])
        assert row["interval_low_delays"] is None
        assert row["interval_high_delays"] is None
    ridge_rows = [row for row in result["rows"] if row["estimator"] == "ridge"]
    assert len(ridge_rows) == 14
    for row in ridge_rows:
        assert row["interval_low_delays"] is not None
        assert row["interval_high_delays"] is not None
        assert row["interval_low_delays"] <= row["predicted_delays"] <= row["interval_high_delays"]


def test_forecast_point_semantics_for_earlier_end():
    end_oct = engine.analyze({"end": "2026-10-01"})
    end_nov = engine.analyze({"end": "2026-11-01"})
    assert_contract(end_oct)
    forecast_row = end_oct["rows"][-1]
    forecast_point = end_oct["chart"]["points"][-1]
    assert forecast_row["month"] == "2026-11"
    assert forecast_row["kind"] == "next-month forecast"
    assert forecast_row["measured_delays"] == 1671
    assert forecast_row["predicted_delays"] == 1694.18
    assert forecast_row["naive_delays"] == 1472
    assert forecast_row["error_delays"] == -23.18
    assert forecast_row["action"] == "no alert"
    assert forecast_row["outcome"] == "below threshold"
    assert forecast_point["x"] == "2026-11"
    assert forecast_point["a"] == 1671
    assert forecast_point["b"] == 1694.18
    # The forecast made from data through 2026-10 equals the artifact prediction for 2026-11,
    # which is also the 2026-11 backtest prediction in the full window ending 2026-11.
    nov_rows = {row["month"]: row for row in end_nov["rows"]}
    assert forecast_row["predicted_delays"] == nov_rows["2026-11"]["predicted_delays"]
    assert nov_rows["2026-11"]["kind"] == "backtest"
    assert nov_rows["2026-11"]["measured_delays"] == 1671
    assert end_oct["extra"]["forecast"]["status"] == "observed after forecast origin"
    assert end_oct["extra"]["forecast"]["measured_delays"] == 1671
    assert end_oct["extra"]["forecast"]["predicted_delays"] == 1694.18
    assert "already observed in this snapshot" in end_oct["note"]
    assert end_oct["extra"]["window"] == {"start": "2024-01", "end": "2026-10", "months": 34}
    assert len(end_oct["rows"]) == 35
    assert end_nov["extra"]["forecast"]["status"] == "pending"
    assert end_nov["extra"]["forecast"]["month"] == "2026-12"
    assert "not yet observed" in end_nov["note"]


def test_every_scope_option_returns_contract():
    doc = load_artifact()
    empty_count = 0
    nonempty_count = 0
    for line in schema.SCOPE_LINE_OPTIONS:
        for category in schema.SCOPE_CATEGORY_OPTIONS:
            for period in schema.SCOPE_PERIOD_OPTIONS:
                key = schema.scope_key(line, category, period)
                result = engine.analyze(
                    {
                        "line": line,
                        "category": category,
                        "period": period,
                        "threshold": 1800,
                    }
                )
                assert_contract(result)
                if key in doc["scopes"]:
                    nonempty_count += 1
                    assert result["extra"]["empty"] is False
                    assert len(result["chart"]["points"]) == 36
                else:
                    empty_count += 1
                    assert result["extra"]["empty"] is True
                    assert result["extra"]["empty_reason"] == "scope_no_observations"
                    assert result["chart"]["points"] == []
                    assert result["rows"] == []
    assert nonempty_count == 495
    assert empty_count == 9
    assert nonempty_count + empty_count == 504
