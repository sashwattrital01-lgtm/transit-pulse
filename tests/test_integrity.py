"""Artifact, EDA, manifest and snapshot integrity tests."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path

import engine
from engine import schema
from engine.artifact import (
    ESTIMATORS,
    load_artifact,
    validate_artifact,
)

ROOT = Path(__file__).resolve().parent.parent


def test_checked_in_artifact_loads_and_validates():
    payload = (ROOT / "artifacts" / "backtest.json.gz").read_bytes()
    decompressed = gzip.decompress(payload)
    assert decompressed.startswith(b"{")
    doc = json.loads(decompressed.decode("utf-8"))
    validate_artifact(doc)
    assert doc == load_artifact()
    assert doc["schema_version"] == 1
    assert doc["title"] == "Transit Pulse"
    assert doc["months"][0] == "2020-01"
    assert doc["months"][-1] == "2026-11"
    assert len(doc["months"]) == 83
    assert doc["lines"] == schema.LINES
    assert doc["categories"] == schema.CATEGORIES
    assert doc["day_types"] == schema.DAY_TYPES
    assert doc["line_divisions"] == schema.LINE_DIVISIONS
    assert doc["forecast_month"] == "2026-12"
    assert doc["prediction_months"] == [schema.month_label(index) for index in range(48, 84)]
    assert len(doc["prediction_months"]) == 36


def test_artifact_cell_table_integrity_and_totals():
    doc = load_artifact()
    cells = doc["cells"]
    assert len(cells) == 19_794
    assert sum(cell[4] for cell in cells) == 2_965_441
    assert sum(1 for cell in cells if cell[4] == 0) == 0
    keys = {(cell[0], cell[1], cell[2], cell[3]) for cell in cells}
    assert len(keys) == len(cells)
    assert all(cell[4] >= 1 for cell in cells)
    assert cells == sorted(cells, key=lambda item: (item[0], item[1], item[2], item[3]))
    assert len({cell[0] for cell in cells}) == 83
    assert len({cell[1] for cell in cells}) == 23
    assert len({cell[2] for cell in cells}) == 2
    assert len({cell[3] for cell in cells}) == 6
    month_totals = [0] * len(doc["months"])
    for month_idx, _, _, _, delays in cells:
        month_totals[month_idx] += delays
    assert month_totals[0] == 37_186
    assert month_totals[3] == 12_390
    assert month_totals[-1] == 38_281
    assert sum(month_totals) == 2_965_441
    assert all(total > 0 for total in month_totals)
    # Source totals by day type and category (real snapshot facts).
    day_totals = [0, 0]
    category_totals = [0] * 6
    for _, _, day_idx, cat_idx, delays in cells:
        day_totals[day_idx] += delays
        category_totals[cat_idx] += delays
    assert day_totals == [2_321_656, 643_785]
    assert category_totals == [423_396, 76_923, 866_052, 387_828, 609_070, 602_172]


def test_artifact_scope_predictions_integrity():
    doc = load_artifact()
    n_predictions = len(doc["prediction_months"])
    scopes = doc["scopes"]
    assert len(scopes) == 495
    assert len(scopes) == 24 * 7 * 3 - 9
    estimators = set()
    for payload in scopes.values():
        assert set(payload) == {"predictions"}
        predictions = payload["predictions"]
        assert len(predictions) == n_predictions
        for entry in predictions:
            assert len(entry) == 5
            pred, lower, upper, naive, estimator = entry
            assert estimator in ESTIMATORS
            estimators.add(estimator)
            for value in (pred, lower, upper, naive):
                assert value is None or (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                )
            if estimator == "ridge":
                assert None not in (pred, lower, upper, naive)
                assert 0 <= lower <= pred <= upper
                assert naive >= 0
            elif estimator == "naive-fallback":
                assert pred is not None and float(pred) == float(naive)
                assert lower is None and upper is None
            else:
                assert pred is None and lower is None and upper is None and naive is None
    assert estimators == {"ridge", "naive-fallback", "none"}


def test_empty_scopes_are_absent_from_artifact():
    doc = load_artifact()
    for key in [
        "B|all|2",
        "B|Crew Availability|2",
        "B|External Factors|2",
        "B|Infrastructure & Equipment|2",
        "B|Operating Conditions|2",
        "B|Planned ROW Work|2",
        "B|Police & Medical|2",
        "S 42nd|External Factors|2",
        "S 42nd|Planned ROW Work|2",
    ]:
        assert key not in doc["scopes"]
    for key in ["B|all|1", "B|all|all", "S 42nd|all|2", "A|all|1", "all|all|1"]:
        assert key in doc["scopes"]


def test_manifest_hashes_and_cross_artifact_consistency():
    manifest = json.loads((ROOT / "artifacts" / "manifest.json").read_text("utf-8"))
    eda = json.loads((ROOT / "artifacts" / "eda.json").read_text("utf-8"))
    selection = json.loads((ROOT / "artifacts" / "model_selection.json").read_text("utf-8"))
    metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text("utf-8"))
    doc = load_artifact()
    artifact_bytes = (ROOT / "artifacts" / "backtest.json.gz").read_bytes()

    assert manifest["derived"]["sha256"] == hashlib.sha256(artifact_bytes).hexdigest()
    assert manifest["derived"]["bytes"] == len(artifact_bytes)
    assert "derived_sha256" not in doc["source"]
    assert manifest["derived"]["cells"] == len(doc["cells"]) == 19_794
    assert manifest["derived"]["scopes"] == len(doc["scopes"]) == 495
    assert manifest["derived"]["forecast_month"] == doc["forecast_month"] == "2026-12"
    assert manifest["derived"]["prediction_months"] == len(doc["prediction_months"]) == 36
    assert manifest["derived"]["bytes"] < 1_000_000

    for manifest_key, path in [
        ("eda_json", "artifacts/eda.json"),
        ("model_selection_json", "artifacts/model_selection.json"),
        ("metrics_json", "artifacts/metrics.json"),
        ("results_md", "docs/results.md"),
    ]:
        file_bytes = (ROOT / path).read_bytes()
        assert manifest["artifact_sha256"][manifest_key] == hashlib.sha256(file_bytes).hexdigest()

    raw_sha = manifest["raw"]["sha256"]
    assert raw_sha == manifest["source"]["raw_sha256"]
    assert raw_sha == doc["source"]["raw_sha256"]
    assert raw_sha == eda["source"]["raw_sha256"]
    assert manifest["raw"]["rows"] == eda["totals"]["reported_cells"] == 19_794
    assert manifest["raw"]["total_delays"] == eda["totals"]["delays"] == 2_965_441
    assert manifest["raw"]["zero_rows"] == eda["totals"]["explicit_zero_rows"] == 0
    assert manifest["raw"]["months"] == eda["totals"]["months"] == 83
    assert manifest["raw"]["first_month"] == eda["totals"]["first_month"] == "2020-01"
    assert manifest["raw"]["last_month"] == eda["totals"]["last_month"] == "2026-11"
    assert manifest["snapshot"] == eda["snapshot"] == metrics["snapshot"] == doc["snapshot"]

    assert selection["selected_alpha"] == manifest["model"]["alpha"] == doc["model"]["alpha"]
    assert selection["selected_validation_mae"] == 588.84
    assert manifest["model"]["kappa"] == doc["model"]["kappa"] == 0.5
    assert manifest["model"]["interval_z"] == doc["model"]["interval_z"] == 1.96
    assert manifest["model"]["min_train"] == doc["model"]["min_train"] == 12
    assert selection["validation_months"] == ["2023-01", "2023-12"]
    assert all(month.startswith("2023-") for month in selection["validation_targets"])
    assert selection["selected_alpha"] == 10.0
    best = min(
        candidate["validation_mae"]
        for candidate in selection["candidates"]
        if candidate["validation_mae"] is not None
    )
    assert selection["selected_validation_mae"] == best
    assert [candidate["alpha"] for candidate in selection["candidates"]] == list(
        schema.MODEL_ALPHA_GRID
    )

    assert metrics["default_scenario"]["params"] == {
        "line": "A",
        "category": "all",
        "period": "1",
        "threshold": 1800,
        "start": "2024-01-01",
        "end": "2026-11-01",
    }
    default_result = engine.analyze({})
    assert metrics["default_scenario"]["metrics"] == default_result["metrics"]
    assert metrics["default_scenario"]["forecast"] == default_result["extra"]["forecast"]
    assert len(metrics["reference_scenarios"]) == 7
    names = [scenario["name"] for scenario in metrics["reference_scenarios"]]
    assert len(names) == len(set(names))
    assert any("supported empty" in name for name in names)
    assert any("empty window" in name for name in names)
    for scenario in metrics["reference_scenarios"]:
        assert set(scenario["params"]) == set(schema.CONTROL_KEYS)
        assert len(scenario["metrics"]) == 4

    results_text = (ROOT / "docs" / "results.md").read_text("utf-8")
    assert "202.10" in results_text
    assert "416.34" in results_text
    assert "1,623.59" in results_text
    assert "2,965,441" in results_text
    assert "19,794" in results_text
    assert manifest["derived"]["sha256"] in results_text
    assert "docs/methods.md" in results_text or "methods.md" in results_text


def test_eda_structure_and_missing_versus_zero():
    eda = json.loads((ROOT / "artifacts" / "eda.json").read_text("utf-8"))
    totals = eda["totals"]
    assert totals["reported_cells"] == 19_794
    assert totals["expected_full_grid_cells"] == 22_908
    assert totals["missing_cells"] == 3_114
    assert totals["coverage_pct"] == 86.41
    assert totals["delays"] == 2_965_441
    assert totals["explicit_zero_rows"] == 0
    assert totals["months"] == 83
    assert totals["lines"] == 23
    assert totals["day_types"] == 2
    assert totals["categories"] == 6
    checks = eda["validation"]["checks"]
    assert eda["validation"]["status"] == "passed"
    assert checks["header_exact"] is True
    assert checks["months_contiguous_from_2020_01"] is True
    assert checks["duplicate_cell_keys"] == 0
    assert checks["delays_non_negative_integers"] is True
    assert checks["line_division_consistent"] is True
    assert checks["all_expected_lines_present"] is True
    assert checks["all_expected_categories_present"] is True
    assert checks["both_day_types_present"] is True
    assert checks["total_delays_matches_cell_sum"] is True
    assert checks["explicit_zero_delay_rows"] == 0
    assert checks["months_without_any_cell"] == 0

    assert len(eda["by_month"]) == 83
    assert sum(item["reported_cells"] for item in eda["by_month"]) == 19_794
    assert sum(item["delays"] for item in eda["by_month"]) == 2_965_441
    assert sum(item["expected_cells"] for item in eda["by_month"]) == 22_908
    assert sum(item["explicit_zero_rows"] for item in eda["by_month"]) == 0
    assert all(item["reported_cells"] > 0 for item in eda["by_month"])
    assert sum(item["delays"] for item in eda["by_year"]) == 2_965_441
    assert sum(item["delays"] for item in eda["by_line"]) == 2_965_441
    assert sum(item["delays"] for item in eda["by_category"]) == 2_965_441
    assert sum(item["delays"] for item in eda["by_day_type"]) == 2_965_441
    assert sum(item["delays"] for item in eda["by_division"]) == 2_965_441
    assert sum(item["reported_cells"] for item in eda["by_line"]) == 19_794
    assert sum(item["reported_cells"] for item in eda["by_category"]) == 19_794

    gaps = eda["missing_vs_zero"]["line_month_gaps"]
    assert len(gaps) == 9
    assert {"month": "2025-04", "line": "S 42nd"} in gaps
    assert {"month": "2026-10", "line": "S 42nd"} in gaps
    assert {"month": "2020-04", "line": "B"} in gaps
    rule = eda["missing_vs_zero"]["rule"].lower()
    assert "unreported, not zero" in rule
    assert "null when no cell is reported" in rule
    assert "explicit zero rows" in rule
    assert "observed zeros" in rule

    line_by_code = {item["line"]: item for item in eda["by_line"]}
    assert line_by_code["S 42nd"]["missing_months"] == [
        "2020-04",
        "2020-05",
        "2020-06",
        "2020-07",
        "2025-04",
        "2026-10",
    ]
    assert line_by_code["B"]["missing_months"] == ["2020-04", "2020-05"]
    assert line_by_code["A"]["missing_months"] == []
    assert line_by_code["N"]["delays"] == 244_965
    assert line_by_code["A"]["division"] == "B DIVISION"
    assert line_by_code["1"]["division"] == "A DIVISION"
