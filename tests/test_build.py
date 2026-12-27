"""Build pipeline, provenance, CLI and byte-determinism tests."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import httpx
import pytest

from engine import build, schema
from engine.artifact import (
    dataset_from_artifact,
    deserialize_artifact,
    load_artifact,
    serialize_artifact,
    validate_artifact,
)
from engine.backtest import (
    build_backtest_document,
    build_scope_series,
    prediction_target_indices,
)
from engine.build import run_build
from engine.ingest import IngestionError, parse_source_csv
from tests.helpers import minimal_source_rows, rows_to_csv_bytes

ROOT = Path(__file__).resolve().parent.parent


def _artifact_to_source_csv(doc: dict) -> bytes:
    """Regenerate valid source CSV rows from the compact checked-in cell table."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(schema.CSV_COLUMNS)
    months = doc["months"]
    lines = doc["lines"]
    day_types = doc["day_types"]
    categories = doc["categories"]
    divisions = doc["line_divisions"]
    for month_idx, line_idx, day_idx, cat_idx, delays in doc["cells"]:
        line = lines[line_idx]
        writer.writerow(
            [
                f"{months[month_idx]}-01T00:00:00.000",
                divisions[line],
                line,
                day_types[day_idx],
                categories[cat_idx],
                str(delays),
            ]
        )
    return buffer.getvalue().encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_reconstructed_source_csv_round_trips_checked_in_artifact():
    doc = load_artifact()
    payload = _artifact_to_source_csv(doc)
    parsed = parse_source_csv(payload)

    assert parsed.row_count == len(doc["cells"]) == 19_794
    assert parsed.cells == [tuple(cell) for cell in doc["cells"]]
    assert parsed.months == doc["months"]
    assert parsed.lines == doc["lines"]
    assert parsed.day_types == doc["day_types"]
    assert parsed.categories == doc["categories"]
    assert parsed.divisions == schema.DIVISIONS
    assert parsed.line_divisions == doc["line_divisions"]
    assert parsed.total_delays == doc["source"]["total_delays"] == 2_965_441
    assert parsed.zero_rows == doc["source"]["zero_delay_rows"] == 0
    assert parsed.raw_sha256 == _sha256(payload)

    dataset = dataset_from_artifact(doc)
    assert dataset.cells == parsed.cells
    assert dataset.months == doc["months"]
    assert dataset.row_count == 19_794
    assert dataset.total_delays == 2_965_441
    assert dataset.zero_rows == 0
    assert dataset.raw_sha256 == doc["source"]["raw_sha256"]
    assert dataset.line_divisions == doc["line_divisions"]


def test_prediction_target_window_and_short_snapshot_rejection():
    assert prediction_target_indices(60) == list(range(48, 61))
    assert len(prediction_target_indices(60)) == 13
    assert prediction_target_indices(83)[0] == 48
    assert prediction_target_indices(83)[-1] == 83
    assert len(prediction_target_indices(83)) == 36
    with pytest.raises(ValueError, match="too short"):
        prediction_target_indices(59)
    with pytest.raises(ValueError, match="too short"):
        prediction_target_indices(0)

    tiny = parse_source_csv(rows_to_csv_bytes(minimal_source_rows(months=["2020-01"])))
    with pytest.raises(ValueError, match="too short"):
        build_backtest_document(tiny, alpha=10.0)


def test_build_scope_series_excludes_only_scopes_without_source_cells():
    rows = minimal_source_rows(months=["2020-01"])
    kept = [
        row
        for row in rows
        if not (row[2] == "B" and row[3] == "2")
        and not (
            row[2] == "S 42nd"
            and row[3] == "2"
            and row[4] in {"External Factors", "Planned ROW Work"}
        )
    ]
    parsed = parse_source_csv(rows_to_csv_bytes(kept))
    series_map = build_scope_series(parsed)

    assert len(series_map) == 24 * 7 * 3 - 9 == 495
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
        assert key not in series_map
    for key in [
        "B|all|1",
        "B|all|all",
        "all|all|all",
        "S 42nd|all|2",
        "S 42nd|External Factors|1",
        "S 42nd|Planned ROW Work|1",
        "S 42nd|Crew Availability|2",
    ]:
        assert key in series_map
    assert series_map["all|all|all"].values == [sum(int(row[5]) for row in kept)]
    assert series_map["all|all|all"].expected == 23 * 2 * 6
    assert len(series_map["all|all|all"].values) == 1


def test_build_rejects_refresh_and_offline_together(tmp_path):
    with pytest.raises(ValueError, match="cannot both be true"):
        run_build(
            raw_path=tmp_path / "missing.csv",
            artifacts_dir=tmp_path / "artifacts",
            docs_dir=tmp_path / "docs",
            refresh=True,
            offline=True,
        )
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "docs").exists()


def test_build_offline_without_cache_fails_and_writes_no_artifacts(tmp_path):
    raw = tmp_path / "data" / "raw" / "mta.csv"
    artifacts = tmp_path / "artifacts"
    docs = tmp_path / "docs"
    with pytest.raises(IngestionError, match="offline mode requires a valid cached raw CSV"):
        run_build(raw_path=raw, artifacts_dir=artifacts, docs_dir=docs, offline=True)
    assert not raw.exists()
    assert not artifacts.exists()
    assert not docs.exists()


def test_build_network_failure_without_cache_fails_and_writes_no_artifacts(tmp_path):
    raw = tmp_path / "data" / "raw" / "mta.csv"
    artifacts = tmp_path / "artifacts"
    docs = tmp_path / "docs"
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, text="unavailable")

    with pytest.raises(IngestionError, match="after 2 attempt"):
        run_build(
            raw_path=raw,
            artifacts_dir=artifacts,
            docs_dir=docs,
            offline=False,
            max_attempts=2,
            backoff_base=0.01,
            transport=httpx.MockTransport(handler),
            sleeper=lambda _: None,
        )
    assert len(calls) == 2
    assert not raw.exists()
    assert not artifacts.exists()
    assert not docs.exists()


def test_build_cli_parses_flags_and_prints_summary(monkeypatch, capsys):
    calls: list[dict] = []

    def fake_run_build(**kwargs):
        calls.append(kwargs)
        return {
            "fetch": {"mode": "cache"},
            "cells": 19_794,
            "scopes": 495,
            "selected_alpha": 10.0,
            "artifact_sha256": "deadbeef",
            "results_path": "docs/results.md",
            "default_metrics": [
                {
                    "label": "Forecast MAE (Ridge model)",
                    "value": 202.1,
                    "unit": "delayed trains/month",
                    "detail": "Seasonal naive MAE 416.34",
                }
            ],
            "default_forecast": {
                "month": "2026-12",
                "predicted_delays": 1623.59,
                "interval_low_delays": 1227.79,
                "interval_high_delays": 2146.87,
                "naive_delays": 1720,
                "status": "pending",
            },
        }

    monkeypatch.setattr(build, "run_build", fake_run_build)

    assert build.main([]) == 0
    assert calls[-1] == {"refresh": False, "offline": False}
    output = capsys.readouterr().out
    assert "Transit Pulse build complete:" in output
    assert "rows=19794" in output
    assert "scopes=495" in output
    assert "alpha=10" in output
    assert "artifact_sha256=deadbeef" in output
    assert "source=cache" in output
    assert "Forecast MAE (Ridge model): 202.1 delayed trains/month" in output
    assert (
        "Next-month forecast 2026-12: 1623.59 [1227.79, 2146.87] vs naive 1720 (pending)" in output
    )

    assert build.main(["--offline"]) == 0
    assert calls[-1] == {"refresh": False, "offline": True}
    assert build.main(["--refresh"]) == 0
    assert calls[-1] == {"refresh": True, "offline": False}


def test_two_offline_rebuilds_are_byte_identical_and_match_checked_in_results(tmp_path):
    checked_doc = load_artifact()
    raw_bytes = _artifact_to_source_csv(checked_doc)
    raw_sha = _sha256(raw_bytes)
    output_files = [
        "artifacts/backtest.json.gz",
        "artifacts/eda.json",
        "artifacts/model_selection.json",
        "artifacts/metrics.json",
        "artifacts/manifest.json",
        "docs/results.md",
    ]

    runs = []
    for name in ("run1", "run2"):
        base = tmp_path / name
        raw = base / "data" / "raw" / "mta.csv"
        raw.parent.mkdir(parents=True)
        raw.write_bytes(raw_bytes)
        summary = run_build(
            raw_path=raw,
            artifacts_dir=base / "artifacts",
            docs_dir=base / "docs",
            offline=True,
        )
        runs.append((base, summary))
    base1, summary1 = runs[0]
    base2, summary2 = runs[1]

    # 1. Byte determinism between two independent builds from identical raw bytes.
    for relative in output_files:
        first = (base1 / relative).read_bytes()
        second = (base2 / relative).read_bytes()
        assert first == second, relative
        assert len(first) > 0

    # 2. Summary is deterministic apart from output directory paths.
    for key in (
        "fetch",
        "selected_alpha",
        "selected_validation_mae",
        "artifact_sha256",
        "artifact_bytes",
        "manifest_sha256",
        "scopes",
        "cells",
        "default_metrics",
        "default_forecast",
    ):
        assert summary1[key] == summary2[key], key
    assert summary1["selected_alpha"] == 10.0
    assert summary1["selected_validation_mae"] == 588.84
    assert summary1["cells"] == 19_794
    assert summary1["scopes"] == 495
    assert summary1["fetch"] == {
        "mode": "cache",
        "url": schema.SOURCE_CSV_URL,
        "attempts": 0,
        "bytes": len(raw_bytes),
        "recovered": False,
        "last_error": None,
    }
    assert summary1["artifact_bytes"] == (base1 / "artifacts" / "backtest.json.gz").stat().st_size
    assert summary1["artifact_sha256"] == _sha256(
        (base1 / "artifacts" / "backtest.json.gz").read_bytes()
    )
    assert summary1["manifest_sha256"] == _sha256(
        (base1 / "artifacts" / "manifest.json").read_bytes()
    )
    assert summary1["results_path"] == str(base1 / "docs" / "results.md")

    # 3. Rebuilt analytical content matches the checked-in artifact exactly.
    artifact_bytes = (base1 / "artifacts" / "backtest.json.gz").read_bytes()
    built_doc = deserialize_artifact(artifact_bytes)
    validate_artifact(built_doc)
    assert artifact_bytes == serialize_artifact(built_doc)
    for key in (
        "schema_version",
        "title",
        "snapshot",
        "months",
        "lines",
        "line_divisions",
        "day_types",
        "day_type_labels",
        "categories",
        "model",
        "prediction_months",
        "forecast_month",
        "cells",
        "scopes",
    ):
        assert built_doc[key] == checked_doc[key], key
    assert built_doc["source"]["raw_sha256"] == raw_sha
    assert built_doc["source"]["raw_rows"] == 19_794
    assert built_doc["source"]["raw_bytes"] is None
    assert {k: v for k, v in built_doc["source"].items() if k != "raw_sha256"} == {
        k: v for k, v in checked_doc["source"].items() if k != "raw_sha256"
    }

    # model_selection.json and metrics.json contain no raw-byte hash, so they match
    # the checked-in files byte-for-byte.
    assert (base1 / "artifacts" / "model_selection.json").read_bytes() == (
        ROOT / "artifacts" / "model_selection.json"
    ).read_bytes()
    assert (base1 / "artifacts" / "metrics.json").read_bytes() == (
        ROOT / "artifacts" / "metrics.json"
    ).read_bytes()
    checked_metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text("utf-8"))
    assert summary1["default_metrics"] == checked_metrics["default_scenario"]["metrics"]
    assert summary1["default_forecast"] == checked_metrics["default_scenario"]["forecast"]
    assert summary1["default_metrics"][0]["value"] == 202.1
    assert summary1["default_metrics"][1]["value"] == 416.34
    assert summary1["default_metrics"][2]["value"] == 91.43
    assert summary1["default_metrics"][3]["value"] == 5
    assert summary1["default_forecast"]["predicted_delays"] == 1623.59
    assert summary1["default_forecast"]["status"] == "pending"

    # EDA content matches except for the raw-byte hash provenance field.
    built_eda = json.loads((base1 / "artifacts" / "eda.json").read_text("utf-8"))
    checked_eda = json.loads((ROOT / "artifacts" / "eda.json").read_text("utf-8"))
    assert built_eda["source"]["raw_sha256"] == raw_sha
    assert {k: v for k, v in built_eda["source"].items() if k != "raw_sha256"} == {
        k: v for k, v in checked_eda["source"].items() if k != "raw_sha256"
    }
    assert {k: v for k, v in built_eda.items() if k != "source"} == {
        k: v for k, v in checked_eda.items() if k != "source"
    }

    # 4. Manifest provenance is internally consistent and uses canonical paths.
    manifest = json.loads((base1 / "artifacts" / "manifest.json").read_text("utf-8"))
    checked_manifest = json.loads((ROOT / "artifacts" / "manifest.json").read_text("utf-8"))
    assert manifest["raw"]["cache_path"] == "data/raw/mta.csv"
    assert manifest["raw"]["sha256"] == raw_sha
    assert manifest["raw"]["bytes"] == len(raw_bytes)
    assert manifest["raw"]["rows"] == 19_794
    assert manifest["raw"]["total_delays"] == 2_965_441
    assert manifest["raw"]["zero_rows"] == 0
    assert manifest["raw"]["first_month"] == "2020-01"
    assert manifest["raw"]["last_month"] == "2026-11"
    assert manifest["raw"]["months"] == 83
    assert manifest["derived"]["path"] == "artifacts/backtest.json.gz"
    assert manifest["derived"]["sha256"] == _sha256(artifact_bytes)
    assert manifest["derived"]["bytes"] == len(artifact_bytes)
    assert manifest["derived"]["cells"] == 19_794
    assert manifest["derived"]["scopes"] == 495
    assert manifest["derived"]["prediction_first_month"] == "2024-01"
    assert manifest["derived"]["prediction_last_month"] == "2026-12"
    assert manifest["derived"]["forecast_month"] == "2026-12"
    assert manifest["artifacts"] == {
        "backtest": "artifacts/backtest.json.gz",
        "eda": "artifacts/eda.json",
        "model_selection": "artifacts/model_selection.json",
        "metrics": "artifacts/metrics.json",
        "results": "docs/results.md",
    }
    for manifest_key, relative in [
        ("eda_json", "artifacts/eda.json"),
        ("model_selection_json", "artifacts/model_selection.json"),
        ("metrics_json", "artifacts/metrics.json"),
        ("results_md", "docs/results.md"),
    ]:
        assert manifest["artifact_sha256"][manifest_key] == _sha256((base1 / relative).read_bytes())
    assert manifest["build"]["analysis_fits_models"] is False
    assert manifest["build"]["analysis_uses_network"] is False
    assert manifest["model"]["alpha"] == 10.0
    assert manifest["model"]["kappa"] == 0.5
    assert manifest["model"]["interval_z"] == 1.96
    assert manifest["model"]["min_train"] == 12
    for key in (
        "schema_version",
        "title",
        "snapshot",
        "model",
        "artifacts",
        "build",
        "data_policy",
    ):
        assert manifest[key] == checked_manifest[key], key
    assert {k: v for k, v in manifest["source"].items() if k != "raw_sha256"} == {
        k: v for k, v in checked_manifest["source"].items() if k != "raw_sha256"
    }
    assert {k: v for k, v in manifest["raw"].items() if k not in {"sha256", "bytes"}} == {
        k: v for k, v in checked_manifest["raw"].items() if k not in {"sha256", "bytes"}
    }
    assert {k: v for k, v in manifest["derived"].items() if k not in {"sha256", "bytes"}} == {
        k: v for k, v in checked_manifest["derived"].items() if k not in {"sha256", "bytes"}
    }

    # 5. Generated results markdown is coherent with the rebuilt hashes.
    results_text = (base1 / "docs" / "results.md").read_text("utf-8")
    assert summary1["artifact_sha256"] in results_text
    assert raw_sha in results_text
    assert "2,965,441" in results_text
    assert "19,794" in results_text
    assert "202.10" in results_text
    assert "416.34" in results_text
    assert "1,623.59" in results_text
    assert "[methods.md](methods.md)" in results_text
    checked_results = (ROOT / "docs" / "results.md").read_text("utf-8")
    # Only the provenance hash lines may differ from the checked-in results doc.
    skip = ("- Raw cache SHA-256:", "- Backtest artifact SHA-256:")
    assert [line for line in results_text.splitlines() if not line.startswith(skip)] == [
        line for line in checked_results.splitlines() if not line.startswith(skip)
    ]


def test_build_refresh_failure_recovers_valid_cache_and_builds(tmp_path):
    checked_doc = load_artifact()
    raw_bytes = _artifact_to_source_csv(checked_doc)
    base = tmp_path / "recovery"
    raw = base / "data" / "raw" / "mta.csv"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(raw_bytes)
    calls: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(503, text="unavailable")

    summary = run_build(
        raw_path=raw,
        artifacts_dir=base / "artifacts",
        docs_dir=base / "docs",
        refresh=True,
        offline=False,
        max_attempts=3,
        backoff_base=0.25,
        transport=httpx.MockTransport(handler),
        sleeper=sleeps.append,
    )
    assert len(calls) == 3
    assert sleeps == [0.25, 0.5]
    assert summary["fetch"]["mode"] == "recovered_cache"
    assert summary["fetch"]["recovered"] is True
    assert summary["fetch"]["attempts"] == 3
    assert summary["fetch"]["bytes"] == len(raw_bytes)
    assert "503" in summary["fetch"]["last_error"]
    assert raw.read_bytes() == raw_bytes
    assert not raw.with_suffix(".csv.part").exists()

    # The recovered cache still produces the exact deterministic artifact.
    artifact_bytes = (base / "artifacts" / "backtest.json.gz").read_bytes()
    built_doc = deserialize_artifact(artifact_bytes)
    assert built_doc == {
        **checked_doc,
        "source": {**checked_doc["source"], "raw_sha256": _sha256(raw_bytes)},
    }
    assert summary["selected_alpha"] == 10.0
    assert (
        summary["default_metrics"]
        == json.loads((ROOT / "artifacts" / "metrics.json").read_text("utf-8"))["default_scenario"][
            "metrics"
        ]
    )
    assert summary["cells"] == 19_794
    assert summary["scopes"] == 495


def test_build_refresh_network_success_uses_downloaded_payload(tmp_path):
    checked_doc = load_artifact()
    raw_bytes = _artifact_to_source_csv(checked_doc)
    base = tmp_path / "network"
    raw = base / "data" / "raw" / "mta.csv"
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, content=raw_bytes)

    summary = run_build(
        raw_path=raw,
        artifacts_dir=base / "artifacts",
        docs_dir=base / "docs",
        refresh=True,
        offline=False,
        max_attempts=2,
        backoff_base=0.01,
        transport=httpx.MockTransport(handler),
        sleeper=lambda _: None,
    )
    assert len(calls) == 1
    assert summary["fetch"]["mode"] == "network"
    assert summary["fetch"]["attempts"] == 1
    assert summary["fetch"]["rows"] == 19_794
    assert summary["fetch"]["sha256"] == _sha256(raw_bytes)
    assert summary["fetch"]["bytes"] == len(raw_bytes)
    assert raw.read_bytes() == raw_bytes
    assert summary["selected_alpha"] == 10.0
    built_doc = deserialize_artifact((base / "artifacts" / "backtest.json.gz").read_bytes())
    assert built_doc["source"]["raw_sha256"] == _sha256(raw_bytes)
    assert built_doc["cells"] == checked_doc["cells"]
