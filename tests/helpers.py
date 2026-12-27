"""Shared test helpers for contract assertions and source fixtures."""

from __future__ import annotations

import csv
import io
import json
import math
from typing import Any

from engine import schema


def _assert_json_safe(value: Any, path: str = "root") -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, (int, float)):
        assert not isinstance(value, bool)
        assert math.isfinite(float(value)), f"non-finite number at {path}"
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), f"non-string key at {path}"
            _assert_json_safe(item, f"{path}.{key}")
        return
    raise AssertionError(f"non-JSON-safe value at {path}: {type(value).__name__}")


def assert_contract(result: dict) -> None:
    """Assert the full analyze() return contract."""
    assert isinstance(result, dict)
    assert set(result) == {"metrics", "chart", "rows", "note", "extra"}
    _assert_json_safe(result)
    json.dumps(result, allow_nan=False)

    metrics = result["metrics"]
    assert isinstance(metrics, list) and len(metrics) == 4
    for metric in metrics:
        assert set(metric) == {"label", "value", "unit", "detail"}
        assert isinstance(metric["label"], str) and metric["label"]
        assert isinstance(metric["unit"], str) and metric["unit"]
        assert isinstance(metric["detail"], str) and metric["detail"]
        value = metric["value"]
        assert value is None or (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
        if "coverage" in metric["label"].lower() and value is not None:
            assert 0.0 <= float(value) <= 100.0
    assert len({metric["label"] for metric in metrics}) == 4

    chart = result["chart"]
    assert set(chart) == {"title", "unit", "a", "b", "points"}
    for key in ("title", "unit", "a", "b"):
        assert isinstance(chart[key], str) and chart[key]
    assert chart["a"] != chart["b"]
    points = chart["points"]
    assert isinstance(points, list)
    assert len(points) == 0 or 12 <= len(points) <= 500
    x_values = []
    for point in points:
        assert isinstance(point, dict)
        assert {"x", "a", "b"} <= set(point) <= {"x", "a", "b", "lo", "hi"}
        assert isinstance(point["x"], str) and point["x"]
        x_values.append(point["x"])
        for key in ("a", "b"):
            assert point[key] is None or (
                isinstance(point[key], (int, float))
                and not isinstance(point[key], bool)
                and math.isfinite(float(point[key]))
            )
        if "lo" in point or "hi" in point:
            assert "lo" in point and "hi" in point
            assert point["b"] is not None
            assert float(point["lo"]) <= float(point["b"]) <= float(point["hi"])
            assert float(point["lo"]) >= 0.0
    assert len(x_values) == len(set(x_values))

    rows = result["rows"]
    assert isinstance(rows, list)
    if rows:
        first_keys = set(rows[0])
        for row in rows:
            assert isinstance(row, dict)
            assert set(row) == first_keys
            for value in row.values():
                assert value is None or isinstance(value, (str, bool, int, float))
                if isinstance(value, float):
                    assert math.isfinite(value)

    note = result["note"]
    assert isinstance(note, str) and note.strip()
    assert "<" not in note and ">" not in note
    assert isinstance(result["extra"], dict)


def minimal_source_rows(
    *,
    months: list[str] | None = None,
    skip: set[tuple[str, str, str, str]] | None = None,
    overrides: dict[tuple[str, str, str, str], int] | None = None,
) -> list[list[str]]:
    """Build valid source rows for ingestion unit tests (small fixture, not product data)."""
    months = months or ["2020-01"]
    skip = skip or set()
    overrides = overrides or {}
    rows: list[list[str]] = []
    for month in months:
        stamp = f"{month}-01T00:00:00.000"
        for line in schema.LINES:
            division = schema.LINE_DIVISIONS[line]
            for day_type in schema.DAY_TYPES:
                for category in schema.CATEGORIES:
                    key = (month, line, day_type, category)
                    if key in skip:
                        continue
                    delays = overrides.get(key, 1)
                    rows.append([stamp, division, line, day_type, category, str(delays)])
    return rows


def rows_to_csv_bytes(rows: list[list[str]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(schema.CSV_COLUMNS)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def minimal_csv_bytes(**kwargs: Any) -> bytes:
    return rows_to_csv_bytes(minimal_source_rows(**kwargs))
