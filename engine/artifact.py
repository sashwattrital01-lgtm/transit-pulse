"""Compact derived artifact serialization, loading and validation."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import struct
import zlib
from functools import lru_cache
from pathlib import Path

from . import schema
from .ingest import ParsedSource

ARTIFACT_SCHEMA_VERSION = 1
ESTIMATORS = {schema.ESTIMATOR_RIDGE, schema.ESTIMATOR_FALLBACK, schema.ESTIMATOR_NONE}


def canonical_json_bytes(document: dict) -> bytes:
    """Deterministic compact UTF-8 JSON bytes."""
    return json.dumps(
        document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def gzip_bytes(payload: bytes) -> bytes:
    """Deterministic gzip stream (mtime=0, fixed flags) for stable artifact hashes."""
    compressor = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    body = compressor.compress(payload) + compressor.flush()
    header = b"\x1f\x8b\x08\x00" + struct.pack("<I", 0) + b"\x02\xff"
    trailer = struct.pack("<II", zlib.crc32(payload) & 0xFFFFFFFF, len(payload) & 0xFFFFFFFF)
    return header + body + trailer


def serialize_artifact(document: dict) -> bytes:
    """Serialize a backtest document to deterministic gzip-compressed JSON."""
    return gzip_bytes(canonical_json_bytes(document))


def deserialize_artifact(payload: bytes) -> dict:
    """Decompress and parse an artifact payload."""
    text = gzip.decompress(payload).decode("utf-8")
    document = json.loads(text)
    if not isinstance(document, dict):
        raise ValueError("artifact root must be a JSON object")
    return document


def sha256_hex(payload: bytes) -> str:
    """SHA-256 hex digest."""
    return hashlib.sha256(payload).hexdigest()


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _nullable_number(value: object) -> bool:
    return value is None or _is_number(value)


def validate_artifact(doc: dict) -> None:
    """Validate the structural contract of a backtest artifact."""
    if not isinstance(doc, dict):
        raise ValueError("artifact must be a JSON object")
    if doc.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(f"unsupported artifact schema_version: {doc.get('schema_version')!r}")
    required = [
        "title",
        "snapshot",
        "source",
        "months",
        "lines",
        "line_divisions",
        "day_types",
        "categories",
        "model",
        "prediction_months",
        "forecast_month",
        "cells",
        "scopes",
    ]
    missing = [key for key in required if key not in doc]
    if missing:
        raise ValueError(f"artifact is missing keys: {missing}")

    months = doc["months"]
    if (
        not isinstance(months, list)
        or not months
        or months != [schema.month_label(index) for index in range(len(months))]
    ):
        raise ValueError("artifact months must be contiguous labels starting at 2020-01")
    if doc["lines"] != schema.LINES:
        raise ValueError("artifact lines do not match the supported schema")
    if doc["day_types"] != schema.DAY_TYPES:
        raise ValueError("artifact day_types do not match the supported schema")
    if doc["categories"] != schema.CATEGORIES:
        raise ValueError("artifact categories do not match the supported schema")
    if doc["line_divisions"] != schema.LINE_DIVISIONS:
        raise ValueError("artifact line_divisions do not match the supported schema")

    model = doc["model"]
    if not isinstance(model, dict):
        raise ValueError("artifact model must be an object")
    if model.get("name") != schema.MODEL_NAME:
        raise ValueError("unexpected model name in artifact")
    for key in ("alpha", "kappa", "interval_z"):
        if not _is_number(model.get(key)) or float(model[key]) <= 0:
            raise ValueError(f"artifact model.{key} must be a positive finite number")
    if not isinstance(model.get("min_train"), int) or model["min_train"] < 1:
        raise ValueError("artifact model.min_train must be a positive integer")

    prediction_months = doc["prediction_months"]
    if not isinstance(prediction_months, list) or not prediction_months:
        raise ValueError("artifact prediction_months must be a non-empty list")
    if prediction_months[-1] != schema.month_label(len(months)):
        raise ValueError("artifact must end with the next-month forecast after observed data")
    if doc["forecast_month"] != prediction_months[-1]:
        raise ValueError("artifact forecast_month does not match final prediction month")

    n_months = len(months)
    n_lines = len(schema.LINES)
    n_days = len(schema.DAY_TYPES)
    n_categories = len(schema.CATEGORIES)
    cells = doc["cells"]
    if not isinstance(cells, list) or not cells:
        raise ValueError("artifact cells must be a non-empty list")
    seen_cells: set[tuple[int, int, int, int]] = set()
    for cell in cells:
        if (
            not isinstance(cell, list)
            or len(cell) != 5
            or not all(isinstance(value, int) and not isinstance(value, bool) for value in cell)
        ):
            raise ValueError("artifact cell must be [month, line, day_type, category, delays] ints")
        m_idx, l_idx, d_idx, c_idx, delays = cell
        if not (0 <= m_idx < n_months and 0 <= l_idx < n_lines):
            raise ValueError("artifact cell month/line index out of range")
        if not (0 <= d_idx < n_days and 0 <= c_idx < n_categories) or delays < 0:
            raise ValueError("artifact cell day_type/category/delays out of range")
        key = (m_idx, l_idx, d_idx, c_idx)
        if key in seen_cells:
            raise ValueError("artifact contains duplicate cell keys")
        seen_cells.add(key)

    scopes = doc["scopes"]
    if not isinstance(scopes, dict) or not scopes:
        raise ValueError("artifact scopes must be a non-empty object")
    allowed_lines = set(schema.SCOPE_LINE_OPTIONS)
    allowed_categories = set(schema.SCOPE_CATEGORY_OPTIONS)
    allowed_periods = set(schema.SCOPE_PERIOD_OPTIONS)
    n_predictions = len(prediction_months)
    for key, payload in scopes.items():
        try:
            line, category, period = schema.scope_key_parts(key)
        except ValueError as exc:
            raise ValueError(f"invalid scope key {key!r}") from exc
        if line not in allowed_lines or category not in allowed_categories:
            raise ValueError(f"scope key {key!r} has unknown line/category")
        if period not in allowed_periods:
            raise ValueError(f"scope key {key!r} has unknown period")
        if not isinstance(payload, dict) or not isinstance(payload.get("predictions"), list):
            raise ValueError(f"scope {key!r} must contain a predictions list")
        predictions = payload["predictions"]
        if len(predictions) != n_predictions:
            raise ValueError(
                f"scope {key!r} has {len(predictions)} predictions, expected {n_predictions}"
            )
        for entry in predictions:
            if not isinstance(entry, list) or len(entry) != 5:
                raise ValueError(
                    f"scope {key!r} prediction must be [pred, lo, hi, naive, estimator]"
                )
            pred, lower, upper, naive, estimator = entry
            if estimator not in ESTIMATORS:
                raise ValueError(f"scope {key!r} has unknown estimator {estimator!r}")
            if not all(_nullable_number(value) for value in (pred, lower, upper, naive)):
                raise ValueError(f"scope {key!r} has non-finite or non-numeric prediction")
            if estimator == schema.ESTIMATOR_RIDGE:
                if pred is None or lower is None or upper is None or naive is None:
                    raise ValueError(f"scope {key!r} ridge prediction is missing required numbers")
                if not (float(lower) <= float(pred) <= float(upper)):
                    raise ValueError(f"scope {key!r} ridge interval does not bracket prediction")
            elif estimator == schema.ESTIMATOR_FALLBACK:
                if pred is None or naive is None or lower is not None or upper is not None:
                    raise ValueError(f"scope {key!r} fallback prediction has invalid shape")
            elif any(value is not None for value in (pred, lower, upper, naive)):
                raise ValueError(f"scope {key!r} none-estimator prediction must be null")


@lru_cache(maxsize=1)
def load_artifact(path: str | None = None) -> dict:
    """Load, validate and cache the checked-in derived backtest artifact."""
    artifact_path = Path(path) if path else schema.ARTIFACT_PATH
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"backtest artifact not found at {artifact_path}; "
            "run `uv run python -m engine.build` to rebuild it"
        )
    payload = artifact_path.read_bytes()
    doc = deserialize_artifact(payload)
    validate_artifact(doc)
    return doc


def clear_cache() -> None:
    """Clear the artifact cache (used by tests after temporary rebuilds)."""
    load_artifact.cache_clear()


def dataset_from_artifact(doc: dict) -> ParsedSource:
    """Reconstruct the cell-table dataset from a validated artifact."""
    cells = [tuple(int(value) for value in cell) for cell in doc["cells"]]
    total_delays = sum(cell[4] for cell in cells)
    zero_rows = sum(1 for cell in cells if cell[4] == 0)
    return ParsedSource(
        cells=cells,
        months=list(doc["months"]),
        lines=list(doc["lines"]),
        day_types=list(doc["day_types"]),
        categories=list(doc["categories"]),
        divisions=list(schema.DIVISIONS),
        line_divisions=dict(doc["line_divisions"]),
        total_delays=total_delays,
        zero_rows=zero_rows,
        row_count=len(cells),
        raw_sha256=str(doc["source"].get("raw_sha256", "")),
    )


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write bytes atomically through a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    temp_path.write_bytes(payload)
    os.replace(temp_path, path)
