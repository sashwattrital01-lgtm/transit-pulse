"""Deterministic walk-forward backtest document builder."""

from __future__ import annotations

from . import schema
from .artifact import ARTIFACT_SCHEMA_VERSION
from .ingest import ParsedSource
from .model import (
    precompute_feature_rows,
    predict_target,
    round2,
)
from .series import ScopeSeries, aggregate_scope, scope_indices


def snapshot_text(dataset: ParsedSource) -> str:
    """Human-readable snapshot provenance derived from the parsed dataset."""
    return (
        f"Snapshot: {dataset.row_count:,} reported cells, {dataset.total_delays:,} delayed trains, "
        f"monthly span {dataset.months[0]} to {dataset.months[-1]} "
        f"({len(dataset.months)} months), from the {schema.SOURCE_TYPE} of Socrata dataset "
        f"{schema.DATASET_ID} (source rows updated {schema.SOURCE_SNAPSHOT_DATE} UTC)."
    )


def build_scope_series(dataset: ParsedSource) -> dict[str, ScopeSeries]:
    """Aggregate cells into every non-empty catalog scope."""
    n_months = len(dataset.months)
    series_map: dict[str, ScopeSeries] = {}
    for line in schema.SCOPE_LINE_OPTIONS:
        for category in schema.SCOPE_CATEGORY_OPTIONS:
            for period in schema.SCOPE_PERIOD_OPTIONS:
                line_indices, day_indices, category_indices = scope_indices(line, category, period)
                series = aggregate_scope(
                    dataset.cells,
                    n_months,
                    line_indices,
                    day_indices,
                    category_indices,
                )
                if sum(series.cells) == 0:
                    continue
                key = schema.scope_key(line, category, period)
                series_map[key] = series
    return series_map


def prediction_target_indices(n_months: int) -> list[int]:
    """Target indices from 2024-01 through the month after the last observed month."""
    holdout_start = schema.month_index(schema.HOLDOUT_START_MONTH)
    if n_months < holdout_start + schema.MIN_WINDOW_MONTHS:
        raise ValueError(
            "source snapshot is too short for a 12-month holdout window starting "
            f"{schema.HOLDOUT_START_MONTH}"
        )
    return list(range(holdout_start, n_months + 1))


def build_predictions(
    series: ScopeSeries,
    target_indices: list[int],
    *,
    alpha: float,
    kappa: float = schema.MODEL_KAPPA,
    z_value: float = schema.MODEL_INTERVAL_Z,
    min_train: int = schema.MODEL_MIN_TRAIN,
) -> list[list]:
    """Precompute walk-forward predictions for one scope and all target months."""
    features = precompute_feature_rows(series, schema.FEATURE_START_MONTH_INDEX)
    predictions: list[list] = []
    for target_idx in target_indices:
        entry = predict_target(
            series,
            target_idx,
            alpha=alpha,
            kappa=kappa,
            z_value=z_value,
            min_train=min_train,
            precomputed_features=features,
        )
        predictions.append(entry)
    return predictions


def build_backtest_document(
    dataset: ParsedSource,
    *,
    alpha: float,
    kappa: float = schema.MODEL_KAPPA,
    z_value: float = schema.MODEL_INTERVAL_Z,
    min_train: int = schema.MODEL_MIN_TRAIN,
    series_map: dict[str, ScopeSeries] | None = None,
) -> dict:
    """Build the complete compact derived document for all scopes."""
    n_months = len(dataset.months)
    targets = prediction_target_indices(n_months)
    prediction_months = [schema.month_label(index) for index in targets]
    if series_map is None:
        series_map = build_scope_series(dataset)
    scopes: dict[str, dict] = {}
    for key in sorted(series_map):
        scopes[key] = {
            "predictions": build_predictions(
                series_map[key],
                targets,
                alpha=alpha,
                kappa=kappa,
                z_value=z_value,
                min_train=min_train,
            )
        }

    cells = [
        [int(month_idx), int(line_idx), int(day_idx), int(cat_idx), int(delays)]
        for month_idx, line_idx, day_idx, cat_idx, delays in sorted(
            dataset.cells, key=lambda item: (item[0], item[1], item[2], item[3])
        )
    ]
    source = {
        "dataset_id": schema.DATASET_ID,
        "name": schema.SOURCE_NAME,
        "publisher": schema.SOURCE_ATTRIBUTION,
        "source_url": schema.SOURCE_CSV_URL,
        "page_url": schema.SOURCE_PAGE_URL,
        "metadata_url": schema.SOURCE_METADATA_URL,
        "source_type": schema.SOURCE_TYPE,
        "attribution": schema.SOURCE_ATTRIBUTION,
        "license": schema.SOURCE_LICENSE,
        "rows_updated_at": schema.SOURCE_ROWS_UPDATED_AT,
        "snapshot_date": schema.SOURCE_SNAPSHOT_DATE,
        "raw_sha256": dataset.raw_sha256,
        "raw_rows": int(dataset.row_count),
        "raw_bytes": None,
        "total_delays": int(dataset.total_delays),
        "zero_delay_rows": int(dataset.zero_rows),
    }
    model = {
        "name": schema.MODEL_NAME,
        "alpha": float(alpha),
        "kappa": float(kappa),
        "interval_z": float(z_value),
        "min_train": int(min_train),
        "feature_names": list(schema.FEATURE_NAMES),
        "share_categories": list(schema.SHARE_CATEGORIES),
        "share_reference_category": schema.CATEGORIES[0],
        "validation_months": [schema.VALIDATION_MONTHS[0], schema.VALIDATION_MONTHS[-1]],
        "validation_panel": [
            schema.scope_key(line, category, period)
            for line, category, period in schema.VALIDATION_PANEL
        ],
        "feature_start_month": schema.month_label(schema.FEATURE_START_MONTH_INDEX),
    }
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "title": schema.TITLE,
        "snapshot": snapshot_text(dataset),
        "source": source,
        "months": list(dataset.months),
        "lines": list(dataset.lines),
        "line_divisions": dict(dataset.line_divisions),
        "day_types": list(dataset.day_types),
        "day_type_labels": dict(schema.DAY_TYPE_LABELS),
        "categories": list(dataset.categories),
        "model": model,
        "prediction_months": prediction_months,
        "forecast_month": prediction_months[-1],
        "cells": cells,
        "scopes": scopes,
    }


def rounded(value: float | None) -> float | None:
    """Round optional numeric value for summaries."""
    return None if value is None else round2(value)
