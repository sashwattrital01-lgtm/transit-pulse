"""Catalog and analysis contract for the shared service."""

from __future__ import annotations

import math
from typing import Any

from . import schema
from .artifact import load_artifact
from .model import round2
from .series import aggregate_scope, scope_indices


def catalog_from_artifact(doc: dict) -> dict:
    """Build the catalog payload from artifact metadata and fixed control definitions."""
    months = doc["months"]
    n_months = len(months)
    holdout_start = schema.month_index(schema.HOLDOUT_START_MONTH)
    start_min_label = schema.HOLDOUT_START_MONTH
    start_max_label = schema.month_label(n_months - schema.MIN_WINDOW_MONTHS)
    end_min_label = schema.month_label(holdout_start + schema.MIN_WINDOW_MONTHS - 1)
    end_max_label = months[-1]

    controls = [
        {
            "key": "line",
            "label": "Subway line",
            "type": "select",
            "default": schema.DEFAULT_LINE,
            "options": [
                {"value": schema.LINE_ALL, "label": "All lines"},
                *[{"value": line, "label": schema.LINE_LABELS[line]} for line in doc["lines"]],
            ],
        },
        {
            "key": "category",
            "label": "Delay category",
            "type": "select",
            "default": schema.DEFAULT_CATEGORY,
            "options": [
                {"value": schema.CATEGORY_ALL, "label": "All categories"},
                *[{"value": category, "label": category} for category in doc["categories"]],
            ],
        },
        {
            "key": "period",
            "label": "Service period",
            "type": "select",
            "default": schema.DEFAULT_PERIOD,
            "options": [
                {"value": "1", "label": schema.DAY_TYPE_LABELS["1"]},
                {"value": "2", "label": schema.DAY_TYPE_LABELS["2"]},
                {"value": "all", "label": schema.PERIOD_LABELS["all"]},
            ],
        },
        {
            "key": "threshold",
            "label": "Alert threshold",
            "type": "range",
            "min": schema.THRESHOLD_MIN,
            "max": schema.THRESHOLD_MAX,
            "step": schema.THRESHOLD_STEP,
            "default": schema.THRESHOLD_DEFAULT,
            "unit": "delayed trains/month",
        },
        {
            "key": "start",
            "label": "Backtest start month",
            "type": "date",
            "min": schema.label_to_date(start_min_label),
            "max": schema.label_to_date(start_max_label),
            "default": schema.label_to_date(start_min_label),
        },
        {
            "key": "end",
            "label": "Backtest end month",
            "type": "date",
            "min": schema.label_to_date(end_min_label),
            "max": schema.label_to_date(end_max_label),
            "default": schema.label_to_date(end_max_label),
        },
    ]
    model = doc["model"]
    methods = [
        *schema.MODEL_METHODS,
        (
            f"Model configuration: Ridge alpha={float(model['alpha']):g} (selected on "
            f"{model['validation_months'][0]} to {model['validation_months'][1]} validation "
            f"months), log-normal variance shift kappa={float(model['kappa']):g}, "
            f"95% interval z={float(model['interval_z']):g}, minimum {model['min_train']} "
            "training rows before the explicit seasonal-naive fallback."
        ),
    ]
    source = doc["source"]
    return {
        "title": schema.TITLE,
        "description": (
            "Forecast next-month MTA subway delayed-train counts by line, delay category and "
            "service period with a walk-forward Ridge count model, seasonal naive baseline, "
            "95% intervals and configurable missed-alert threshold. Counts delays only; "
            "never invents trip times."
        ),
        "source": f"NY Open Data - {schema.SOURCE_NAME} (Socrata {schema.DATASET_ID})",
        "source_url": source["source_url"],
        "snapshot": doc["snapshot"],
        "methods": methods,
        "controls": controls,
    }


def _controls_by_key(doc: dict) -> dict[str, dict]:
    return {control["key"]: control for control in catalog_from_artifact(doc)["controls"]}


def _number_text(value: float) -> str:
    if float(value).is_integer():
        return f"{value:,.0f}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _normalize_params(doc: dict, params: Any) -> dict:
    """Merge defaults and validate all control values and cross-field combinations."""
    controls = _controls_by_key(doc)
    if params is None:
        supplied: dict = {}
    elif isinstance(params, dict):
        supplied = params
    else:
        raise ValueError("params must be a dict of control values")
    unknown = sorted(set(supplied) - set(controls))
    if unknown:
        raise ValueError(f"unknown parameter(s) {unknown}; allowed controls are {sorted(controls)}")

    normalized: dict[str, Any] = {}
    for key in schema.CONTROL_KEYS:
        control = controls[key]
        value = supplied[key] if key in supplied else control["default"]
        if control["type"] == "select":
            allowed = [option["value"] for option in control["options"]]
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(f"{key} must be one of {allowed}; got {value!r}")
            normalized[key] = value
        elif control["type"] == "range":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a finite number; got {value!r}")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"{key} must be a finite number; got {value!r}")
            if numeric < float(control["min"]) or numeric > float(control["max"]):
                raise ValueError(
                    f"{key} must be between {control['min']} and {control['max']}; got {value!r}"
                )
            normalized[key] = numeric
        elif control["type"] == "date":
            parsed = schema.parse_iso_date(value, key)
            label = schema.date_to_month_label(parsed)
            low = schema.month_index(control["min"][:7])
            high = schema.month_index(control["max"][:7])
            index = schema.month_index(label)
            if not low <= index <= high:
                raise ValueError(
                    f"{key} must fall between {control['min']} and {control['max']}; got {value!r}"
                )
            normalized[f"{key}_label"] = label
            normalized[f"{key}_idx"] = index
        else:  # pragma: no cover - defensive
            raise ValueError(f"unsupported control type for {key!r}")

    start_idx = normalized["start_idx"]
    end_idx = normalized["end_idx"]
    span = end_idx - start_idx + 1
    if span < schema.MIN_WINDOW_MONTHS:
        raise ValueError(
            "date window must cover at least "
            f"{schema.MIN_WINDOW_MONTHS} months and start must not be after end "
            f"(got {normalized['start_label']} to {normalized['end_label']}, {span} month(s))"
        )
    observed_last_idx = len(doc["months"]) - 1
    if end_idx > observed_last_idx:
        raise ValueError(f"end must not be after the last observed month {doc['months'][-1]}")
    return normalized


def _scope_meta(normalized: dict) -> dict:
    line = normalized["line"]
    category = normalized["category"]
    period = normalized["period"]
    periods_included = list(schema.DAY_TYPES) if period == schema.PERIOD_ALL else [period]
    return {
        "line": line,
        "line_label": schema.line_label(line),
        "category": category,
        "category_label": schema.category_label(category),
        "period": period,
        "period_label": schema.period_label(period),
        "periods_included": [schema.DAY_TYPE_LABELS.get(item, item) for item in periods_included],
    }


def _model_meta(doc: dict) -> dict:
    model = doc["model"]
    return {
        "name": model["name"],
        "alpha": float(model["alpha"]),
        "kappa": float(model["kappa"]),
        "interval_z": float(model["interval_z"]),
        "min_train": int(model["min_train"]),
        "validation_months": list(model["validation_months"]),
    }


def _threshold_value(value: float) -> int | float:
    return int(value) if float(value).is_integer() else float(value)


def _empty_result(doc: dict, normalized: dict, reason_code: str, reason: str) -> dict:
    scope = _scope_meta(normalized)
    start_label = normalized["start_label"]
    end_label = normalized["end_label"]
    span = normalized["end_idx"] - normalized["start_idx"] + 1
    line_text = f"{scope['line_label']} {scope['period_label']} {scope['category_label']}"
    title = (
        f"{scope['line_label']} - {scope['period_label']} - {scope['category_label']}: "
        "measured vs forecast delayed trains per month"
    )
    metrics = [
        {
            "label": "Forecast MAE (Ridge model)",
            "value": None,
            "unit": "delayed trains/month",
            "detail": f"Undefined: {reason}",
        },
        {
            "label": "Seasonal naive MAE",
            "value": None,
            "unit": "delayed trains/month",
            "detail": f"Undefined: {reason}",
        },
        {
            "label": "95% interval coverage",
            "value": None,
            "unit": "%",
            "detail": f"Undefined: {reason}",
        },
        {
            "label": "Missed alerts",
            "value": None,
            "unit": "months",
            "detail": f"Undefined at threshold {_number_text(normalized['threshold'])}: {reason}",
        },
    ]
    return {
        "metrics": metrics,
        "chart": {
            "title": title,
            "unit": "delayed trains/month",
            "a": "Measured",
            "b": "Forecast",
            "points": [],
        },
        "rows": [],
        "note": reason,
        "extra": {
            "scope": scope,
            "threshold": _threshold_value(normalized["threshold"]),
            "window": {"start": start_label, "end": end_label, "months": span},
            "forecast": None,
            "evaluation": {
                "window_months": span,
                "scored_months": 0,
                "missing_months": None,
                "unpredicted_months": None,
                "fallback_months": None,
                "interval_scored_months": 0,
                "covered_months": 0,
                "alert_months_measured": None,
                "caught_alerts": None,
                "missed_alerts": None,
                "false_alarms": None,
                "naive_missed_alerts": None,
                "mae_model": None,
                "mae_naive": None,
                "coverage_pct": None,
                "mean_interval_width": None,
            },
            "model": _model_meta(doc),
            "coverage": {
                "reported_cells_window": 0,
                "expected_cells_window": 0,
                "full_series_reported_cells": 0,
                "full_series_expected_cells": 0,
            },
            "empty": True,
            "empty_reason": reason_code,
            "scope_text": line_text,
        },
    }


def _comparison_text(percent_difference: float) -> str:
    if abs(percent_difference) < 0.05:
        return "equal (0.0% difference)"
    direction = "lower" if percent_difference < 0 else "higher"
    return f"{abs(percent_difference):.1f}% {direction}"


def _compute_metrics(
    scored: list[dict],
    threshold: float,
    min_train: int,
) -> tuple[list[dict], dict]:
    scored_count = len(scored)
    threshold_text = _number_text(threshold)
    if scored_count == 0:
        undefined = "no measured month in the window has a usable forecast"
        metrics = [
            {
                "label": "Forecast MAE (Ridge model)",
                "value": None,
                "unit": "delayed trains/month",
                "detail": f"Undefined: {undefined}.",
            },
            {
                "label": "Seasonal naive MAE",
                "value": None,
                "unit": "delayed trains/month",
                "detail": f"Undefined: {undefined}.",
            },
            {
                "label": "95% interval coverage",
                "value": None,
                "unit": "%",
                "detail": f"Undefined: {undefined}.",
            },
            {
                "label": "Missed alerts",
                "value": None,
                "unit": "months",
                "detail": (
                    f"Undefined: {undefined} at the {threshold_text} "
                    "delayed-trains/month threshold."
                ),
            },
        ]
        summary = {
            "scored_months": 0,
            "fallback_months": 0,
            "interval_scored_months": 0,
            "covered_months": 0,
            "alert_months_measured": None,
            "caught_alerts": None,
            "missed_alerts": None,
            "false_alarms": None,
            "naive_missed_alerts": None,
            "mae_model": None,
            "mae_naive": None,
            "coverage_pct": None,
            "mean_interval_width": None,
        }
        return metrics, summary

    mae_model = round2(
        sum(abs(float(row["measured"]) - float(row["predicted"])) for row in scored) / scored_count
    )
    mae_naive = round2(
        sum(abs(float(row["measured"]) - float(row["naive"])) for row in scored) / scored_count
    )
    fallback_count = sum(1 for row in scored if row["estimator"] == schema.ESTIMATOR_FALLBACK)
    pct_difference = 0.0 if mae_naive == 0 else 100.0 * (mae_model - mae_naive) / mae_naive
    comparison = _comparison_text(pct_difference)
    fallback_note = (
        f" Includes {fallback_count} seasonal-naive fallback month(s) with fewer than "
        f"{min_train} training rows."
        if fallback_count
        else ""
    )

    interval_rows = [row for row in scored if row["lower"] is not None and row["upper"] is not None]
    interval_scored = len(interval_rows)
    covered = sum(
        1
        for row in interval_rows
        if float(row["lower"]) <= float(row["measured"]) <= float(row["upper"])
    )
    coverage_pct = round(100.0 * covered / interval_scored, 2) if interval_scored else None
    mean_width = (
        round2(
            sum(float(row["upper"]) - float(row["lower"]) for row in interval_rows)
            / interval_scored
        )
        if interval_scored
        else None
    )

    alert_months = sum(1 for row in scored if float(row["measured"]) >= threshold)
    caught = sum(
        1
        for row in scored
        if float(row["measured"]) >= threshold and float(row["predicted"]) >= threshold
    )
    missed = alert_months - caught
    false_alarms = sum(
        1
        for row in scored
        if float(row["measured"]) < threshold and float(row["predicted"]) >= threshold
    )
    naive_missed = sum(
        1
        for row in scored
        if float(row["measured"]) >= threshold and float(row["naive"]) < threshold
    )

    if interval_scored:
        coverage_detail = (
            f"{covered} of {interval_scored} interval-scored month(s) inside the 95% band "
            f"({coverage_pct:.2f}% vs 95% nominal); mean width "
            f"{mean_width:,.2f} delayed trains/month."
        )
        if interval_scored < scored_count:
            coverage_detail += f" {scored_count - interval_scored} fallback month(s) excluded."
    else:
        coverage_detail = (
            f"Undefined: all {scored_count} scored month(s) used seasonal-naive fallback "
            "without prediction intervals."
        )

    if alert_months == 0:
        missed_detail = (
            f"Threshold {threshold_text} delayed trains/month: no scored month reached the "
            f"threshold; model issued {false_alarms} false alarm(s); seasonal naive missed 0."
        )
    else:
        missed_detail = (
            f"Threshold {threshold_text} delayed trains/month: model caught {caught} of "
            f"{alert_months} measured alert month(s), missed {missed}, false alarms "
            f"{false_alarms}; seasonal naive missed {naive_missed} of {alert_months}."
        )

    metrics = [
        {
            "label": "Forecast MAE (Ridge model)",
            "value": mae_model,
            "unit": "delayed trains/month",
            "detail": (
                f"Seasonal naive MAE {mae_naive:,.2f}; model is {comparison} across "
                f"{scored_count} scored month(s).{fallback_note}"
            ),
        },
        {
            "label": "Seasonal naive MAE",
            "value": mae_naive,
            "unit": "delayed trains/month",
            "detail": (
                "Baseline repeats the same month one year earlier (searching earlier observed "
                "same-month lags, else the latest prior observation). "
                f"Model MAE {mae_model:,.2f}; model is {comparison} across "
                f"{scored_count} scored month(s)."
            ),
        },
        {
            "label": "95% interval coverage",
            "value": coverage_pct,
            "unit": "%",
            "detail": coverage_detail,
        },
        {
            "label": "Missed alerts",
            "value": missed,
            "unit": "months",
            "detail": missed_detail,
        },
    ]
    summary = {
        "scored_months": scored_count,
        "fallback_months": fallback_count,
        "interval_scored_months": interval_scored,
        "covered_months": covered,
        "alert_months_measured": alert_months,
        "caught_alerts": caught,
        "missed_alerts": missed,
        "false_alarms": false_alarms,
        "naive_missed_alerts": naive_missed,
        "mae_model": mae_model,
        "mae_naive": mae_naive,
        "coverage_pct": coverage_pct,
        "mean_interval_width": mean_width,
    }
    return metrics, summary


def analyze_with_artifact(doc: dict, params: dict | None = None) -> dict:
    """Run the full analysis contract against a validated artifact document."""
    normalized = _normalize_params(doc, params)
    line = normalized["line"]
    category = normalized["category"]
    period = normalized["period"]
    threshold = float(normalized["threshold"])
    start_idx = normalized["start_idx"]
    end_idx = normalized["end_idx"]
    start_label = normalized["start_label"]
    end_label = normalized["end_label"]
    span = end_idx - start_idx + 1
    key = schema.scope_key(line, category, period)
    scope = _scope_meta(normalized)
    model_meta = _model_meta(doc)
    title = (
        f"{scope['line_label']} - {scope['period_label']} - {scope['category_label']}: "
        "measured vs forecast delayed trains per month"
    )

    if key not in doc["scopes"]:
        reason = (
            f"No reported {scope['line_label']} {scope['period_label']} "
            f"{scope['category_label']} delayed-train cells exist in the "
            f"{doc['months'][0]} to {doc['months'][-1]} source snapshot; this scope is a "
            "supported empty result rather than zero delays. Units: delayed trains per month."
        )
        return _empty_result(doc, normalized, "scope_no_observations", reason)

    months = doc["months"]
    n_months = len(months)
    line_indices, day_indices, category_indices = scope_indices(
        line,
        category,
        period,
        lines=doc["lines"],
        day_types=doc["day_types"],
        categories=doc["categories"],
    )
    series = aggregate_scope(
        doc["cells"],
        n_months,
        line_indices,
        day_indices,
        category_indices,
        n_categories=len(doc["categories"]),
    )
    prediction_months = doc["prediction_months"]
    prediction_start_idx = schema.month_index(prediction_months[0])
    prediction_entries = doc["scopes"][key]["predictions"]

    points: list[dict] = []
    rows: list[dict] = []
    scored: list[dict] = []
    window_missing = 0
    window_unpredicted = 0
    window_reported_cells = 0
    forecast_idx = end_idx + 1
    forecast_label = schema.month_label(forecast_idx)

    for target_idx in range(start_idx, forecast_idx + 1):
        label = schema.month_label(target_idx)
        kind = "next-month forecast" if target_idx == forecast_idx else "backtest"
        entry = prediction_entries[target_idx - prediction_start_idx]
        predicted, lower, upper, naive, estimator = entry
        observed = target_idx < n_months
        measured = series.values[target_idx] if observed else None
        reported_cells = series.cells[target_idx] if observed else 0
        coverage_pct = (
            round(100.0 * reported_cells / series.expected, 1)
            if observed and series.expected > 0
            else None
        )
        if kind == "backtest":
            window_reported_cells += reported_cells
            if measured is None:
                window_missing += 1
            elif predicted is None:
                window_unpredicted += 1

        point: dict[str, Any] = {"x": label, "a": measured, "b": predicted}
        if lower is not None and upper is not None:
            point["lo"] = lower
            point["hi"] = upper
        points.append(point)

        if kind == "next-month forecast" and measured is None:
            action = "forecast only"
            outcome = "pending forecast"
        elif measured is None:
            action = "no observation"
            outcome = "not reported"
        elif predicted is None:
            action = "no forecast"
            outcome = "above threshold" if measured >= threshold else "below threshold"
        elif measured >= threshold:
            outcome = "above threshold"
            action = "alert confirmed" if predicted >= threshold else "missed alert"
        else:
            outcome = "below threshold"
            action = "false alarm" if predicted >= threshold else "no alert"

        error = (
            round2(float(measured) - float(predicted))
            if measured is not None and predicted is not None
            else None
        )
        rows.append(
            {
                "month": label,
                "kind": kind,
                "measured_delays": measured,
                "predicted_delays": predicted,
                "naive_delays": naive,
                "interval_low_delays": lower,
                "interval_high_delays": upper,
                "error_delays": error,
                "reported_cells": reported_cells,
                "expected_cells": series.expected,
                "coverage_pct": coverage_pct,
                "estimator": estimator,
                "action": action,
                "outcome": outcome,
            }
        )
        if kind == "backtest" and measured is not None and predicted is not None:
            scored.append(
                {
                    "measured": measured,
                    "predicted": predicted,
                    "naive": naive,
                    "lower": lower,
                    "upper": upper,
                    "estimator": estimator,
                }
            )

    metrics, summary = _compute_metrics(scored, threshold, int(doc["model"]["min_train"]))
    forecast_row = rows[-1]
    forecast_measured = forecast_row["measured_delays"]
    forecast_observed = forecast_measured is not None

    note_parts: list[str] = []
    if summary["scored_months"] == 0:
        note_parts.append(
            f"No reported cells exist for this scope in {start_label} to {end_label}, so "
            "measured values are gaps (not zero) and accuracy metrics are undefined."
        )
    else:
        note_parts.append(
            "Units: delayed trains per month (counts, not trips or minutes). "
            f"{summary['scored_months']} of {span} window months scored; {window_missing} "
            "without reported cells and "
            f"{window_unpredicted} without a usable forecast are excluded from MAE and alerts."
        )
    note_parts.append(
        f"Final point {forecast_label} is the next-month forecast from data through "
        f"{end_label}"
        + (
            " and is already observed in this snapshot."
            if forecast_observed
            else " (not yet observed)."
        )
    )
    if summary["fallback_months"]:
        note_parts.append(
            f"{summary['fallback_months']} sparse-history month(s) use seasonal-naive fallback "
            "without intervals."
        )
    note = " ".join(note_parts)

    extra = {
        "scope": scope,
        "threshold": _threshold_value(threshold),
        "window": {"start": start_label, "end": end_label, "months": span},
        "forecast": {
            "month": forecast_label,
            "predicted_delays": forecast_row["predicted_delays"],
            "naive_delays": forecast_row["naive_delays"],
            "interval_low_delays": forecast_row["interval_low_delays"],
            "interval_high_delays": forecast_row["interval_high_delays"],
            "measured_delays": forecast_measured,
            "estimator": forecast_row["estimator"],
            "status": "observed after forecast origin" if forecast_observed else "pending",
        },
        "evaluation": {
            "window_months": span,
            "scored_months": summary["scored_months"],
            "missing_months": window_missing,
            "unpredicted_months": window_unpredicted,
            "fallback_months": summary["fallback_months"],
            "interval_scored_months": summary["interval_scored_months"],
            "covered_months": summary["covered_months"],
            "alert_months_measured": summary["alert_months_measured"],
            "caught_alerts": summary["caught_alerts"],
            "missed_alerts": summary["missed_alerts"],
            "false_alarms": summary["false_alarms"],
            "naive_missed_alerts": summary["naive_missed_alerts"],
            "mae_model": summary["mae_model"],
            "mae_naive": summary["mae_naive"],
            "coverage_pct": summary["coverage_pct"],
            "mean_interval_width": summary["mean_interval_width"],
        },
        "model": model_meta,
        "coverage": {
            "reported_cells_window": int(window_reported_cells),
            "expected_cells_window": int(series.expected * span),
            "full_series_reported_cells": int(sum(series.cells)),
            "full_series_expected_cells": int(series.expected * n_months),
        },
        "empty": False,
        "empty_reason": None,
        "scope_text": (f"{scope['line_label']} {scope['period_label']} {scope['category_label']}"),
    }
    return {
        "metrics": metrics,
        "chart": {
            "title": title,
            "unit": "delayed trains/month",
            "a": "Measured",
            "b": "Forecast",
            "points": points,
        },
        "rows": rows,
        "note": note,
        "extra": extra,
    }


def catalog() -> dict:
    """Return the catalog payload for the shared service."""
    return catalog_from_artifact(load_artifact())


def analyze(params: dict | None = None) -> dict:
    """Analyze one normalized control set using the precomputed backtest artifact."""
    return analyze_with_artifact(load_artifact(), params)
