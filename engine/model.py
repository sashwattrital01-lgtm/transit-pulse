"""Features, Ridge count model, seasonal naive baseline and prediction intervals."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from . import schema
from .series import ScopeSeries


def round2(value: float) -> float:
    """Round to two decimals and normalise negative zero."""
    result = round(float(value), 2)
    return 0.0 if result == 0 else result


def build_feature_vector(series: ScopeSeries, target_idx: int) -> list[float] | None:
    """Build the 12-feature vector for ``target_idx`` using months strictly before it.

    Every feature is computed only from indices ``j < target_idx``. ``target_idx`` may
    equal ``len(values)`` for the next-month forecast.
    """
    values = series.values
    n_months = len(values)
    upper = min(target_idx, n_months)
    if upper <= 0:
        return None

    last_idx: int | None = None
    for j in range(upper - 1, -1, -1):
        if values[j] is not None:
            last_idx = j
            break
    if last_idx is None:
        return None
    last_value = float(values[last_idx])  # type: ignore[arg-type]

    lag12_idx: int | None = None
    for j in range(min(target_idx - 12, upper - 1), -1, -1):
        if values[j] is not None:
            lag12_idx = j
            break
    lag12_value = float(values[lag12_idx]) if lag12_idx is not None else last_value

    prior3 = [values[j] for j in range(max(0, target_idx - 3), upper) if values[j] is not None]
    roll3 = float(sum(prior3) / len(prior3)) if prior3 else last_value
    prior12 = [values[j] for j in range(max(0, target_idx - 12), upper) if values[j] is not None]
    roll12 = float(sum(prior12) / len(prior12)) if prior12 else last_value

    angle = 2.0 * math.pi * (target_idx % 12) / 12.0
    sin_month = math.sin(angle)
    cos_month = math.cos(angle)

    share_source: int | None = None
    for j in range(upper - 1, -1, -1):
        if sum(series.category_matrix[j]) > 0:
            share_source = j
            break
    n_categories = len(series.category_matrix[0]) if series.category_matrix else 0
    shares = [0.0] * max(n_categories - 1, 0)
    if share_source is not None and n_categories > 0:
        total = float(sum(series.category_matrix[share_source]))
        if total > 0:
            shares = [
                float(series.category_matrix[share_source][category_idx]) / total
                for category_idx in range(1, n_categories)
            ]

    coverage = (
        float(series.cells[last_idx]) / float(series.expected) if series.expected > 0 else 0.0
    )
    vector = [
        last_value,
        lag12_value,
        roll3,
        roll12,
        sin_month,
        cos_month,
        *shares,
        coverage,
    ]
    if len(vector) != len(schema.FEATURE_NAMES):
        raise ValueError(
            f"feature vector length {len(vector)} does not match {len(schema.FEATURE_NAMES)}"
        )
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("non-finite feature value")
    return vector


def seasonal_naive(values: Sequence[int | None], target_idx: int) -> int | None:
    """Seasonal naive: same month one year earlier, else latest prior observation."""
    upper = min(target_idx, len(values))
    for j in range(min(target_idx - 12, upper - 1), -1, -1):
        if values[j] is not None:
            return int(values[j])  # type: ignore[arg-type]
    for j in range(upper - 1, -1, -1):
        if values[j] is not None:
            return int(values[j])  # type: ignore[arg-type]
    return None


def fit_ridge_predict(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    x_new: Sequence[float],
    *,
    alpha: float,
    kappa: float = schema.MODEL_KAPPA,
    z_value: float = schema.MODEL_INTERVAL_Z,
) -> dict:
    """Fit standardized Ridge on log1p targets and predict one new row.

    Returns the log-space point, log-normal mean adjustment, residual scale, prediction
    standard error, effective degrees of freedom and count-space prediction/interval.
    """
    X = np.asarray(features, dtype=np.float64)
    z = np.asarray(targets, dtype=np.float64)
    x = np.asarray(x_new, dtype=np.float64)
    if X.ndim != 2 or z.ndim != 1 or x.ndim != 1 or X.shape[0] != z.shape[0]:
        raise ValueError("training features/targets/new row shapes are inconsistent")
    if X.shape[0] < 1 or X.shape[1] != x.shape[0]:
        raise ValueError("training set is empty or feature dimension differs")
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("alpha must be a positive finite number")
    n, p = X.shape
    feature_mean = X.mean(axis=0)
    feature_std = X.std(axis=0)
    feature_std = np.where(feature_std > 1e-12, feature_std, 1.0)
    Z = (X - feature_mean) / feature_std
    z_new = (x - feature_mean) / feature_std

    design = np.empty((n, p + 1), dtype=np.float64)
    design[:, 0] = 1.0
    design[:, 1:] = Z
    query = np.empty(p + 1, dtype=np.float64)
    query[0] = 1.0
    query[1:] = z_new

    penalty = np.eye(p + 1, dtype=np.float64) * float(alpha)
    penalty[0, 0] = 0.0
    gram = design.T @ design
    system = gram + penalty
    inverse = np.linalg.inv(system)
    beta = inverse @ (design.T @ z)
    residual = z - design @ beta
    dof = float(np.trace(inverse @ gram))
    sigma2 = float(residual @ residual) / max(float(n) - dof, 1.0)
    leverage = float(query @ inverse @ query)
    se = math.sqrt(max(sigma2 * (1.0 + leverage), 0.0))

    log_mu = float(query @ beta) + float(kappa) * se * se
    prediction = math.expm1(log_mu)
    lower = math.expm1(log_mu - float(z_value) * se)
    upper = math.expm1(log_mu + float(z_value) * se)
    values = (prediction, lower, upper, se, log_mu)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("non-finite model output")
    prediction = max(0.0, prediction)
    lower = max(0.0, min(lower, prediction))
    upper = max(upper, prediction)
    return {
        "prediction": prediction,
        "lower": lower,
        "upper": upper,
        "se": se,
        "log_mu": log_mu,
        "sigma2": sigma2,
        "dof": dof,
        "n_train": int(n),
        "alpha": float(alpha),
    }


def _feature_lookup(
    series: ScopeSeries,
    max_target_idx: int,
    feature_start: int,
    precomputed: Mapping[int, list[float] | None] | None,
) -> dict[int, list[float] | None]:
    if precomputed is not None:
        return dict(precomputed)
    return {
        r: build_feature_vector(series, r)
        for r in range(feature_start, min(max_target_idx, len(series.values)))
    }


def predict_target(
    series: ScopeSeries,
    target_idx: int,
    *,
    alpha: float,
    kappa: float = schema.MODEL_KAPPA,
    z_value: float = schema.MODEL_INTERVAL_Z,
    min_train: int = schema.MODEL_MIN_TRAIN,
    feature_start: int = schema.FEATURE_START_MONTH_INDEX,
    precomputed_features: Mapping[int, list[float] | None] | None = None,
) -> list:
    """Predict one target month as ``[pred, lo, hi, naive, estimator]``.

    Training rows are ``r`` with ``feature_start <= r < target_idx`` whose measured
    target is present. Ridge is used only with at least ``min_train`` rows; otherwise
    the seasonal naive value is used as an explicit fallback with no interval, or the
    prediction is ``None`` when no prior observation exists.
    """
    values = series.values
    naive_value = seasonal_naive(values, target_idx)
    features = _feature_lookup(series, target_idx, feature_start, precomputed_features)
    x_new = features.get(target_idx)
    if x_new is None:
        x_new = build_feature_vector(series, target_idx)

    train_rows: list[list[float]] = []
    train_targets: list[float] = []
    upper = min(target_idx, len(values))
    for r in range(feature_start, upper):
        if values[r] is None:
            continue
        vector = features.get(r)
        if vector is None:
            continue
        train_rows.append(vector)
        train_targets.append(math.log1p(float(values[r])))  # type: ignore[arg-type]

    if x_new is None or naive_value is None or len(train_rows) < min_train:
        if naive_value is not None and x_new is not None:
            fallback = round2(float(naive_value))
            return [
                fallback,
                None,
                None,
                int(naive_value),
                schema.ESTIMATOR_FALLBACK,
            ]
        return [None, None, None, None, schema.ESTIMATOR_NONE]

    fitted = fit_ridge_predict(
        train_rows,
        train_targets,
        x_new,
        alpha=alpha,
        kappa=kappa,
        z_value=z_value,
    )
    prediction = round2(fitted["prediction"])
    lower = max(0.0, min(round2(fitted["lower"]), prediction))
    upper = max(round2(fitted["upper"]), prediction)
    return [
        prediction,
        lower,
        upper,
        int(naive_value),
        schema.ESTIMATOR_RIDGE,
    ]


def precompute_feature_rows(
    series: ScopeSeries,
    feature_start: int = schema.FEATURE_START_MONTH_INDEX,
) -> dict[int, list[float] | None]:
    """Precompute feature vectors for all training rows of a scope."""
    return {r: build_feature_vector(series, r) for r in range(feature_start, len(series.values))}


def select_alpha(
    validation_series: Mapping[str, ScopeSeries],
    validation_targets: Sequence[int],
    *,
    alpha_grid: Sequence[float] = schema.MODEL_ALPHA_GRID,
    kappa: float = schema.MODEL_KAPPA,
    z_value: float = schema.MODEL_INTERVAL_Z,
    min_train: int = schema.MODEL_MIN_TRAIN,
) -> dict:
    """Choose Ridge alpha by validation MAE; ties favour the smaller alpha."""
    candidates: list[dict] = []
    best_alpha: float | None = None
    best_mae: float | None = None
    for alpha in alpha_grid:
        absolute_error = 0.0
        scored = 0
        fallback = 0
        for key in sorted(validation_series):
            series = validation_series[key]
            if not any(
                0 <= t < len(series.values) and series.values[t] is not None
                for t in validation_targets
            ):
                continue
            max_target = max(validation_targets)
            features = {
                r: build_feature_vector(series, r)
                for r in range(
                    schema.FEATURE_START_MONTH_INDEX, min(max_target, len(series.values))
                )
            }
            for t in validation_targets:
                if not 0 <= t < len(series.values) or series.values[t] is None:
                    continue
                entry = predict_target(
                    series,
                    t,
                    alpha=alpha,
                    kappa=kappa,
                    z_value=z_value,
                    min_train=min_train,
                    precomputed_features=features,
                )
                if entry[0] is None:
                    continue
                absolute_error += abs(float(series.values[t]) - float(entry[0]))  # type: ignore[arg-type]
                scored += 1
                fallback += int(entry[4] == schema.ESTIMATOR_FALLBACK)
        mae = round2(absolute_error / scored) if scored else None
        candidates.append(
            {
                "alpha": float(alpha),
                "validation_mae": mae,
                "scored_months": int(scored),
                "fallback_months": int(fallback),
            }
        )
        if mae is not None and (best_mae is None or mae < best_mae):
            best_mae = mae
            best_alpha = float(alpha)
    if best_alpha is None:
        raise ValueError("no validation months were scored for any alpha")
    return {
        "criterion": "lowest mean absolute error on validation months; ties favour smaller alpha",
        "candidates": candidates,
        "selected_alpha": best_alpha,
        "selected_validation_mae": best_mae,
        "kappa": float(kappa),
        "interval_z": float(z_value),
        "min_train": int(min_train),
    }
