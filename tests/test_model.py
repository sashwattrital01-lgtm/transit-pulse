"""Feature, leakage, Ridge, baseline, fallback and alpha-selection tests."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from engine import schema
from engine.artifact import load_artifact
from engine.backtest import build_predictions, prediction_target_indices
from engine.model import (
    build_feature_vector,
    fit_ridge_predict,
    precompute_feature_rows,
    predict_target,
    round2,
    seasonal_naive,
    select_alpha,
)
from engine.series import ScopeSeries, aggregate_scope_by_key


def _series(
    values: list[int | None],
    *,
    cells: list[int] | None = None,
    expected: int = 1,
    category_matrix: list[list[int]] | None = None,
) -> ScopeSeries:
    n = len(values)
    return ScopeSeries(
        values=list(values),
        cells=list(cells) if cells is not None else [1] * n,
        expected=expected,
        category_matrix=(
            [list(row) for row in category_matrix]
            if category_matrix is not None
            else [[0] * len(schema.CATEGORIES) for _ in range(n)]
        ),
    )


def _manual_ridge(
    features: list[list[float]],
    targets: list[float],
    x_new: list[float],
    *,
    alpha: float,
    kappa: float = 0.5,
    z_value: float = 1.96,
) -> dict:
    """Independent NumPy implementation of the documented Ridge/interval formula."""
    X = np.array(features, dtype=float)
    z = np.array(targets, dtype=float)
    x = np.array(x_new, dtype=float)
    n, p = X.shape
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    Z = (X - mean) / std
    z_new = (x - mean) / std
    D = np.column_stack([np.ones(n), Z])
    d0 = np.concatenate([[1.0], z_new])
    penalty = np.diag([0.0] + [alpha] * p)
    gram = D.T @ D
    system = gram + penalty
    beta = np.linalg.solve(system, D.T @ z)
    residual = z - D @ beta
    dof = float(np.trace(np.linalg.solve(system, gram)))
    sigma2 = float(residual @ residual) / max(n - dof, 1.0)
    leverage = float(d0 @ np.linalg.solve(system, d0))
    se = math.sqrt(max(sigma2 * (1.0 + leverage), 0.0))
    log_mu = float(d0 @ beta) + kappa * se * se
    prediction = max(0.0, math.expm1(log_mu))
    lower = max(0.0, min(math.expm1(log_mu - z_value * se), prediction))
    upper = max(math.expm1(log_mu + z_value * se), prediction)
    return {
        "prediction": prediction,
        "lower": lower,
        "upper": upper,
        "se": se,
        "log_mu": log_mu,
        "sigma2": sigma2,
        "dof": dof,
    }


def _dense_series(n_months: int = 72) -> ScopeSeries:
    """Deterministic dense series with seasonality, trend and category mix."""
    values = [
        500 + int(180 * math.sin(2 * math.pi * j / 12)) + (j % 12) * 15 + 3 * j
        for j in range(n_months)
    ]
    cells = [6] * n_months
    matrix = []
    for j in range(n_months):
        base = values[j]
        matrix.append(
            [
                base // 10,
                (base // 5) + (j % 3),
                (base // 4) + (j % 5),
                (base // 6) + (j % 2),
                (base // 8) + 1,
                (base // 12) + (j % 4),
            ]
        )
    return _series(values, cells=cells, expected=6, category_matrix=matrix)


def test_feature_vector_exact_formula():
    n = 26
    values = [100 + 10 * j for j in range(n)]
    cells = [1] * n
    cells[24] = 2
    matrix = [[0] * 6 for _ in range(n)]
    matrix[23] = [99, 99, 99, 99, 99, 99]
    matrix[24] = [10, 20, 30, 40, 50, 50]  # total 200
    series = _series(values, cells=cells, expected=4, category_matrix=matrix)

    vector = build_feature_vector(series, 25)
    angle = 2.0 * math.pi * (25 % 12) / 12.0
    expected = [
        340.0,  # last observed = values[24]
        230.0,  # lag12 = values[13]
        330.0,  # roll3 = mean(values[22..24])
        285.0,  # roll12 = mean(values[13..24])
        math.sin(angle),
        math.cos(angle),
        20 / 200,
        30 / 200,
        40 / 200,
        50 / 200,
        50 / 200,
        2 / 4,  # coverage of the last observed month
    ]
    assert len(vector) == 12 == len(schema.FEATURE_NAMES)
    assert vector == pytest.approx(expected, rel=0, abs=1e-12)
    assert vector[0] == 340.0
    assert vector[1] == 230.0
    assert vector[2] == 330.0
    assert vector[3] == 285.0
    assert vector[4] == pytest.approx(math.sin(math.pi / 6))
    assert vector[5] == pytest.approx(math.cos(math.pi / 6))
    assert vector[6:11] == pytest.approx([0.1, 0.15, 0.2, 0.25, 0.25])
    assert vector[11] == 0.5
    assert all(math.isfinite(value) for value in vector)

    # Target index equal to len(values) is the next-month forecast row.
    series_next = _series(values[:25], cells=cells[:25], expected=4, category_matrix=matrix[:25])
    assert build_feature_vector(series_next, 25) == pytest.approx(expected, rel=0, abs=1e-12)


def test_feature_vector_missing_gap_fallbacks_and_category_source():
    n = 26
    values = [None] * n
    values[15] = 10
    values[20] = 20
    values[24] = 40
    cells = [0] * n
    cells[24] = 3
    matrix = [[0] * 6 for _ in range(n)]
    matrix[22] = [5, 5, 10, 10, 10, 10]  # total 50, prior to last observed
    matrix[24] = [0, 0, 0, 0, 0, 0]  # no category data in the last month
    series = _series(values, cells=cells, expected=6, category_matrix=matrix)

    vector = build_feature_vector(series, 25)
    angle = 2.0 * math.pi * (25 % 12) / 12.0
    assert vector[0] == 40.0  # last observed
    assert vector[1] == 40.0  # no observation at or before t-12 -> last observed
    assert vector[2] == 40.0  # roll3 over [None, None, 40]
    assert vector[3] == pytest.approx((10 + 20 + 40) / 3)  # roll12 over observed values
    assert vector[4] == pytest.approx(math.sin(angle))
    assert vector[5] == pytest.approx(math.cos(angle))
    # Category shares come from the latest month with any category data (index 22).
    assert vector[6:11] == pytest.approx([0.1, 0.2, 0.2, 0.2, 0.2])
    assert vector[11] == 0.5  # cells[24] / expected

    # No prior category data at all -> all shares zero.
    empty_shares = _series(values, cells=cells, expected=6)
    assert build_feature_vector(empty_shares, 25)[6:11] == [0.0, 0.0, 0.0, 0.0, 0.0]

    # A zero expected cell count is treated as zero coverage, not a crash.
    zero_expected = _series(values, cells=cells, expected=0)
    assert build_feature_vector(zero_expected, 25)[11] == 0.0

    # No prior observation at all -> no feature vector.
    assert build_feature_vector(_series([None, None, 5]), 1) is None
    assert build_feature_vector(_series([None, None, 5]), 0) is None


def test_feature_vector_uses_only_prior_values_no_leakage():
    base = _dense_series(72)
    for target in (13, 30, 55, 71):
        original = build_feature_vector(base, target)
        assert original is not None
        mutated = copy.deepcopy(base)
        for j in range(target, len(base.values)):
            mutated.values[j] = 9_999_999 + j
            mutated.cells[j] = 0
            mutated.category_matrix[j] = [0, 0, 0, 0, 0, 0]
        assert build_feature_vector(mutated, target) == original

        # Changing the immediately prior month must affect the feature vector; otherwise
        # the invariance assertion above would be vacuous.
        prior_changed = copy.deepcopy(base)
        prior_changed.values[target - 1] = 123_456
        assert build_feature_vector(prior_changed, target) != original


def test_feature_vector_ignores_target_month_observation():
    series = _dense_series(40)
    before = build_feature_vector(series, 36)
    mutated = copy.deepcopy(series)
    mutated.values[36] = 1_000_000
    mutated.cells[36] = 0
    mutated.category_matrix[36] = [1, 2, 3, 4, 5, 6]
    assert build_feature_vector(mutated, 36) == before


def test_seasonal_naive_rules():
    values: list[int | None] = [None] * 30
    values[5] = 7
    values[10] = 9
    values[17] = 11
    values[27] = 30
    values[29] = 50

    # 1. Same month one year earlier.
    assert seasonal_naive(values, 29) == 11
    # 2. If that month is missing, search earlier observed same-month lags.
    values[17] = None
    assert seasonal_naive(values, 29) == 9
    values[10] = None
    assert seasonal_naive(values, 29) == 7
    # 3. If no observation exists at or before t-12, use the latest prior observation.
    values[5] = None
    assert seasonal_naive(values, 29) == 30
    # 4. Next-month row (target == len) only looks at observed history.
    assert seasonal_naive(values, 30) == 50
    # 5. No prior observations -> None; target itself is never read.
    empty: list[int | None] = [None] * 15
    empty[10] = 5
    assert seasonal_naive(empty, 10) is None
    assert seasonal_naive(empty, 0) is None
    assert seasonal_naive(empty, 22) == 5
    assert seasonal_naive([None, None], 2) is None
    # Input sequence is not mutated.
    snapshot = list(values)
    seasonal_naive(values, 29)
    assert values == snapshot


def test_fit_ridge_predict_matches_independent_reference():
    n = 34
    features: list[list[float]] = []
    for i in range(n):
        row = [
            float(i),
            float(i % 5),
            float((i * 7) % 13) / 10.0,
            math.sin(i / 3.0),
            math.cos(i / 4.0),
            0.0,  # constant column exercises zero-std guard
            0.25,  # second constant column
            float(i * i) / 100.0,
            float(i % 2),
            float((i * 3) % 11) / 11.0,
            math.sin(i / 5.0 + 0.3),
            float(n - i),
        ]
        assert len(row) == 12
        features.append(row)
    counts = [max(0, int(600 + 120 * math.sin(i / 2.0) + 9 * i + (i % 4) * 25)) for i in range(n)]
    targets = [math.log1p(value) for value in counts]
    x_new = [35.0, 2.0, 0.4, 0.1, -0.2, 0.0, 0.25, 12.25, 1.0, 0.2, 0.7, 1.0]

    result = fit_ridge_predict(features, targets, x_new, alpha=3.0, kappa=0.5, z_value=1.96)
    expected = _manual_ridge(features, targets, x_new, alpha=3.0, kappa=0.5, z_value=1.96)
    for key in ("prediction", "lower", "upper", "se", "log_mu", "sigma2", "dof"):
        assert result[key] == pytest.approx(expected[key], rel=1e-10, abs=1e-10)
    assert result["n_train"] == n
    assert result["alpha"] == 3.0
    assert result["prediction"] > 0
    assert 0 <= result["lower"] <= result["prediction"] <= result["upper"]
    assert result["dof"] < n

    # Stronger penalty shrinks predictions toward the training mean; weaker penalty
    # tracks the noisy training signal more closely.
    weak = fit_ridge_predict(features, targets, x_new, alpha=0.001)
    strong = fit_ridge_predict(features, targets, x_new, alpha=1000.0)
    mean_prediction = math.expm1(float(np.mean(targets)))
    assert abs(strong["prediction"] - mean_prediction) < abs(weak["prediction"] - mean_prediction)

    # Non-finite or invalid inputs are rejected.
    for bad_alpha in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            fit_ridge_predict(features, targets, x_new, alpha=bad_alpha)
    with pytest.raises(ValueError):
        fit_ridge_predict(features, targets[:-1], x_new, alpha=1.0)
    with pytest.raises(ValueError):
        fit_ridge_predict(features, targets, x_new[:-1], alpha=1.0)
    with pytest.raises(ValueError):
        fit_ridge_predict(features[:-1], targets[:-1], [float("nan")] * 12, alpha=1.0)
    with pytest.raises(ValueError):
        fit_ridge_predict([], [], x_new, alpha=1.0)


def test_fit_ridge_predict_clamps_negative_log_predictions_to_zero():
    features = [[float(i), 1.0] for i in range(12)]
    targets = [math.log1p(i + 1) for i in range(12)]
    x_new = [-1000.0, 1.0]
    result = fit_ridge_predict(features, targets, x_new, alpha=0.01)
    assert result["log_mu"] < 0
    assert result["prediction"] == 0.0
    assert result["lower"] == 0.0
    assert result["upper"] >= 0.0
    assert result["se"] > 0


def test_predict_target_independent_refit_and_no_future_leakage():
    series = _dense_series(72)
    target = 50
    alpha = 10.0
    entry = predict_target(series, target, alpha=alpha)

    # Independent refit using only observed rows r in [12, target).
    train_features = []
    train_targets = []
    for r in range(12, target):
        if series.values[r] is not None:
            train_features.append(build_feature_vector(series, r))
            train_targets.append(math.log1p(float(series.values[r])))
    assert len(train_features) == 38
    x_new = build_feature_vector(series, target)
    expected = _manual_ridge(train_features, train_targets, x_new, alpha=alpha)
    expected_prediction = round2(expected["prediction"])
    expected_lower = max(0.0, min(round2(expected["lower"]), expected_prediction))
    expected_upper = max(round2(expected["upper"]), expected_prediction)
    assert entry == [
        expected_prediction,
        expected_lower,
        expected_upper,
        series.values[target - 12],
        "ridge",
    ]

    # Altering the target month and all future months cannot change the prediction.
    mutated = copy.deepcopy(series)
    for j in range(target, len(mutated.values)):
        mutated.values[j] = 7_777_777
        mutated.cells[j] = 0
        mutated.category_matrix[j] = [1000, 0, 0, 0, 0, 0]
    assert predict_target(mutated, target, alpha=alpha) == entry

    # Altering the immediately prior month does change the prediction.
    prior_mutated = copy.deepcopy(series)
    prior_mutated.values[target - 1] = int(prior_mutated.values[target - 1]) + 500
    assert predict_target(prior_mutated, target, alpha=alpha) != entry

    # Precomputed features must not change the result.
    features = precompute_feature_rows(series)
    assert predict_target(series, target, alpha=alpha, precomputed_features=features) == entry
    # Precomputed features only cover training/target rows below len(values), and the
    # next-month forecast row is built on demand.
    assert len(features) == len(series.values) - schema.FEATURE_START_MONTH_INDEX


def test_predict_target_matches_checked_in_artifact_predictions():
    doc = load_artifact()
    key = "A|all|1"
    series = aggregate_scope_by_key(
        doc["cells"],
        len(doc["months"]),
        key,
        lines=doc["lines"],
        day_types=doc["day_types"],
        categories=doc["categories"],
    )
    predictions = doc["scopes"][key]["predictions"]
    alpha = doc["model"]["alpha"]
    start_idx = schema.month_index(doc["prediction_months"][0])
    for offset in (0, 17, 34, 35):  # 2024-01, 2025-06, 2026-11, next-month 2026-12
        target_idx = start_idx + offset
        fresh = predict_target(series, target_idx, alpha=alpha)
        assert fresh == predictions[offset]
    assert predictions[-1] == [1623.59, 1227.79, 2146.87, 1720, "ridge"]


def test_predict_target_fallback_threshold_and_none_states():
    # Fewer than 12 training rows (rows 12..19 = 8) -> explicit seasonal-naive fallback.
    short_values = [100 + j for j in range(20)]
    short = _series(short_values)
    fallback = predict_target(short, 20, alpha=10.0)
    assert fallback == [108.0, None, None, 108, "naive-fallback"]
    assert fallback[0] == round2(float(fallback[3]))

    # Exactly 12 training rows -> Ridge is used.
    full = _series([100 + j for j in range(25)])
    ridge = predict_target(full, 24, alpha=10.0)
    assert ridge[4] == "ridge"
    assert ridge[1] is not None and ridge[2] is not None
    assert ridge[3] == 112
    assert ridge[1] <= ridge[0] <= ridge[2]

    # Missing months among candidate training rows reduce the count below 12.
    sparse_values: list[int | None] = [100 + j for j in range(25)]
    for j in range(12, 18):
        sparse_values[j] = None
    sparse = _series(sparse_values)
    sparse_fallback = predict_target(sparse, 24, alpha=10.0)
    # The lag-12 month (index 12) is missing, so the seasonal naive searches earlier
    # observed months and lands on index 11 (= 111).
    assert sparse_fallback == [111.0, None, None, 111, "naive-fallback"]

    # No prior observation -> estimator "none" and all-null prediction.
    empty = _series([None] * 30)
    assert predict_target(empty, 25, alpha=10.0) == [None, None, None, None, "none"]
    assert predict_target(empty, 0, alpha=10.0) == [None, None, None, None, "none"]

    # Only a target-month value exists; prior months are all missing.
    only_target: list[int | None] = [None] * 30
    only_target[25] = 42
    assert predict_target(_series(only_target), 25, alpha=10.0) == [None, None, None, None, "none"]

    # A single prior observation with insufficient training rows falls back cleanly.
    single = _series([None] * 10 + [999] + [None] * 9)
    fallback_single = predict_target(single, 24, alpha=10.0)
    assert fallback_single == [999.0, None, None, 999, "naive-fallback"]


def test_build_predictions_is_walk_forward_for_every_target():
    series = _dense_series(72)
    targets = prediction_target_indices(72)
    assert targets == list(range(48, 73))
    baseline = build_predictions(series, targets, alpha=10.0)

    cutoff = 60
    mutated = copy.deepcopy(series)
    for j in range(cutoff, len(mutated.values)):
        if mutated.values[j] is not None:
            mutated.values[j] = int(mutated.values[j]) + 2_000
    mutated_predictions = build_predictions(mutated, targets, alpha=10.0)
    for index, target in enumerate(targets):
        if target < cutoff:
            assert mutated_predictions[index] == baseline[index]
    assert any(
        mutated_predictions[index] != baseline[index]
        for index, target in enumerate(targets)
        if target >= cutoff
    )

    # Prediction for the first holdout month only uses training rows from 2021-01 to 2023-12.
    first = baseline[0]
    expected = predict_target(series, 48, alpha=10.0)
    assert first == expected
    assert first[4] == "ridge"


def _constant_series(value: int = 50, n_months: int = 60) -> ScopeSeries:
    return _series([value] * n_months)


def test_select_alpha_tie_breaks_to_smaller_alpha_and_handles_empty_panel():
    validation_targets = [schema.month_index(label) for label in schema.VALIDATION_MONTHS]
    assert validation_targets == list(range(36, 48))
    panel = {"A|all|1": _constant_series(50), "1|all|1": _constant_series(50)}

    selection = select_alpha(panel, validation_targets)
    assert selection["selected_alpha"] == schema.MODEL_ALPHA_GRID[0] == 0.1
    assert selection["selected_validation_mae"] == 0.0
    assert [candidate["alpha"] for candidate in selection["candidates"]] == list(
        schema.MODEL_ALPHA_GRID
    )
    for candidate in selection["candidates"]:
        assert candidate["validation_mae"] == 0.0
        assert candidate["scored_months"] == 24
        assert candidate["fallback_months"] == 0
    assert selection["kappa"] == 0.5
    assert selection["interval_z"] == 1.96
    assert selection["min_train"] == 12
    assert "ties favour smaller alpha" in selection["criterion"]

    # Scopes with no observed validation month are skipped, not counted as zero error.
    mixed_panel = {
        "A|all|1": _constant_series(50),
        "empty|all|1": _series([None] * 60),
    }
    mixed = select_alpha(mixed_panel, validation_targets)
    assert mixed["selected_validation_mae"] == 0.0
    assert all(candidate["scored_months"] == 12 for candidate in mixed["candidates"])

    # No scoreable validation month at all -> explicit error.
    with pytest.raises(ValueError, match="no validation months were scored"):
        select_alpha({"empty|all|1": _series([None] * 60)}, validation_targets)
    with pytest.raises(ValueError, match="no validation months were scored"):
        select_alpha({"A|all|1": _constant_series(50)}, [])


def test_select_alpha_reproduces_checked_in_selection():
    doc = load_artifact()
    validation_targets = [schema.month_index(label) for label in schema.VALIDATION_MONTHS]
    panel = {}
    for line, category, period in schema.VALIDATION_PANEL:
        key = schema.scope_key(line, category, period)
        panel[key] = aggregate_scope_by_key(
            doc["cells"],
            len(doc["months"]),
            key,
            lines=doc["lines"],
            day_types=doc["day_types"],
            categories=doc["categories"],
        )
    selection = select_alpha(panel, validation_targets)
    checked_in = json.loads(
        (schema.PROJECT_ROOT / "artifacts" / "model_selection.json").read_text("utf-8")
    )
    assert selection["selected_alpha"] == checked_in["selected_alpha"] == 10.0
    assert selection["selected_validation_mae"] == checked_in["selected_validation_mae"] == 588.84
    assert selection["candidates"] == checked_in["candidates"]
    assert selection["criterion"] == checked_in["criterion"]
    assert selection["kappa"] == checked_in["kappa"]
    assert selection["interval_z"] == checked_in["interval_z"]
    assert selection["min_train"] == checked_in["min_train"]
    # The validation months precede the default holdout window.
    assert max(validation_targets) < schema.month_index(schema.HOLDOUT_START_MONTH)
    # Selection is deterministic.
    assert select_alpha(panel, validation_targets) == selection
