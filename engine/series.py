"""Scope aggregation and missing-versus-zero handling."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from . import schema


@dataclass(frozen=True)
class ScopeSeries:
    """Monthly series for one line/category/period scope.

    ``values[m]`` is the sum of reported cells for month ``m`` or ``None`` when no
    cell was reported. ``cells[m]`` is the number of reported cells. ``category_matrix``
    always contains all categories for the line/period scope so prior incident-mix
    features do not depend on the selected category.
    """

    values: list[int | None]
    cells: list[int]
    expected: int
    category_matrix: list[list[int]]


def scope_indices(
    line: str,
    category: str,
    period: str,
    lines: Sequence[str] = schema.LINES,
    day_types: Sequence[str] = schema.DAY_TYPES,
    categories: Sequence[str] = schema.CATEGORIES,
) -> tuple[list[int], list[int], list[int]]:
    """Resolve catalog control values into index lists."""
    if line == schema.LINE_ALL:
        line_indices = list(range(len(lines)))
    else:
        line_indices = [list(lines).index(line)]
    if period == schema.PERIOD_ALL:
        day_indices = list(range(len(day_types)))
    else:
        day_indices = [list(day_types).index(period)]
    if category == schema.CATEGORY_ALL:
        category_indices = list(range(len(categories)))
    else:
        category_indices = [list(categories).index(category)]
    return line_indices, day_indices, category_indices


def aggregate_scope(
    cells: Iterable[tuple[int, int, int, int, int]],
    n_months: int,
    line_indices: Sequence[int],
    day_indices: Sequence[int],
    category_indices: Sequence[int],
    n_categories: int = len(schema.CATEGORIES),
) -> ScopeSeries:
    """Aggregate raw/derived cells into one scope series.

    A month with only explicit zero-delay cells is observed with total ``0``. A month
    with no matching cells remains ``None`` (missing) and is never converted to zero.
    Partial-coverage months keep the sum of their reported cells together with their
    reported-cell count.
    """
    line_set = set(line_indices)
    day_set = set(day_indices)
    category_set = set(category_indices)
    values: list[int | None] = [None] * n_months
    cell_counts = [0] * n_months
    category_matrix = [[0] * n_categories for _ in range(n_months)]

    for month_idx, line_idx, day_idx, cat_idx, delays in cells:
        if line_idx in line_set and day_idx in day_set:
            category_matrix[month_idx][cat_idx] += delays
            if cat_idx in category_set:
                current = values[month_idx]
                values[month_idx] = delays if current is None else current + delays
                cell_counts[month_idx] += 1

    expected = len(line_set) * len(day_set) * len(category_set)
    return ScopeSeries(
        values=values,
        cells=cell_counts,
        expected=expected,
        category_matrix=category_matrix,
    )


def aggregate_scope_by_key(
    cells: Iterable[tuple[int, int, int, int, int]],
    n_months: int,
    key: str,
    lines: Sequence[str] = schema.LINES,
    day_types: Sequence[str] = schema.DAY_TYPES,
    categories: Sequence[str] = schema.CATEGORIES,
) -> ScopeSeries:
    """Aggregate cells for a scope key such as ``"A|all|1"``."""
    line, category, period = schema.scope_key_parts(key)
    line_indices, day_indices, category_indices = scope_indices(
        line, category, period, lines=lines, day_types=day_types, categories=categories
    )
    return aggregate_scope(
        cells,
        n_months,
        line_indices,
        day_indices,
        category_indices,
        n_categories=len(categories),
    )
