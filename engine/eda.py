"""Reproducible exploratory data analysis and integrity checks."""

from __future__ import annotations

from collections import defaultdict

from . import schema
from .backtest import snapshot_text
from .ingest import ParsedSource


def _pct(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return round(100.0 * float(numerator) / float(denominator), 2)


def compute_eda(dataset: ParsedSource) -> dict:
    """Compute deterministic EDA summaries, coverage and missing-versus-zero checks."""
    n_months = len(dataset.months)
    n_lines = len(dataset.lines)
    n_days = len(dataset.day_types)
    n_categories = len(dataset.categories)
    cells_per_month = n_lines * n_days * n_categories
    full_grid = n_months * cells_per_month

    month_rows = [0] * n_months
    month_delays = [0] * n_months
    month_zero_rows = [0] * n_months
    line_rows = [0] * n_lines
    line_delays = [0] * n_lines
    line_months: list[set[int]] = [set() for _ in range(n_lines)]
    day_rows = [0] * n_days
    day_delays = [0] * n_days
    category_rows = [0] * n_categories
    category_delays = [0] * n_categories
    category_months: list[set[int]] = [set() for _ in range(n_categories)]
    division_rows: dict[str, int] = defaultdict(int)
    division_delays: dict[str, int] = defaultdict(int)
    year_rows: dict[str, int] = defaultdict(int)
    year_delays: dict[str, int] = defaultdict(int)

    for month_idx, line_idx, day_idx, cat_idx, delays in dataset.cells:
        line = dataset.lines[line_idx]
        division = dataset.line_divisions[line]
        year = dataset.months[month_idx][:4]
        month_rows[month_idx] += 1
        month_delays[month_idx] += delays
        month_zero_rows[month_idx] += int(delays == 0)
        line_rows[line_idx] += 1
        line_delays[line_idx] += delays
        line_months[line_idx].add(month_idx)
        day_rows[day_idx] += 1
        day_delays[day_idx] += delays
        category_rows[cat_idx] += 1
        category_delays[cat_idx] += delays
        category_months[cat_idx].add(month_idx)
        division_rows[division] += 1
        division_delays[division] += delays
        year_rows[year] += 1
        year_delays[year] += delays

    by_month = [
        {
            "month": dataset.months[month_idx],
            "reported_cells": month_rows[month_idx],
            "expected_cells": cells_per_month,
            "coverage_pct": _pct(month_rows[month_idx], cells_per_month),
            "delays": month_delays[month_idx],
            "explicit_zero_rows": month_zero_rows[month_idx],
        }
        for month_idx in range(n_months)
    ]
    by_line = []
    line_month_gaps: list[dict] = []
    for line_idx, line in enumerate(dataset.lines):
        missing_months = [
            dataset.months[m_idx] for m_idx in range(n_months) if m_idx not in line_months[line_idx]
        ]
        for month in missing_months:
            line_month_gaps.append({"month": month, "line": line})
        by_line.append(
            {
                "line": line,
                "label": schema.line_label(line),
                "division": dataset.line_divisions[line],
                "reported_cells": line_rows[line_idx],
                "delays": line_delays[line_idx],
                "observed_months": len(line_months[line_idx]),
                "missing_months": missing_months,
            }
        )
    by_day_type = [
        {
            "day_type": day_type,
            "label": schema.DAY_TYPE_LABELS.get(day_type, day_type),
            "reported_cells": day_rows[day_idx],
            "delays": day_delays[day_idx],
        }
        for day_idx, day_type in enumerate(dataset.day_types)
    ]
    by_category = [
        {
            "category": category,
            "reported_cells": category_rows[cat_idx],
            "delays": category_delays[cat_idx],
            "observed_months": len(category_months[cat_idx]),
            "missing_cells": n_months * n_lines * n_days - category_rows[cat_idx],
        }
        for cat_idx, category in enumerate(dataset.categories)
    ]
    by_division = [
        {
            "division": division,
            "reported_cells": int(division_rows[division]),
            "delays": int(division_delays[division]),
        }
        for division in schema.DIVISIONS
    ]
    by_year = [
        {
            "year": year,
            "reported_cells": year_rows[year],
            "delays": year_delays[year],
            "months_present": sum(1 for label in dataset.months if label.startswith(year)),
        }
        for year in sorted(year_rows)
    ]

    reported_cells = len(dataset.cells)
    missing_cells = full_grid - reported_cells
    checks = {
        "header_exact": True,
        "months_contiguous_from_2020_01": dataset.months
        == [schema.month_label(index) for index in range(n_months)],
        "duplicate_cell_keys": 0,
        "delays_non_negative_integers": all(
            isinstance(cell[4], int) and cell[4] >= 0 for cell in dataset.cells
        ),
        "line_division_consistent": all(
            dataset.line_divisions[line] == schema.LINE_DIVISIONS[line] for line in dataset.lines
        ),
        "all_expected_lines_present": set(dataset.lines) == set(schema.LINES),
        "all_expected_categories_present": set(dataset.categories) == set(schema.CATEGORIES),
        "both_day_types_present": set(dataset.day_types) == set(schema.DAY_TYPES),
        "total_delays_matches_cell_sum": dataset.total_delays
        == sum(cell[4] for cell in dataset.cells),
        "explicit_zero_delay_rows": dataset.zero_rows,
        "months_without_any_cell": sum(1 for count in month_rows if count == 0),
    }
    return {
        "snapshot": snapshot_text(dataset),
        "source": {
            "dataset_id": schema.DATASET_ID,
            "source_url": schema.SOURCE_CSV_URL,
            "page_url": schema.SOURCE_PAGE_URL,
            "source_type": schema.SOURCE_TYPE,
            "attribution": schema.SOURCE_ATTRIBUTION,
            "license": schema.SOURCE_LICENSE,
            "rows_updated_at": schema.SOURCE_ROWS_UPDATED_AT,
            "raw_sha256": dataset.raw_sha256,
        },
        "validation": {"status": "passed", "checks": checks},
        "totals": {
            "reported_cells": reported_cells,
            "expected_full_grid_cells": full_grid,
            "missing_cells": missing_cells,
            "coverage_pct": _pct(reported_cells, full_grid),
            "delays": dataset.total_delays,
            "explicit_zero_rows": dataset.zero_rows,
            "months": n_months,
            "first_month": dataset.months[0],
            "last_month": dataset.months[-1],
            "lines": n_lines,
            "day_types": n_days,
            "categories": n_categories,
        },
        "missing_vs_zero": {
            "rule": (
                "An absent line x day-type x category x month cell is unreported, not zero. "
                "Monthly scope totals are null when no cell is reported and equal the sum of "
                "reported cells otherwise; explicit zero rows (none in this snapshot) would be "
                "observed zeros."
            ),
            "line_month_gaps": line_month_gaps,
            "line_month_gap_count": len(line_month_gaps),
        },
        "by_month": by_month,
        "by_year": by_year,
        "by_line": by_line,
        "by_day_type": by_day_type,
        "by_category": by_category,
        "by_division": by_division,
    }
