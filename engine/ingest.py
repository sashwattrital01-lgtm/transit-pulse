"""Public MTA source ingestion, validation and atomic caching."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import httpx

from . import schema


@dataclass(frozen=True)
class ParsedSource:
    """Validated MTA monthly cell table."""

    cells: list[tuple[int, int, int, int, int]]
    months: list[str]
    lines: list[str]
    day_types: list[str]
    categories: list[str]
    divisions: list[str]
    line_divisions: dict[str, str]
    total_delays: int
    zero_rows: int
    row_count: int
    raw_sha256: str


class IngestionError(RuntimeError):
    """Raised when no valid source snapshot can be obtained."""


_INTEGER_RE = re.compile(r"[+-]?\d+")


def _decode(data: bytes | str) -> str:
    if isinstance(data, bytes):
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise schema.SourceValidationError(f"source is not valid UTF-8: {exc}") from exc
    if isinstance(data, str):
        return data.lstrip("\ufeff")
    raise schema.SourceValidationError("source must be bytes or text")


def _parse_month(value: str, row_number: int) -> int:
    text = value.strip()
    if not text:
        raise schema.SourceValidationError(f"row {row_number}: month is empty")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise schema.SourceValidationError(
            f"row {row_number}: month is not an ISO date/timestamp: {value!r}"
        ) from exc
    if parsed.day != 1 or parsed.hour or parsed.minute or parsed.second or parsed.microsecond:
        raise schema.SourceValidationError(
            f"row {row_number}: month must be the first day of a month at midnight: {value!r}"
        )
    label = f"{parsed.year:04d}-{parsed.month:02d}"
    try:
        return schema.month_index(label)
    except ValueError as exc:
        raise schema.SourceValidationError(f"row {row_number}: {exc}") from exc


def parse_source_csv(data: bytes | str) -> ParsedSource:
    """Parse and validate raw source CSV bytes/text into a compact cell table.

    Validation covers exact header, row width, timestamp alignment, known schema
    values, division/line consistency, non-negative integer delays, duplicate keys,
    contiguous months from 2020-01 and non-empty input. Explicit zero rows are kept
    as observed zeros and are distinct from absent cells.
    """
    text = _decode(data)
    raw_bytes = data.encode("utf-8") if isinstance(data, str) else data
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise schema.SourceValidationError("source CSV is empty") from exc
    header = [column.strip() for column in header]
    if header != schema.CSV_COLUMNS:
        raise schema.SourceValidationError(
            f"unexpected header {header!r}; expected {schema.CSV_COLUMNS!r}"
        )

    line_to_idx = {line: i for i, line in enumerate(schema.LINES)}
    day_to_idx = {day: i for i, day in enumerate(schema.DAY_TYPES)}
    category_to_idx = {category: i for i, category in enumerate(schema.CATEGORIES)}

    cells: list[tuple[int, int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    month_indices: set[int] = set()
    observed_lines: set[str] = set()
    observed_days: set[str] = set()
    observed_categories: set[str] = set()
    observed_divisions: set[str] = set()
    line_division: dict[str, str] = {}
    division_by_line_idx = {line: schema.LINE_DIVISIONS[line] for line in schema.LINES}
    total_delays = 0
    zero_rows = 0
    row_count = 0

    for row_number, raw_row in enumerate(reader, start=2):
        if not raw_row or all(not field.strip() for field in raw_row):
            continue
        if len(raw_row) != len(schema.CSV_COLUMNS):
            raise schema.SourceValidationError(
                f"row {row_number}: expected {len(schema.CSV_COLUMNS)} fields, got {len(raw_row)}"
            )
        row = [field.strip() for field in raw_row]
        month_text, division, line, day_type, category, delays_text = row
        month_idx = _parse_month(month_text, row_number)
        if division not in schema.DIVISIONS:
            raise schema.SourceValidationError(f"row {row_number}: unknown division {division!r}")
        if line not in line_to_idx:
            raise schema.SourceValidationError(f"row {row_number}: unknown line {line!r}")
        if day_type not in day_to_idx:
            raise schema.SourceValidationError(
                f"row {row_number}: day_type must be '1' or '2', got {day_type!r}"
            )
        if category not in category_to_idx:
            raise schema.SourceValidationError(
                f"row {row_number}: unknown reporting_category {category!r}"
            )
        expected_division = division_by_line_idx[line]
        if division != expected_division:
            raise schema.SourceValidationError(
                f"row {row_number}: line {line!r} belongs to {expected_division}, not {division!r}"
            )
        previous_division = line_division.setdefault(line, division)
        if previous_division != division:
            raise schema.SourceValidationError(
                f"row {row_number}: line {line!r} maps to multiple divisions"
            )
        if not _INTEGER_RE.fullmatch(delays_text):
            raise schema.SourceValidationError(
                f"row {row_number}: delays must be an integer, got {delays_text!r}"
            )
        delays = int(delays_text)
        if delays < 0:
            raise schema.SourceValidationError(
                f"row {row_number}: delays must be non-negative, got {delays}"
            )
        if delays > 10_000_000:
            raise schema.SourceValidationError(
                f"row {row_number}: delays value is implausibly large: {delays}"
            )

        cell_key = (
            month_idx,
            line_to_idx[line],
            day_to_idx[day_type],
            category_to_idx[category],
        )
        if cell_key in seen:
            raise schema.SourceValidationError(f"row {row_number}: duplicate cell key {cell_key!r}")
        seen.add(cell_key)
        cells.append((*cell_key, delays))
        month_indices.add(month_idx)
        observed_lines.add(line)
        observed_days.add(day_type)
        observed_categories.add(category)
        observed_divisions.add(division)
        line_division[line] = division
        total_delays += delays
        zero_rows += int(delays == 0)
        row_count += 1

    if row_count == 0:
        raise schema.SourceValidationError("source CSV contains no data rows")
    if not month_indices:
        raise schema.SourceValidationError("source CSV contains no months")
    max_month = max(month_indices)
    expected_months = set(range(0, max_month + 1))
    if month_indices != expected_months:
        missing = sorted(expected_months - month_indices)
        examples = ", ".join(schema.month_label(index) for index in missing[:5])
        raise schema.SourceValidationError(
            f"source months must be contiguous from {schema.OBSERVED_START_MONTH}; "
            f"missing whole months: {examples}"
        )
    if observed_lines != set(schema.LINES):
        missing = sorted(set(schema.LINES) - observed_lines)
        extra = sorted(observed_lines - set(schema.LINES))
        raise schema.SourceValidationError(
            f"source line set does not match schema; missing={missing}, extra={extra}"
        )
    if observed_days != set(schema.DAY_TYPES):
        raise schema.SourceValidationError("source does not contain both day_type values")
    if observed_categories != set(schema.CATEGORIES):
        missing = sorted(set(schema.CATEGORIES) - observed_categories)
        extra = sorted(observed_categories - set(schema.CATEGORIES))
        raise schema.SourceValidationError(
            f"source category set does not match schema; missing={missing}, extra={extra}"
        )
    if observed_divisions != set(schema.DIVISIONS):
        raise schema.SourceValidationError("source does not contain both divisions")

    cells.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    months = [schema.month_label(index) for index in range(max_month + 1)]
    return ParsedSource(
        cells=cells,
        months=months,
        lines=list(schema.LINES),
        day_types=list(schema.DAY_TYPES),
        categories=list(schema.CATEGORIES),
        divisions=list(schema.DIVISIONS),
        line_divisions={line: line_division[line] for line in schema.LINES},
        total_delays=total_delays,
        zero_rows=zero_rows,
        row_count=row_count,
        raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


def parse_source_file(path: Path) -> ParsedSource:
    """Read and validate a raw CSV file from disk."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise IngestionError(f"cannot read raw source file {path}: {exc}") from exc
    return parse_source_csv(data)


def fetch_raw_csv(
    dest: Path,
    *,
    url: str = schema.SOURCE_CSV_URL,
    refresh: bool = False,
    offline: bool = False,
    timeout: float = 60.0,
    max_attempts: int = 4,
    backoff_base: float = 1.0,
    transport: httpx.BaseTransport | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict:
    """Fetch, validate and atomically cache the source CSV with retry and recovery.

    Existing valid cache is reused unless ``refresh`` is true. Network downloads are
    written to a ``.part`` file, validated before atomic replacement, and retried with
    exponential backoff on transport errors, timeouts, HTTP 429/5xx or invalid payloads.
    If downloading fails and a previously valid cache exists, the cache is recovered and
    reported rather than losing the last good snapshot.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cache_valid = False
    cache_error: str | None = None
    cache_bytes = 0
    if dest.exists():
        try:
            cached = parse_source_file(dest)
            cache_valid = True
            cache_bytes = dest.stat().st_size
            del cached
        except (IngestionError, schema.SourceValidationError) as exc:
            cache_error = str(exc)

    if cache_valid and not refresh:
        return {
            "mode": "cache",
            "url": url,
            "attempts": 0,
            "bytes": cache_bytes,
            "recovered": False,
            "last_error": None,
        }
    if offline:
        if cache_valid:
            return {
                "mode": "cache",
                "url": url,
                "attempts": 0,
                "bytes": cache_bytes,
                "recovered": False,
                "last_error": None,
            }
        raise IngestionError(
            "offline mode requires a valid cached raw CSV at "
            f"{dest}; {cache_error or 'file does not exist'}"
        )
    if max_attempts < 1:
        raise IngestionError("max_attempts must be at least 1")

    part_path = dest.with_suffix(dest.suffix + ".part")
    last_error: str | None = cache_error
    client_kwargs: dict = {
        "timeout": httpx.Timeout(timeout),
        "follow_redirects": True,
        "headers": {"User-Agent": "transit-pulse-engine/0.1 (public research pipeline)"},
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        with httpx.Client(**client_kwargs) as client:
            for attempt in range(1, max_attempts + 1):
                try:
                    response = client.get(url)
                    status = response.status_code
                    if status != 200:
                        retryable = status in {408, 425, 429, 500, 502, 503, 504}
                        kind = "retryable HTTP" if retryable else "non-retryable HTTP"
                        raise _AttemptError(f"{kind} status {status} from {url}", retryable)
                    payload = response.content
                    if not payload:
                        raise _AttemptError("downloaded source CSV is empty")
                    part_path.write_bytes(payload)
                    parsed = parse_source_csv(payload)
                    if part_path.exists():
                        os.replace(part_path, dest)
                    return {
                        "mode": "network",
                        "url": url,
                        "attempts": attempt,
                        "bytes": len(payload),
                        "recovered": False,
                        "last_error": None,
                        "rows": parsed.row_count,
                        "sha256": parsed.raw_sha256,
                    }
                except schema.SourceValidationError as exc:
                    last_error = f"downloaded payload failed validation: {exc}"
                except _AttemptError as exc:
                    last_error = str(exc)
                    if exc.retryable is False:
                        break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                finally:
                    if part_path.exists():
                        try:
                            part_path.unlink()
                        except OSError:
                            pass
                if attempt < max_attempts:
                    sleeper(backoff_base * (2 ** (attempt - 1)))
    except httpx.HTTPError as exc:  # pragma: no cover - client-level failure
        last_error = f"{type(exc).__name__}: {exc}"

    if cache_valid:
        return {
            "mode": "recovered_cache",
            "url": url,
            "attempts": max_attempts,
            "bytes": cache_bytes,
            "recovered": True,
            "last_error": last_error,
        }
    raise IngestionError(
        f"could not obtain a valid source CSV after {max_attempts} attempt(s): {last_error}"
    )


class _AttemptError(Exception):
    """Internal attempt failure with a retryability flag."""

    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable
