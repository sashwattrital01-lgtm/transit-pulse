"""Source ingestion, validation, retry, caching and recovery tests."""

from __future__ import annotations

import copy
import csv
import hashlib
import io

import httpx
import pytest

from engine import schema
from engine.ingest import (
    IngestionError,
    fetch_raw_csv,
    parse_source_csv,
    parse_source_file,
)
from engine.series import aggregate_scope_by_key
from tests.helpers import minimal_csv_bytes, minimal_source_rows, rows_to_csv_bytes


def _rows(months: list[str] | None = None) -> list[list[str]]:
    return minimal_source_rows(months=months or ["2020-01"])


def _drop(rows: list[list[str]], column: int, value: str) -> list[list[str]]:
    return [row for row in rows if row[column] != value]


def _replace(rows: list[list[str]], row_index: int, column: int, value: str) -> list[list[str]]:
    mutated = copy.deepcopy(rows)
    mutated[row_index][column] = value
    return mutated


def test_parse_valid_csv_compacts_sorted_cell_table():
    rows = minimal_source_rows(months=["2020-01", "2020-02"])
    payload = rows_to_csv_bytes(rows)
    parsed = parse_source_csv(payload)

    assert parsed.row_count == len(rows) == 23 * 2 * 6 * 2
    assert parsed.total_delays == len(rows)
    assert parsed.zero_rows == 0
    assert parsed.months == ["2020-01", "2020-02"]
    assert parsed.lines == schema.LINES
    assert parsed.day_types == schema.DAY_TYPES
    assert parsed.categories == schema.CATEGORIES
    assert parsed.divisions == schema.DIVISIONS
    assert parsed.line_divisions == schema.LINE_DIVISIONS
    assert parsed.raw_sha256 == hashlib.sha256(payload).hexdigest()
    assert len(parsed.cells) == len(rows)
    assert parsed.cells == sorted(parsed.cells)
    assert all(cell[4] == 1 for cell in parsed.cells)
    assert parsed.cells[0] == (0, 0, 0, 0, 1)
    assert parsed.cells[-1] == (
        1,
        len(schema.LINES) - 1,
        len(schema.DAY_TYPES) - 1,
        len(schema.CATEGORIES) - 1,
        1,
    )


def test_parse_accepts_str_bom_whitespace_and_plus_signed_counts():
    rows = minimal_source_rows()
    rows[0][5] = "+5"
    text = rows_to_csv_bytes(rows).decode("utf-8")
    spaced_lines = []
    for index, line in enumerate(text.splitlines()):
        if index == 0:
            spaced_lines.append(" " + " , ".join(line.split(",")) + " ")
        else:
            spaced_lines.append(" " + " , ".join(line.split(",")) + " ")
    spaced = "\n".join(spaced_lines) + "\n"

    from_str = parse_source_csv(spaced)
    from_utf8_sig = parse_source_csv(("\ufeff" + spaced).encode("utf-8"))
    for parsed in (from_str, from_utf8_sig):
        assert parsed.row_count == len(rows)
        assert parsed.total_delays == len(rows) - 1 + 5
        assert parsed.cells[0][4] == 5
    assert from_str.raw_sha256 == hashlib.sha256(spaced.encode("utf-8")).hexdigest()
    assert (
        from_utf8_sig.raw_sha256 == hashlib.sha256(("\ufeff" + spaced).encode("utf-8")).hexdigest()
    )


def test_parse_skips_blank_lines_and_allows_partial_cell_grid():
    rows = minimal_source_rows(months=["2020-01", "2020-02"])
    # Remove every 2020-01 cell for B line; a partial grid of cells is valid source data.
    partial = [row for row in rows if not (row[0].startswith("2020-01") and row[2] == "B")]
    text = rows_to_csv_bytes(partial).decode("utf-8")
    lines = text.splitlines()
    payload = "\n".join([lines[0], "", *lines[1:], "   ", ""]) + "\n"
    parsed = parse_source_csv(payload)
    assert parsed.row_count == len(partial)
    assert parsed.months == ["2020-01", "2020-02"]
    # B weekend is still fully present in 2020-02 in this fixture.
    series = aggregate_scope_by_key(parsed.cells, len(parsed.months), "B|all|all")
    assert series.values[0] is None
    assert series.cells[0] == 0
    assert series.values[1] == 12
    assert series.cells[1] == 12
    assert series.expected == 12


def test_explicit_zero_rows_are_observed_zeros_and_distinct_from_missing_cells():
    rows = minimal_source_rows(months=["2020-01", "2020-02"])
    # Keep one explicit zero cell for B in 2020-01, drop the other 11 B cells that month.
    kept = []
    for row in rows:
        is_b_january = row[0].startswith("2020-01") and row[2] == "B"
        is_zero_cell = row[3] == "1" and row[4] == schema.CATEGORIES[0]
        if is_b_january and not is_zero_cell:
            continue
        if is_zero_cell and is_b_january:
            row = [*row[:5], "0"]
        kept.append(row)
    parsed = parse_source_csv(rows_to_csv_bytes(kept))
    assert parsed.zero_rows == 1
    assert sum(cell[4] == 0 for cell in parsed.cells) == 1
    zero_cell = next(
        cell
        for cell in parsed.cells
        if cell[0] == 0 and cell[1] == schema.LINES.index("B") and cell[2] == 0 and cell[3] == 0
    )
    assert zero_cell[4] == 0

    series = aggregate_scope_by_key(parsed.cells, 2, "B|all|all")
    assert series.values[0] == 0  # explicit zero: observed, not missing
    assert series.cells[0] == 1
    assert series.values[1] == 12
    assert series.cells[1] == 12
    assert series.expected == 12

    # A month with no cells at all stays missing (None), never coerced to zero.
    only_zero_month = [row for row in kept if not (row[0].startswith("2020-02") and row[2] == "B")]
    parsed_missing = parse_source_csv(rows_to_csv_bytes(only_zero_month))
    series_missing = aggregate_scope_by_key(parsed_missing.cells, 2, "B|all|all")
    assert series_missing.values == [0, None]
    assert series_missing.cells == [1, 0]


def _bad_header(rows):
    return b"month,division,line,day_type,reporting_category\n"


def _header_only(rows):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerow(schema.CSV_COLUMNS)
    return buffer.getvalue().encode("utf-8")


def _short_row(rows):
    mutated = copy.deepcopy(rows)
    mutated[0] = mutated[0][:5]
    return rows_to_csv_bytes(mutated)


def _extra_row(rows):
    mutated = copy.deepcopy(rows)
    mutated[0] = [*mutated[0], "extra"]
    return rows_to_csv_bytes(mutated)


def _duplicate_row(rows):
    return rows_to_csv_bytes([*rows, copy.deepcopy(rows[0])])


def _field(column, value, row_index=0):
    def build(rows):
        return rows_to_csv_bytes(_replace(rows, row_index, column, value))

    return build


def _drop_column_value(column, value):
    def build(rows):
        return rows_to_csv_bytes(_drop(rows, column, value))

    return build


def _drop_a_division(rows):
    a_division = {
        line for line, division in schema.LINE_DIVISIONS.items() if division == "A DIVISION"
    }
    return rows_to_csv_bytes([row for row in rows if row[2] not in a_division])


def _gap_month(rows):
    return rows_to_csv_bytes(minimal_source_rows(months=["2020-01", "2020-03"]))


INVALID_CASES = [
    ("empty_file", lambda rows: b"", "empty"),
    ("wrong_header", _bad_header, "unexpected header"),
    ("header_only", _header_only, "no data rows"),
    ("short_row", _short_row, "expected 6 fields"),
    ("extra_field", _extra_row, "expected 6 fields"),
    ("malformed_month", _field(0, "not-a-date"), "ISO date/timestamp"),
    ("non_first_day", _field(0, "2020-01-02T00:00:00.000"), "first day of a month"),
    ("non_midnight_time", _field(0, "2020-01-01T01:00:00.000"), "first day of a month"),
    ("month_before_series_start", _field(0, "2019-12-01T00:00:00.000"), "precedes the 2020-01"),
    ("empty_month", _field(0, ""), "month is empty"),
    ("unknown_division", _field(1, "C DIVISION"), "unknown division"),
    (
        "division_line_mismatch",
        _field(1, "B DIVISION"),
        "belongs to A DIVISION",
    ),
    ("unknown_line", _field(2, "Z"), "unknown line"),
    ("bad_day_type", _field(3, "3"), "day_type must be '1' or '2'"),
    ("unknown_category", _field(4, "Weather"), "unknown reporting_category"),
    ("negative_delays", _field(5, "-1"), "non-negative"),
    ("float_delays", _field(5, "1.5"), "must be an integer"),
    ("empty_delays", _field(5, ""), "must be an integer"),
    ("comma_decimal_delays", _field(5, "1,5"), "must be an integer"),
    ("implausible_delays", _field(5, "10000001"), "implausibly large"),
    ("duplicate_cell", _duplicate_row, "duplicate cell key"),
    ("whole_month_gap", _gap_month, "missing whole months: 2020-02"),
    ("missing_line", _drop_column_value(2, "1"), "line set does not match"),
    ("missing_category", _drop_column_value(4, "Planned ROW Work"), "category set does not match"),
    ("missing_day_type", _drop_column_value(3, "2"), "both day_type values"),
    ("missing_division", _drop_a_division, "line set does not match"),
]


@pytest.mark.parametrize(
    "build_payload, match",
    [pytest.param(builder, match, id=name) for name, builder, match in INVALID_CASES],
)
def test_parse_rejects_invalid_source_payloads(build_payload, match):
    rows = _rows()
    payload = build_payload(rows)
    with pytest.raises(schema.SourceValidationError, match=match):
        parse_source_csv(payload)


def test_parse_rejects_invalid_encoding_and_non_text_inputs():
    with pytest.raises(schema.SourceValidationError, match="not valid UTF-8"):
        parse_source_csv(b"\xff\xfe\x00")
    with pytest.raises(schema.SourceValidationError, match="bytes or text"):
        parse_source_csv(42)  # type: ignore[arg-type]


def test_parse_source_file_reads_valid_and_rejects_missing_or_invalid(tmp_path):
    valid = minimal_csv_bytes(months=["2020-01"])
    good_path = tmp_path / "mta.csv"
    good_path.write_bytes(valid)
    parsed = parse_source_file(good_path)
    assert parsed.row_count == 276
    assert parsed.raw_sha256 == hashlib.sha256(valid).hexdigest()

    missing_path = tmp_path / "missing.csv"
    with pytest.raises(IngestionError, match="cannot read raw source file"):
        parse_source_file(missing_path)

    bad_path = tmp_path / "bad.csv"
    bad_path.write_bytes(b"bad,header\n")
    with pytest.raises(schema.SourceValidationError):
        parse_source_file(bad_path)


# --------------------------------------------------------------------------- #
# fetch_raw_csv: cache, network, retry, validation and recovery
# --------------------------------------------------------------------------- #


VALID_PAYLOAD = minimal_csv_bytes(months=["2020-01"])


class _Network:
    """httpx.MockTransport handler that replays scripted responses."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        index = len(self.requests) - 1
        step = self.steps[index] if index < len(self.steps) else self.steps[-1]
        if callable(step) and not isinstance(step, Exception):
            step = step(request)
        if isinstance(step, Exception):
            raise step
        return step


def _ok(payload: bytes = VALID_PAYLOAD) -> httpx.Response:
    return httpx.Response(200, content=payload)


def _transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_fetch_reuses_valid_cache_without_network(tmp_path):
    dest = tmp_path / "data" / "raw" / "mta.csv"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(VALID_PAYLOAD)
    network = _Network([AssertionError("network must not be called")])

    result = fetch_raw_csv(dest, transport=_transport(network))
    assert result == {
        "mode": "cache",
        "url": schema.SOURCE_CSV_URL,
        "attempts": 0,
        "bytes": len(VALID_PAYLOAD),
        "recovered": False,
        "last_error": None,
    }
    assert network.requests == []

    offline = fetch_raw_csv(dest, offline=True, transport=_transport(network))
    assert offline == result
    assert network.requests == []
    assert dest.read_bytes() == VALID_PAYLOAD
    assert not dest.with_suffix(".csv.part").exists()


def test_fetch_offline_requires_valid_cache_and_never_uses_network(tmp_path):
    dest = tmp_path / "data" / "raw" / "mta.csv"
    with pytest.raises(IngestionError, match="offline mode requires a valid cached raw CSV"):
        fetch_raw_csv(dest, offline=True)
    assert not dest.exists()

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"not a csv")
    with pytest.raises(IngestionError, match="offline mode requires a valid cached raw CSV"):
        fetch_raw_csv(dest, offline=True)
    assert dest.read_bytes() == b"not a csv"


def test_fetch_network_success_sets_timeout_and_writes_atomically(tmp_path):
    dest = tmp_path / "nested" / "raw" / "mta.csv"
    network = _Network([_ok()])
    result = fetch_raw_csv(
        dest,
        transport=_transport(network),
        timeout=12.5,
        backoff_base=0.0,
        sleeper=lambda _: pytest.fail("no retry sleep expected on success"),
    )
    assert result["mode"] == "network"
    assert result["url"] == schema.SOURCE_CSV_URL
    assert result["attempts"] == 1
    assert result["bytes"] == len(VALID_PAYLOAD)
    assert result["rows"] == 276
    assert result["sha256"] == hashlib.sha256(VALID_PAYLOAD).hexdigest()
    assert result["recovered"] is False
    assert result["last_error"] is None
    assert dest.read_bytes() == VALID_PAYLOAD
    assert not dest.with_suffix(".csv.part").exists()

    assert len(network.requests) == 1
    request = network.requests[0]
    assert request.method == "GET"
    assert str(request.url) == schema.SOURCE_CSV_URL
    assert "transit-pulse" in request.headers["user-agent"]
    timeout = request.extensions["timeout"]
    assert set(timeout.values()) == {12.5}


def test_fetch_invalid_cache_without_refresh_triggers_network_download(tmp_path):
    dest = tmp_path / "mta.csv"
    dest.write_bytes(b"corrupt")
    network = _Network([_ok()])
    result = fetch_raw_csv(dest, transport=_transport(network))
    assert result["mode"] == "network"
    assert result["attempts"] == 1
    assert len(network.requests) == 1
    assert dest.read_bytes() == VALID_PAYLOAD


@pytest.mark.parametrize("status", [408, 425, 429, 500, 502, 503, 504])
def test_fetch_retries_retryable_http_statuses_with_backoff(tmp_path, status):
    dest = tmp_path / "mta.csv"
    network = _Network([httpx.Response(status, text="busy"), _ok()])
    sleeps: list[float] = []
    result = fetch_raw_csv(
        dest,
        transport=_transport(network),
        max_attempts=3,
        backoff_base=0.25,
        sleeper=sleeps.append,
    )
    assert result["mode"] == "network"
    assert result["attempts"] == 2
    assert sleeps == [0.25]
    assert len(network.requests) == 2
    assert dest.read_bytes() == VALID_PAYLOAD


def test_fetch_retries_503_twice_then_succeeds_with_exponential_backoff(tmp_path):
    dest = tmp_path / "mta.csv"
    network = _Network(
        [
            httpx.Response(503, text="unavailable"),
            httpx.Response(503, text="unavailable"),
            _ok(),
        ]
    )
    sleeps: list[float] = []
    result = fetch_raw_csv(
        dest,
        transport=_transport(network),
        max_attempts=4,
        backoff_base=0.5,
        sleeper=sleeps.append,
    )
    assert result["attempts"] == 3
    assert result["mode"] == "network"
    assert sleeps == [0.5, 1.0]
    assert len(network.requests) == 3


def test_fetch_retries_invalid_payload_then_accepts_valid(tmp_path):
    dest = tmp_path / "mta.csv"
    network = _Network([_ok(b"wrong,header\n"), _ok(b""), _ok(VALID_PAYLOAD)])
    sleeps: list[float] = []
    result = fetch_raw_csv(
        dest,
        transport=_transport(network),
        max_attempts=4,
        backoff_base=0.1,
        sleeper=sleeps.append,
    )
    assert result["attempts"] == 3
    assert result["mode"] == "network"
    assert sleeps == [0.1, 0.2]
    assert dest.read_bytes() == VALID_PAYLOAD
    assert not dest.with_suffix(".csv.part").exists()


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda request: httpx.ReadTimeout("read timed out", request=request),
        lambda request: httpx.ConnectError("connection refused", request=request),
        lambda request: httpx.RemoteProtocolError("protocol broken", request=request),
    ],
    ids=["timeout", "connect", "protocol"],
)
def test_fetch_retries_transport_errors_and_timeouts(tmp_path, error_factory):
    dest = tmp_path / "mta.csv"
    network = _Network([error_factory, error_factory, _ok()])
    sleeps: list[float] = []
    result = fetch_raw_csv(
        dest,
        transport=_transport(network),
        max_attempts=4,
        backoff_base=0.01,
        sleeper=sleeps.append,
    )
    assert result["attempts"] == 3
    assert sleeps == [0.01, 0.02]
    assert dest.read_bytes() == VALID_PAYLOAD


def test_fetch_does_not_retry_non_retryable_http_status(tmp_path):
    dest = tmp_path / "mta.csv"
    network = _Network([httpx.Response(404, text="not found"), _ok()])
    sleeps: list[float] = []
    with pytest.raises(IngestionError, match="non-retryable HTTP status 404"):
        fetch_raw_csv(
            dest,
            transport=_transport(network),
            max_attempts=4,
            backoff_base=0.5,
            sleeper=sleeps.append,
        )
    assert len(network.requests) == 1
    assert sleeps == []
    assert not dest.exists()
    assert not dest.with_suffix(".csv.part").exists()


def test_fetch_fails_after_exhausting_attempts_without_cache(tmp_path):
    dest = tmp_path / "mta.csv"
    network = _Network([httpx.Response(503, text="unavailable")])
    sleeps: list[float] = []
    with pytest.raises(IngestionError, match="after 3 attempt"):
        fetch_raw_csv(
            dest,
            transport=_transport(network),
            max_attempts=3,
            backoff_base=2.0,
            sleeper=sleeps.append,
        )
    assert len(network.requests) == 3
    assert sleeps == [2.0, 4.0]
    assert not dest.exists()
    assert not dest.with_suffix(".csv.part").exists()


def test_fetch_fails_when_all_payloads_are_invalid(tmp_path):
    dest = tmp_path / "mta.csv"
    network = _Network([_ok(b"bad,header\n")])
    sleeps: list[float] = []
    with pytest.raises(IngestionError, match="failed validation"):
        fetch_raw_csv(
            dest,
            transport=_transport(network),
            max_attempts=2,
            backoff_base=0.01,
            sleeper=sleeps.append,
        )
    assert len(network.requests) == 2
    assert sleeps == [0.01]
    assert not dest.exists()
    assert not dest.with_suffix(".csv.part").exists()


def test_fetch_recovers_previous_valid_cache_when_refresh_fails(tmp_path):
    dest = tmp_path / "mta.csv"
    dest.write_bytes(VALID_PAYLOAD)
    network = _Network([httpx.Response(503, text="unavailable")])
    sleeps: list[float] = []
    result = fetch_raw_csv(
        dest,
        refresh=True,
        transport=_transport(network),
        max_attempts=3,
        backoff_base=0.1,
        sleeper=sleeps.append,
    )
    assert result["mode"] == "recovered_cache"
    assert result["recovered"] is True
    assert result["attempts"] == 3
    assert result["bytes"] == len(VALID_PAYLOAD)
    assert "503" in result["last_error"]
    assert len(network.requests) == 3
    assert sleeps == [0.1, 0.2]
    assert dest.read_bytes() == VALID_PAYLOAD
    assert not dest.with_suffix(".csv.part").exists()


def test_fetch_recovery_stops_on_non_retryable_status(tmp_path):
    dest = tmp_path / "mta.csv"
    dest.write_bytes(VALID_PAYLOAD)
    network = _Network([httpx.Response(404, text="missing")])
    sleeps: list[float] = []
    result = fetch_raw_csv(
        dest,
        refresh=True,
        transport=_transport(network),
        max_attempts=5,
        backoff_base=0.1,
        sleeper=sleeps.append,
    )
    assert result["mode"] == "recovered_cache"
    assert result["recovered"] is True
    assert "404" in result["last_error"]
    assert len(network.requests) == 1
    assert sleeps == []
    assert dest.read_bytes() == VALID_PAYLOAD


def test_fetch_refresh_success_replaces_existing_cache(tmp_path):
    dest = tmp_path / "mta.csv"
    dest.write_bytes(VALID_PAYLOAD)
    rows = minimal_source_rows()
    rows[0][5] = "7"
    new_payload = rows_to_csv_bytes(rows)
    assert new_payload != VALID_PAYLOAD
    network = _Network([_ok(new_payload)])
    result = fetch_raw_csv(dest, refresh=True, transport=_transport(network))
    assert result["mode"] == "network"
    assert result["attempts"] == 1
    assert result["sha256"] == hashlib.sha256(new_payload).hexdigest()
    assert dest.read_bytes() == new_payload
    reparsed = parse_source_file(dest)
    assert reparsed.total_delays == 276 + 6
    assert reparsed.cells[0][4] == 7


def test_fetch_offline_ignores_refresh_and_serves_valid_cache(tmp_path):
    dest = tmp_path / "mta.csv"
    dest.write_bytes(VALID_PAYLOAD)
    network = _Network([AssertionError("offline must not use network")])
    result = fetch_raw_csv(dest, refresh=True, offline=True, transport=_transport(network))
    assert result["mode"] == "cache"
    assert result["attempts"] == 0
    assert network.requests == []


def test_fetch_rejects_invalid_max_attempts(tmp_path):
    dest = tmp_path / "mta.csv"
    with pytest.raises(IngestionError, match="max_attempts must be at least 1"):
        fetch_raw_csv(dest, max_attempts=0)
