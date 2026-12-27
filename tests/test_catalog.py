"""Catalog interface tests."""

from __future__ import annotations

import json
import math
from datetime import date

import pytest

import engine
from engine import schema
from tests.helpers import _assert_json_safe


def test_catalog_contract_shape_and_types():
    catalog = engine.catalog()
    assert set(catalog) == {
        "title",
        "description",
        "source",
        "source_url",
        "snapshot",
        "methods",
        "controls",
    }
    for key in ("title", "description", "source", "source_url", "snapshot"):
        assert isinstance(catalog[key], str) and catalog[key].strip()
    assert isinstance(catalog["methods"], list)
    assert len(catalog["methods"]) >= 4
    assert all(isinstance(item, str) and item.strip() for item in catalog["methods"])
    assert isinstance(catalog["controls"], list)
    assert 3 <= len(catalog["controls"]) <= 6
    _assert_json_safe(catalog)
    json.dumps(catalog, allow_nan=False)


def test_catalog_source_url_and_snapshot_evidence():
    catalog = engine.catalog()
    assert catalog["source_url"] == schema.SOURCE_CSV_URL
    assert catalog["source_url"].startswith("https://data.ny.gov/resource/9zbp-wz3y.csv")
    assert "MTA" in catalog["source"]
    assert "NY Open Data" in catalog["source"]
    assert "9zbp-wz3y" in catalog["source"]
    assert "2020-01" in catalog["snapshot"]
    assert "2026-11" in catalog["snapshot"]
    assert "83 months" in catalog["snapshot"]
    assert "CSV export" in catalog["snapshot"]
    assert "19,794 reported cells" in catalog["snapshot"]
    assert "2,965,441 delayed trains" in catalog["snapshot"]
    assert catalog["title"] == "Transit Pulse"


def test_catalog_controls_follow_type_rules():
    catalog = engine.catalog()
    controls = {control["key"]: control for control in catalog["controls"]}
    assert list(controls) == ["line", "category", "period", "threshold", "start", "end"]
    assert len(catalog["controls"]) == len(controls)

    for control in catalog["controls"]:
        assert {"key", "label", "type", "default"} <= set(control)
        assert isinstance(control["key"], str) and control["key"]
        assert isinstance(control["label"], str) and control["label"]
        kind = control["type"]
        assert kind in {"select", "range", "date"}
        if kind == "select":
            assert set(control) == {"key", "label", "type", "default", "options"}
            options = control["options"]
            assert isinstance(options, list) and len(options) >= 2
            values = []
            for option in options:
                assert set(option) == {"value", "label"}
                assert isinstance(option["value"], str) and option["value"]
                assert isinstance(option["label"], str) and option["label"]
                values.append(option["value"])
            assert len(values) == len(set(values))
            assert isinstance(control["default"], str)
            assert control["default"] in values
        elif kind == "range":
            assert set(control) == {
                "key",
                "label",
                "type",
                "default",
                "min",
                "max",
                "step",
                "unit",
            }
            for key in ("min", "max", "step", "default"):
                assert isinstance(control[key], (int, float))
                assert not isinstance(control[key], bool)
                assert math.isfinite(float(control[key]))
            assert control["min"] < control["max"]
            assert control["step"] > 0
            assert control["min"] <= control["default"] <= control["max"]
            assert isinstance(control["unit"], str) and control["unit"]
        else:
            assert set(control) == {"key", "label", "type", "default", "min", "max"}
            parsed = {}
            for key in ("min", "max", "default"):
                assert isinstance(control[key], str)
                parsed[key] = date.fromisoformat(control[key])
                assert date.fromisoformat(control[key]).isoformat() == control[key]
            assert parsed["min"] <= parsed["default"] <= parsed["max"]

    lines = [option["value"] for option in controls["line"]["options"]]
    assert lines == ["all", *schema.LINES]
    assert len(lines) == 24
    categories = [option["value"] for option in controls["category"]["options"]]
    assert categories == ["all", *schema.CATEGORIES]
    periods = [option["value"] for option in controls["period"]["options"]]
    assert periods == ["1", "2", "all"]
    assert [controls["period"]["default"]] == ["1"]
    assert controls["line"]["default"] == "A"
    assert controls["category"]["default"] == "all"
    assert controls["threshold"]["default"] == 1800
    assert controls["start"]["default"] == "2024-01-01"
    assert controls["end"]["default"] == "2026-11-01"


def test_catalog_is_deterministic():
    assert engine.catalog() == engine.catalog()


@pytest.mark.parametrize("key", ["line", "category", "period", "threshold", "start", "end"])
def test_each_control_key_is_unique(key):
    keys = [control["key"] for control in engine.catalog()["controls"]]
    assert keys.count(key) == 1
