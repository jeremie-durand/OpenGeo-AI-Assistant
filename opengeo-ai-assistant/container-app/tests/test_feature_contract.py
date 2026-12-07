"""Feature contract parsing: geometry forms, broken input and properties."""

import json
from datetime import datetime, timezone
from decimal import Decimal

import pytest
import shapely
from services.vector_search.features import contract
from shapely.geometry import Point, Polygon, mapping

SQUARE = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])


@pytest.mark.parametrize(
    "value",
    [
        shapely.to_wkb(SQUARE),
        bytearray(shapely.to_wkb(SQUARE)),
        memoryview(shapely.to_wkb(SQUARE)),
        shapely.to_wkb(SQUARE, hex=True),
        mapping(SQUARE),
        json.dumps(mapping(SQUARE)),
    ],
)
def test_geometry_forms(value: object) -> None:
    geometry = contract.parse_geometry(value)
    assert geometry is not None
    assert geometry.equals(SQUARE)


@pytest.mark.parametrize(
    "value",
    [None, b"not wkb", "zz", "{bad json", {"type": "Nope"}, 42, Point()],
)
def test_broken_or_empty_geometry_is_none(value: object) -> None:
    assert contract.parse_geometry(value) is None


def test_self_intersecting_polygon_is_repaired() -> None:
    bowtie = Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
    geometry = contract.parse_geometry(shapely.to_wkb(bowtie))
    assert geometry is not None and geometry.is_valid


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, {}),
        ('{"a": 1}', {"a": 1}),
        ("not json", {}),
        ("[1, 2]", {}),
        ([1, 2], {}),
        ({"a": {"b": [1]}}, {"a": {"b": [1]}}),
    ],
)
def test_normalize_properties(value: object, expected: dict) -> None:
    assert contract.normalize_properties(value) == expected


def test_non_serializable_values_become_strings() -> None:
    when = datetime(2024, 5, 1, tzinfo=timezone.utc)
    props = contract.normalize_properties({"d": Decimal("1.5"), "t": when, 3: "x"})
    assert props == {"d": "1.5", "t": "2024-05-01T00:00:00+00:00", "3": "x"}
    json.dumps(props)


def test_non_finite_numbers_become_null() -> None:
    props = contract.normalize_properties(
        {"x": float("nan"), "y": [float("inf"), 1.5], "z": 2}
    )
    assert props == {"x": None, "y": [None, 1.5], "z": 2}
    json.dumps(props, allow_nan=False)


def test_nested_values_keep_their_structure() -> None:
    when = datetime(2024, 5, 1, tzinfo=timezone.utc)
    props = contract.normalize_properties(
        {"a": {"t": when, "n": 1, "d": Decimal("2")}, "b": ({"c": when},)}
    )
    assert props == {
        "a": {"t": "2024-05-01T00:00:00+00:00", "n": 1, "d": "2"},
        "b": [{"c": "2024-05-01T00:00:00+00:00"}],
    }


def test_non_finite_score_becomes_none() -> None:
    hit = contract.make_hit("l", 1, mapping(Point(0, 0)), {}, float("nan"))
    assert hit is not None and hit.score is None


def test_drop_warning_names_only_layer_and_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING"):
        contract.make_hit("rep\norts", "4\r2", b"garbage", {"secret": "text"})
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "\n" not in message and "\r" not in message
    assert "rep orts/4 2" in message
    assert "secret" not in message


def test_make_hit_builds_or_drops() -> None:
    hit = contract.make_hit(
        "reports", 42, mapping(Point(1, 2)), '{"name": "A"}', 0.9, "2024-01-01"
    )
    assert hit is not None
    assert (hit.layer, hit.id, hit.score, hit.datetime) == (
        "reports",
        "42",
        0.9,
        "2024-01-01",
    )
    assert hit.properties == {"name": "A"}
    assert contract.make_hit("reports", 1, None, {}) is None


def test_layer_label_falls_back_to_id() -> None:
    assert contract.FeatureLayer("parcels", "semantic").label == "parcels"
    assert contract.FeatureLayer("p", "semantic", title="Parcels").label == "Parcels"
