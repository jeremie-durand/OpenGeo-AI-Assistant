"""Feature page compaction: simplification, rounding and the byte budget."""

import math

import pytest
from services.vector_search.features import geometry as fg
from services.vector_search.features.contract import FeatureHit
from shapely.geometry import LineString, Point, Polygon, shape


def circle(vertices: int, radius: float = 0.01, x: float = -71.9) -> Polygon:
    """Return a detailed polygon with *vertices* points around (x, 45.4)."""
    return Polygon(
        [
            (
                x + radius * math.cos(2 * math.pi * i / vertices),
                45.4 + radius * math.sin(2 * math.pi * i / vertices),
            )
            for i in range(vertices)
        ]
    )


def hit(geometry: object, feature_id: str = "1", score: object = 0.8) -> FeatureHit:
    """Return a hit in layer `parcels`."""
    return FeatureHit("parcels", feature_id, geometry, {"name": "A"}, score)


def vertex_count(feature: dict) -> int:
    """Return the number of exterior vertices of a GeoJSON polygon feature."""
    return len(feature["geometry"]["coordinates"][0])


def test_detailed_polygon_loses_vertices_and_stays_valid() -> None:
    features, trimmed = fg.simplify_page([hit(circle(5000))])
    assert trimmed == 0
    assert vertex_count(features[0]) < 5000
    assert shape(features[0]["geometry"]).is_valid


def test_point_is_unchanged_apart_from_rounding() -> None:
    features, _ = fg.simplify_page([hit(Point(-71.123456789, 45.987654321))])
    assert features[0]["geometry"] == {
        "type": "Point",
        "coordinates": (-71.123457, 45.987654),
    }


def test_feature_shape_and_internal_keys() -> None:
    feature = fg.simplify_page([hit(Point(1, 2), "42")])[0][0]
    assert feature["type"] == "Feature"
    assert feature["id"] == "42"
    assert feature["properties"] == {"name": "A", "_layer": "parcels", "_score": 0.8}
    structured = fg.simplify_page([hit(Point(1, 2), score=None)])[0][0]
    assert "_score" not in structured["properties"]


def test_tolerance_grows_with_extent() -> None:
    small = fg.page_tolerance([hit(Point(0, 0)), hit(Point(0.01, 0.01))])
    large = fg.page_tolerance([hit(Point(0, 0)), hit(Point(10, 10))])
    assert large > small
    assert fg.page_tolerance([hit(Point(0, 0))]) == fg.MIN_TOLERANCE


def test_line_is_simplified() -> None:
    line = LineString([(i / 1000, (i % 2) * 1e-9) for i in range(1000)])
    feature = fg.simplify_page([hit(line)])[0][0]
    assert len(feature["geometry"]["coordinates"]) < 1000


def test_oversized_page_gets_coarser_before_trimming() -> None:
    hits = [hit(circle(2000, x=-71.9 + i * 0.05), str(i)) for i in range(3)]
    fine, _ = fg.simplify_page(hits)
    budget = sum(fg._size(f) for f in fine) - 1
    coarse, trimmed = fg.simplify_page(hits, budget=budget)
    assert trimmed == 0
    assert vertex_count(coarse[0]) < vertex_count(fine[0])


def test_page_still_too_large_is_trimmed_from_the_end() -> None:
    hits = [hit(Point(i, i), str(i)) for i in range(10)]
    features, trimmed = fg.simplify_page(hits, budget=300)
    assert trimmed > 0
    assert [f["id"] for f in features] == [str(i) for i in range(len(features))]
    assert len(features) + trimmed == 10
    assert sum(fg._size(feature) for feature in features) <= 300


def test_single_oversized_feature_is_still_returned() -> None:
    hits = [hit(circle(4000), "big"), hit(Point(0, 0), "next")]
    features, trimmed = fg.simplify_page(hits, budget=10)
    assert [feature["id"] for feature in features] == ["big"]
    assert trimmed == 1


def test_tolerance_formula_is_pinned() -> None:
    page = [hit(Point(0, 0)), hit(Point(2, 1))]
    assert fg.page_tolerance(page) == 2 / fg.TOLERANCE_DIVISOR


def test_tolerance_across_the_antimeridian() -> None:
    fiji = [hit(Point(179.9, -17.8)), hit(Point(-179.9, -17.9))]
    assert fg.page_tolerance(fiji) == pytest.approx(0.2 / fg.TOLERANCE_DIVISOR)
    world = [hit(Point(-170, 0)), hit(Point(0, 0)), hit(Point(170, 0))]
    assert fg.page_tolerance(world) == pytest.approx(190 / fg.TOLERANCE_DIVISOR)


def test_rounding_never_makes_a_tiny_polygon_invalid() -> None:
    sliver = Polygon([(0, 0), (1e-7, 0), (1e-7, 1e-7), (0, 1e-7)])
    feature = fg.simplify_page([hit(sliver)])[0][0]
    assert shape(feature["geometry"]).is_valid


def test_empty_page() -> None:
    assert fg.simplify_page([]) == ([], 0)
