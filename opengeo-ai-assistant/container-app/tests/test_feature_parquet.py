"""Parquet feature search: real DuckDB on a temporary GeoParquet-like file."""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence

import duckdb
import pytest
import shapely
from services.vector_search.backends.base import (
    BackendConfigError,
    BackendUnavailableError,
    FeatureQuery,
)
from services.vector_search.backends.parquet import ParquetBackend
from shapely.geometry import Point, box

UTC = timezone.utc
FEATURES = [
    # id, layer, embedding, geometry, datetime
    ("1", "reports", [1.0, 0.0, 0.0], Point(-71.9, 45.4), datetime(2024, 4, 2)),
    ("2", "reports", [0.9, 0.1, 0.0], Point(-71.85, 45.38), datetime(2023, 6, 1)),
    ("3", "parcels", [0.8, 0.2, 0.0], box(-71.95, 45.35, -71.9, 45.4), None),
    ("4", "reports", [0.0, 1.0, 0.0], Point(-73.6, 45.5), datetime(2024, 1, 5)),
    ("5", "islands", [0.7, 0.3, 0.0], box(179.5, -17.0, 180.0, -16.5), None),
]


def write_features(
    path: Path,
    features: Sequence[Any] = FEATURES,
    columns: Optional[List[str]] = None,
    geom_override: Optional[bytes] = None,
    bounds: Optional[Sequence[float]] = None,
) -> None:
    """Write *features* to *path* with the Parquet feature contract columns."""
    rows = []
    for feature_id, layer, embedding, geometry, when in features:
        minx, miny, maxx, maxy = bounds or geometry.bounds
        rows.append(
            (
                feature_id,
                layer,
                f"text {feature_id}",
                embedding,
                geom_override or shapely.to_wkb(geometry),
                when.replace(tzinfo=UTC) if when else None,
                json.dumps({"name": f"Feature {feature_id}"}),
                minx,
                miny,
                maxx,
                maxy,
            )
        )
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE f (id VARCHAR, layer VARCHAR, text VARCHAR, "
            "embedding FLOAT[], geom BLOB, datetime TIMESTAMPTZ, properties VARCHAR, "
            "minx DOUBLE, miny DOUBLE, maxx DOUBLE, maxy DOUBLE)"
        )
        connection.executemany(f"INSERT INTO f VALUES ({', '.join('?' * 11)})", rows)
        select = ", ".join(columns) if columns else "*"
        connection.execute(
            f"COPY (SELECT {select} FROM f) TO '{path}' (FORMAT parquet)"
        )


@pytest.fixture
def backend(tmp_path: Path) -> ParquetBackend:
    path = tmp_path / "features.parquet"
    write_features(path)
    return ParquetBackend(str(path), False, str(tmp_path))


def search(backend: ParquetBackend, **kwargs: Any) -> List[str]:
    """Return the ids a feature search returns."""
    query = FeatureQuery("q", kwargs.pop("k", 10), vector=[1.0, 0.0, 0.0], **kwargs)
    hits = asyncio.run(backend.search_features(query))
    return [hit.id for hit in hits]


def test_ranks_by_similarity_with_properties(backend: ParquetBackend) -> None:
    query = FeatureQuery("q", 2, vector=[1.0, 0.0, 0.0])
    hits = asyncio.run(backend.search_features(query))
    assert [hit.id for hit in hits] == ["1", "2"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].properties == {"name": "Feature 1"}
    assert hits[0].layer == "reports"
    assert hits[0].geometry.equals(Point(-71.9, 45.4))
    assert hits[0].datetime.startswith("2024-04-02")


def test_bbox_filter(backend: ParquetBackend) -> None:
    sherbrooke = (-72.0, 45.3, -71.8, 45.5)
    assert search(backend, bbox=sherbrooke) == ["1", "2", "3"]


def test_query_crossing_the_antimeridian(backend: ParquetBackend) -> None:
    assert search(backend, bbox=(179.0, -18.0, -179.0, -16.0)) == ["5"]


def test_stored_box_crossing_the_antimeridian(tmp_path: Path) -> None:
    path = tmp_path / "fiji.parquet"
    fiji = [("f", "islands", [1.0, 0.0, 0.0], Point(179.9, -17.0), None)]
    write_features(path, fiji, bounds=(179.5, -17.5, -179.5, -16.5))
    backend = ParquetBackend(str(path), False, str(tmp_path))
    assert search(backend, bbox=(179.0, -18.0, 180.0, -16.0)) == ["f"]
    assert search(backend, bbox=(-180.0, -18.0, -179.0, -16.0)) == ["f"]
    assert search(backend, bbox=(0.0, -18.0, 10.0, -16.0)) == []


def test_equal_scores_page_without_overlap(tmp_path: Path) -> None:
    path = tmp_path / "ties.parquet"
    same = [
        (str(i), "reports", [1.0, 0.0, 0.0], Point(-71.9, 45.4), None) for i in range(6)
    ]
    write_features(path, same)
    backend = ParquetBackend(str(path), False, str(tmp_path))
    pages = [search(backend, k=2, offset=offset) for offset in (0, 2, 4)]
    flat = [feature_id for page in pages for feature_id in page]
    assert sorted(flat) == [str(i) for i in range(6)]
    assert flat == sorted(flat)


def test_unembedded_rows_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "unembedded.parquet"
    write_features(path, [("u", "reports", None, Point(0, 0), None), *FEATURES[:1]])
    backend = ParquetBackend(str(path), False, str(tmp_path))
    assert search(backend) == ["1"]


def test_interval_excludes_undated_rows(backend: ParquetBackend) -> None:
    year_2024 = (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC))
    assert search(backend, interval=year_2024) == ["1", "4"]


def test_layer_filter(backend: ParquetBackend) -> None:
    assert search(backend, layers=("parcels", "islands")) == ["3", "5"]


def test_offset_pages_do_not_overlap(backend: ParquetBackend) -> None:
    first = search(backend, k=2)
    second = search(backend, k=2, offset=2)
    assert first == ["1", "2"] and second == ["3", "5"]
    assert not set(first) & set(second)


def test_bad_geometry_rows_are_dropped(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    write_features(path, FEATURES[:1], geom_override=b"junk")
    backend = ParquetBackend(str(path), False, str(tmp_path))
    assert search(backend) == []
    hits = asyncio.run(
        backend.search_features(FeatureQuery("q", 5, vector=[1.0, 0.0, 0.0]))
    )
    assert hits.scanned == 1


def test_null_geometry_and_bbox_never_match(tmp_path: Path) -> None:
    path = tmp_path / "nulls.parquet"
    write_features(path)
    with duckdb.connect() as connection:
        connection.execute(
            f"COPY (SELECT * FROM read_parquet('{path}') UNION ALL "
            "SELECT '9', 'reports', 't', [1.0, 0.0, 0.0]::FLOAT[], NULL, NULL, "
            "'{}', NULL, NULL, NULL, NULL) "
            f"TO '{tmp_path / 'with_nulls.parquet'}' (FORMAT parquet)"
        )
    backend = ParquetBackend(str(tmp_path / "with_nulls.parquet"), False, str(tmp_path))
    assert "9" not in search(backend, k=10)
    assert "9" not in search(backend, k=10, bbox=(-180.0, -90.0, 179.0, 90.0))
    assert search(backend, k=2) == ["1", "2"]


def test_check_passes_and_reports_dimension_mismatch(backend: ParquetBackend) -> None:
    asyncio.run(backend.check_features(3))
    with pytest.raises(BackendConfigError, match="3 dimensions.*384"):
        asyncio.run(backend.check_features(384))


def test_missing_bbox_columns_are_named(tmp_path: Path) -> None:
    path = tmp_path / "nobbox.parquet"
    columns = ["id", "layer", "text", "embedding", "geom", "datetime", "properties"]
    write_features(path, columns=columns)
    backend = ParquetBackend(str(path), False, str(tmp_path))
    with pytest.raises(BackendConfigError) as error:
        asyncio.run(backend.check_features(3))
    assert "minx" in str(error.value) and "maxy" in str(error.value)


def test_missing_file(tmp_path: Path) -> None:
    backend = ParquetBackend(str(tmp_path / "none.parquet"), False, str(tmp_path))
    with pytest.raises(BackendConfigError, match="does not exist"):
        asyncio.run(backend.check_features(3))
    with pytest.raises(BackendUnavailableError):
        search(backend)


def test_layers(backend: ParquetBackend) -> None:
    layers = asyncio.run(backend.feature_layers())
    assert [layer.layer for layer in layers] == ["islands", "parcels", "reports"]
    assert {layer.method for layer in layers} == {"semantic"}


def test_feature_reads_never_modify_the_file(backend: ParquetBackend) -> None:
    path = Path(backend.location)
    before = path.stat().st_mtime_ns
    search(backend)
    asyncio.run(backend.check_features(3))
    asyncio.run(backend.feature_layers())
    assert path.stat().st_mtime_ns == before
