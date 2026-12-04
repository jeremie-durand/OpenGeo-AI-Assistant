"""PostgreSQL feature search: generated SQL, view checks and layers."""

import asyncio
import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pytest
import shapely
from services.vector_search.backends.base import BackendConfigError, FeatureQuery
from services.vector_search.backends.postgres import PostgresBackend
from shapely.geometry import Point

WRITE_RE = re.compile(r"^\s*(INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)", re.I)
FEATURE_COLUMNS = {
    "id": -1,
    "layer": -1,
    "text": -1,
    "embedding": 384,
    "geom": -1,
    "datetime": -1,
    "properties": -1,
}
POINT_WKB = shapely.to_wkb(Point(-71.9, 45.4))


def row(**values: Any) -> Dict[str, Any]:
    """Return a feature row with defaults for unspecified columns."""
    base = {
        "layer": "reports",
        "id": "1",
        "score": 0.9,
        "geom": POINT_WKB,
        "properties": json.dumps({"name": "Flood A"}),
        "datetime": datetime(2024, 4, 2, tzinfo=timezone.utc),
    }
    return {**base, **values}


class FakeConnection:
    """Records statements; answers catalog and search queries from fixtures."""

    def __init__(
        self,
        relations: Optional[Dict[str, Dict[str, int]]] = None,
        rows: Optional[List[Dict[str, Any]]] = None,
        sample_dims: Optional[int] = None,
        layer_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.statements: List[Tuple[str, Tuple[Any, ...]]] = []
        self.relations = (
            {"opengeo_search_features": FEATURE_COLUMNS}
            if relations is None
            else relations
        )
        self.rows = [row()] if rows is None else rows
        self.sample_dims = sample_dims
        self.layer_rows = layer_rows or []

    async def fetch(self, sql: str, *args: Any) -> List[Dict[str, Any]]:
        self.statements.append((sql, args))
        if "pg_attribute" in sql:
            columns = self.relations.get(args[0], {})
            return [{"attname": k, "atttypmod": v} for k, v in columns.items()]
        if "score" in sql:
            return self.rows
        return self.layer_rows

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self.statements.append((sql, args))
        return self.sample_dims


def make(connection: FakeConnection) -> PostgresBackend:
    async def factory() -> FakeConnection:
        return connection

    return PostgresBackend("postgresql://db/geo", "unused", True, 5.0, factory)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_search_binds_every_filter() -> None:
    connection = FakeConnection()
    query = FeatureQuery(
        "flood",
        51,
        offset=50,
        layers=("reports",),
        vector=[0.1, 0.2],
        bbox=(-72.0, 45.3, -71.8, 45.5),
        interval=(
            datetime(2024, 1, 1, tzinfo=timezone.utc),
            datetime(2024, 12, 31, tzinfo=timezone.utc),
        ),
    )
    hits = run(make(connection).search_features(query))
    sql, args = connection.statements[0]
    assert '"opengeo_search_features"' in sql
    assert (
        "ORDER BY embedding <=> $1 FETCH FIRST ($2::int + $3::int) ROWS WITH TIES) "
        "AS ranked" in sql
    )
    assert "ORDER BY distance, layer, id LIMIT $2 OFFSET $3" in sql
    assert "WHERE embedding IS NOT NULL AND" in sql
    assert "ST_MakeEnvelope($4, $5, $6, $7, 4326)" in sql
    assert "datetime IS NOT NULL AND datetime >= $8 AND datetime <= $9" in sql
    assert "layer = ANY($10::text[])" in sql
    assert "-72.0" not in sql and "2024" not in sql and "reports" not in sql
    assert args[:3] == ([0.1, 0.2], 51, 50)
    assert args[-1] == ["reports"]
    assert hits[0].layer == "reports" and hits[0].score == 0.9
    assert hits[0].properties == {"name": "Flood A"}
    assert hits[0].geometry.equals(Point(-71.9, 45.4))


def test_search_never_selects_text_or_embedding_values() -> None:
    connection = FakeConnection()
    run(make(connection).search_features(FeatureQuery("q", 5, vector=[1.0])))
    select = connection.statements[0][0].split("FROM")[0]
    assert " text" not in select and "embedding," not in select
    assert "embedding AS" not in select


def test_search_without_filters_is_unconstrained() -> None:
    connection = FakeConnection()
    run(make(connection).search_features(FeatureQuery("q", 5, vector=[1.0])))
    sql, args = connection.statements[0]
    assert "WHERE embedding IS NOT NULL AND geom IS NOT NULL AND TRUE AND TRUE" in sql
    assert args == ([1.0], 5, 0)


def test_null_geometries_never_match_a_bbox() -> None:
    connection = FakeConnection()
    query = FeatureQuery("q", 5, vector=[1.0], bbox=(-72.0, 45.3, -71.8, 45.5))
    run(make(connection).search_features(query))
    sql = connection.statements[0][0]
    assert "geom IS NULL" not in sql
    assert "(geom IS NOT NULL AND (ST_Intersects" in sql


def test_search_splits_antimeridian_bbox() -> None:
    connection = FakeConnection()
    query = FeatureQuery("q", 3, vector=[1.0], bbox=(170.0, -50.0, -170.0, -30.0))
    run(make(connection).search_features(query))
    sql, args = connection.statements[0]
    assert sql.count("ST_Intersects") == 2
    assert args[3:] == (170.0, -50.0, 180.0, -30.0, -180.0, -50.0, -170.0, -30.0)


def test_rows_with_bad_geometry_are_dropped() -> None:
    connection = FakeConnection(rows=[row(geom=b"junk"), row(id="2")])
    hits = run(make(connection).search_features(FeatureQuery("q", 5, vector=[1.0])))
    assert [hit.id for hit in hits] == ["2"]
    assert hits.scanned == 2


def test_search_needs_a_vector() -> None:
    with pytest.raises(BackendConfigError):
        run(make(FakeConnection()).search_features(FeatureQuery("q", 5)))


def test_missing_view_names_view_and_columns() -> None:
    with pytest.raises(BackendConfigError) as error:
        run(make(FakeConnection(relations={})).check_features(384))
    message = str(error.value)
    assert "opengeo_search_features" in message
    assert "layer" in message and "properties" in message


def test_missing_column_is_named() -> None:
    columns = {k: v for k, v in FEATURE_COLUMNS.items() if k != "properties"}
    connection = FakeConnection(relations={"opengeo_search_features": columns})
    with pytest.raises(BackendConfigError, match="missing the columns: properties"):
        run(make(connection).check_features(384))


def test_dimension_mismatch_states_both() -> None:
    columns = {**FEATURE_COLUMNS, "embedding": 1536}
    connection = FakeConnection(relations={"opengeo_search_features": columns})
    with pytest.raises(BackendConfigError, match="1536.*384"):
        run(make(connection).check_features(384))


def test_untyped_vector_column_reads_one_row() -> None:
    columns = {**FEATURE_COLUMNS, "embedding": -1}
    connection = FakeConnection(
        relations={"opengeo_search_features": columns}, sample_dims=384
    )
    run(make(connection).check_features(384))
    assert "vector_dims(embedding)" in connection.statements[-1][0]


def test_layers_from_distinct_values() -> None:
    connection = FakeConnection(
        layer_rows=[{"layer": "parcels", "title": None, "description": None}]
    )
    layers = run(make(connection).feature_layers())
    assert [(layer.layer, layer.label) for layer in layers] == [("parcels", "parcels")]
    assert "SELECT DISTINCT layer" in connection.statements[-1][0]


def test_layers_view_supplies_titles() -> None:
    connection = FakeConnection(
        relations={
            "opengeo_search_features": FEATURE_COLUMNS,
            "opengeo_search_feature_layers": {
                "layer": -1,
                "title": -1,
                "description": -1,
            },
        },
        layer_rows=[
            {"layer": "reports", "title": "Flood reports", "description": "Citizen"}
        ],
    )
    layers = run(make(connection).feature_layers())
    assert layers[0].label == "Flood reports"
    assert layers[0].description == "Citizen"
    sql = connection.statements[-1][0]
    assert "SELECT layer, title, description FROM" in sql
    assert '"opengeo_search_feature_layers"' in sql


def test_layers_view_without_description_selects_null() -> None:
    connection = FakeConnection(
        relations={
            "opengeo_search_features": FEATURE_COLUMNS,
            "opengeo_search_feature_layers": {"layer": -1, "title": -1},
        },
        layer_rows=[
            {"layer": "reports", "title": "Flood reports", "description": None}
        ],
    )
    layers = run(make(connection).feature_layers())
    assert layers[0].label == "Flood reports"
    assert (
        "SELECT layer, title, NULL AS description FROM" in connection.statements[-1][0]
    )


def test_layers_view_without_layer_column_falls_back_to_distinct() -> None:
    connection = FakeConnection(
        relations={
            "opengeo_search_features": FEATURE_COLUMNS,
            "opengeo_search_feature_layers": {"name": -1},
        },
        layer_rows=[{"layer": "reports", "title": None, "description": None}],
    )
    run(make(connection).feature_layers())
    assert "SELECT DISTINCT layer" in connection.statements[-1][0]


def test_feature_methods_never_write() -> None:
    connection = FakeConnection()
    backend = make(connection)
    run(backend.check_features(384))
    run(backend.feature_layers())
    run(backend.search_features(FeatureQuery("q", 5, vector=[1.0])))
    assert not any(WRITE_RE.match(sql) for sql, _ in connection.statements)


POSTGRES_URL = os.getenv("VECTOR_TEST_POSTGRES_URL", "")


@pytest.mark.skipif(not POSTGRES_URL, reason="VECTOR_TEST_POSTGRES_URL is not set")
def test_integration_feature_view() -> None:
    table = f"opengeo_test.features_{uuid.uuid4().hex[:8]}"
    backend = PostgresBackend(POSTGRES_URL, "unused", True, 10.0)

    async def scenario() -> None:
        async with backend._connection() as connection:
            await connection.execute("CREATE SCHEMA IF NOT EXISTS opengeo_test")
            await connection.execute(
                f"CREATE TABLE {table} (id text, layer text, text text, "
                "embedding vector(3), geom geometry(Geometry, 4326), "
                "datetime timestamptz, properties jsonb)"
            )
            await connection.execute(
                f"INSERT INTO {table} VALUES "
                "('1', 'reports', 'flooded basement', '[1,0,0]', "
                "ST_SetSRID(ST_MakePoint(-71.9, 45.4), 4326), "
                "'2024-04-02T00:00:00Z', '{\"name\": \"A\"}'), "
                "('2', 'reports', 'fallen tree', '[0,1,0]', "
                "ST_SetSRID(ST_MakePoint(-60, 50), 4326), NULL, '{}'), "
                "('t3', 'ties', 'same', '[0,0,1]', "
                "ST_SetSRID(ST_MakePoint(0, 0), 4326), NULL, '{}'), "
                "('t2', 'ties', 'same', '[0,0,1]', "
                "ST_SetSRID(ST_MakePoint(0, 0), 4326), NULL, '{}'), "
                "('t1', 'ties', 'same', '[0,0,1]', "
                "ST_SetSRID(ST_MakePoint(0, 0), 4326), NULL, '{}'), "
                "('n', 'ties', 'unembedded', NULL, "
                "ST_SetSRID(ST_MakePoint(0, 0), 4326), NULL, '{}')"
            )
        try:
            async with backend._connection() as connection:
                await connection.execute(
                    f"CREATE VIEW opengeo_search_features AS SELECT * FROM {table}"
                )
            await backend.check_features(3)
            with pytest.raises(BackendConfigError, match="3 dimensions.*384"):
                await backend.check_features(384)
            sherbrooke = FeatureQuery(
                "q", 5, vector=[1.0, 0.0, 0.0], bbox=(-72.0, 45.3, -71.8, 45.5)
            )
            hits = await backend.search_features(sherbrooke)
            assert [(h.id, h.properties) for h in hits] == [("1", {"name": "A"})]
            assert hits[0].score == pytest.approx(1.0)
            paged = await backend.search_features(
                FeatureQuery("q", 1, offset=1, vector=[1.0, 0.0, 0.0])
            )
            assert [h.id for h in paged] == ["2"]
            dated = await backend.search_features(
                FeatureQuery(
                    "q",
                    5,
                    vector=[0.0, 1.0, 0.0],
                    interval=(
                        datetime(2024, 1, 1, tzinfo=timezone.utc),
                        datetime(2024, 12, 31, tzinfo=timezone.utc),
                    ),
                )
            )
            assert [h.id for h in dated] == ["1"]
            pages = [
                await backend.search_features(
                    FeatureQuery(
                        "q", 2, offset=offset, layers=("ties",), vector=[0.0, 0.0, 1.0]
                    )
                )
                for offset in (0, 2)
            ]
            ids = [hit.id for page in pages for hit in page]
            assert ids == ["t1", "t2", "t3"]
            layers = await backend.feature_layers()
            assert [layer.layer for layer in layers] == ["reports", "ties"]
        finally:
            async with backend._connection() as connection:
                await connection.execute("DROP VIEW IF EXISTS opengeo_search_features")
                await connection.execute(f"DROP TABLE {table}")

    run(scenario())
