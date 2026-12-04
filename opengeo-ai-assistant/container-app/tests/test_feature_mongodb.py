"""MongoDB feature search: pipeline shape, index checks and layers."""

import asyncio
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pytest
from services.vector_search.backends.base import (
    BackendConfigError,
    BackendNotReadyError,
    FeatureQuery,
)
from services.vector_search.backends.mongodb import (
    FEATURE_FILTER_FIELDS,
    MongoBackend,
    feature_filter,
    index_definition,
)

UTC = timezone.utc
WRITES = {"bulk_write", "delete_many", "create_search_index", "drop_search_index"}
SAMPLE = {
    "id": "1",
    "layer": "reports",
    "text": "flooded basement",
    "embedding": [0.1] * 384,
    "geom": {"type": "Point", "coordinates": [-71.9, 45.4]},
    "minx": -71.9,
    "miny": 45.4,
    "maxx": -71.9,
    "maxy": 45.4,
}


class FakeCursor:
    def __init__(self, rows: List[Dict[str, Any]]) -> None:
        self.rows = rows

    async def to_list(self, length: Optional[int] = None) -> List[Dict[str, Any]]:
        return self.rows


class FakeCollection:
    """Records calls; answers from canned rows, index states and layer values."""

    def __init__(
        self,
        indexes: Optional[List[Dict[str, Any]]] = None,
        sample: Optional[Dict[str, Any]] = SAMPLE,
        rows: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.calls: List[tuple] = []
        self.indexes = [feature_index(384)] if indexes is None else indexes
        self.sample = sample
        self.rows = rows if rows is not None else [row()]

    async def aggregate(self, pipeline: List[Dict[str, Any]]) -> FakeCursor:
        self.calls.append(("aggregate", pipeline))
        return FakeCursor(self.rows)

    async def list_search_indexes(self, name: str) -> FakeCursor:
        self.calls.append(("list_search_indexes", name))
        return FakeCursor(self.indexes)

    async def find_one(
        self, query: Dict[str, Any], projection: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        self.calls.append(("find_one", query, projection))
        return self.sample

    async def distinct(self, key: str) -> List[Any]:
        self.calls.append(("distinct", key))
        return self.layer_values

    layer_values: List[Any] = ["reports", None, "parcels"]


def row(**values: Any) -> Dict[str, Any]:
    """Return a projected feature row."""
    base = {
        "id": "1",
        "layer": "reports",
        "geom": {"type": "Point", "coordinates": [-71.9, 45.4]},
        "properties": {"name": "A"},
        "datetime": datetime(2024, 4, 2, tzinfo=UTC),
        "score": 0.95,
    }
    return {**base, **values}


def feature_index(
    dimension: int, queryable: bool = True, filters: Any = FEATURE_FILTER_FIELDS
) -> Dict[str, Any]:
    """Return an index description with the given filter paths."""
    fields = [{"type": "vector", "path": "embedding", "numDimensions": dimension}]
    fields += [{"type": "filter", "path": name} for name in filters]
    return {
        "name": "opengeo_feature_index",
        "queryable": queryable,
        "latestDefinition": {"fields": fields},
    }


def make(collection: FakeCollection) -> MongoBackend:
    return MongoBackend(
        "mongodb://db/geo",
        "geo",
        "opengeo_search_features",
        "opengeo_feature_index",
        True,
        5.0,
        lambda: collection,
    )


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_pipeline_pages_filters_and_projects() -> None:
    rows = [row(id=str(i), score=1.0 - i / 100) for i in range(60)]
    collection = FakeCollection(rows=rows)
    query = FeatureQuery(
        "flood",
        51,
        offset=50,
        layers=("reports",),
        vector=[0.1, 0.2],
        bbox=(-72.0, 45.3, -71.8, 45.5),
        interval=(datetime(2024, 1, 1, tzinfo=UTC), None),
    )
    hits = run(make(collection).search_features(query))
    pipeline = collection.calls[0][1]
    stage = pipeline[0]["$vectorSearch"]
    assert stage["index"] == "opengeo_feature_index"
    assert (stage["limit"], stage["numCandidates"]) == (102, 1020)
    assert pipeline[2] == {"$sort": {"score": -1, "layer": 1, "id": 1}}
    assert len(pipeline) == 3
    assert [hit.id for hit in hits] == [str(i) for i in range(50, 60)]
    clauses = stage["filter"]["$and"]
    assert {"layer": {"$in": ["reports"]}} in clauses
    assert {"miny": {"$lte": 45.5}} in clauses
    assert {"datetime": {"$gte": datetime(2024, 1, 1, tzinfo=UTC)}} in clauses
    projection = pipeline[1]["$project"]
    assert "text" not in projection and "embedding" not in projection
    assert projection["score"] == {"$meta": "vectorSearchScore"}
    assert hits[0].properties == {"name": "A"} and hits[0].score == 0.5
    assert hits[0].datetime.startswith("2024-04-02")


class WindowCollection(FakeCollection):
    """Answers each aggregate with the top `limit` rows of a fixed ranking."""

    def __init__(self, ranking: List[Dict[str, Any]]) -> None:
        super().__init__()
        self.ranking = ranking

    async def aggregate(self, pipeline: List[Dict[str, Any]]) -> Any:
        self.calls.append(("aggregate", pipeline))
        limit = pipeline[0]["$vectorSearch"]["limit"]
        top = self.ranking[:limit]
        top = sorted(top, key=lambda r: (-r["score"], r["layer"], r["id"]))

        class Cursor:
            async def to_list(self, length: Optional[int] = None) -> List[Any]:
                return top

        return Cursor()


def test_tied_group_at_the_edge_widens_the_window() -> None:
    ranking = [row(id=f"t{i}", score=0.9) for i in (3, 1, 2, 4, 5)]
    ranking.append(row(id="low", score=0.1))
    collection = WindowCollection(ranking)
    backend = make(collection)
    pages = [
        run(backend.search_features(FeatureQuery("q", 2, offset=o, vector=[1.0])))
        for o in (0, 2, 4)
    ]
    assert [[hit.id for hit in page] for page in pages] == [
        ["t1", "t2"],
        ["t3", "t4"],
        ["t5", "low"],
    ]
    limits = [c[1][0]["$vectorSearch"]["limit"] for c in collection.calls]
    assert limits[:2] == [3, 5]


def test_no_tie_at_the_edge_needs_one_query() -> None:
    ranking = [row(id=str(i), score=1.0 - i / 10) for i in range(5)]
    collection = WindowCollection(ranking)
    run(make(collection).search_features(FeatureQuery("q", 2, vector=[1.0])))
    assert len(collection.calls) == 1


def test_window_growth_is_capped(caplog: pytest.LogCaptureFixture) -> None:
    from services.vector_search.backends import mongodb

    ranking = [row(id=f"{i:05d}", score=0.5) for i in range(mongodb.MAX_TIE_WINDOW + 5)]
    collection = WindowCollection(ranking)
    with caplog.at_level("WARNING"):
        hits = run(make(collection).search_features(FeatureQuery("q", 2, vector=[1.0])))
    assert len(hits) == 2
    stages = [c[1][0]["$vectorSearch"] for c in collection.calls]
    assert stages[-1]["limit"] == mongodb.MAX_TIE_WINDOW + 1
    assert all(s["numCandidates"] <= 10_000 for s in stages)
    assert all(s["limit"] <= s["numCandidates"] for s in stages)
    assert "paging may repeat or skip ties" in caplog.text


def test_deep_offset_stays_within_candidate_limit() -> None:
    collection = FakeCollection(rows=[])
    query = FeatureQuery("q", 200, offset=4000, vector=[1.0])
    run(make(collection).search_features(query))
    stage = collection.calls[0][1][0]["$vectorSearch"]
    assert stage["numCandidates"] <= 10_000
    assert stage["limit"] <= stage["numCandidates"]


def test_zero_k_returns_nothing_without_querying() -> None:
    collection = FakeCollection()
    assert (
        run(make(collection).search_features(FeatureQuery("q", 0, vector=[1.0]))) == []
    )
    assert collection.calls == []


def test_no_filters_and_minimum_candidates() -> None:
    collection = FakeCollection()
    run(make(collection).search_features(FeatureQuery("q", 5, vector=[1.0])))
    stage = collection.calls[0][1][0]["$vectorSearch"]
    assert "filter" not in stage
    assert stage["numCandidates"] == 100


def test_antimeridian_query_is_an_or() -> None:
    query = FeatureQuery("q", 5, vector=[1.0], bbox=(170.0, -50.0, -170.0, -30.0))
    clauses = feature_filter(query)["$and"]
    assert "$or" in clauses[-1] and len(clauses[-1]["$or"]) == 2


def test_rows_with_bad_geometry_are_dropped() -> None:
    collection = FakeCollection(rows=[row(geom={"type": "Bad"}), row(id="2")])
    hits = run(make(collection).search_features(FeatureQuery("q", 5, vector=[1.0])))
    assert [hit.id for hit in hits] == ["2"]
    assert hits.scanned == 2


def test_search_needs_a_vector() -> None:
    with pytest.raises(BackendConfigError):
        run(make(FakeCollection()).search_features(FeatureQuery("q", 5)))


def test_check_passes() -> None:
    collection = FakeCollection()
    run(make(collection).check_features(384))
    projection = collection.calls[0][2]
    assert projection["embedding"] == 1 and "properties" not in projection


def test_check_on_an_empty_collection_checks_the_index_only() -> None:
    run(make(FakeCollection(sample=None)).check_features(384))


def test_index_with_only_a_definition_is_read() -> None:
    index = feature_index(384)
    index["definition"] = index.pop("latestDefinition")
    run(make(FakeCollection(indexes=[index])).check_features(384))


def test_crossing_box_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    sample = {**SAMPLE, "minx": 170.0, "maxx": -170.0}
    with caplog.at_level("WARNING"):
        run(make(FakeCollection(sample=sample)).check_features(384))
    assert "antimeridian" in caplog.text


@pytest.mark.parametrize(
    "interval, expected",
    [
        (
            (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 12, 31, tzinfo=UTC)),
            [
                {"datetime": {"$gte": datetime(2024, 1, 1, tzinfo=UTC)}},
                {"datetime": {"$lte": datetime(2024, 12, 31, tzinfo=UTC)}},
            ],
        ),
        (
            (None, datetime(2024, 12, 31, tzinfo=UTC)),
            [{"datetime": {"$lte": datetime(2024, 12, 31, tzinfo=UTC)}}],
        ),
    ],
)
def test_datetime_bounds(interval: Any, expected: List[Dict[str, Any]]) -> None:
    query = FeatureQuery("q", 5, vector=[1.0], interval=interval)
    assert feature_filter(query) == {"$and": expected}


def test_missing_fields_are_named() -> None:
    sample = {k: v for k, v in SAMPLE.items() if k not in ("layer", "maxy")}
    with pytest.raises(BackendConfigError, match="layer, maxy"):
        run(make(FakeCollection(sample=sample)).check_features(384))


def test_missing_index() -> None:
    with pytest.raises(BackendConfigError, match="opengeo_feature_index"):
        run(make(FakeCollection(indexes=[])).check_features(384))


def test_index_without_filter_fields_is_rejected() -> None:
    collection = FakeCollection(indexes=[feature_index(384, filters=("layer",))])
    with pytest.raises(BackendConfigError, match="minx, miny, maxx, maxy, datetime"):
        run(make(collection).check_features(384))


def test_dimension_mismatch_states_both() -> None:
    collection = FakeCollection(indexes=[feature_index(1536)])
    with pytest.raises(BackendConfigError, match="1536.*384"):
        run(make(collection).check_features(384))


def test_index_not_queryable_yet() -> None:
    collection = FakeCollection(indexes=[feature_index(384, queryable=False)])
    with pytest.raises(BackendNotReadyError):
        run(make(collection).check_features(384))


def test_layers_are_sorted_without_nulls() -> None:
    layers = run(make(FakeCollection()).feature_layers())
    assert [layer.layer for layer in layers] == ["parcels", "reports"]


def test_layers_are_capped() -> None:
    collection = FakeCollection()
    collection.layer_values = [f"l{i:04d}" for i in range(500)]
    layers = run(make(collection).feature_layers())
    assert len(layers) == 200 and layers[0].layer == "l0000"


def test_feature_methods_never_write() -> None:
    collection = FakeCollection()
    backend = make(collection)
    run(backend.check_features(384))
    run(backend.feature_layers())
    run(backend.search_features(FeatureQuery("q", 5, vector=[1.0])))
    assert not {name for name, *_ in collection.calls} & WRITES


MONGODB_URL = os.getenv("VECTOR_TEST_MONGODB_URL", "")


@pytest.mark.skipif(not MONGODB_URL, reason="VECTOR_TEST_MONGODB_URL is not set")
def test_integration_feature_search() -> None:
    from pymongo import AsyncMongoClient
    from pymongo.operations import SearchIndexModel

    name = f"features_{uuid.uuid4().hex[:8]}"
    backend = MongoBackend(
        MONGODB_URL, "opengeo_test", name, "opengeo_feature_index", True, 10.0
    )

    async def scenario() -> None:
        client = AsyncMongoClient(MONGODB_URL, tz_aware=True)
        collection = client["opengeo_test"][name]
        await collection.insert_many(
            [
                {**SAMPLE, "embedding": [1.0, 0.0, 0.0], "properties": {"n": 1}},
                {
                    **SAMPLE,
                    "id": "2",
                    "embedding": [0.0, 1.0, 0.0],
                    "minx": -60.0,
                    "maxx": -60.0,
                    "miny": 50.0,
                    "maxy": 50.0,
                    "properties": {},
                },
                *[
                    {
                        **SAMPLE,
                        "id": f"t{i}",
                        "layer": "ties",
                        "embedding": [0.0, 0.0, 1.0],
                        "properties": {},
                    }
                    for i in (3, 1, 2)
                ],
                *[
                    {
                        **SAMPLE,
                        "id": f"w{i:02d}",
                        "layer": "wide",
                        "embedding": [0.0, 1.0, 1.0],
                        "properties": {},
                    }
                    for i in reversed(range(12))
                ],
            ]
        )
        definition = index_definition(3)
        definition["fields"] = [definition["fields"][0]] + [
            {"type": "filter", "path": path} for path in FEATURE_FILTER_FIELDS
        ]
        await collection.create_search_index(
            SearchIndexModel(
                definition=definition,
                name="opengeo_feature_index",
                type="vectorSearch",
            )
        )
        try:
            deadline = time.monotonic() + 120
            while True:
                try:
                    await backend.check_features(3)
                    break
                except BackendNotReadyError:
                    assert time.monotonic() < deadline
                    await asyncio.sleep(2)
            query = FeatureQuery(
                "q", 5, vector=[1.0, 0.0, 0.0], bbox=(-72.0, 45.3, -71.8, 45.5)
            )
            hits = await backend.search_features(query)
            assert [(hit.id, hit.properties) for hit in hits][0] == ("1", {"n": 1})
            assert "2" not in [hit.id for hit in hits]
            pages = [
                await backend.search_features(
                    FeatureQuery(
                        "q", 2, offset=offset, layers=("ties",), vector=[0.0, 0.0, 1.0]
                    )
                )
                for offset in (0, 2)
            ]
            assert [hit.id for page in pages for hit in page] == ["t1", "t2", "t3"]
            wide = [
                await backend.search_features(
                    FeatureQuery(
                        "q", 2, offset=offset, layers=("wide",), vector=[0.0, 1.0, 1.0]
                    )
                )
                for offset in range(0, 12, 2)
            ]
            assert [hit.id for page in wide for hit in page] == [
                f"w{i:02d}" for i in range(12)
            ]
        finally:
            await collection.drop()
            await client.close()

    run(scenario())
