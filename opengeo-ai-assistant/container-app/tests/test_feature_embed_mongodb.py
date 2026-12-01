"""MongoDB feature embedding: in-place updates, idempotence, bbox and the CLI."""

import asyncio
import os
import uuid
from typing import Any, Dict, List

import pytest
from services.vector_search import cli
from services.vector_search.features import embed
from services.vector_search.features.settings import FeatureSettings
from vector_search_fakes import FakeEmbedder

POINT = {"type": "Point", "coordinates": [-71.9, 45.4]}
CROSSING = {
    "type": "Polygon",
    "coordinates": [
        [[179.5, -17], [-179.5, -17], [-179.5, -16], [179.5, -16], [179.5, -17]]
    ],
}


class FakeCursor:
    """Supports the find().sort().limit().to_list() chain."""

    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self.docs = docs

    def sort(self, key: str, direction: int) -> "FakeCursor":
        self.docs = sorted(self.docs, key=lambda d: d[key])
        return self

    def limit(self, count: int) -> "FakeCursor":
        self.docs = self.docs[:count]
        return self

    async def to_list(self, length: int) -> List[Dict[str, Any]]:
        return [dict(doc) for doc in self.docs]


class FakeCollection:
    """Documents in memory; applies UpdateOne $set requests."""

    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self.docs = {doc["_id"]: dict(doc) for doc in docs}
        self.writes: List[Any] = []

    def find(self, query: Dict[str, Any], projection: Dict[str, Any]) -> FakeCursor:
        after = query.get("_id", {}).get("$gt")
        docs = [d for d in self.docs.values() if after is None or d["_id"] > after]
        return FakeCursor([{k: d[k] for k in projection if k in d} for d in docs])

    async def bulk_write(self, requests: List[Any]) -> None:
        self.writes.append(requests)
        for request in requests:
            doc = self.docs[request._filter["_id"]]
            doc.update(request._doc["$set"])


def docs() -> List[Dict[str, Any]]:
    return [
        {
            "_id": 1,
            "id": "1",
            "layer": "reports",
            "text": "flooded basement",
            "geom": POINT,
        },
        {"_id": 2, "id": "2", "layer": "reports", "text": "fallen tree", "geom": POINT},
        {"_id": 3, "id": "3", "layer": "islands", "text": "reef", "geom": CROSSING},
        {
            "_id": 4,
            "id": "4",
            "layer": "reports",
            "text": "bad",
            "geom": {"type": "Bad"},
        },
    ]


def job(collection: FakeCollection, embedder: FakeEmbedder, model: str = "m1") -> Any:
    return embed.MongoFeatureEmbedder(
        "mongodb://db/geo", "geo", "features", embedder, model, 2, lambda: collection
    )


def test_first_run_sets_embedding_hash_model_and_bbox() -> None:
    collection, embedder = FakeCollection(docs()), FakeEmbedder()
    report = asyncio.run(job(collection, embedder).run())
    assert (report.added, report.unchanged, report.removed) == (3, 0, 0)
    first = collection.docs[1]
    assert first["model"] == "m1" and len(first["embedding"]) == embedder.dim
    assert first["content_hash"] == embed.content_hash("m1", "flooded basement")
    assert (first["minx"], first["maxy"]) == (-71.9, 45.4)
    assert "embedding" not in collection.docs[4]


def test_crossing_box_is_stored_full_width() -> None:
    collection = FakeCollection(docs())
    asyncio.run(job(collection, FakeEmbedder()).run())
    reef = collection.docs[3]
    assert (reef["minx"], reef["maxx"]) == (-180.0, 180.0)


def test_second_run_writes_nothing() -> None:
    collection, embedder = FakeCollection(docs()), FakeEmbedder()
    asyncio.run(job(collection, embedder).run())
    collection.writes.clear()
    embedder.embedded.clear()
    report = asyncio.run(job(collection, embedder).run())
    assert report.unchanged == 3 and embedder.embedded == []
    assert collection.writes == []


def test_changed_text_and_model_change() -> None:
    collection, embedder = FakeCollection(docs()), FakeEmbedder()
    asyncio.run(job(collection, embedder).run())
    collection.docs[2]["text"] = "fallen tree on a car"
    embedder.embedded.clear()
    report = asyncio.run(job(collection, embedder).run())
    assert (report.updated, report.unchanged) == (1, 2)
    assert embedder.embedded == ["fallen tree on a car"]
    report = asyncio.run(job(collection, embedder, "m2").run())
    assert report.updated == 3


def test_missing_bbox_is_filled_without_reembedding() -> None:
    collection, embedder = FakeCollection(docs()), FakeEmbedder()
    asyncio.run(job(collection, embedder).run())
    del collection.docs[1]["minx"]
    embedder.embedded.clear()
    asyncio.run(job(collection, embedder).run())
    assert collection.docs[1]["minx"] == -71.9 and embedder.embedded == []


def test_cli_builds_the_mongodb_job(monkeypatch) -> None:
    monkeypatch.setattr(cli, "create_embedder", lambda store: FakeEmbedder())
    settings = FeatureSettings.from_env(
        {
            "VECTOR_FEATURES_URL": "mongodb://db/geo",
            "VECTOR_FEATURES_COLLECTION": "parcels",
        }
    )
    built = cli._feature_embedder(settings, 5)
    assert isinstance(built, embed.MongoFeatureEmbedder)
    assert (built._database, built._collection_name, built._batch) == (
        "geo",
        "parcels",
        5,
    )


MONGODB_URL = os.getenv("VECTOR_TEST_MONGODB_URL", "")


@pytest.mark.skipif(not MONGODB_URL, reason="VECTOR_TEST_MONGODB_URL is not set")
def test_integration_mongodb_embed() -> None:
    from pymongo import AsyncMongoClient

    name = f"embed_{uuid.uuid4().hex[:8]}"

    async def scenario() -> None:
        client = AsyncMongoClient(MONGODB_URL, tz_aware=True)
        collection = client["opengeo_test"][name]
        await collection.insert_many(
            [{k: v for k, v in d.items() if k != "_id"} for d in docs()]
        )
        try:
            job = embed.MongoFeatureEmbedder(
                MONGODB_URL, "opengeo_test", name, FakeEmbedder(), "fake", 2
            )
            first = await job.run()
            again = await job.run()
            assert (first.added, again.unchanged) == (3, 3)
            stored = await collection.find_one({"id": "1"})
            assert stored["model"] == "fake" and stored["minx"] == -71.9
        finally:
            await collection.drop()
            await client.close()

    asyncio.run(scenario())


def test_moved_geometry_rewrites_the_bbox_only() -> None:
    collection, embedder = FakeCollection(docs()), FakeEmbedder()
    asyncio.run(job(collection, embedder).run())
    collection.docs[1]["geom"] = {"type": "Point", "coordinates": [-73.5, 45.5]}
    embedder.embedded.clear()
    asyncio.run(job(collection, embedder).run())
    assert (collection.docs[1]["minx"], collection.docs[1]["maxy"]) == (-73.5, 45.5)
    assert embedder.embedded == []


def test_integrator_crossing_box_is_repaired() -> None:
    collection = FakeCollection(docs())
    asyncio.run(job(collection, FakeEmbedder()).run())
    collection.docs[3].update({"minx": 179.5, "maxx": -179.5})
    asyncio.run(job(collection, FakeEmbedder()).run())
    assert (collection.docs[3]["minx"], collection.docs[3]["maxx"]) == (-180.0, 180.0)


def test_documents_with_the_same_layer_and_id_are_both_embedded() -> None:
    same = docs()[:2]
    same[1] = {**same[1], "id": "1"}
    collection = FakeCollection(same)
    asyncio.run(job(collection, FakeEmbedder()).run())
    assert all("embedding" in doc for doc in collection.docs.values())


def test_model_change_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    collection = FakeCollection(docs())
    asyncio.run(job(collection, FakeEmbedder(), "m1").run())
    with caplog.at_level("WARNING"):
        asyncio.run(job(collection, FakeEmbedder(), "m2").run())
    assert caplog.text.count("holds vectors of another model") == 1
