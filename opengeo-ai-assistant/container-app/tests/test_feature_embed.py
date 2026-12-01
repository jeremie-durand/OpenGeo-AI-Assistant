"""Feature embedding command: idempotence, model changes, removal and CLI."""

import asyncio
import os
import uuid
from typing import Any, Dict, List, Tuple

import pytest
from services.vector_search import cli
from services.vector_search.features import embed
from services.vector_search.features.settings import FeatureSettings
from vector_search_fakes import FakeEmbedder

MAIN = "opengeo.feature_embeddings"
STAGING = "opengeo.feature_embeddings_rebuild"


class FakeTransaction:
    """Records that statements ran inside a transaction."""

    def __init__(self, connection: "FakeConnection") -> None:
        self.connection = connection

    async def __aenter__(self) -> None:
        self.connection.in_transaction = True

    async def __aexit__(self, *exc: Any) -> bool:
        self.connection.in_transaction = False
        return False


class FakeConnection:
    """An in-memory source view and embeddings tables speaking asyncpg calls."""

    def __init__(self, source: Dict[Tuple[str, str], str]) -> None:
        self.source = source
        self.tables: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {MAIN: {}}
        self.statements: List[str] = []
        self.transactional: List[str] = []
        self.in_transaction = False
        self.closed = False

    @property
    def table(self) -> Dict[Tuple[str, str], Dict[str, Any]]:
        return self.tables[MAIN]

    def transaction(self) -> FakeTransaction:
        return FakeTransaction(self)

    locked = False

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self.statements.append(sql)
        if "pg_try_advisory_lock" in sql:
            if FakeConnection.locked:
                return False
            return True
        return None

    async def execute(self, sql: str, *args: Any) -> str:
        self.statements.append(sql)
        if self.in_transaction:
            self.transactional.append(sql)
        if sql.startswith(f"CREATE TABLE {STAGING}"):
            self.tables[STAGING] = {}
        elif sql.startswith("DROP TABLE"):
            self.tables.pop(STAGING, None)
        elif sql == f"DELETE FROM {MAIN}":
            self.tables[MAIN] = {}
        elif sql.startswith(f"INSERT INTO {MAIN} SELECT"):
            self.tables[MAIN] = dict(self.tables[STAGING])
        return "OK"

    async def fetch(self, sql: str, *args: Any) -> List[Dict[str, Any]]:
        self.statements.append(sql)
        if "DISTINCT model" in sql:
            return [{"model": m} for m in {v["model"] for v in self.table.values()}]
        if f"FROM {MAIN}" in sql:
            return [
                {"layer": k[0], "id": k[1], "content_hash": v["content_hash"]}
                for k, v in self.table.items()
            ]
        after, limit = (args[0], args[1]), args[2]
        keys = sorted(k for k in self.source if k > after)[:limit]
        return [{"layer": k[0], "id": k[1], "text": self.source[k]} for k in keys]

    async def executemany(self, sql: str, rows: List[Tuple[Any, ...]]) -> None:
        self.statements.append(sql)
        target = STAGING if f"INTO {STAGING}" in sql else MAIN
        for row in rows:
            if sql.startswith("INSERT"):
                layer, fid, digest, model, vector = row
                self.tables[target][(layer, fid)] = {
                    "content_hash": digest,
                    "model": model,
                    "embedding": vector,
                }
            else:
                self.tables[MAIN].pop((row[0], row[1]), None)

    async def close(self) -> None:
        self.closed = True


def job(
    connection: FakeConnection, embedder: FakeEmbedder, model: str = "m1"
) -> embed.PostgresFeatureEmbedder:
    async def factory() -> FakeConnection:
        return connection

    return embed.PostgresFeatureEmbedder(
        "postgresql://db/geo", embedder, model, 2, factory
    )


SOURCE = {
    ("reports", "1"): "flooded basement",
    ("reports", "2"): "fallen tree",
    ("parcels", "9"): "agricultural parcel",
}


def test_first_run_embeds_everything_in_batches() -> None:
    connection, embedder = FakeConnection(dict(SOURCE)), FakeEmbedder()
    report = asyncio.run(job(connection, embedder).run())
    assert (report.added, report.updated, report.unchanged, report.removed) == (
        3,
        0,
        0,
        0,
    )
    assert len(connection.table) == 3 and connection.closed
    assert sum("LIMIT $3" in s for s in connection.statements) == 3


def test_second_run_embeds_nothing() -> None:
    connection, embedder = FakeConnection(dict(SOURCE)), FakeEmbedder()
    asyncio.run(job(connection, embedder).run())
    embedder.embedded.clear()
    report = asyncio.run(job(connection, embedder).run())
    assert report.unchanged == 3 and report.added == report.updated == 0
    assert embedder.embedded == []


def test_one_changed_text_reembeds_one_row() -> None:
    connection, embedder = FakeConnection(dict(SOURCE)), FakeEmbedder()
    asyncio.run(job(connection, embedder).run())
    connection.source[("reports", "2")] = "fallen tree on a car"
    embedder.embedded.clear()
    report = asyncio.run(job(connection, embedder).run())
    assert (report.updated, report.unchanged) == (1, 2)
    assert embedder.embedded == ["fallen tree on a car"]


def test_model_change_reembeds_everything_in_one_swap() -> None:
    connection, embedder = FakeConnection(dict(SOURCE)), FakeEmbedder()
    asyncio.run(job(connection, embedder, "m1").run())
    del connection.source[("parcels", "9")]
    report = asyncio.run(job(connection, embedder, "m2").run())
    assert (report.updated, report.removed) == (2, 1)
    assert {row["model"] for row in connection.table.values()} == {"m2"}
    assert set(connection.table) == {("reports", "1"), ("reports", "2")}
    assert connection.transactional[:2] == [
        f"DELETE FROM {MAIN}",
        f"INSERT INTO {MAIN} SELECT * FROM {STAGING}",
    ]
    assert STAGING not in connection.tables


class FailingEmbedder(FakeEmbedder):
    """Fails on its second batch, like an interrupted run."""

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.embedded:
            raise RuntimeError("interrupted")
        return await super().embed_documents(texts)


def test_interrupted_model_change_keeps_the_old_vectors() -> None:
    connection = FakeConnection(dict(SOURCE))
    asyncio.run(job(connection, FakeEmbedder(), "m1").run())
    with pytest.raises(RuntimeError):
        asyncio.run(job(connection, FailingEmbedder(), "m2").run())
    assert {row["model"] for row in connection.table.values()} == {"m1"}
    assert len(connection.table) == 3


def test_rows_gone_from_the_source_are_removed() -> None:
    connection, embedder = FakeConnection(dict(SOURCE)), FakeEmbedder()
    asyncio.run(job(connection, embedder).run())
    del connection.source[("parcels", "9")]
    report = asyncio.run(job(connection, embedder).run())
    assert report.removed == 1 and ("parcels", "9") not in connection.table


def test_integrator_tables_are_never_written() -> None:
    connection = FakeConnection(dict(SOURCE))
    asyncio.run(job(connection, FakeEmbedder()).run())
    writes = [
        s
        for s in connection.statements
        if s.split()[0] in ("INSERT", "DELETE", "UPDATE")
    ]
    assert writes and all("opengeo.feature_embeddings" in s for s in writes)


def test_report_line() -> None:
    assert (
        embed.EmbedReport(1, 2, 3, 4).line()
        == "added=1 updated=2 unchanged=3 removed=4"
    )


@pytest.mark.parametrize(
    "env, message",
    [
        ({}, "VECTOR_FEATURES_URL"),
        ({"VECTOR_FEATURES_URL": "ftp://host/x"}, "VECTOR_FEATURES_URL"),
        ({"VECTOR_FEATURES_URL": "mongodb://db/geo"}, "not supported"),
        ({"VECTOR_FEATURES_URL": "https://api.example.com/search"}, "embeds its own"),
        (
            {
                "VECTOR_FEATURES_URL": "postgresql://db/geo",
                "VECTOR_SEARCH_ENABLED": "false",
            },
            "disabled",
        ),
    ],
)
def test_cli_refuses_unusable_stores(
    env: Dict[str, str], message: str, capsys: pytest.CaptureFixture
) -> None:
    status = cli.run_embed_features(10, FeatureSettings.from_env(env))
    assert status == 2
    assert message in capsys.readouterr().err


def test_postgres_job_uses_the_real_url_and_model(monkeypatch) -> None:
    monkeypatch.setattr(cli, "create_embedder", lambda store: FakeEmbedder())
    settings = FeatureSettings.from_env(
        {
            "VECTOR_FEATURES_URL": "postgresql://user:secret@db/geo",
            "EMBEDDING_MODEL": "my-model",
        }
    )
    built = cli._feature_embedder(settings, 7)
    assert isinstance(built, embed.PostgresFeatureEmbedder)
    assert built._url == "postgresql://user:secret@db/geo"
    assert (built._model, built._batch) == ("my-model", 7)


def test_main_runs_the_command(monkeypatch, capsys) -> None:
    seen: Dict[str, Any] = {}

    class StubJob:
        async def run(self) -> embed.EmbedReport:
            return embed.EmbedReport(added=2)

    def fake_builder(settings: Any, batch: int, *args: Any) -> StubJob:
        seen["batch"] = batch
        return StubJob()

    monkeypatch.setattr(cli, "_feature_embedder", fake_builder)
    assert cli.main(["embed-features", "--batch", "0"]) == 0
    assert seen["batch"] == 1
    assert "added=2" in capsys.readouterr().out


POSTGRES_URL = os.getenv("VECTOR_TEST_POSTGRES_URL", "")
SHARED_OBJECTS = (
    "opengeo.feature_embeddings",
    "opengeo_feature_source",
    "opengeo_search_features",
)


@pytest.mark.skipif(not POSTGRES_URL, reason="VECTOR_TEST_POSTGRES_URL is not set")
def test_integration_postgres_embed_and_join() -> None:
    import asyncpg
    from pgvector.asyncpg import register_vector
    from services.vector_search.backends.base import FeatureQuery
    from services.vector_search.backends.postgres import PostgresBackend

    source = f"opengeo_test.reports_{uuid.uuid4().hex[:8]}"
    embedder = FakeEmbedder(dim=8)

    async def scenario() -> None:
        connection = await asyncpg.connect(POSTGRES_URL)
        await register_vector(connection)
        for name in SHARED_OBJECTS:
            if await connection.fetchval("SELECT to_regclass($1)", name):
                await connection.close()
                pytest.skip(f"{name} already exists: use a throwaway database")
        await connection.execute("CREATE SCHEMA IF NOT EXISTS opengeo_test")
        await connection.execute(
            f"CREATE TABLE {source} (id text, layer text, text text, "
            "geom geometry(Geometry, 4326), datetime timestamptz, properties jsonb)"
        )
        await connection.execute(
            f"INSERT INTO {source} VALUES ('1', 'reports', 'flooded basement', "
            "ST_SetSRID(ST_MakePoint(-71.9, 45.4), 4326), NULL, '{\"n\": 1}'), "
            "('2', 'reports', 'fallen tree', "
            "ST_SetSRID(ST_MakePoint(-71.8, 45.4), 4326), NULL, '{\"n\": 2}')"
        )
        try:
            await connection.execute(
                "CREATE VIEW opengeo_feature_source AS "
                f"SELECT layer, id, text FROM {source}"
            )
            first = await embed.PostgresFeatureEmbedder(
                POSTGRES_URL, embedder, "fake", 1
            ).run()
            again = await embed.PostgresFeatureEmbedder(
                POSTGRES_URL, embedder, "fake", 1
            ).run()
            assert (first.added, again.unchanged) == (2, 2)
            await connection.execute(
                "CREATE VIEW opengeo_search_features AS SELECT s.id, s.layer, s.text, "
                "e.embedding::vector(8) AS embedding, s.geom, s.datetime, s.properties "
                f"FROM {source} s JOIN opengeo.feature_embeddings e "
                "ON e.layer = s.layer AND e.id = s.id"
            )
            backend = PostgresBackend(POSTGRES_URL, "unused", True, 10.0)
            await backend.check_features(8)
            vector = (await embedder.embed_documents(["flooded basement"]))[0]
            hits = await backend.search_features(FeatureQuery("q", 1, vector=vector))
            assert [hit.id for hit in hits] == ["1"]
            swapped = await embed.PostgresFeatureEmbedder(
                POSTGRES_URL, embedder, "fake-v2", 1
            ).run()
            assert swapped.updated == 2
            models = await connection.fetch(
                "SELECT DISTINCT model FROM opengeo.feature_embeddings"
            )
            assert [row["model"] for row in models] == ["fake-v2"]
            assert not await connection.fetchval(
                "SELECT to_regclass('opengeo.feature_embeddings_rebuild')"
            )
            hits = await backend.search_features(FeatureQuery("q", 1, vector=vector))
            assert [hit.id for hit in hits] == ["1"]
        finally:
            await connection.execute("DROP VIEW IF EXISTS opengeo_search_features")
            await connection.execute("DROP VIEW IF EXISTS opengeo_feature_source")
            await connection.execute(f"DROP TABLE {source}")
            await connection.execute("DROP TABLE IF EXISTS opengeo.feature_embeddings")
            await connection.close()

    asyncio.run(scenario())


def test_rebuild_keeps_rows_already_on_the_new_model() -> None:
    connection, embedder = FakeConnection(dict(SOURCE)), FakeEmbedder()
    asyncio.run(job(connection, embedder, "m2").run())
    connection.table[("reports", "1")]["model"] = "m1"
    report = asyncio.run(job(connection, embedder, "m2").run())
    assert set(connection.table) == set(SOURCE)
    assert {row["model"] for row in connection.table.values()} == {"m2"}
    assert report.unchanged == 3


def test_overlapping_runs_are_refused(monkeypatch) -> None:
    monkeypatch.setattr(FakeConnection, "locked", True)
    connection = FakeConnection(dict(SOURCE))
    with pytest.raises(embed.EmbedError, match="in progress"):
        asyncio.run(job(connection, FakeEmbedder()).run())
    assert connection.table == {} and connection.closed
