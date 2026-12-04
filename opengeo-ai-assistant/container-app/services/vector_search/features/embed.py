"""Operator command that embeds the integrator's features into their store.

Rows are read in batches; only rows whose text or model changed since the
last run are embedded (content hash), so re-running is cheap and safe.
"""

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from ..embedders import Embedder

logger = logging.getLogger(__name__)

DEFAULT_BATCH = 256
SOURCE_VIEW = "opengeo_feature_source"
EMBEDDINGS_TABLE = "opengeo.feature_embeddings"
STAGING_TABLE = "opengeo.feature_embeddings_rebuild"
LOCK_KEY = 3570357
Key = Tuple[str, str]
ConnectionFactory = Callable[[], Awaitable[Any]]


class EmbedError(RuntimeError):
    """The embedding command cannot run with this configuration."""


@dataclass
class EmbedReport:
    """What one embedding run changed."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0

    def line(self) -> str:
        """Return the summary printed by the command."""
        return (
            f"added={self.added} updated={self.updated} "
            f"unchanged={self.unchanged} removed={self.removed}"
        )


def content_hash(model: str, text: str) -> str:
    """Return the hash that decides whether a row must be embedded again."""
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()


async def embed_changed(
    embedder: Embedder,
    model: str,
    rows: Sequence[Tuple[Key, str]],
    stored: Dict[Key, str],
    report: EmbedReport,
    write_all: bool = False,
) -> List[Tuple[Key, str, List[float]]]:
    """Embed the rows whose hash differs from *stored*; count every row.

    With *write_all*, unchanged rows are embedded and returned too (a full
    rebuild must write every row), while still being counted as unchanged.
    Returns (key, hash, embedding) for the rows to write.
    """
    pending: List[Tuple[Key, str, str]] = []
    for key, text in rows:
        digest = content_hash(model, text or "")
        if stored.get(key) == digest:
            report.unchanged += 1
            if write_all:
                pending.append((key, digest, text or ""))
            continue
        if key in stored:
            report.updated += 1
        else:
            report.added += 1
        pending.append((key, digest, text or ""))
    if not pending:
        return []
    vectors = await embedder.embed_documents([text for _, _, text in pending])
    return [
        (key, digest, list(vector))
        for (key, digest, _), vector in zip(pending, vectors, strict=True)
    ]


class PostgresFeatureEmbedder:
    """Fills `opengeo.feature_embeddings` from the `opengeo_feature_source` view.

    The integrator's tables are never written: their `opengeo_search_features`
    view joins this table on (layer, id).
    """

    def __init__(
        self,
        url: str,
        embedder: Embedder,
        model: str,
        batch: int = DEFAULT_BATCH,
        connection_factory: Optional[ConnectionFactory] = None,
    ) -> None:
        self._url = url
        self._embedder = embedder
        self._model = model
        self._batch = batch
        self._factory = connection_factory

    async def _connect(self) -> Any:
        """Open one connection with the pgvector codec."""
        if self._factory is not None:
            return await self._factory()
        import asyncpg
        from pgvector.asyncpg import register_vector

        connection = await asyncpg.connect(self._url)
        await register_vector(connection)
        return connection

    async def run(self) -> EmbedReport:
        """Embed new and changed rows, then delete rows gone from the source.

        When the stored rows come from another model, every row is written to
        a staging table first and the embeddings table is replaced in one
        transaction, so searches never see vectors of two models (or sizes).
        """
        connection = await self._connect()
        try:
            if not await connection.fetchval(
                "SELECT pg_try_advisory_lock($1)", LOCK_KEY
            ):
                raise EmbedError("Another embed-features run is in progress.")
            await self._prepare(connection)
            stored = await self._stored(connection)
            rebuild = await self._model_changed(connection)
            target = STAGING_TABLE if rebuild else EMBEDDINGS_TABLE
            if rebuild:
                await connection.execute(f"DROP TABLE IF EXISTS {STAGING_TABLE}")
                await connection.execute(
                    f"CREATE TABLE {STAGING_TABLE} (LIKE {EMBEDDINGS_TABLE} INCLUDING ALL)"
                )
            report = EmbedReport()
            seen = await self._embed_all(connection, stored, report, target, rebuild)
            gone = set(stored) - seen
            if rebuild:
                await self._swap(connection)
                report.removed = len(gone)
            else:
                report.removed = await self._delete(connection, gone)
            return report
        finally:
            await connection.close()

    async def _model_changed(self, connection: Any) -> bool:
        """Return True when stored rows were embedded with another model."""
        models = await connection.fetch(
            f"SELECT DISTINCT model FROM {EMBEDDINGS_TABLE}"
        )
        return any(row["model"] != self._model for row in models)

    async def _swap(self, connection: Any) -> None:
        """Replace every embedding with the staged ones in one transaction."""
        async with connection.transaction():
            await connection.execute(f"DELETE FROM {EMBEDDINGS_TABLE}")
            await connection.execute(
                f"INSERT INTO {EMBEDDINGS_TABLE} SELECT * FROM {STAGING_TABLE}"
            )
            await connection.execute(f"DROP TABLE {STAGING_TABLE}")

    async def _prepare(self, connection: Any) -> None:
        """Create the embeddings table (and its schema) when missing."""
        await connection.execute("CREATE SCHEMA IF NOT EXISTS opengeo")
        await connection.execute(
            f"CREATE TABLE IF NOT EXISTS {EMBEDDINGS_TABLE} ("
            "layer text NOT NULL, id text NOT NULL, content_hash text NOT NULL, "
            "model text NOT NULL, embedding vector NOT NULL, "
            "PRIMARY KEY (layer, id))"
        )

    async def _stored(self, connection: Any) -> Dict[Key, str]:
        """Return the hash of every row already embedded."""
        rows = await connection.fetch(
            f"SELECT layer, id, content_hash FROM {EMBEDDINGS_TABLE}"
        )
        return {(row["layer"], row["id"]): row["content_hash"] for row in rows}

    async def _embed_all(
        self,
        connection: Any,
        stored: Dict[Key, str],
        report: EmbedReport,
        target: str = EMBEDDINGS_TABLE,
        write_all: bool = False,
    ) -> set:
        """Walk the source in keyset batches; return every key seen."""
        seen: set = set()
        after: Key = ("", "")
        while True:
            rows = await connection.fetch(
                f"SELECT layer::text AS layer, id::text AS id, text FROM {SOURCE_VIEW} "
                "WHERE (layer::text, id::text) > ($1, $2) "
                "ORDER BY layer::text, id::text LIMIT $3",
                after[0],
                after[1],
                self._batch,
            )
            if not rows:
                return seen
            batch = [((row["layer"], row["id"]), row["text"]) for row in rows]
            seen.update(key for key, _ in batch)
            written = await embed_changed(
                self._embedder, self._model, batch, stored, report, write_all
            )
            await self._upsert(connection, written, target)
            after = batch[-1][0]
            logger.info(f"[FS] embedded up to {after[0]}/{after[1]}")

    async def _upsert(
        self,
        connection: Any,
        rows: List[Tuple[Key, str, List[float]]],
        target: str = EMBEDDINGS_TABLE,
    ) -> None:
        """Insert or replace one batch of embeddings into *target*."""
        if not rows:
            return
        await connection.executemany(
            f"INSERT INTO {target} "
            "(layer, id, content_hash, model, embedding) VALUES ($1, $2, $3, $4, $5) "
            "ON CONFLICT (layer, id) DO UPDATE SET content_hash = EXCLUDED.content_hash, "
            "model = EXCLUDED.model, embedding = EXCLUDED.embedding",
            [(key[0], key[1], digest, self._model, vec) for key, digest, vec in rows],
        )

    async def _delete(self, connection: Any, gone: set) -> int:
        """Delete embeddings whose source row disappeared."""
        if not gone:
            return 0
        await connection.executemany(
            f"DELETE FROM {EMBEDDINGS_TABLE} WHERE layer = $1 AND id = $2",
            sorted(gone),
        )
        return len(gone)


PARQUET_TABLE_DDL = """
CREATE TABLE features (
    id VARCHAR, layer VARCHAR, text VARCHAR, embedding FLOAT[], geom BLOB,
    datetime VARCHAR, properties VARCHAR,
    minx DOUBLE, miny DOUBLE, maxx DOUBLE, maxy DOUBLE,
    content_hash VARCHAR, model VARCHAR
)
"""
OPTIONAL_SOURCE_COLUMNS = ("datetime", "properties")
REQUIRED_SOURCE_COLUMNS = ("id", "layer", "text", "geom")


def _sql_literal(value: str) -> str:
    """Quote *value* as a SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


class ParquetFeatureEmbedder:
    """Writes the contract file `out` from an input file of raw features.

    The input needs `id, layer, text, geom` (WKB) and may have `datetime` and
    `properties`. Embeddings of unchanged rows are copied from an existing
    `out` inside DuckDB (never loaded into Python); rows are staged in an
    on-disk DuckDB file, and the new file replaces `out` atomically.
    Duplicate (layer, id) rows are skipped with a warning.
    """

    def __init__(
        self,
        source: str,
        out: str,
        embedder: Embedder,
        model: str,
        batch: int = DEFAULT_BATCH,
    ) -> None:
        self._source = source
        self._out = out
        self._embedder = embedder
        self._model = model
        self._batch = batch
        self._stage = f"{out}.building.duckdb"

    def _clean_stage(self) -> None:
        """Remove a staging database and its write-ahead log, if any."""
        import os

        for path in (self._stage, f"{self._stage}.wal"):
            if os.path.exists(path):
                os.remove(path)

    async def run(self) -> EmbedReport:
        """Embed new and changed rows and rewrite the contract file."""
        import asyncio

        import duckdb

        self._clean_stage()
        try:
            report = EmbedReport()
            with duckdb.connect(self._stage) as staging:
                staging.execute(PARQUET_TABLE_DDL)
                previous = await asyncio.to_thread(self._previous, staging)
                cursor = staging.cursor().execute(self._select(staging))
                seen = await self._copy_batches(cursor, staging, previous, report)
                await asyncio.to_thread(self._finish, staging, bool(previous))
            report.removed = len(set(previous) - seen)
            return report
        finally:
            self._clean_stage()

    def _previous(self, staging: Any) -> Dict[Key, str]:
        """Load the old file's vectors into the stage; return only the hashes."""
        import os

        if not os.path.exists(self._out):
            return {}
        staging.execute(
            "CREATE TABLE previous AS SELECT layer, id, content_hash, embedding "
            f"FROM read_parquet({_sql_literal(self._out)})"
        )
        rows = staging.execute(
            "SELECT layer, id, content_hash FROM previous"
        ).fetchall()
        return {(r[0], r[1]): r[2] for r in rows}

    def _select(self, connection: Any) -> str:
        """Return the source query, naming missing optional columns NULL."""
        source = f"read_parquet({_sql_literal(self._source)})"
        described = connection.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        columns = {row[0] for row in described}
        missing = [name for name in REQUIRED_SOURCE_COLUMNS if name not in columns]
        if missing:
            raise EmbedError(
                f"The source file is missing the columns: {', '.join(missing)}."
            )
        optional = [
            f"CAST({name} AS VARCHAR)" if name in columns else "NULL"
            for name in OPTIONAL_SOURCE_COLUMNS
        ]
        return (
            "SELECT CAST(layer AS VARCHAR), CAST(id AS VARCHAR), text, geom, "
            f"{', '.join(optional)} FROM {source} ORDER BY 1, 2"
        )

    async def _copy_batches(
        self,
        cursor: Any,
        staging: Any,
        previous: Dict[Key, str],
        report: EmbedReport,
    ) -> set:
        """Embed and stage the source in batches; return every key seen.

        Unchanged rows are staged without a vector; `_finish` copies theirs
        from the previous file inside DuckDB.
        """
        seen: set = set()
        while True:
            rows = cursor.fetchmany(self._batch)
            if not rows:
                return seen
            usable: Dict[Key, Tuple[Sequence[Any], Any]] = {}
            for row in rows:
                key = (row[0], row[1])
                if key in seen:
                    logger.warning(f"[FS] skipped duplicate {key[0]}/{key[1]}")
                    continue
                seen.add(key)
                geometry = self._geometry(row)
                if geometry is not None:
                    usable[key] = (row, geometry)
            fresh = {
                key: vector
                for key, _, vector in await embed_changed(
                    self._embedder,
                    self._model,
                    [(key, row[2]) for key, (row, _) in usable.items()],
                    previous,
                    report,
                )
            }
            staged = [
                self._row(row, geometry, fresh.get(key))
                for key, (row, geometry) in usable.items()
            ]
            if staged:
                staging.executemany(
                    f"INSERT INTO features VALUES ({', '.join('?' * 13)})", staged
                )

    @staticmethod
    def _geometry(row: Sequence[Any]) -> Any:
        """Return the row's geometry, or None (logged) when it is unusable."""
        from .contract import parse_geometry

        geometry = parse_geometry(row[3])
        if geometry is None:
            logger.warning(f"[FS] skipped {row[0]}/{row[1]}: unusable geometry")
        return geometry

    def _row(
        self, row: Sequence[Any], geometry: Any, vector: Optional[List[float]]
    ) -> Tuple[Any, ...]:
        """Return the staged contract row (no vector yet when unchanged)."""
        layer, feature_id, text, geom, when, properties = row
        minx, miny, maxx, maxy = geometry.bounds
        return (
            feature_id,
            layer,
            text,
            vector,
            bytes(geom),
            when,
            properties,
            minx,
            miny,
            maxx,
            maxy,
            content_hash(self._model, text or ""),
            self._model,
        )

    def _finish(self, staging: Any, has_previous: bool) -> None:
        """Copy reused vectors, then export and swap the file in."""
        import os
        import tempfile

        if has_previous:
            staging.execute(
                "UPDATE features SET embedding = previous.embedding FROM previous "
                "WHERE features.embedding IS NULL AND features.layer = previous.layer "
                "AND features.id = previous.id"
            )
        empty = staging.execute(
            "SELECT count(*) FROM features "
            "WHERE embedding IS NULL OR len(embedding) = 0"
        ).fetchone()[0]
        if empty:
            raise EmbedError(
                f"{empty} rows have no embedding (the previous file is damaged); "
                "delete it and run again to embed every row."
            )
        directory = os.path.dirname(os.path.abspath(self._out))
        handle, temp_path = tempfile.mkstemp(suffix=".parquet", dir=directory)
        os.close(handle)
        try:
            staging.execute(
                f"COPY features TO {_sql_literal(temp_path)} (FORMAT parquet)"
            )
            os.replace(temp_path, self._out)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


MONGO_PROJECTION = {
    "_id": 1,
    "id": 1,
    "layer": 1,
    "text": 1,
    "geom": 1,
    "content_hash": 1,
    "model": 1,
    "minx": 1,
    "miny": 1,
    "maxx": 1,
    "maxy": 1,
}
BBOX_FIELDS = ("minx", "miny", "maxx", "maxy")


class MongoFeatureEmbedder:
    """Sets `embedding`, `content_hash`, `model` and the bbox on each document.

    This is an explicit operator action on the integrator's own collection;
    the running application never writes there. Documents are walked by
    `_id` in batches (one BSON type of `_id` per collection), only new or
    changed texts are embedded, and a bbox that no longer matches the
    geometry is rewritten. A model change re-embeds batch by batch, so
    searches see both models until the run ends (logged; recreate the
    Atlas index first when the dimension changes).
    """

    def __init__(
        self,
        url: str,
        database: str,
        collection: str,
        embedder: Embedder,
        model: str,
        batch: int = DEFAULT_BATCH,
        collection_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._url = url
        self._database = database
        self._collection_name = collection
        self._embedder = embedder
        self._model = model
        self._batch = batch
        self._factory = collection_factory
        self._client: Any = None
        self._warned_model = False

    def _collection(self) -> Any:
        """Return the feature collection, opening the client when needed."""
        if self._factory is not None:
            return self._factory()
        from pymongo import AsyncMongoClient

        self._client = AsyncMongoClient(self._url, tz_aware=True)
        return self._client[self._database][self._collection_name]

    async def run(self) -> EmbedReport:
        """Embed new and changed documents and fill missing bounding boxes."""
        collection = self._collection()
        report = EmbedReport()
        last_id: Any = None
        try:
            while True:
                query = {} if last_id is None else {"_id": {"$gt": last_id}}
                cursor = collection.find(query, MONGO_PROJECTION).sort("_id", 1)
                docs = await cursor.limit(self._batch).to_list(length=self._batch)
                if not docs:
                    return report
                await self._embed_batch(collection, docs, report)
                last_id = docs[-1]["_id"]
        finally:
            if self._client is not None:
                await self._client.close()
                self._client = None

    async def _embed_batch(
        self, collection: Any, docs: List[Dict[str, Any]], report: EmbedReport
    ) -> None:
        """Embed one batch and write the changed documents."""
        from pymongo import UpdateOne

        from .contract import parse_geometry

        self._warn_model_change(docs)
        usable: Dict[Any, Tuple[Dict[str, Any], Any]] = {}
        for doc in docs:
            geometry = parse_geometry(doc.get("geom"))
            if geometry is None:
                logger.warning(
                    f"[FS] skipped {doc.get('layer')}/{doc.get('id')}: unusable geometry"
                )
                continue
            usable[doc["_id"]] = (doc, geometry)
        stored = {
            key: doc.get("content_hash")
            for key, (doc, _) in usable.items()
            if doc.get("content_hash")
        }
        rows = [(key, doc.get("text") or "") for key, (doc, _) in usable.items()]
        written = await embed_changed(self._embedder, self._model, rows, stored, report)
        updates = []
        for key, digest, vector in written:
            doc, geometry = usable[key]
            fields = {"embedding": vector, "content_hash": digest, "model": self._model}
            updates.append(
                UpdateOne({"_id": doc["_id"]}, {"$set": {**fields, **_bbox(geometry)}})
            )
        changed = {key for key, _, _ in written}
        for key, (doc, geometry) in usable.items():
            box = _bbox(geometry)
            if key not in changed and any(doc.get(f) != box[f] for f in BBOX_FIELDS):
                updates.append(UpdateOne({"_id": doc["_id"]}, {"$set": box}))
        if updates:
            await collection.bulk_write(updates)

    def _warn_model_change(self, docs: List[Dict[str, Any]]) -> None:
        """Log once when documents were embedded with another model."""
        if self._warned_model:
            return
        if any(doc.get("model") not in (None, self._model) for doc in docs):
            self._warned_model = True
            logger.warning(
                f"[FS] '{self._collection_name}' holds vectors of another model: "
                "searches mix both models until this run ends."
            )


def _bbox(geometry: Any) -> Dict[str, float]:
    """Return the MongoDB bbox fields of *geometry* (full width across 180°)."""
    minx, miny, maxx, maxy = geometry.bounds
    if maxx - minx > 180:
        minx, maxx = -180.0, 180.0
    return {"minx": minx, "miny": miny, "maxx": maxx, "maxy": maxy}
