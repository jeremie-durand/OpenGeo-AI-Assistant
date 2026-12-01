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
