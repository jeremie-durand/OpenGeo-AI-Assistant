"""Parquet feature embedding: contract file, reuse, bbox and the CLI."""

import asyncio
import json
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import duckdb
import pytest
import shapely
from services.vector_search import cli
from services.vector_search.backends.base import FeatureQuery
from services.vector_search.backends.parquet import ParquetBackend
from services.vector_search.features import embed
from services.vector_search.features.settings import FeatureSettings
from shapely.geometry import Point, box
from vector_search_fakes import FakeEmbedder

ROWS = [
    ("1", "reports", "flooded basement", Point(-71.9, 45.4)),
    ("2", "reports", "fallen tree", Point(-71.8, 45.38)),
    ("9", "parcels", "agricultural parcel", box(-72.0, 45.3, -71.95, 45.35)),
]


def write_source(
    path: Path,
    rows: Sequence[Tuple[str, str, str, Any]] = ROWS,
    extra: bool = True,
    geom_override: Optional[bytes] = None,
) -> None:
    """Write a raw-features file (with or without datetime/properties)."""
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE TABLE s (id VARCHAR, layer VARCHAR, text VARCHAR, geom BLOB, "
            "datetime TIMESTAMPTZ, properties VARCHAR)"
        )
        connection.executemany(
            "INSERT INTO s VALUES (?, ?, ?, ?, NULL, ?)",
            [
                (
                    fid,
                    layer,
                    text,
                    geom_override or shapely.to_wkb(geom),
                    json.dumps({"n": fid}),
                )
                for fid, layer, text, geom in rows
            ],
        )
        columns = "*" if extra else "id, layer, text, geom"
        connection.execute(
            f"COPY (SELECT {columns} FROM s) TO '{path}' (FORMAT parquet)"
        )


def run_job(source: Path, out: Path, embedder: FakeEmbedder, model: str = "m1") -> Any:
    job = embed.ParquetFeatureEmbedder(str(source), str(out), embedder, model, 2)
    return asyncio.run(job.run())


def test_contract_file_is_searchable(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source)
    embedder = FakeEmbedder(dim=8)
    report = run_job(source, out, embedder)
    assert (report.added, report.unchanged) == (3, 0)
    backend = ParquetBackend(str(out), False, str(tmp_path))
    asyncio.run(backend.check_features(8))
    vector = asyncio.run(embedder.embed_documents(["flooded basement"]))[0]
    hits = asyncio.run(backend.search_features(FeatureQuery("q", 1, vector=vector)))
    assert [hit.id for hit in hits] == ["1"]
    assert hits[0].properties == {"n": "1"}


def test_bbox_is_computed_from_geom(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source)
    run_job(source, out, FakeEmbedder(dim=8))
    with duckdb.connect() as connection:
        row = connection.execute(
            f"SELECT minx, miny, maxx, maxy FROM read_parquet('{out}') WHERE id = '9'"
        ).fetchone()
    assert row == (-72.0, 45.3, -71.95, 45.35)


def test_second_run_reuses_embeddings(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source)
    embedder = FakeEmbedder(dim=8)
    run_job(source, out, embedder)
    embedder.embedded.clear()
    report = run_job(source, out, embedder)
    assert report.unchanged == 3 and embedder.embedded == []


def test_one_changed_text_and_one_removed_row(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source)
    embedder = FakeEmbedder(dim=8)
    run_job(source, out, embedder)
    changed = [("1", "reports", "flooded garage", Point(-71.9, 45.4)), ROWS[1]]
    write_source(source, changed)
    embedder.embedded.clear()
    report = run_job(source, out, embedder)
    assert (report.updated, report.unchanged, report.removed) == (1, 1, 1)
    assert embedder.embedded == ["flooded garage"]


def test_model_change_reembeds_everything(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source)
    run_job(source, out, FakeEmbedder(dim=8), "m1")
    report = run_job(source, out, FakeEmbedder(dim=8), "m2")
    assert report.updated == 3


def test_optional_columns_may_be_missing(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source, extra=False)
    run_job(source, out, FakeEmbedder(dim=8))
    backend = ParquetBackend(str(out), False, str(tmp_path))
    asyncio.run(backend.check_features(8))


def test_bad_geometry_rows_are_skipped(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    mixed = tmp_path / "mixed.parquet"
    write_source(source, ROWS[:2])
    with duckdb.connect() as connection:
        connection.execute(
            "COPY (SELECT id, layer, text, CASE WHEN id = '1' THEN 'junk'::BLOB "
            f"ELSE geom END AS geom FROM read_parquet('{source}')) "
            f"TO '{mixed}' (FORMAT parquet)"
        )
    embedder = FakeEmbedder(dim=8)
    run_job(mixed, out, embedder)
    with duckdb.connect() as connection:
        ids = connection.execute(f"SELECT id FROM read_parquet('{out}')").fetchall()
    assert ids == [("2",)]
    assert embedder.embedded == ["fallen tree"]


def test_duplicate_keys_are_skipped_across_batches(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source, [ROWS[0], ROWS[0], ROWS[0], ROWS[1]])
    run_job(source, out, FakeEmbedder(dim=8))
    with duckdb.connect() as connection:
        ids = connection.execute(
            f"SELECT id FROM read_parquet('{out}') ORDER BY id"
        ).fetchall()
    assert ids == [("1",), ("2",)]


def _vectors(path: Path) -> List[Tuple[str, List[float]]]:
    with duckdb.connect() as connection:
        rows = connection.execute(
            f"SELECT id, embedding FROM read_parquet('{path}') ORDER BY id"
        ).fetchall()
    return [(row[0], list(row[1] or [])) for row in rows]


def test_reused_vectors_are_copied_from_the_previous_file(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source)
    embedder = FakeEmbedder(dim=8)
    run_job(source, out, embedder)
    before = _vectors(out)
    embedder.embedded.clear()
    run_job(source, out, embedder)
    assert embedder.embedded == []
    after = _vectors(out)
    assert after == before and all(len(vector) == 8 for _, vector in after)
    backend = ParquetBackend(str(out), False, str(tmp_path))
    asyncio.run(backend.check_features(8))
    query = asyncio.run(embedder.embed_documents(["fallen tree"]))[0]
    hits = asyncio.run(backend.search_features(FeatureQuery("q", 1, vector=query)))
    assert [hit.id for hit in hits] == ["2"]


def test_damaged_previous_file_is_refused(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    write_source(source)
    run_job(source, out, FakeEmbedder(dim=8))
    damaged = tmp_path / "damaged.parquet"
    with duckdb.connect() as connection:
        connection.execute(
            "COPY (SELECT * REPLACE (NULL::FLOAT[] AS embedding) "
            f"FROM read_parquet('{out}')) TO '{damaged}' (FORMAT parquet)"
        )
    damaged.replace(out)
    with pytest.raises(embed.EmbedError, match="no embedding"):
        run_job(source, out, FakeEmbedder(dim=8))
    assert not list(tmp_path.glob("*.building.duckdb*"))


def test_missing_required_column_is_an_error(tmp_path: Path) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "out.parquet"
    with duckdb.connect() as connection:
        connection.execute(f"COPY (SELECT 'x' AS id) TO '{source}' (FORMAT parquet)")
    with pytest.raises(embed.EmbedError, match="layer, text, geom"):
        run_job(source, out, FakeEmbedder(dim=8))
    assert not out.exists()
    assert not list(tmp_path.glob("*.building.duckdb*"))


def test_cli_needs_source_and_out(tmp_path: Path, capsys) -> None:
    settings = FeatureSettings.from_env(
        {"VECTOR_FEATURES_URL": "s3://b/features.parquet"}
    )
    assert cli.run_embed_features(10, settings) == 2
    assert "--source" in capsys.readouterr().err


def test_cli_out_defaults_to_a_local_store(tmp_path: Path, monkeypatch) -> None:
    source, out = tmp_path / "in.parquet", tmp_path / "features.parquet"
    write_source(source)
    settings = FeatureSettings.from_env({"VECTOR_FEATURES_URL": f"file://{out}"})
    monkeypatch.setattr(cli, "create_embedder", lambda store: FakeEmbedder(dim=8))
    assert cli.run_embed_features(10, settings, source=str(source)) == 0
    assert out.exists()


def test_cli_refuses_a_remote_out(tmp_path: Path, capsys) -> None:
    settings = FeatureSettings.from_env({"VECTOR_FEATURES_URL": "s3://b/f.parquet"})
    status = cli.run_embed_features(
        10, settings, source="in.parquet", out="s3://b/f.parquet"
    )
    assert status == 2 and "local file path" in capsys.readouterr().err
