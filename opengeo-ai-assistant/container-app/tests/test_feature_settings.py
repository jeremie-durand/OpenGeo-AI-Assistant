"""Feature search settings: store resolution, read-only mode, caps and masking."""

import re
from pathlib import Path
from typing import Optional

import pytest
from services.vector_search import settings as vs
from services.vector_search.features import settings as fs

ENV_EXAMPLE = next(
    (
        parent / ".env.example"
        for parent in Path(__file__).resolve().parents
        if (parent / ".env.example").exists()
    ),
    Path("/nonexistent/.env.example"),
)


def resolve(**env: str) -> fs.FeatureSettings:
    """Resolve feature settings from exactly *env*."""
    return fs.FeatureSettings.from_env(env)


@pytest.mark.parametrize(
    "search_url, features_url, backend",
    [
        ("postgresql://db/geo", "", vs.BACKEND_POSTGRES),
        ("mongodb://db/geo", "", vs.BACKEND_MONGODB),
        ("https://search.example.com/v1", "", vs.BACKEND_HTTP),
        ("", "s3://bucket/features.parquet", vs.BACKEND_PARQUET),
        ("postgresql://db/geo", "mongodb://other/geo", vs.BACKEND_MONGODB),
        ("", "postgresql://db/geo", vs.BACKEND_POSTGRES),
    ],
)
def test_store_resolution(search_url: str, features_url: str, backend: str) -> None:
    settings = resolve(VECTOR_SEARCH_URL=search_url, VECTOR_FEATURES_URL=features_url)
    assert settings.store is not None
    assert settings.store.backend == backend
    assert settings.semantic_configured


@pytest.mark.parametrize(
    "search_url",
    ["", "file:///data/index.parquet", "s3://bucket/index.parquet"],
)
def test_parquet_collection_index_is_not_shared(search_url: str) -> None:
    settings = resolve(VECTOR_SEARCH_URL=search_url)
    assert settings.store is None
    assert not settings.semantic_configured


def test_features_url_location() -> None:
    store = resolve(VECTOR_FEATURES_URL="file:///data/features.parquet").store
    assert store is not None
    assert store.location == "/data/features.parquet"


@pytest.mark.parametrize(
    "url", ["postgresql://db/geo", "mongodb://db/geo", "file:///f.parquet"]
)
def test_store_is_always_read_only(url: str) -> None:
    store = resolve(VECTOR_FEATURES_URL=url, VECTOR_SEARCH_MODE="managed").store
    assert store is not None
    assert store.mode == vs.MODE_EXTERNAL


def test_vector_search_disabled_turns_semantic_off() -> None:
    settings = resolve(
        VECTOR_FEATURES_URL="postgresql://db/geo", VECTOR_SEARCH_ENABLED="false"
    )
    assert not settings.semantic_configured


def test_mongo_names_default_and_override() -> None:
    default = resolve(VECTOR_FEATURES_URL="mongodb://db/geo").store
    custom = resolve(
        VECTOR_FEATURES_URL="mongodb://db/geo",
        VECTOR_FEATURES_COLLECTION="parcels",
        VECTOR_FEATURES_MONGO_INDEX="parcels_idx",
        VECTOR_SEARCH_COLLECTION="collections_doc",
    ).store
    assert default is not None and custom is not None
    assert (default.mongo_collection, default.mongo_index) == (
        fs.DEFAULT_FEATURE_COLLECTION,
        fs.DEFAULT_FEATURE_MONGO_INDEX,
    )
    assert (custom.mongo_collection, custom.mongo_index) == ("parcels", "parcels_idx")


@pytest.mark.parametrize(
    "raw, expected",
    [(None, 50), ("20", 20), ("1000", 200), ("0", 50), ("abc", 50), ("-3", 50)],
)
def test_page_size_is_clamped(raw: Optional[str], expected: int) -> None:
    env = {} if raw is None else {"FEATURE_SEARCH_PAGE_SIZE": raw}
    assert fs.FeatureSettings.from_env(env).page_size == expected


def test_max_results_default_and_override() -> None:
    assert resolve().max_results == 500
    assert resolve(FEATURE_SEARCH_MAX_RESULTS="120").max_results == 120


def test_page_size_never_exceeds_max_results() -> None:
    settings = resolve(FEATURE_SEARCH_MAX_RESULTS="20")
    assert (settings.page_size, settings.max_results) == (20, 20)


def test_bad_shared_url_gives_no_store() -> None:
    assert resolve(VECTOR_SEARCH_URL="ftp://host/x").store is None


def test_structured_needs_explicit_vector_api_url() -> None:
    assert not resolve().structured_configured
    settings = resolve(VECTOR_API_URL="https://features.example.com/")
    assert settings.structured_configured
    assert settings.ogc_url == "https://features.example.com"


def test_credentials_are_masked() -> None:
    settings = resolve(
        VECTOR_FEATURES_URL="postgresql://user:secret@db/geo",
        VECTOR_API_URL="https://u:apisecret@features.example.com?key=abc",
    )
    assert "secret" not in str(settings.display_url)
    assert "apisecret" not in str(settings.display_ogc_url)
    assert "abc" not in str(settings.display_ogc_url)
    assert "secret" not in repr(settings)


def test_bad_features_url_names_the_features_variable() -> None:
    store = resolve(VECTOR_FEATURES_URL="ftp://host/x").store
    assert store is not None and store.error
    assert "VECTOR_FEATURES_URL" in store.error
    assert "VECTOR_SEARCH_URL" not in store.error


def test_mongodb_caps_max_results(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING"):
        settings = resolve(
            VECTOR_FEATURES_URL="mongodb://db/geo", FEATURE_SEARCH_MAX_RESULTS="2000"
        )
    assert settings.max_results == 999
    assert "lowered to 999" in caplog.text
    assert resolve(VECTOR_FEATURES_URL="mongodb://db/geo").max_results == 500
    postgres = resolve(
        VECTOR_FEATURES_URL="postgresql://db/geo", FEATURE_SEARCH_MAX_RESULTS="2000"
    )
    assert postgres.max_results == 2000


def test_mongodb_cap_matches_the_backend_window() -> None:
    from services.vector_search.backends.mongodb import MAX_TIE_WINDOW

    assert fs.MONGODB_MAX_RESULTS == MAX_TIE_WINDOW


def test_env_example_documents_every_feature_setting() -> None:
    if not ENV_EXAMPLE.exists():
        pytest.skip(".env.example is not available (tests run inside the image)")
    pattern = r"^#?\s*((?:VECTOR_FEATURES|FEATURE_SEARCH|VECTOR_API)_?[A-Z_]*)="
    keys = set(re.findall(pattern, ENV_EXAMPLE.read_text(), re.M))
    assert keys == set(fs.FEATURE_ENV_KEYS)
