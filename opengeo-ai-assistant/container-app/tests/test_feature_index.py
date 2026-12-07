"""FeatureIndex: status machine, layer lists, searches and the shared embedder."""

import asyncio
from typing import Any, List, Optional

import pytest
from services.vector_search import embedders
from services.vector_search.backends.base import (
    BackendConfigError,
    BackendNotReadyError,
    BackendUnavailableError,
    FeatureQuery,
)
from services.vector_search.features import index as fi
from services.vector_search.features.contract import FeatureHit, FeatureLayer
from services.vector_search.features.settings import FeatureSettings
from services.vector_search.settings import VectorSearchSettings
from shapely.geometry import Point

STORE_ENV = {"VECTOR_FEATURES_URL": "postgresql://db/geo"}


class FakeEmbedder:
    """Returns a fixed 3-dimension vector."""

    def __init__(self) -> None:
        self.queries: List[str] = []

    async def dimension(self) -> int:
        return 3

    async def embed_query(self, text: str) -> List[float]:
        self.queries.append(text)
        return [1.0, 0.0, 0.0]


class FakeBackend:
    """A feature store whose check outcome and layers can be changed."""

    def __init__(self) -> None:
        self.failure: Optional[Exception] = None
        self.search_failure: Optional[Exception] = None
        self.layer_names = ["reports"]
        self.queries: List[FeatureQuery] = []
        self.dimensions: List[Optional[int]] = []
        self.delay = 0.0

    async def check_features(self, dimension: Optional[int]) -> None:
        self.dimensions.append(dimension)
        if self.failure:
            raise self.failure

    async def feature_layers(self) -> List[FeatureLayer]:
        return [FeatureLayer(name, "semantic") for name in self.layer_names]

    async def search_features(self, query: FeatureQuery) -> List[FeatureHit]:
        self.queries.append(query)
        await asyncio.sleep(self.delay)
        if self.search_failure:
            raise self.search_failure
        return [FeatureHit("reports", "1", Point(0, 0), {"n": 1}, 0.9)]


def make(
    env: Optional[dict] = None,
    backend: Optional[FakeBackend] = None,
    ogc_layers: Any = None,
) -> fi.FeatureIndex:
    settings = FeatureSettings.from_env(STORE_ENV if env is None else env)
    return fi.FeatureIndex(
        settings, backend or FakeBackend(), FakeEmbedder(), ogc_layers
    )


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def test_disabled_without_a_store() -> None:
    index = make(env={})
    run(index.check())
    assert index.status == fi.STATUS_DISABLED
    assert not index.available and index.layers == []


def test_disabled_when_vector_search_is_off() -> None:
    index = make(env={**STORE_ENV, "VECTOR_SEARCH_ENABLED": "false"})
    run(index.check())
    assert index.status == fi.STATUS_DISABLED


def test_settings_error_degrades_with_reason() -> None:
    index = make(env={"VECTOR_FEATURES_URL": "ftp://x"})
    run(index.check())
    assert index.status == fi.STATUS_DEGRADED
    assert "VECTOR_FEATURES_URL" in index.reason


def test_ready_with_layers_and_embedder_dimension() -> None:
    backend = FakeBackend()
    index = make(backend=backend)
    run(index.check())
    assert index.semantic_ready and index.available
    assert [layer.layer for layer in index.layers] == ["reports"]
    assert backend.dimensions == [3]


def test_ready_to_degraded_and_back() -> None:
    backend = FakeBackend()
    index = make(backend=backend)
    run(index.check())
    backend.failure = BackendConfigError("View missing")
    run(index.check())
    assert index.status == fi.STATUS_DEGRADED and index.reason == "View missing"
    assert index.layers == []
    backend.failure = None
    run(index.check())
    assert index.semantic_ready


def test_not_ready_index_reports_building() -> None:
    backend = FakeBackend()
    backend.failure = BackendNotReadyError("not queryable yet")
    index = make(backend=backend)
    run(index.check())
    assert index.status == fi.STATUS_BUILDING


def test_new_layer_appears_after_a_check() -> None:
    backend = FakeBackend()
    index = make(backend=backend)
    run(index.check())
    backend.layer_names = ["reports", "inspections"]
    run(index.check())
    assert [layer.layer for layer in index.layers] == ["reports", "inspections"]


def test_query_time_error_keeps_the_status() -> None:
    backend = FakeBackend()
    backend.search_failure = BackendUnavailableError("down")
    index = make(backend=backend)
    run(index.check())
    with pytest.raises(BackendUnavailableError):
        run(index.search(FeatureQuery("flood", 5)))
    assert index.semantic_ready


def test_search_embeds_the_text() -> None:
    backend = FakeBackend()
    index = make(backend=backend)
    run(index.check())
    hits = run(index.search(FeatureQuery("flood", 5, layers=("reports",))))
    assert hits[0].id == "1"
    assert backend.queries[0].vector == [1.0, 0.0, 0.0]
    assert backend.queries[0].layers == ("reports",)


def test_search_times_out() -> None:
    backend = FakeBackend()
    backend.delay = 0.5
    env = {**STORE_ENV, "VECTOR_SEARCH_TIMEOUT_SECONDS": "0.05"}
    index = make(env=env, backend=backend)
    run(index.check())
    with pytest.raises(BackendUnavailableError, match="timed out"):
        run(index.search(FeatureQuery("flood", 5)))


def test_search_refused_when_not_ready() -> None:
    index = make(env={})
    with pytest.raises(BackendUnavailableError, match="not configured"):
        run(index.search(FeatureQuery("flood", 5)))


def test_ogc_layers_without_a_feature_store() -> None:
    async def ogc() -> List[FeatureLayer]:
        return [FeatureLayer("parcels", "structured", title="Parcels")]

    index = make(env={"VECTOR_API_URL": "https://ogc.example.com"}, ogc_layers=ogc)
    run(index.check())
    assert index.status == fi.STATUS_DISABLED
    assert index.structured_available and index.available
    assert [(layer.layer, layer.method) for layer in index.layers] == [
        ("parcels", "structured")
    ]


def test_unreachable_ogc_does_not_degrade_semantic() -> None:
    async def ogc() -> List[FeatureLayer]:
        raise BackendUnavailableError("connection refused")

    env = {**STORE_ENV, "VECTOR_API_URL": "https://ogc.example.com"}
    index = make(env=env, ogc_layers=ogc)
    run(index.check())
    assert index.semantic_ready
    assert not index.structured_available
    assert index.describe()["structured_reason"] == "connection refused"


def test_describe_masks_credentials() -> None:
    env = {
        "VECTOR_FEATURES_URL": "postgresql://user:secret@db/geo",
        "VECTOR_API_URL": "https://u:apisecret@ogc.example.com",
    }

    async def offline() -> List[FeatureLayer]:
        raise BackendUnavailableError("offline")

    index = make(env=env, ogc_layers=offline)
    run(index.check())
    text = str(index.describe())
    assert "secret" not in text
    assert index.describe()["status"] == fi.STATUS_READY


def test_run_stops_when_nothing_is_configured() -> None:
    run(asyncio.wait_for(make(env={}).run(), timeout=1))


def test_run_stops_on_a_settings_error() -> None:
    index = make(env={"VECTOR_FEATURES_URL": "ftp://x"})
    run(asyncio.wait_for(index.run(), timeout=1))
    assert index.status == fi.STATUS_DEGRADED


def test_collection_and_feature_indexes_hold_the_same_embedder() -> None:
    from services.vector_search.index import VectorIndex

    env = {"VECTOR_SEARCH_URL": "postgresql://db/geo"}
    vector = VectorIndex(VectorSearchSettings.from_env(env))
    feature = fi.FeatureIndex(FeatureSettings.from_env(env))
    vector._ensure_components()
    feature._ensure_components()
    assert vector._embedder is not None
    assert vector._embedder is feature._embedder


def test_feature_and_collection_indexes_share_one_embedder() -> None:
    settings = VectorSearchSettings.from_env({})
    assert embedders.shared_embedder(settings) is embedders.shared_embedder(settings)
    store = FeatureSettings.from_env(STORE_ENV).store
    assert embedders.shared_embedder(store) is embedders.shared_embedder(settings)


def test_get_feature_index_is_a_singleton() -> None:
    fi.reset_feature_index()
    assert fi.get_feature_index() is fi.get_feature_index()
    fi.reset_feature_index()


def test_reasons_never_show_credentials() -> None:
    index = make(env=STORE_ENV)
    index.status = fi.STATUS_DEGRADED
    index.reason = "connect failed: postgresql://user:secret@db:5432/geo (refused)"
    index.structured_reason = "GET https://ogc.example.com/c?token=abc123 failed"
    info = index.describe()
    assert "secret" not in info["reason"] and "db:5432/geo" in info["reason"]
    assert "abc123" not in info["structured_reason"]
    assert "ogc.example.com" in info["structured_reason"]


def test_vector_api_url_wires_the_ogc_client() -> None:
    from services.vector_search.features.ogc import OgcFeaturesClient

    settings = FeatureSettings.from_env(
        {
            "VECTOR_API_URL": "https://ogc.example.com/",
            "VECTOR_SEARCH_TIMEOUT_SECONDS": "7",
        }
    )
    index = fi.FeatureIndex(settings)
    assert isinstance(index.ogc, OgcFeaturesClient)
    assert index.ogc.base_url == "https://ogc.example.com"
    assert index._ogc_layers == index.ogc.collections
    assert index._can_change


def test_no_ogc_client_without_vector_api_url() -> None:
    index = fi.FeatureIndex(FeatureSettings.from_env({}))
    assert index.ogc is None and index._ogc_layers is None


def test_failure_logs_and_state_mask_urls(caplog) -> None:
    backend = FakeBackend()
    backend.failure = BackendConfigError("no view at postgresql://u:secret@db/geo")

    async def offline() -> List[FeatureLayer]:
        raise BackendUnavailableError("https://ogc.example.com/x?token=abc123 down")

    env = {**STORE_ENV, "VECTOR_API_URL": "https://ogc.example.com"}
    index = make(env=env, backend=backend, ogc_layers=offline)
    with caplog.at_level("INFO", logger=fi.__name__):
        run(index.check())
    assert "secret" not in caplog.text and "abc123" not in caplog.text
    assert "db/geo" in caplog.text and "ogc.example.com" in caplog.text
    assert "secret" not in (index.reason or "")
    assert "abc123" not in (index.structured_reason or "")
