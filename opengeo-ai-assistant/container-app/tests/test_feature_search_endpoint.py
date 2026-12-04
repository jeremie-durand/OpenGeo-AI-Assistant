"""POST /api/features/search: paging, cursor validation, 503s, rate limit, auth."""

import asyncio
from typing import Any, Dict, List, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from services.vector_search.backends.base import BackendUnavailableError, FeatureQuery
from services.vector_search.features import cursor
from services.vector_search.features import index as fi
from services.vector_search.features.contract import (
    FeatureHit,
    FeatureHits,
    FeatureLayer,
    FeaturePage,
)
from services.vector_search.features.settings import FeatureSettings
from shapely.geometry import Point

URL = "/api/features/search"
OGC = "https://user:secret@ogc.example.com/ogc"
NEXT = "https://ogc.example.com/ogc/collections/parcels/items?offset=50"


class FakeOgc:
    """Serves structured next pages and records every requested URL."""

    def __init__(self) -> None:
        self.urls: List[Any] = []
        self.error: Optional[Exception] = None
        self.delay = 0.0

    async def next_page(self, url: str, limit: int, layer: str) -> FeaturePage:
        self.urls.append((url, limit, layer))
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        hits = [FeatureHit(layer, f"p{i}", Point(0, 0), {"i": i}) for i in range(2)]
        return FeaturePage(hits, True, NEXT.replace("50", "52"))


class PagedIndex(fi.FeatureIndex):
    """A ready feature index with 120 ranked semantic rows."""

    def __init__(self, total: int = 120) -> None:
        settings = FeatureSettings.from_env(
            {"VECTOR_FEATURES_URL": "postgresql://db/geo", "VECTOR_API_URL": OGC}
        )
        self.fake_ogc = FakeOgc()
        super().__init__(settings, ogc_layers=self._layers, ogc=self.fake_ogc)
        self.status = fi.STATUS_READY
        self.structured_available = True
        self.semantic_layers = [FeatureLayer("reports", "semantic", "Flood reports")]
        self.structured_layers = [FeatureLayer("parcels", "structured", "Parcels")]
        self.total = total
        self.error: Optional[Exception] = None
        self.queries: List[FeatureQuery] = []

    async def _layers(self) -> List[FeatureLayer]:
        return self.structured_layers

    async def search(self, query: FeatureQuery) -> FeatureHits:
        self.queries.append(query)
        if self.error:
            raise self.error
        rows = range(query.offset, min(query.offset + query.k, self.total))
        hits = (
            FeatureHit("reports", str(i), Point(i / 100, 0), {"i": i}) for i in rows
        )
        return FeatureHits(hits, scanned=len(rows))


@pytest.fixture
def index(monkeypatch: pytest.MonkeyPatch) -> PagedIndex:
    from routers import features as route

    fake = PagedIndex()
    monkeypatch.setattr(route, "get_feature_index", lambda: fake)
    return fake


def client() -> TestClient:
    from fastapi_app import app

    return TestClient(app)


def post(body: Dict[str, Any]) -> Any:
    return client().post(URL, json=body)


def semantic_cursor(offset: int = 50, layers: Any = ("reports",)) -> str:
    return cursor.encode_semantic(
        "flood", list(layers), [-1.0, -1.0, 2.0, 1.0], None, offset
    )


def test_second_page_has_no_overlap(index: PagedIndex) -> None:
    first = [str(i) for i in range(50)]
    response = post({"cursor": semantic_cursor(50)})
    assert response.status_code == 200
    body = response.json()
    ids = [feature["id"] for feature in body["features"]]
    assert ids == [str(i) for i in range(50, 100)]
    assert not set(ids) & set(first)
    assert body["method"] == "semantic" and body["returned"] == 50
    decoded = cursor.decode(body["next"], "", 500, {"reports"})
    assert decoded.offset == 100
    assert index.queries[0].offset == 50 and index.queries[0].bbox == (
        -1.0,
        -1.0,
        2.0,
        1.0,
    )


def test_last_page_has_no_next(index: PagedIndex) -> None:
    body = post({"cursor": semantic_cursor(100)}).json()
    assert body["returned"] == 20 and body["next"] is None


def test_structured_page_follows_the_link(index: PagedIndex) -> None:
    value = cursor.encode_structured(NEXT, 50, "parcels")
    body = post({"cursor": value}).json()
    assert index.fake_ogc.urls == [(NEXT, 50, "parcels")]
    assert body["method"] == "structured" and body["returned"] == 2
    decoded = cursor.decode(body["next"], OGC, 500, {"parcels"})
    assert decoded.offset == 52 and decoded.layer == "parcels"


@pytest.mark.parametrize(
    "value",
    [
        "garbage",
        semantic_cursor(50, ["unknown"]),
        semantic_cursor(50, ["parcels"]),
        cursor.encode_structured(NEXT, 50, "reports"),
    ],
)
def test_bad_cursor_is_422(index: PagedIndex, value: str) -> None:
    assert post({"cursor": value}).status_code == 422
    assert index.queries == [] and index.fake_ogc.urls == []


def test_foreign_host_cursor_is_422_and_sends_nothing(index: PagedIndex) -> None:
    value = cursor.encode_structured(
        "https://evil.example.com/ogc/collections/parcels/items", 50, "parcels"
    )
    assert post({"cursor": value}).status_code == 422
    assert index.fake_ogc.urls == []


@pytest.mark.parametrize(
    "body", [{}, {"cursor": ""}, {"cursor": "x" * 9000}, {"cursor": "a", "x": 1}]
)
def test_validation_errors(index: PagedIndex, body: Dict[str, Any]) -> None:
    assert post(body).status_code == 422


def test_degraded_semantic_is_503(index: PagedIndex) -> None:
    index.status = fi.STATUS_DEGRADED
    index.reason = "PostgreSQL is unreachable"
    response = post({"cursor": semantic_cursor()})
    assert response.status_code == 503
    assert "PostgreSQL is unreachable" in response.json()["detail"]


def test_degraded_reason_never_shows_credentials(index: PagedIndex) -> None:
    index.status = fi.STATUS_DEGRADED
    index.reason = "connect failed: postgresql://user:secret@db.internal/geo"
    response = post({"cursor": semantic_cursor()})
    assert response.status_code == 503
    assert "secret" not in response.text and "db.internal" in response.text


def test_structured_limit_is_clamped_to_the_result_cap(index: PagedIndex) -> None:
    link = "https://ogc.example.com/ogc/collections/parcels/items?offset=480&limit=1000"
    post({"cursor": cursor.encode_structured(link, 480, "parcels")})
    assert index.fake_ogc.urls == [(link, 20, "parcels")]


def test_structured_timeout_is_503(index: PagedIndex, monkeypatch) -> None:
    index.settings = FeatureSettings.from_env(
        {
            "VECTOR_FEATURES_URL": "postgresql://db/geo",
            "VECTOR_API_URL": OGC,
            "VECTOR_SEARCH_TIMEOUT_SECONDS": "0.05",
        }
    )
    index.fake_ogc.delay = 0.5
    response = post({"cursor": cursor.encode_structured(NEXT, 50, "parcels")})
    assert response.status_code == 503


def test_backend_error_is_503_without_credentials(index: PagedIndex) -> None:
    index.error = BackendUnavailableError(f"timeout talking to {OGC}")
    response = post({"cursor": semantic_cursor()})
    assert response.status_code == 503
    assert "secret" not in response.text and "ogc.example.com" not in response.text


def test_structured_unavailable_is_503(index: PagedIndex) -> None:
    index.fake_ogc.error = BackendUnavailableError("down")
    response = post({"cursor": cursor.encode_structured(NEXT, 50, "parcels")})
    assert response.status_code == 503


def test_disabled_feature_search_rejects_cursors(monkeypatch) -> None:
    from routers import features as route

    disabled = fi.FeatureIndex(FeatureSettings.from_env({}))
    monkeypatch.setattr(route, "get_feature_index", lambda: disabled)
    assert post({"cursor": semantic_cursor()}).status_code == 503


def _mini_app(*middlewares: Any) -> FastAPI:
    from routers import features as route

    app = FastAPI()
    for middleware in middlewares:
        app.add_middleware(middleware)
    app.include_router(route.router)
    return app


def test_rate_limit_429(index: PagedIndex, monkeypatch) -> None:
    import rate_limit_middleware as rl
    from limits import parse
    from limits.storage import MemoryStorage
    from limits.strategies import FixedWindowRateLimiter

    monkeypatch.setattr(rl, "_search_limit", parse("2/minute"))
    monkeypatch.setattr(rl, "_strategy", FixedWindowRateLimiter(MemoryStorage()))
    test_client = TestClient(_mini_app(rl.RateLimitMiddleware))
    body = {"cursor": semantic_cursor()}
    codes = [test_client.post(URL, json=body).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_auth_401_without_key(index: PagedIndex, monkeypatch) -> None:
    monkeypatch.setenv("API_KEY", "a" * 64)
    from auth_middleware import ApiKeyAuthMiddleware

    test_client = TestClient(_mini_app(ApiKeyAuthMiddleware))
    body = {"cursor": semantic_cursor()}
    assert test_client.post(URL, json=body).status_code == 401
    ok = test_client.post(URL, json=body, headers={"X-Api-Key": "a" * 64})
    assert ok.status_code == 200
