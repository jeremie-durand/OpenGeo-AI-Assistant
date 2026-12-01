"""HTTP retriever feature contract against an in-process stub server."""

import asyncio
from typing import Any, Awaitable, Callable, Dict, List

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from services.vector_search.backends.base import BackendUnavailableError, FeatureQuery
from services.vector_search.backends.http import HttpRetrieverBackend

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]
POINT = {"type": "Point", "coordinates": [-71.9, 45.4]}
FEATURES = {
    "results": [
        {
            "id": "r1",
            "layer": "reports",
            "score": 7.5,
            "geometry": POINT,
            "properties": {"name": "Flood A"},
            "datetime": "2024-04-02T00:00:00Z",
        },
        {"id": 2, "layer": "reports", "score": 3, "geometry": POINT},
    ]
}


def serve(handler: Handler, scenario: Callable[[str], Awaitable[Any]]) -> Any:
    """Run *scenario* with the URL of a stub server answering with *handler*."""

    async def main() -> Any:
        app = web.Application()
        app.router.add_post("/search", handler)
        server = TestServer(app)
        await server.start_server()
        try:
            return await scenario(str(server.make_url("/search")))
        finally:
            await server.close()

    return asyncio.run(main())


def recording(seen: List[Dict[str, Any]], payload: Any, status: int = 200) -> Handler:
    async def handler(request: web.Request) -> web.Response:
        seen.append(await request.json())
        return web.json_response(payload, status=status)

    return handler


def feature_search(payload: Any, query: FeatureQuery, status: int = 200) -> Any:
    """Return (hits, bodies seen) of one feature search against the stub."""
    seen: List[Dict[str, Any]] = []

    async def scenario(url: str) -> Any:
        return await HttpRetrieverBackend(url, None, 5.0).search_features(query)

    return serve(recording(seen, payload, status), scenario), seen


def test_exact_body_from_the_spec() -> None:
    bbox = (-72.0, 45.3, -71.8, 45.5)
    _, seen = feature_search(FEATURES, FeatureQuery("flood reports", 50, bbox=bbox))
    assert seen[0] == {
        "query": "flood reports",
        "k": 50,
        "offset": 0,
        "kind": "features",
        "bbox": [-72.0, 45.3, -71.8, 45.5],
    }


def test_body_with_layers_datetime_and_offset() -> None:
    query = FeatureQuery(
        "notes", 51, offset=50, layers=("inspections",), datetime_text="2024-01-01/.."
    )
    _, seen = feature_search(FEATURES, query)
    assert seen[0]["offset"] == 50
    assert seen[0]["layers"] == ["inspections"]
    assert seen[0]["datetime"] == "2024-01-01/.."


def test_results_are_parsed_with_passthrough_scores() -> None:
    hits, _ = feature_search(FEATURES, FeatureQuery("q", 10))
    assert [(hit.id, hit.layer, hit.score) for hit in hits] == [
        ("r1", "reports", 7.5),
        ("2", "reports", 3.0),
    ]
    assert hits[0].properties == {"name": "Flood A"}
    assert hits[1].properties == {}
    assert hits[0].datetime == "2024-04-02T00:00:00Z"


def test_results_are_capped_at_k() -> None:
    hits, _ = feature_search(FEATURES, FeatureQuery("q", 1))
    assert len(hits) == 1


@pytest.mark.parametrize(
    "result",
    [
        {"id": "x", "layer": "reports", "score": 1},
        {"id": "x", "score": 1, "geometry": POINT},
        {"id": "x", "layer": "", "score": 1, "geometry": POINT},
        {"layer": "reports", "score": 1, "geometry": POINT},
        {"id": "x", "layer": "reports", "score": "high", "geometry": POINT},
        {"id": "", "layer": "reports", "score": 1, "geometry": POINT},
        {"id": "x", "layer": "reports", "score": 10**400, "geometry": POINT},
        {"id": "x", "layer": "reports", "score": 1, "geometry": POINT, "properties": 3},
        "not an object",
    ],
)
def test_invalid_result_makes_the_search_unavailable(result: Any) -> None:
    with pytest.raises(BackendUnavailableError):
        feature_search({"results": [result]}, FeatureQuery("q", 5))


def test_unusable_geometry_drops_only_that_result() -> None:
    payload = {
        "results": [
            {"id": "bad", "layer": "l", "score": 1, "geometry": {"type": "Nope"}},
            FEATURES["results"][0],
        ]
    }
    hits, _ = feature_search(payload, FeatureQuery("q", 5))
    assert [hit.id for hit in hits] == ["r1"]
    assert hits.scanned == 2


def test_http_500_is_unavailable() -> None:
    with pytest.raises(BackendUnavailableError, match="HTTP 500"):
        feature_search({"error": "boom"}, FeatureQuery("q", 5), status=500)


def test_layer_list_and_check() -> None:
    seen: List[Dict[str, Any]] = []
    payload = {
        "layers": [
            {"layer": "reports", "title": "Flood reports", "description": "Citizen"},
            {"layer": "parcels"},
        ]
    }

    async def scenario(url: str) -> Any:
        backend = HttpRetrieverBackend(url, None, 5.0)
        await backend.check_features(384)
        return await backend.feature_layers()

    layers = serve(recording(seen, payload), scenario)
    assert seen[0] == {"kind": "feature_layers"}
    assert [(layer.layer, layer.label, layer.description) for layer in layers] == [
        ("reports", "Flood reports", "Citizen"),
        ("parcels", "parcels", ""),
    ]


def test_long_layer_list_is_capped_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    payload = {"layers": [{"layer": f"l{i}"} for i in range(250)]}

    async def scenario(url: str) -> Any:
        return await HttpRetrieverBackend(url, None, 5.0).feature_layers()

    with caplog.at_level("WARNING"):
        layers = serve(recording([], payload), scenario)
    assert len(layers) == 200
    assert "250 feature layers" in caplog.text


@pytest.mark.parametrize(
    "payload, status",
    [({"layers": "x"}, 200), ({"layers": [{"title": "no name"}]}, 200), ({}, 503)],
)
def test_bad_layer_list_fails_the_check(payload: Any, status: int) -> None:
    async def scenario(url: str) -> Any:
        await HttpRetrieverBackend(url, None, 5.0).check_features(None)

    with pytest.raises(BackendUnavailableError):
        serve(recording([], payload, status), scenario)


def test_collection_parser_rejects_an_overflowing_score() -> None:
    from services.vector_search.backends.http import parse_results

    with pytest.raises(BackendUnavailableError, match="not finite"):
        parse_results({"results": [{"id": "mtbs", "score": 10**400}]})
