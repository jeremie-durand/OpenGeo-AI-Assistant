"""OGC API Features client against an in-process stub server."""

import asyncio
import base64
from typing import Any, Awaitable, Callable, Dict, List, Optional

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from services.vector_search.backends.base import BackendUnavailableError
from services.vector_search.features import ogc

POINT = {"type": "Point", "coordinates": [-71.9, 45.4]}
QUERYABLES = {"properties": {"area_ha": {"type": "number"}, "zoning": {}}}


class Stub:
    """Answers OGC endpoints from canned payloads and records requests."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []
        self.collections: Any = {
            "collections": [
                {"id": "parcels", "title": "Parcels", "description": "Cadastre"},
                {"title": "no id"},
                {"id": "roads"},
            ]
        }
        self.queryables: Optional[Dict[str, Any]] = QUERYABLES
        self.items_status = 200
        self.base = ""

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/ogc/collections", self.list_collections)
        app.router.add_get("/ogc/collections/{id}/queryables", self.list_queryables)
        app.router.add_get("/ogc/collections/{id}/items", self.items)
        app.router.add_get("/slow/collections", self.slow)
        app.router.add_get("/html/collections", self.html)
        return app

    async def slow(self, request: web.Request) -> web.Response:
        await asyncio.sleep(1)
        return web.json_response({"collections": []})

    async def html(self, request: web.Request) -> web.Response:
        return web.Response(text="<html>maintenance</html>", content_type="text/html")

    async def list_collections(self, request: web.Request) -> web.Response:
        self.requests.append({"path": request.path})
        return web.json_response(self.collections)

    async def list_queryables(self, request: web.Request) -> web.Response:
        self.requests.append({"path": request.path})
        if self.queryables is None:
            return web.json_response({}, status=404)
        return web.json_response(self.queryables)

    async def items(self, request: web.Request) -> web.Response:
        self.requests.append(
            {
                "path": request.path,
                "query": dict(request.query),
                "auth": request.headers.get("Authorization"),
            }
        )
        if request.match_info["id"] == "missing":
            return web.json_response({"code": "NotFound"}, status=404)
        if self.items_status != 200:
            return web.json_response({"code": "bad"}, status=self.items_status)
        return web.json_response(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": "p1",
                        "geometry": POINT,
                        "properties": {"area_ha": 3.2, "datetime": "2024-01-01"},
                    },
                    {"type": "Feature", "id": "bad", "geometry": None},
                ],
                "links": [
                    {"rel": "self", "href": "items"},
                    {
                        "rel": "next",
                        "href": f"{self.base}/ogc/collections/parcels/items"
                        "?offset=50&limit=50",
                    },
                ],
            }
        )


def serve(
    stub: Stub, scenario: Callable[[ogc.OgcFeaturesClient], Awaitable[Any]]
) -> Any:
    """Run *scenario* with a client pointed at the stub's /ogc base."""

    async def main() -> Any:
        server = TestServer(stub.app())
        await server.start_server()
        stub.base = str(server.make_url("")).rstrip("/")
        try:
            client = ogc.OgcFeaturesClient(f"{stub.base}/ogc", 5.0)
            return await scenario(client)
        finally:
            await server.close()

    return asyncio.run(main())


def test_collections_become_structured_layers() -> None:
    layers = serve(Stub(), lambda client: client.collections())
    assert [(layer.layer, layer.label, layer.method) for layer in layers] == [
        ("parcels", "Parcels", "structured"),
        ("roads", "Roads", "structured"),
    ]
    assert layers[0].description == "Cadastre"


@pytest.mark.parametrize(
    ("layer_id", "title", "expected"),
    [
        ("public.flood_reports", "public.flood_reports", "Flood reports"),
        ("public.flood_reports", "", "Flood reports"),
        ("land-use", None, "Land use"),
        ("parcels", "Cadastre parcels", "Cadastre parcels"),
        ("public._", "", "public._"),
        ("roads.v2", "", "Roads v2"),
        ("gis.parcels", "gis.parcels", "Gis parcels"),
        ("parcels.2024", None, "Parcels 2024"),
    ],
)
def test_layer_title_is_readable_when_missing_or_the_id(
    layer_id: str, title: Any, expected: str
) -> None:
    assert ogc.layer_title(layer_id, title) == expected


def test_collections_without_list_is_unavailable() -> None:
    stub = Stub()
    stub.collections = {"nope": 1}
    with pytest.raises(BackendUnavailableError):
        serve(stub, lambda client: client.collections())


def test_exact_query_string_for_a_filter() -> None:
    stub = Stub()
    page = serve(
        stub,
        lambda client: client.search_items(
            "parcels",
            50,
            bbox=[-72.1, 45.2, -71.8, 45.5],
            datetime="2024-01-01/..",
            cql2="area_ha > 2",
        ),
    )
    items = [r for r in stub.requests if r["path"].endswith("/items")][0]
    assert items["path"] == "/ogc/collections/parcels/items"
    assert items["query"] == {
        "limit": "50",
        "bbox": "-72.1,45.2,-71.8,45.5",
        "datetime": "2024-01-01/..",
        "filter": "area_ha > 2",
        "filter-lang": "cql2-text",
    }
    assert [hit.id for hit in page.hits] == ["p1"]
    assert page.hits[0].layer == "parcels" and page.hits[0].score is None
    assert page.hits[0].datetime == "2024-01-01"
    assert page.has_more
    assert page.next_url.endswith("/ogc/collections/parcels/items?offset=50&limit=50")


def test_unknown_property_sends_nothing_and_lists_allowed() -> None:
    stub = Stub()
    with pytest.raises(ogc.UnknownPropertyError) as error:
        serve(
            stub,
            lambda client: client.search_items("parcels", 50, cql2="owner = 'X'"),
        )
    assert error.value.unknown == ["owner"]
    assert error.value.allowed == ["area_ha", "zoning"]
    assert not [r for r in stub.requests if r["path"].endswith("/items")]


def test_no_published_queryables_allows_any_property() -> None:
    stub = Stub()
    stub.queryables = None
    page = serve(
        stub, lambda client: client.search_items("parcels", 50, cql2="owner = 'X'")
    )
    assert page.hits


def test_queryables_are_cached() -> None:
    stub = Stub()

    async def scenario(client: ogc.OgcFeaturesClient) -> None:
        await client.queryables("parcels")
        await client.queryables("parcels")

    serve(stub, scenario)
    assert len([r for r in stub.requests if "queryables" in r["path"]]) == 1


def test_server_400_maps_to_filter_rejected() -> None:
    stub = Stub()
    stub.items_status = 400
    with pytest.raises(ogc.FilterRejectedError):
        serve(
            stub, lambda client: client.search_items("parcels", 50, cql2="zoning = 'A'")
        )


def test_server_500_is_unavailable() -> None:
    stub = Stub()
    stub.items_status = 500
    with pytest.raises(BackendUnavailableError):
        serve(stub, lambda client: client.search_items("parcels", 50))


def test_next_page_forces_the_limit() -> None:
    stub = Stub()

    async def scenario(client: ogc.OgcFeaturesClient) -> Any:
        url = f"{stub.base}/ogc/collections/parcels/items?offset=50&limit=100000"
        return await client.next_page(url, 50, "parcels")

    page = serve(stub, scenario)
    assert stub.requests[-1]["query"] == {"offset": "50", "limit": "50"}
    assert page.hits[0].layer == "parcels"


def test_next_page_keeps_the_known_layer_id() -> None:
    stub = Stub()

    async def scenario(client: ogc.OgcFeaturesClient) -> Any:
        url = f"{stub.base}/ogc/collections/ns%3Aroads/items?offset=50"
        return await client.next_page(url, 50, "ns:roads")

    page = serve(stub, scenario)
    assert page.hits[0].layer == "ns:roads"


def test_unknown_collection_is_an_unknown_layer() -> None:
    with pytest.raises(ogc.UnknownLayerError, match="missing"):
        serve(Stub(), lambda client: client.search_items("missing", 50))


def test_timeout_is_unavailable_without_the_url() -> None:
    stub = Stub()

    async def scenario(client: ogc.OgcFeaturesClient) -> Any:
        slow = ogc.OgcFeaturesClient(f"{stub.base}/slow", 0.2)
        return await slow.collections()

    with pytest.raises(BackendUnavailableError) as error:
        serve(stub, scenario)
    assert "127.0.0.1" not in str(error.value) and "slow" not in str(error.value)


def test_unreachable_server_is_unavailable_without_the_url() -> None:
    client = ogc.OgcFeaturesClient("http://user:secret@127.0.0.1:9/ogc", 1.0)
    with pytest.raises(BackendUnavailableError) as error:
        asyncio.run(client.collections())
    assert "secret" not in str(error.value) and "127.0.0.1" not in str(error.value)


def test_html_body_is_unavailable() -> None:
    stub = Stub()

    async def scenario(client: ogc.OgcFeaturesClient) -> Any:
        return await ogc.OgcFeaturesClient(f"{stub.base}/html", 5.0).collections()

    with pytest.raises(BackendUnavailableError):
        serve(stub, scenario)


def test_malformed_queryables_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    stub = Stub()
    stub.queryables = {"type": "object"}
    with caplog.at_level("WARNING"):
        names = serve(stub, lambda client: client.queryables("parcels"))
    assert names is None
    assert "no properties object" in caplog.text


def test_off_origin_next_link_is_ignored() -> None:
    client = ogc.OgcFeaturesClient("https://features.example.com/ogc", 5.0)
    payload = {
        "features": [],
        "links": [{"rel": "next", "href": "https://evil.example.com/items"}],
    }
    page = client._page("parcels", payload)
    assert page.next_url is None and not page.has_more


@pytest.mark.parametrize(
    "cql2, expected",
    [
        ("area_ha > 2", {"area_ha"}),
        ("zoning = 'AND area_ha'", {"zoning"}),
        ("\"owner name\" LIKE 'A%' AND area_ha >= 2", {"owner name", "area_ha"}),
        ("CASEI(zoning) = casei('agricole')", {"zoning"}),
        ("S_INTERSECTS(geom, POINT(1 2)) AND NOT built IS NULL", {"geom", "built"}),
        ("date_x > DATE('2024-01-01')", {"date_x"}),
        ("a IN (1, 2) OR b BETWEEN 1 AND 3", {"a", "b"}),
        ("area_ha > 2e5 AND pop < 1.5E3 AND x > .5", {"area_ha", "pop", "x"}),
        ("e5 > 2e-3", {"e5"}),
        ('"2020_pop" > 5', {"2020_pop"}),
        ("\"zone 3\" = 'A'", {"zone 3"}),
        ("name = 'o\"neil' AND \"o'neil\" = 1", {"name", "o'neil"}),
    ],
)
def test_filter_properties(cql2: str, expected: set) -> None:
    assert ogc.filter_properties(cql2) == expected


def test_items_url_quotes_the_layer() -> None:
    assert ogc.items_url("https://h/ogc", "a/b c") == (
        "https://h/ogc/collections/a%2Fb%20c/items"
    )


def test_bbox_keeps_full_precision() -> None:
    stub = Stub()
    serve(
        stub,
        lambda client: client.search_items(
            "parcels", 50, bbox=[-122.419416, 37.774929, -122.401234, 37.789012]
        ),
    )
    assert stub.requests[-1]["query"]["bbox"] == (
        "-122.419416,37.774929,-122.401234,37.789012"
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/ogc/collections/parcels/items",
        "{base}/admin/collections/parcels/items",
        "{base}/ogcx/collections/parcels/items",
        "{base}/ogc/../admin/collections/parcels/items",
        "{base}/ogc/%2e%2e/admin/collections/parcels/items",
        "{base}/ogc/collections/./parcels/items",
    ],
)
def test_next_page_refuses_links_off_the_base(url: str) -> None:
    stub = Stub()

    async def scenario(client: ogc.OgcFeaturesClient) -> Any:
        return await client.next_page(url.format(base=stub.base), 50, "parcels")

    with pytest.raises(ogc.FilterRejectedError):
        serve(stub, scenario)
    assert stub.requests == []


def test_credentials_are_sent_as_auth_and_next_links_kept() -> None:
    stub = Stub()

    async def scenario(_: ogc.OgcFeaturesClient) -> Any:
        host = stub.base.split("://", 1)[1]
        client = ogc.OgcFeaturesClient(f"http://user:p%40ss@{host}/ogc", 5.0)
        first = await client.search_items("parcels", 50)
        second = await client.next_page(first.next_url, 50, "parcels")
        return client, first, second

    client, first, second = serve(stub, scenario)
    assert "user" not in client.base_url
    assert first.has_more and "user" not in first.next_url
    assert second.hits
    expected = "Basic " + base64.b64encode(b"user:p@ss").decode()
    assert {r["auth"] for r in stub.requests if r["path"].endswith("/items")} == {
        expected
    }


@pytest.mark.parametrize(
    "base, href, expected",
    [
        (
            "https://h/ogc",
            "https://h:443/ogc/collections/a/items",
            "https://h:443/ogc/collections/a/items",
        ),
        (
            "https://u:p@h/ogc",
            "https://h/ogc/collections/a/items",
            "https://h/ogc/collections/a/items",
        ),
        (
            "https://h/ogc",
            "/ogc/collections/a/items?offset=5",
            "https://h/ogc/collections/a/items?offset=5",
        ),
        ("https://h/ogc", "https://h/other", None),
        ("https://h/ogc", "http://h/ogc/collections/a/items", None),
        ("https://h/ogc", "ftp://h/ogc/x", None),
        ("https://h/ogc", None, None),
        ("https://h/ogc", 5, None),
        ("https://h/ogc", ["https://h/ogc/collections/a/items"], None),
        ("http://h/ogc", "http://h:abc/ogc/collections/a/items", None),
        ("http://h/ogc", "http://h:99999/ogc/collections/a/items", None),
        ("http://h/ogc", "http://[::1/ogc/collections/a/items", None),
        (
            "http://[::1]:8080/ogc",
            "http://[::1]:8080/ogc/collections/a/items",
            "http://[::1]:8080/ogc/collections/a/items",
        ),
        (
            "http://u:p@[::1]:8080/ogc",
            "/ogc/collections/a/items",
            "http://[::1]:8080/ogc/collections/a/items",
        ),
    ],
)
def test_same_server(base: str, href: Any, expected: Any) -> None:
    assert ogc.same_server(base, href) == expected


def test_ipv6_base_url_is_kept_valid() -> None:
    client = ogc.OgcFeaturesClient("http://u:p@[::1]:8080/ogc/", 5.0)
    assert client.base_url == "http://[::1]:8080/ogc"


def test_redirects_are_not_followed() -> None:
    stub = Stub()

    async def scenario(_: ogc.OgcFeaturesClient) -> Any:
        app = web.Application()

        async def redirect(request: web.Request) -> web.Response:
            raise web.HTTPFound("/elsewhere/collections")

        app.router.add_get("/r/collections", redirect)
        server = TestServer(app)
        await server.start_server()
        try:
            base = str(server.make_url("/r")).rstrip("/")
            return await ogc.OgcFeaturesClient(base, 5.0).collections()
        finally:
            await server.close()

    with pytest.raises(BackendUnavailableError, match="HTTP 302"):
        serve(stub, scenario)
