"""Feature paging cursors: round trip, tampering and range checks."""

import base64
import json

import pytest
from services.vector_search.features import cursor as fc

OGC = "https://features.example.com/ogc"
LAYERS = {"reports", "parcels"}


def decode(value: str, known: object = LAYERS) -> fc.Cursor:
    """Decode with the test server, a 500 cap and the known layers."""
    return fc.decode(value, OGC, 500, known)


def forge(payload: dict) -> str:
    """Encode an arbitrary payload the way a client could."""
    raw = json.dumps(payload).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def test_semantic_round_trip() -> None:
    value = fc.encode_semantic(
        "flood reports", ["reports"], [-72.0, 45.3, -71.8, 45.5], "2024-01-01/..", 50
    )
    assert decode(value) == fc.SemanticCursor(
        query="flood reports",
        layers=["reports"],
        bbox=[-72.0, 45.3, -71.8, 45.5],
        datetime="2024-01-01/..",
        offset=50,
    )


def test_semantic_without_filters() -> None:
    value = fc.encode_semantic("notes", [], None, None, 50)
    decoded = decode(value)
    assert isinstance(decoded, fc.SemanticCursor)
    assert (decoded.bbox, decoded.datetime, decoded.layers) == (None, None, [])


def test_structured_round_trip() -> None:
    url = f"{OGC}/collections/parcels/items?offset=50&limit=50"
    assert decode(fc.encode_structured(url, 50, "parcels")) == fc.StructuredCursor(
        url, 50, "parcels"
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/collections/x/items",
        "http://features.example.com/ogc/collections/x/items",
        "https://features.example.com:8443/ogc/items",
        "file:///etc/passwd",
        "/ogc/collections/x/items",
        "https://features.example.com@evil.com/ogc/collections/x/items",
    ],
)
def test_structured_url_on_another_origin_is_rejected(url: str) -> None:
    with pytest.raises(fc.CursorError):
        decode(fc.encode_structured(url, 50, "parcels"))


@pytest.mark.parametrize(
    "path",
    [
        "/admin",
        "/ogc/collections/x",
        "/ogc/collections/x/items/12",
        "/ogc/collections//items",
        "/ogc/collections/../items",
        "/ogc/collections/./items",
        "/other/collections/x/items",
        "/ogc/collections/x/queryables",
    ],
)
def test_structured_url_must_be_an_items_endpoint(path: str) -> None:
    value = fc.encode_structured(f"https://features.example.com{path}", 50, "parcels")
    with pytest.raises(fc.CursorError):
        decode(value)


def test_structured_cursor_without_ogc_server_is_rejected() -> None:
    value = fc.encode_structured(f"{OGC}/collections/parcels/items", 50, "parcels")
    with pytest.raises(fc.CursorError):
        fc.decode(value, "", 500, LAYERS)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "!!!",
        "x" * (fc.MAX_CURSOR_LENGTH + 1),
        forge([1]),
        forge({"v": 9}),
        forge({"v": True, "m": "semantic", "q": "x", "l": [], "o": 50}),
        base64.urlsafe_b64encode(b"\xff\xfe").decode(),
        base64.urlsafe_b64encode(b"[" * 6000).decode().rstrip("="),
    ],
)
def test_garbage_is_rejected(value: str) -> None:
    with pytest.raises(fc.CursorError):
        decode(value)


@pytest.mark.parametrize("offset", [0, -1, 500, 900, "50", True, None])
def test_offset_out_of_range_is_rejected(offset: object) -> None:
    value = forge({"v": 1, "m": "semantic", "q": "x", "l": [], "o": offset})
    with pytest.raises(fc.CursorError):
        decode(value)


@pytest.mark.parametrize(
    "fields",
    [
        {"m": "other"},
        {"q": ""},
        {"q": "x" * 501},
        {"q": "   "},
        {"l": "reports"},
        {"l": ["secret_layer"]},
        {"b": [10, 0, 5, 1]},
        {"b": [0, 0, 1]},
        {"d": "not a date"},
        {"d": 2024},
    ],
)
def test_tampered_semantic_fields_are_rejected(fields: dict) -> None:
    payload = {"v": 1, "m": "semantic", "q": "x", "l": [], "o": 50, **fields}
    with pytest.raises(fc.CursorError):
        decode(forge(payload))


def test_empty_known_list_rejects_every_named_layer() -> None:
    value = fc.encode_semantic("x", ["reports"], None, None, 50)
    with pytest.raises(fc.CursorError):
        decode(value, known=set())
    assert isinstance(
        decode(fc.encode_semantic("x", [], None, None, 50), known=set()),
        fc.SemanticCursor,
    )


def test_structured_cursor_with_credentialed_server() -> None:
    url = "https://features.example.com/ogc/collections/parcels/items?offset=50"
    value = fc.encode_structured(url, 50, "parcels")
    decoded = fc.decode(value, "https://u:p@features.example.com/ogc", 500, LAYERS)
    assert decoded == fc.StructuredCursor(url, 50, "parcels")
    with pytest.raises(fc.CursorError):
        fc.decode(
            fc.encode_structured(
                "https://u:p@features.example.com/ogc/collections/parcels/items",
                50,
                "parcels",
            ),
            "https://features.example.com/ogc",
            500,
            LAYERS,
        )


@pytest.mark.parametrize(
    "url",
    [
        "https://features.example.com:abc/ogc/collections/x/items",
        "https://[::1/ogc/collections/x/items",
    ],
)
def test_malformed_structured_url_is_a_cursor_error(url: str) -> None:
    with pytest.raises(fc.CursorError):
        decode(fc.encode_structured(url, 50, "parcels"))


@pytest.mark.parametrize(
    "url, layer",
    [
        (f"{OGC}/collections/parcels/items", "secret"),
        (f"{OGC}/collections/roads/items", "parcels"),
        (f"{OGC}/collections/%2e%2e/items", "parcels"),
    ],
)
def test_structured_layer_must_be_known_and_match_the_link(
    url: str, layer: str
) -> None:
    with pytest.raises(fc.CursorError):
        decode(fc.encode_structured(url, 50, layer))


def test_structured_layer_with_quoted_id() -> None:
    url = f"{OGC}/collections/ns%3Aroads/items?offset=50"
    value = fc.encode_structured(url, 50, "ns:roads")
    assert decode(value, known={"ns:roads"}).layer == "ns:roads"
