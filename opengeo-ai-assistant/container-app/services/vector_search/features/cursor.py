"""Opaque paging cursors: what is needed to fetch the next page of a search."""

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Any, Collection, Dict, List, Optional, Sequence, Union
from urllib.parse import unquote, urlsplit

from pydantic import TypeAdapter, ValidationError
from request_models import Bbox

from ..documents import parse_datetime_filter
from .contract import METHOD_SEMANTIC, METHOD_STRUCTURED
from .ogc import same_server

VERSION = 1
MAX_CURSOR_LENGTH = 8192
MAX_QUERY_LENGTH = 500
_BBOX = TypeAdapter(Bbox)


class CursorError(ValueError):
    """The cursor is malformed, tampered with or out of range."""


@dataclass(frozen=True)
class SemanticCursor:
    """Next page of a semantic search: rerun it from `offset`."""

    query: str
    layers: List[str]
    bbox: Optional[List[float]]
    datetime: Optional[str]
    offset: int


@dataclass(frozen=True)
class StructuredCursor:
    """Next page of a structured search: the server's next link."""

    url: str
    offset: int
    layer: str


Cursor = Union[SemanticCursor, StructuredCursor]


def encode_semantic(
    query: str,
    layers: Sequence[str],
    bbox: Optional[Sequence[float]],
    datetime: Optional[str],
    offset: int,
) -> str:
    """Return the cursor of a semantic search's next page."""
    return _encode(
        {
            "m": METHOD_SEMANTIC,
            "q": query,
            "l": list(layers),
            "b": list(bbox) if bbox else None,
            "d": datetime,
            "o": offset,
        }
    )


def encode_structured(url: str, offset: int, layer: str) -> str:
    """Return the cursor of a structured search's next page of *layer*."""
    return _encode({"m": METHOD_STRUCTURED, "u": url, "o": offset, "l": layer})


def _encode(payload: Dict[str, Any]) -> str:
    """Serialize *payload* as compact, URL-safe base64 JSON."""
    text = json.dumps({"v": VERSION, **payload}, separators=(",", ":"))
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def decode(
    cursor: str,
    ogc_url: str,
    max_results: int,
    known_layers: Collection[str],
) -> Cursor:
    """Decode and validate *cursor*; raise CursorError when it is unusable.

    A structured cursor must point at an items endpoint of *ogc_url*; a
    semantic one may only name *known_layers*. The caller still clamps the
    page size of a structured next link rather than trusting its `limit`.
    """
    payload = _payload(cursor)
    offset = payload.get("o")
    if not isinstance(offset, int) or isinstance(offset, bool):
        raise CursorError("Cursor offset is missing.")
    if not 0 < offset < max_results:
        raise CursorError("Cursor offset is out of range.")
    method = payload.get("m")
    if method == METHOD_SEMANTIC:
        return _semantic(payload, offset, known_layers)
    if method == METHOD_STRUCTURED:
        return _structured(payload, offset, ogc_url, known_layers)
    raise CursorError("Cursor method is unknown.")


def _payload(cursor: str) -> Dict[str, Any]:
    """Return the JSON object inside *cursor*."""
    if not cursor or len(cursor) > MAX_CURSOR_LENGTH:
        raise CursorError("Cursor is empty or too long.")
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        payload = json.loads(raw)
    except (binascii.Error, ValueError, RecursionError):
        raise CursorError("Cursor cannot be decoded.") from None
    if not isinstance(payload, dict) or type(payload.get("v")) is not int:
        raise CursorError("Cursor version is not supported.")
    if payload["v"] != VERSION:
        raise CursorError("Cursor version is not supported.")
    return payload


def _semantic(
    payload: Dict[str, Any], offset: int, known_layers: Collection[str]
) -> SemanticCursor:
    """Validate the fields of a semantic cursor."""
    query, layers = payload.get("q"), payload.get("l")
    if not isinstance(query, str) or not query.strip():
        raise CursorError("Cursor query is invalid.")
    if len(query) > MAX_QUERY_LENGTH:
        raise CursorError("Cursor query is invalid.")
    if not isinstance(layers, list) or not all(isinstance(x, str) for x in layers):
        raise CursorError("Cursor layers are invalid.")
    if not set(layers) <= set(known_layers):
        raise CursorError("Cursor names an unknown layer.")
    return SemanticCursor(
        query=query,
        layers=layers,
        bbox=_bbox(payload.get("b")),
        datetime=_datetime(payload.get("d")),
        offset=offset,
    )


def _bbox(value: Any) -> Optional[List[float]]:
    """Validate an optional bbox with the API's Bbox rules."""
    if value is None:
        return None
    try:
        return _BBOX.validate_python(value)
    except ValidationError:
        raise CursorError("Cursor bbox is invalid.") from None


def _datetime(value: Any) -> Optional[str]:
    """Validate an optional RFC 3339 instant or interval."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise CursorError("Cursor datetime is invalid.")
    try:
        parse_datetime_filter(value)
    except ValueError:
        raise CursorError("Cursor datetime is invalid.") from None
    return value


def _structured(
    payload: Dict[str, Any],
    offset: int,
    ogc_url: str,
    known_layers: Collection[str],
) -> StructuredCursor:
    """Validate that a structured cursor stays on a known layer's items.

    The link must be on the OGC API origin, under its base path, and name the
    cursor's layer, which must be a known layer.
    """
    url, layer = payload.get("u"), payload.get("l")
    if not ogc_url or not isinstance(url, str):
        raise CursorError("Cursor next link is invalid.")
    if not isinstance(layer, str) or layer not in set(known_layers):
        raise CursorError("Cursor names an unknown layer.")
    try:
        has_userinfo = urlsplit(url).username is not None
    except ValueError:
        raise CursorError("Cursor next link is invalid.") from None
    if has_userinfo or same_server(ogc_url, url) != url:
        raise CursorError("Cursor next link is not on the configured server.")
    path = urlsplit(url).path
    if not _is_items_path(path, urlsplit(ogc_url).path):
        raise CursorError("Cursor next link is not an items endpoint.")
    if unquote(path.rstrip("/").split("/")[-2]) != layer:
        raise CursorError("Cursor next link does not match its layer.")
    return StructuredCursor(url=url, offset=offset, layer=layer)


def _is_items_path(path: str, base_path: str) -> bool:
    """Return True for `{base}/collections/{id}/items` and nothing else."""
    prefix = f"{base_path.rstrip('/')}/collections/"
    if not path.startswith(prefix):
        return False
    parts = path[len(prefix) :].split("/")
    return len(parts) == 2 and parts[0] not in ("", ".", "..") and parts[1] == "items"
