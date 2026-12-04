"""OGC API Features client: collections, queryables and items with CQL2 filters."""

import asyncio
import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import (
    parse_qsl,
    quote,
    unquote,
    urlencode,
    urljoin,
    urlsplit,
    urlunsplit,
)

import aiohttp

from ..backends.base import BackendConfigError, BackendUnavailableError
from ..backends.http import safe_error
from .contract import METHOD_STRUCTURED, FeatureHit, FeatureLayer, FeaturePage, make_hit

logger = logging.getLogger(__name__)

QUERYABLES_TTL_SECONDS = 10 * 60
MAX_LAYERS = 200
DEFAULT_SCHEMA_PREFIX = "public."
GEOJSON_ACCEPT = "application/geo+json, application/json;q=0.9"
CQL2_KEYWORDS = {
    "and",
    "or",
    "not",
    "like",
    "between",
    "in",
    "is",
    "null",
    "true",
    "false",
    "date",
    "timestamp",
    "interval",
    "casei",
    "accenti",
    "s_intersects",
    "s_within",
    "s_contains",
    "s_disjoint",
    "s_equals",
    "s_touches",
    "s_overlaps",
    "s_crosses",
    "t_after",
    "t_before",
    "t_during",
    "t_equals",
    "t_intersects",
    "a_contains",
    "a_containedby",
    "a_equals",
    "a_overlaps",
    "point",
    "linestring",
    "polygon",
    "multipoint",
    "multilinestring",
    "multipolygon",
    "geometrycollection",
    "bbox",
}
_TOKEN_RE = re.compile(
    r"(?P<string>'(?:[^']|'')*')"
    r'|"(?P<quoted>(?:[^"]|"")+)"'
    r"|(?P<number>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_.:]*)"
)
DEFAULT_PORTS = {"http": 80, "https": 443}


class FilterRejectedError(BackendConfigError):
    """The server, or the queryables check, refused the CQL2 filter."""


class UnknownLayerError(FilterRejectedError):
    """The server has no collection with this id (HTTP 404 on its items)."""


class UnknownPropertyError(FilterRejectedError):
    """The CQL2 filter names properties that are not queryable."""

    def __init__(self, unknown: Sequence[str], allowed: Sequence[str]) -> None:
        self.unknown = list(unknown)
        self.allowed = list(allowed)
        super().__init__(
            f"Not queryable: {', '.join(self.unknown)}. "
            f"Queryable properties: {', '.join(self.allowed) or 'none'}."
        )


def filter_properties(cql2: str) -> Set[str]:
    """Return the property names a CQL2 text filter refers to.

    Strings are skipped, quoted identifiers are unquoted, and CQL2 keywords
    and function names are ignored. This only enforces the allow-list; the
    server validates the filter itself.
    """
    names: Set[str] = set()
    for match in _TOKEN_RE.finditer(cql2):
        if match.group("quoted") is not None:
            names.add(match.group("quoted").replace('""', '"'))
            continue
        token = match.group("name")
        if token is None:
            continue
        is_call = cql2[match.end() :].lstrip().startswith("(")
        if token.lower() not in CQL2_KEYWORDS and not is_call:
            names.add(token)
    return names


def _server(url: str) -> Tuple[str, str, Optional[int], str]:
    """Return (scheme, host, effective port, path) of *url*, ignoring userinfo."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    port = parts.port or DEFAULT_PORTS.get(scheme)
    return scheme, (parts.hostname or "").lower(), port, parts.path


def same_server(base: str, href: Optional[str]) -> Optional[str]:
    """Resolve *href* against *base*; return it only when it stays under *base*.

    Scheme, host and effective port must match and the path must be under the
    base path with no `.` or `..` segment (also percent-encoded); userinfo is
    ignored on both sides and dropped from the result.
    """
    if not isinstance(href, str) or not href:
        return None
    try:
        resolved = urljoin(f"{base.rstrip('/')}/", href)
        scheme, host, port, path = _server(resolved)
        base_scheme, base_host, base_port, base_path = _server(base)
    except ValueError:
        return None
    if scheme not in DEFAULT_PORTS or (scheme, host, port) != (
        base_scheme,
        base_host,
        base_port,
    ):
        return None
    if not path.startswith(f"{base_path.rstrip('/')}/"):
        return None
    if any(segment in (".", "..") for segment in unquote(path).split("/")):
        return None
    return _without_userinfo(resolved)


def _without_userinfo(url: str) -> str:
    """Return *url* without user and password (IPv6 brackets kept)."""
    parts = urlsplit(url)
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def items_url(base: str, layer: str) -> str:
    """Return the items endpoint of *layer* under *base*."""
    return f"{base}/collections/{quote(layer, safe='')}/items"


def with_limit(url: str, limit: int) -> str:
    """Return *url* with its `limit` query parameter set to *limit*."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k != "limit"]
    query.append(("limit", str(limit)))
    return urlunsplit(parts._replace(query=urlencode(query)))


class OgcFeaturesClient:
    """Read-only client for one OGC API Features server."""

    def __init__(self, base_url: str, timeout: float) -> None:
        parts = urlsplit(base_url.rstrip("/"))
        self._headers = {"Accept": GEOJSON_ACCEPT}
        if parts.username:
            self._headers["Authorization"] = aiohttp.encode_basic_auth(
                unquote(parts.username), unquote(parts.password or "")
            )
        self.base_url = _without_userinfo(base_url.rstrip("/"))
        self._timeout = timeout
        self._queryables: Dict[str, Tuple[float, Optional[List[str]]]] = {}

    async def _get(self, url: str, params: Optional[Dict[str, str]] = None) -> Any:
        """GET JSON from the server; map failures, keep 400 and 404 apart."""
        timeout = aiohttp.ClientTimeout(total=self._timeout)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(
                    url, params=params, headers=self._headers, allow_redirects=False
                ) as response:
                    if response.status == 400:
                        raise FilterRejectedError(
                            "The OGC API Features server rejected the request."
                        )
                    if response.status == 404:
                        return None
                    if response.status // 100 != 2:
                        raise BackendUnavailableError(
                            f"The OGC API Features server answered "
                            f"HTTP {response.status}."
                        )
                    return await response.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise BackendUnavailableError(
                f"The OGC API Features server failed: {safe_error(exc)}"
            ) from None

    async def collections(self) -> List[FeatureLayer]:
        """Return the server's collections as structured-search layers."""
        payload = await self._get(f"{self.base_url}/collections")
        items = payload.get("collections") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise BackendUnavailableError(
                "The OGC API Features server returned no collections list."
            )
        layers = []
        for item in items[:MAX_LAYERS]:
            layer_id = item.get("id") if isinstance(item, dict) else None
            if not isinstance(layer_id, str) or not layer_id:
                continue
            layers.append(
                FeatureLayer(
                    layer=layer_id,
                    method=METHOD_STRUCTURED,
                    title=layer_title(layer_id, item.get("title")),
                    description=_text(item.get("description")),
                )
            )
        return layers

    async def queryables(self, layer: str) -> Optional[List[str]]:
        """Return the queryable property names of *layer*, or None if unknown.

        Results are cached for 10 minutes per layer; callers pass only ids from
        the known layer list, which keeps the cache bounded. A 404 means the
        server publishes no queryables, so every property is allowed.
        """
        cached = self._queryables.get(layer)
        if cached and time.monotonic() - cached[0] < QUERYABLES_TTL_SECONDS:
            return cached[1]
        url = f"{self.base_url}/collections/{quote(layer, safe='')}/queryables"
        payload = await self._get(url)
        names = None
        if isinstance(payload, dict) and isinstance(payload.get("properties"), dict):
            names = sorted(str(name) for name in payload["properties"])
        elif payload is not None:
            logger.warning(
                f"[FS] queryables of '{layer}' have no properties object; "
                "the filter is not checked locally."
            )
        self._queryables[layer] = (time.monotonic(), names)
        return names

    async def check_filter(self, layer: str, cql2: str) -> None:
        """Raise UnknownPropertyError when *cql2* names non-queryable properties."""
        allowed = await self.queryables(layer)
        if allowed is None:
            return
        unknown = sorted(filter_properties(cql2) - set(allowed))
        if unknown:
            raise UnknownPropertyError(unknown, allowed)

    async def search_items(
        self,
        layer: str,
        limit: int,
        bbox: Optional[Sequence[float]] = None,
        datetime: Optional[str] = None,
        cql2: Optional[str] = None,
    ) -> FeaturePage:
        """Fetch the first page of *layer*'s items matching the filters."""
        if cql2:
            await self.check_filter(layer, cql2)
        params = {"limit": str(limit)}
        if bbox is not None:
            params["bbox"] = ",".join(repr(float(value)) for value in bbox)
        if datetime:
            params["datetime"] = datetime
        if cql2:
            params["filter"] = cql2
            params["filter-lang"] = "cql2-text"
        payload = await self._get(items_url(self.base_url, layer), params)
        return self._page(layer, payload)

    async def next_page(self, url: str, limit: int, layer: str) -> FeaturePage:
        """Fetch a next link of *layer*, with `limit` forced to *limit*.

        The link must stay under the configured base URL; anything else is
        refused before a request is sent.
        """
        checked = same_server(self.base_url, url)
        if checked is None:
            raise FilterRejectedError("The next link is not on the configured server.")
        payload = await self._get(with_limit(checked, limit))
        return self._page(layer, payload)

    def _page(self, layer: str, payload: Any) -> FeaturePage:
        """Turn a GeoJSON FeatureCollection into a page with its next link."""
        if payload is None:
            raise UnknownLayerError(f"The layer '{layer}' does not exist.")
        features = payload.get("features") if isinstance(payload, dict) else None
        if not isinstance(features, list):
            raise BackendUnavailableError(
                "The OGC API Features server returned no FeatureCollection."
            )
        hits = [hit for hit in map(_feature_hit(layer), features) if hit]
        next_url = self._next_link(payload)
        return FeaturePage(hits=hits, has_more=next_url is not None, next_url=next_url)

    def _next_link(self, payload: Dict[str, Any]) -> Optional[str]:
        """Return the same-origin `next` link, or None."""
        for link in payload.get("links") or []:
            if isinstance(link, dict) and link.get("rel") == "next":
                return same_server(self.base_url, link.get("href"))
        return None


def _feature_hit(layer: str) -> Any:
    """Return a converter from one GeoJSON feature of *layer* to a hit."""

    def convert(feature: Any) -> Optional[FeatureHit]:
        if not isinstance(feature, dict):
            return None
        properties = feature.get("properties") or {}
        when = properties.get("datetime") if isinstance(properties, dict) else None
        return make_hit(
            layer,
            feature.get("id", ""),
            feature.get("geometry"),
            properties,
            None,
            when,
        )

    return convert


def layer_title(layer_id: str, title: Any) -> str:
    """Return *title*, or a readable title when it is missing or the id itself.

    Servers like TiPg title a collection with its id ("public.flood_reports").
    Only PostgreSQL's default schema prefix "public." is dropped; other dots and
    separators become spaces ("roads.v2" -> "Roads v2").
    """
    text = _text(title).strip()
    if text and text != layer_id:
        return text
    name = layer_id.removeprefix(DEFAULT_SCHEMA_PREFIX)
    words = re.sub(r"[._\-\s]+", " ", name).strip()
    return words[:1].upper() + words[1:] if words else layer_id


def _text(value: Any) -> str:
    """Return *value* when it is a string, else an empty string."""
    return value if isinstance(value, str) else ""
