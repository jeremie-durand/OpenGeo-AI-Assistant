"""HTTP retriever backend: the integrator's own search API ranks the results."""

import asyncio
import logging
import math
from numbers import Real
from typing import Any, Collection, Dict, List, Optional, Sequence

import aiohttp

from ..features.contract import (
    METHOD_SEMANTIC,
    FeatureHits,
    FeatureLayer,
    make_hit,
)
from .base import (
    BackendConfigError,
    BackendHit,
    BackendInfo,
    BackendUnavailableError,
    FeatureQuery,
    SearchQuery,
    StoredDocument,
)

HEALTH_CHECK_QUERY = "vector search health check"
logger = logging.getLogger(__name__)
KIND_FEATURES = "features"
KIND_FEATURE_LAYERS = "feature_layers"
MAX_LAYERS = 200


def safe_error(exc: BaseException) -> str:
    """Describe *exc* without its request details (headers hold the token)."""
    status = getattr(exc, "status", None)
    name = type(exc).__name__
    return f"{name} (HTTP {status})" if isinstance(status, int) else name


def request_body(query: SearchQuery) -> Dict[str, Any]:
    """Return the JSON body of the HTTP retriever contract."""
    body: Dict[str, Any] = {"query": query.text, "k": query.k, "kind": query.kind}
    if query.bbox is not None:
        body["bbox"] = list(query.bbox)
    if query.datetime_text:
        body["datetime"] = query.datetime_text
    return body


def numeric_score(value: Any, label: str) -> float:
    """Return *value* as a finite float, or raise BackendUnavailableError."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise BackendUnavailableError(f"{label} has no numeric score.")
    try:
        score = float(value)
    except OverflowError:
        score = math.inf
    if not math.isfinite(score):
        raise BackendUnavailableError(f"{label} has a score that is not finite.")
    return score


def parse_results(payload: Any) -> List[BackendHit]:
    """Validate a `{"results": [{"id", "score", ...}]}` response."""
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise BackendUnavailableError("The HTTP retriever returned no results list.")
    hits = []
    for item in results:
        if not isinstance(item, dict):
            raise BackendUnavailableError("The HTTP retriever returned a bad result.")
        doc_id, score = item.get("id"), item.get("score")
        if not isinstance(doc_id, str) or not doc_id:
            raise BackendUnavailableError("An HTTP retriever result has no id.")
        score = numeric_score(score, f"Result '{doc_id}'")
        hits.append(
            BackendHit(
                id=doc_id,
                score=score,
                title=str(item.get("title") or ""),
                description=str(item.get("description") or ""),
            )
        )
    return hits


def feature_request_body(query: FeatureQuery) -> Dict[str, Any]:
    """Return the JSON body of a feature search."""
    body: Dict[str, Any] = {
        "query": query.text,
        "k": query.k,
        "offset": query.offset,
        "kind": KIND_FEATURES,
    }
    if query.bbox is not None:
        body["bbox"] = list(query.bbox)
    if query.datetime_text:
        body["datetime"] = query.datetime_text
    if query.layers:
        body["layers"] = list(query.layers)
    return body


def parse_feature_results(payload: Any, k: int) -> FeatureHits:
    """Validate a feature response; a result without layer or geometry fails it.

    Results whose geometry is present but unusable are dropped, like in every
    other feature source.
    """
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise BackendUnavailableError("The HTTP retriever returned no results list.")
    results = results[:k]
    hits = []
    for item in results:
        _require_feature_fields(item)
        hit = make_hit(
            item["layer"],
            item["id"],
            item["geometry"],
            item.get("properties"),
            numeric_score(item["score"], "A feature result"),
            item.get("datetime"),
        )
        if hit is not None:
            hits.append(hit)
    return FeatureHits(hits, scanned=len(results))


def _require_feature_fields(item: Any) -> None:
    """Raise BackendUnavailableError unless *item* holds the feature fields."""
    if not isinstance(item, dict):
        raise BackendUnavailableError("The HTTP retriever returned a bad result.")
    feature_id = item.get("id")
    if isinstance(feature_id, bool) or not isinstance(feature_id, (str, int)):
        raise BackendUnavailableError("A feature result has no id.")
    if feature_id == "":
        raise BackendUnavailableError("A feature result has no id.")
    if not isinstance(item.get("layer"), str) or not item["layer"]:
        raise BackendUnavailableError("A feature result has no layer.")
    if not isinstance(item.get("geometry"), dict):
        raise BackendUnavailableError("A feature result has no geometry.")
    numeric_score(item.get("score"), "A feature result")
    properties = item.get("properties")
    if properties is not None and not isinstance(properties, dict):
        raise BackendUnavailableError("A feature result has invalid properties.")


def parse_feature_layers(payload: Any) -> List[FeatureLayer]:
    """Validate a `{"layers": [{"layer", "title"?, "description"?}]}` response."""
    layers = payload.get("layers") if isinstance(payload, dict) else None
    if not isinstance(layers, list):
        raise BackendUnavailableError("The HTTP retriever returned no layers list.")
    if len(layers) > MAX_LAYERS:
        logger.warning(
            f"[FS] the HTTP retriever listed {len(layers)} feature layers; "
            f"only the first {MAX_LAYERS} are used."
        )
    parsed = []
    for item in layers[:MAX_LAYERS]:
        name = item.get("layer") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name:
            raise BackendUnavailableError("A feature layer has no name.")
        parsed.append(
            FeatureLayer(
                layer=name,
                method=METHOD_SEMANTIC,
                title=_text(item.get("title")),
                description=_text(item.get("description")),
            )
        )
    return parsed


def _text(value: Any) -> str:
    """Return *value* when it is a string, else an empty string."""
    return value if isinstance(value, str) else ""


class HttpRetrieverBackend:
    """POSTs the query text to the integrator's URL; always read-only."""

    read_only = True

    def __init__(self, url: str, api_key: Optional[str], timeout: float) -> None:
        self._url = url
        self._api_key = api_key
        self._timeout = timeout

    def _headers(self) -> Dict[str, str]:
        """Return request headers, with the bearer token when configured."""
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def _post(self, body: Dict[str, Any]) -> Any:
        """POST *body*; any failure counts as unavailable, never as empty."""
        timeout = aiohttp.ClientTimeout(total=self._timeout)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(
                    self._url, json=body, headers=self._headers()
                ) as response:
                    if response.status // 100 != 2:
                        raise BackendUnavailableError(
                            f"The HTTP retriever answered HTTP {response.status}."
                        )
                    return await response.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise BackendUnavailableError(
                f"The HTTP retriever failed: {safe_error(exc)}"
            ) from None

    async def search(self, query: SearchQuery) -> List[BackendHit]:
        """Send the query; any failure counts as unavailable, never as empty."""
        return parse_results(await self._post(request_body(query)))[: query.k]

    async def search_features(self, query: FeatureQuery) -> FeatureHits:
        """Send a `kind: features` search; the integrator's API ranks."""
        payload = await self._post(feature_request_body(query))
        return parse_feature_results(payload, query.k)

    async def feature_layers(self) -> List[FeatureLayer]:
        """Ask the integrator's API for its feature layers."""
        return parse_feature_layers(await self._post({"kind": KIND_FEATURE_LAYERS}))

    async def check_features(self, dimension: Optional[int]) -> None:
        """Probe the feature contract through the layer list."""
        await self.feature_layers()

    async def stored(self) -> Dict[str, StoredDocument]:
        """The HTTP retriever stores nothing the assistant can read."""
        raise BackendConfigError("The HTTP retriever is read-only.")

    async def upsert(self, documents: Sequence[StoredDocument]) -> None:
        """The HTTP retriever cannot be written."""
        raise BackendConfigError("The HTTP retriever is read-only.")

    async def delete_missing(self, keep_ids: Collection[str]) -> int:
        """The HTTP retriever cannot be written."""
        raise BackendConfigError("The HTTP retriever is read-only.")

    async def describe(self) -> BackendInfo:
        """Nothing is known about the integrator's store."""
        return BackendInfo()

    async def check(self, dimension: Optional[int]) -> None:
        """Probe the retriever with a one-result search."""
        await self.search(SearchQuery(text=HEALTH_CHECK_QUERY, k=1))
