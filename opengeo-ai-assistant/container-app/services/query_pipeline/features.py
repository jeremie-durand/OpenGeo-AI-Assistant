"""Feature search stage of /api/query: plan, scope, search, compact and answer."""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Sequence

from services.query_pipeline.response import build_complete_response
from services.query_pipeline.state import QueryState
from services.query_pipeline.translation import current_view_fallback_bbox
from services.vector_search import retriever
from services.vector_search.backends.base import (
    BackendConfigError,
    BackendUnavailableError,
)
from services.vector_search.documents import normalize_bbox
from services.vector_search.features import answer, cursor
from services.vector_search.features.contract import (
    METHOD_SEMANTIC,
    METHOD_STRUCTURED,
    FeatureLayer,
    FeaturePage,
)
from services.vector_search.features.geometry import MAX_PAGE_BYTES, simplify_page
from services.vector_search.features.index import FeatureIndex, get_feature_index
from services.vector_search.features.ogc import (
    FilterRejectedError,
    UnknownPropertyError,
)
from services.vector_search.features.planner import (
    FeaturePlan,
    PlanUnavailableError,
    plan_feature_search,
)

logger = logging.getLogger(__name__)

FEATURE_INTENT = "feature"
MAX_QUERYABLE_LAYERS = 20
UNLIMITED_BYTES = 2**62
CONDITIONS_NOT_APPLIED = (
    "The conditions in your question could not be applied to this layer."
)


def is_feature_intent(state: QueryState) -> bool:
    """Return True when the router sent this query to feature search."""
    return state.intent_type == FEATURE_INTENT


def unknown_property_message(error: UnknownPropertyError) -> str:
    """Tell the user which properties can be filtered."""
    allowed = ", ".join(error.allowed) or "none"
    return (
        f"These properties cannot be filtered: {', '.join(error.unknown)}. "
        f"Filterable properties: {allowed}."
    )


def layer_titles(layers: Sequence[FeatureLayer]) -> Dict[str, str]:
    """Map each layer id to its display title."""
    return {layer.layer: layer.label for layer in layers}


async def _queryables(
    index: FeatureIndex,
    layers: Sequence[FeatureLayer],
    hinted: Sequence[str],
) -> Dict[str, Optional[List[str]]]:
    """Return the queryables of the structured layers to plan with.

    Only the router-hinted structured layers are fetched when there are any,
    all at once and within one timeout; a failure leaves a layer unknown.
    """
    if index.ogc is None:
        return {}
    structured = [layer.layer for layer in layers if layer.method == METHOD_STRUCTURED]
    names = [name for name in structured if name in hinted] or structured
    names = names[:MAX_QUERYABLE_LAYERS]

    async def fetch(name: str) -> Optional[List[str]]:
        try:
            return await index.ogc.queryables(name)
        except Exception as exc:
            logger.warning(
                f"[FS] queryables of '{name}' unavailable: {type(exc).__name__}"
            )
            return None

    try:
        values = await asyncio.wait_for(
            asyncio.gather(*(fetch(name) for name in names)),
            timeout=index.settings.timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.warning("[FS] queryables timed out; planning without them")
        return {name: None for name in names}
    return dict(zip(names, values))


async def resolve_scope(
    place: Optional[str], req_body: Dict[str, Any]
) -> Optional[List[float]]:
    """Return the bbox of the named place, else the map view, else None."""
    if place:
        from location_resolver import EnhancedLocationResolver

        try:
            bbox = await EnhancedLocationResolver().resolve_location_to_bbox(place)
        except Exception as exc:
            logger.warning(f"[FS] place not resolved: {type(exc).__name__}")
            bbox = None
        resolved = normalize_bbox(bbox) if bbox else None
        if resolved:
            return list(resolved)
    view = current_view_fallback_bbox({**req_body, "search_current_view": True})
    bbox = normalize_bbox(view) if view else None
    return list(bbox) if bbox else None


async def search_plan(
    index: FeatureIndex, plan: FeaturePlan, bbox: Optional[List[float]]
) -> FeaturePage:
    """Run the plan with the semantic retriever or the OGC client."""
    if plan.method == METHOD_SEMANTIC:
        return await retriever.search_features(
            plan.search_text, plan.layers, bbox, plan.datetime, index=index
        )
    if index.ogc is None or not plan.layers:
        raise BackendUnavailableError("Structured feature search is not configured.")
    return await asyncio.wait_for(
        index.ogc.search_items(
            plan.layers[0],
            index.settings.page_size,
            bbox=bbox,
            datetime=plan.datetime,
            cql2=plan.cql2,
        ),
        timeout=index.settings.timeout_seconds,
    )


def next_cursor(
    index: FeatureIndex,
    plan: FeaturePlan,
    bbox: Optional[List[float]],
    page: FeaturePage,
    trimmed: int,
    start: int = 0,
) -> Optional[str]:
    """Return the cursor of the page after the one fetched from *start*.

    A semantic page shortened by the size budget resumes at the first trimmed
    hit's position or earlier (hit i comes from raw row i or later), so rows
    may repeat but are never skipped. Structured pages are never trimmed and
    follow the server's next link.
    """
    settings = index.settings
    if plan.method == METHOD_SEMANTIC:
        offset = start + len(page.hits) - trimmed
        if not (page.has_more or trimmed) or offset >= settings.max_results:
            return None
        return cursor.encode_semantic(
            plan.search_text, plan.layers, bbox, plan.datetime, max(offset, start + 1)
        )
    returned = start + len(page.hits)
    if not page.next_url or returned >= settings.max_results:
        return None
    return cursor.encode_structured(page.next_url, returned, plan.layers[0])


def feature_collection(
    features: List[Dict[str, Any]],
    plan: FeaturePlan,
    titles: Dict[str, str],
    next_value: Optional[str],
) -> Dict[str, Any]:
    """Return the `map_data` FeatureCollection."""
    return {
        "type": "FeatureCollection",
        "features": features,
        "layers": list(plan.layers)
        or sorted({f["properties"]["_layer"] for f in features}),
        "layer_titles": titles,
        "method": plan.method,
        "returned": len(features),
        "next": next_value,
    }


def _respond(state: QueryState, message: str) -> Dict[str, Any]:
    """Return the /api/query response for this stage."""
    state.response_message = message
    return build_complete_response(state)


async def run_feature_search(state: QueryState) -> Optional[Dict[str, Any]]:
    """Answer a feature_search request; None when the intent is not feature.

    Failures never fail the request: the user gets a message instead.
    """
    if not is_feature_intent(state):
        return None
    try:
        return await _run(state, get_feature_index())
    except Exception as exc:
        logger.warning(f"[FS] feature search failed: {type(exc).__name__}")
        logger.debug("[FS] feature search failure details", exc_info=True)
        state.map_data = None
        return _respond(state, answer.unavailable_message())


async def _run(state: QueryState, index: FeatureIndex) -> Dict[str, Any]:
    """Plan, scope, search, compact and summarise one feature search."""
    if not index.available:
        return _respond(state, answer.unavailable_message())
    action = state.router_action or {}
    layers = index.layers
    titles = layer_titles(layers)
    try:
        plan = await plan_feature_search(
            state.natural_query,
            layers,
            await _queryables(index, layers, action.get("layers") or ()),
            action.get("layers") or (),
            action.get("location"),
        )
    except PlanUnavailableError:
        return _respond(state, answer.unavailable_message())
    bbox = await resolve_scope(plan.place, state.req_body)
    try:
        page = await search_plan(index, plan, bbox)
    except UnknownPropertyError as exc:
        return _respond(state, unknown_property_message(exc))
    except FilterRejectedError:
        return _respond(state, CONDITIONS_NOT_APPLIED)
    except (BackendUnavailableError, BackendConfigError, asyncio.TimeoutError):
        return _respond(state, answer.unavailable_message())
    budget = MAX_PAGE_BYTES if plan.method == METHOD_SEMANTIC else UNLIMITED_BYTES
    features, trimmed = await asyncio.to_thread(simplify_page, page.hits, budget)
    next_value = next_cursor(index, plan, bbox, page, trimmed)
    state.map_data = feature_collection(features, plan, titles, next_value)
    shown = page.hits[: len(features)]
    message = await answer.summarize(
        state.natural_query, shown, titles, next_value is not None
    )
    return _respond(state, message)
