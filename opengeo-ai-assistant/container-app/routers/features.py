"""Feature search paging: the next page of a feature search, without an LLM call."""

import asyncio
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from request_models import FeatureSearchRequest
from services.query_pipeline.features import (
    feature_collection,
    layer_titles,
    next_cursor,
)
from services.vector_search import retriever
from services.vector_search.backends.base import (
    BackendConfigError,
    BackendUnavailableError,
)
from services.vector_search.features import cursor
from services.vector_search.features.contract import (
    METHOD_SEMANTIC,
    METHOD_STRUCTURED,
    FeaturePage,
)
from services.vector_search.features.geometry import MAX_PAGE_BYTES, simplify_page
from services.vector_search.features.index import FeatureIndex, get_feature_index
from services.vector_search.features.ogc import FilterRejectedError
from services.vector_search.features.planner import FeaturePlan

logger = logging.getLogger(__name__)
router = APIRouter()

BAD_CURSOR = "The cursor is invalid or expired."
UNAVAILABLE = "Feature search is unavailable (unreachable or timed out)."
STRUCTURED_BUDGET = 2**62


def _known_layers(index: FeatureIndex, method: str) -> set:
    """Return the layer ids of *method*, kept even while it is degraded."""
    layers = (
        index.semantic_layers if method == METHOD_SEMANTIC else index.structured_layers
    )
    return {layer.layer for layer in layers}


def _decode(index: FeatureIndex, value: str) -> cursor.Cursor:
    """Decode the cursor against the layers of its method; 422 when invalid."""
    known = _known_layers(index, METHOD_SEMANTIC) | _known_layers(
        index, METHOD_STRUCTURED
    )
    try:
        decoded = cursor.decode(
            value, index.settings.ogc_url, index.settings.max_results, known
        )
    except cursor.CursorError:
        raise HTTPException(status_code=422, detail=BAD_CURSOR) from None
    method = (
        METHOD_SEMANTIC
        if isinstance(decoded, cursor.SemanticCursor)
        else METHOD_STRUCTURED
    )
    layers = decoded.layers if method == METHOD_SEMANTIC else [decoded.layer]
    if not set(layers) <= _known_layers(index, method):
        raise HTTPException(status_code=422, detail=BAD_CURSOR)
    return decoded


async def _semantic_page(
    index: FeatureIndex, decoded: cursor.SemanticCursor
) -> Dict[str, Any]:
    """Fetch and package the next semantic page."""
    if not index.semantic_ready:
        raise HTTPException(status_code=503, detail=index.unavailable_message())
    page = await asyncio.wait_for(
        retriever.search_features(
            decoded.query,
            decoded.layers,
            decoded.bbox,
            decoded.datetime,
            decoded.offset,
            index=index,
        ),
        timeout=index.settings.timeout_seconds,
    )
    plan = FeaturePlan(
        METHOD_SEMANTIC,
        tuple(decoded.layers),
        decoded.query,
        datetime=decoded.datetime,
    )
    return await _package(index, plan, decoded.bbox, page, decoded.offset)


async def _structured_page(
    index: FeatureIndex, decoded: cursor.StructuredCursor
) -> Dict[str, Any]:
    """Fetch and package the next structured page."""
    if index.ogc is None or not index.structured_available:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)
    limit = min(index.settings.page_size, index.settings.max_results - decoded.offset)
    page = await asyncio.wait_for(
        index.ogc.next_page(decoded.url, limit, decoded.layer),
        timeout=index.settings.timeout_seconds,
    )
    plan = FeaturePlan(METHOD_STRUCTURED, (decoded.layer,), "")
    return await _package(index, plan, None, page, decoded.offset)


async def _package(
    index: FeatureIndex,
    plan: FeaturePlan,
    bbox: Optional[list],
    page: FeaturePage,
    start: int,
) -> Dict[str, Any]:
    """Compact the page and build its FeatureCollection with the next cursor."""
    budget = MAX_PAGE_BYTES if plan.method == METHOD_SEMANTIC else STRUCTURED_BUDGET
    features, trimmed = await asyncio.to_thread(simplify_page, page.hits, budget)
    next_value = next_cursor(index, plan, bbox, page, trimmed, start)
    return feature_collection(features, plan, layer_titles(index.layers), next_value)


@router.post("/api/features/search")
async def feature_search_page(body: FeatureSearchRequest) -> Dict[str, Any]:
    """Return the next page of a feature search; 422 bad cursor, 503 unavailable."""
    index = get_feature_index()
    if not index.available:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)
    decoded = _decode(index, body.cursor)
    try:
        if isinstance(decoded, cursor.SemanticCursor):
            return await _semantic_page(index, decoded)
        return await _structured_page(index, decoded)
    except FilterRejectedError:
        raise HTTPException(status_code=422, detail=BAD_CURSOR) from None
    except (BackendUnavailableError, BackendConfigError, asyncio.TimeoutError) as exc:
        logger.warning(f"[FS] feature page unavailable: {type(exc).__name__}")
        raise HTTPException(status_code=503, detail=UNAVAILABLE) from None
