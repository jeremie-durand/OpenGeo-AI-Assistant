"""Retriever: text in, ranked collection hits with `renderable` and `source` out."""

import asyncio
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from pc_tasks_config_loader import get_collection_title
from services import dashboard_catalog

from .backends.base import (
    BackendHit,
    BackendUnavailableError,
    FeatureQuery,
    SearchQuery,
)
from .documents import (
    SOURCE_EXTERNAL,
    SOURCE_PLANETARY_COMPUTER,
    SOURCE_PRIVATE_STAC,
    Bbox,
    normalize_bbox,
    parse_datetime_filter,
)
from .features.contract import FeaturePage
from .features.index import FeatureIndex, get_feature_index
from .index import VectorIndex, get_index
from .settings import MODE_EXTERNAL

KIND_COLLECTIONS = "collections"
KIND_FEATURES = "features"


@dataclass(frozen=True)
class SearchHit:
    """One ranked collection, ready for the query pipeline or the API."""

    id: str
    title: str
    description: str
    score: float
    source: str
    renderable: bool


def _pc_titles() -> Dict[str, str]:
    """Map every renderable Planetary Computer STAC id to its title."""
    return {
        stac_id: get_collection_title(config_id) or stac_id
        for config_id, stac_id in dashboard_catalog.renderable_collections().items()
    }


def _source(index: VectorIndex, collection_id: str, pc_ids: Sequence[str]) -> str:
    """Return where a hit comes from."""
    if index.settings.mode == MODE_EXTERNAL:
        return SOURCE_EXTERNAL
    if collection_id in index.private_ids and collection_id not in pc_ids:
        return SOURCE_PRIVATE_STAC
    return SOURCE_PLANETARY_COMPUTER


def to_search_hits(index: VectorIndex, hits: List[BackendHit]) -> List[SearchHit]:
    """Attach `renderable`, `source` and known titles, best score first."""
    titles = _pc_titles()
    renderable = index.renderable_ids
    results = [
        SearchHit(
            id=hit.id,
            title=hit.title or titles.get(hit.id, hit.id),
            description=hit.description,
            score=hit.score,
            source=_source(index, hit.id, list(titles)),
            renderable=hit.id in renderable,
        )
        for hit in hits
    ]
    return sorted(results, key=lambda hit: hit.score, reverse=True)


async def search(
    text: str,
    k: int = 10,
    bbox: Optional[Sequence[float]] = None,
    datetime: Optional[str] = None,
    kind: str = KIND_COLLECTIONS,
    index: Optional[VectorIndex] = None,
) -> List[SearchHit]:
    """Search collections by meaning.

    Raises BackendUnavailableError when vector search cannot answer (not ready,
    backend failure or timeout), and ValueError for a malformed datetime.
    """
    if kind == KIND_FEATURES:
        raise ValueError("Feature searches go through search_features().")
    index = index or get_index()
    query_bbox: Optional[Bbox] = normalize_bbox(bbox) if bbox else None
    query = SearchQuery(
        text=text,
        k=k,
        kind=kind,
        bbox=query_bbox,
        interval=parse_datetime_filter(datetime) if datetime else None,
        datetime_text=datetime,
    )
    try:
        hits = await index.search(query)
    except asyncio.TimeoutError:
        raise BackendUnavailableError("Vector search timed out.") from None
    return to_search_hits(index, hits)


async def search_features(
    text: str,
    layers: Sequence[str] = (),
    bbox: Optional[Sequence[float]] = None,
    datetime: Optional[str] = None,
    offset: int = 0,
    index: Optional[FeatureIndex] = None,
) -> FeaturePage:
    """Search the integrator's features by meaning; one page from *offset*.

    A page never goes past `max_results`: the last one is shortened to what is
    left. `has_more` is True when the backend returned a full page of raw rows
    (rows dropped for a bad geometry do not end paging) and the cap is not
    reached. Raises BackendUnavailableError when feature search cannot answer,
    and ValueError for a negative offset or a malformed datetime.
    """
    if offset < 0:
        raise ValueError("offset must not be negative")
    index = index or get_feature_index()
    max_results = index.settings.max_results
    k = min(index.settings.page_size, max_results - offset)
    if k <= 0:
        return FeaturePage(hits=[], has_more=False)
    query = FeatureQuery(
        text=text,
        k=k,
        offset=offset,
        layers=tuple(layers),
        bbox=normalize_bbox(bbox) if bbox else None,
        interval=parse_datetime_filter(datetime) if datetime else None,
        datetime_text=datetime,
    )
    hits = await index.search(query)
    has_more = hits.scanned >= k and offset + k < max_results
    return FeaturePage(hits=list(hits), has_more=has_more)
