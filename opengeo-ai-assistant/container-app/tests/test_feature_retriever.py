"""Feature retriever: paging from raw row counts, caps and errors."""

import asyncio
from typing import Any, List

import pytest
from services.vector_search import retriever
from services.vector_search.backends.base import BackendUnavailableError, FeatureQuery
from services.vector_search.features import index as fi
from services.vector_search.features.contract import FeatureHit, FeatureHits
from services.vector_search.features.settings import FeatureSettings
from shapely.geometry import Point


class PagedIndex(fi.FeatureIndex):
    """A ready feature index answering from a fixed number of raw rows."""

    def __init__(self, total: int, dropped: tuple = (), **env: str) -> None:
        settings = FeatureSettings.from_env(
            {"VECTOR_FEATURES_URL": "postgresql://db/geo", **env}
        )
        super().__init__(settings)
        self.status = fi.STATUS_READY
        self.total = total
        self.dropped = set(dropped)
        self.queries: List[FeatureQuery] = []

    async def search(self, query: FeatureQuery) -> FeatureHits:
        self.queries.append(query)
        rows = range(query.offset, min(query.offset + query.k, self.total))
        hits = (
            (
                None
                if i in self.dropped
                else FeatureHit("reports", str(i), Point(0, 0), {}, 0.5)
            )
            for i in rows
        )
        return FeatureHits(hits, scanned=len(rows))


def search(index: Any, **kwargs: Any) -> Any:
    return asyncio.run(retriever.search_features("flood", index=index, **kwargs))


def test_full_page_has_more() -> None:
    index = PagedIndex(120)
    page = search(index)
    assert [hit.id for hit in page.hits] == [str(i) for i in range(50)]
    assert page.has_more
    assert index.queries[0].k == 50 and index.queries[0].offset == 0


def test_short_last_page_has_no_more() -> None:
    page = search(PagedIndex(120), offset=100)
    assert len(page.hits) == 20 and not page.has_more


def test_dropped_rows_do_not_end_paging() -> None:
    page = search(PagedIndex(120, dropped=(3, 7)))
    assert len(page.hits) == 48
    assert page.has_more


def test_result_cap_ends_paging() -> None:
    index = PagedIndex(10_000, FEATURE_SEARCH_MAX_RESULTS="100")
    assert search(index, offset=0).has_more
    assert not search(index, offset=50).has_more


def test_cap_not_a_multiple_of_the_page_size() -> None:
    index = PagedIndex(10_000, FEATURE_SEARCH_MAX_RESULTS="120")
    pages = [search(index, offset=offset) for offset in (0, 50, 100)]
    assert [len(page.hits) for page in pages] == [50, 50, 20]
    assert [page.has_more for page in pages] == [True, True, False]
    assert [query.k for query in index.queries] == [50, 50, 20]


def test_large_page_size_respects_the_cap() -> None:
    index = PagedIndex(10_000, FEATURE_SEARCH_PAGE_SIZE="200")
    total = sum(len(search(index, offset=o).hits) for o in (0, 200, 400))
    assert total == 500
    assert not search(index, offset=400).has_more


def test_offset_at_or_past_the_cap_is_empty() -> None:
    index = PagedIndex(10_000)
    page = search(index, offset=500)
    assert page.hits == [] and not page.has_more
    assert index.queries == []


def test_negative_offset_is_rejected() -> None:
    with pytest.raises(ValueError, match="offset"):
        search(PagedIndex(10), offset=-1)


def test_filters_are_passed_to_the_index() -> None:
    index = PagedIndex(10)
    search(
        index,
        layers=["reports"],
        bbox=[-72.0, 45.3, -71.8, 45.5],
        datetime="2024-01-01/..",
    )
    query = index.queries[0]
    assert query.layers == ("reports",)
    assert query.bbox == (-72.0, 45.3, -71.8, 45.5)
    assert query.datetime_text == "2024-01-01/.."
    assert query.interval[0].year == 2024 and query.interval[1] is None


def test_malformed_datetime_raises_value_error() -> None:
    with pytest.raises(ValueError):
        search(PagedIndex(10), datetime="last week")


def test_unavailable_index_raises() -> None:
    index = fi.FeatureIndex(FeatureSettings.from_env({}))
    with pytest.raises(BackendUnavailableError):
        search(index)


def test_collection_search_refuses_the_features_kind() -> None:
    with pytest.raises(ValueError, match="search_features"):
        asyncio.run(retriever.search("x", kind="features"))


def test_backend_hits_keep_their_scanned_count() -> None:
    hits = FeatureHits([None, FeatureHit("l", "1", Point(0, 0))], scanned=2)
    assert len(hits) == 1 and hits.scanned == 2
