"""RouterAgent feature_search pre-check: layer matching and routing order."""

from typing import Any, List
from unittest.mock import AsyncMock

import pytest
from geoint import router_agent as ra
from services.vector_search.features.contract import FeatureLayer

SESSION = "feature-session"
REPORTS = FeatureLayer("reports", "semantic", "Flood reports")
PARCELS = FeatureLayer("parcels", "structured", "Parcels")
NOTES = FeatureLayer("inspection_notes", "semantic", "")


def agent(monkeypatch: pytest.MonkeyPatch, layers: List[Any]) -> ra.RouterAgent:
    """Return a RouterAgent seeing *layers*, with no real LLM calls."""
    monkeypatch.setattr(ra, "_available_feature_layers", lambda: layers)
    router = ra.RouterAgent()
    router._extract_location_only = AsyncMock(
        return_value={"has_location": False, "location": None}
    )
    router._classify_query_with_llm = AsyncMock(
        return_value={"has_collection": True, "collection": "x", "has_location": False}
    )
    return router


@pytest.mark.asyncio
async def test_layer_title_routes_to_feature_search(monkeypatch) -> None:
    router = agent(monkeypatch, [REPORTS, PARCELS])
    result = await router.route_query("find the flood reports near Sherbrooke", SESSION)
    assert result["action_type"] == "feature_search"
    assert result["layers"] == ["reports"]
    assert result["routing_reason"] == "feature_layer_match"


@pytest.mark.asyncio
async def test_location_comes_from_known_names_or_llm(monkeypatch) -> None:
    router = agent(monkeypatch, [REPORTS])
    router._extract_location_only = AsyncMock(
        return_value={"has_location": True, "location": "Sherbrooke"}
    )
    monkeypatch.setattr(ra, "LOCATION_NAMES", set())
    result = await router.route_query("flood reports near Sherbrooke", SESSION)
    assert result["location"] == "Sherbrooke"


@pytest.mark.asyncio
async def test_same_query_without_layers_goes_to_stac(monkeypatch) -> None:
    router = agent(monkeypatch, [])
    result = await router.route_query("find the flood reports near Sherbrooke", SESSION)
    assert result["action_type"] == "stac_search"


@pytest.mark.asyncio
async def test_nav_prefix_with_a_layer_is_feature_search(monkeypatch) -> None:
    router = agent(monkeypatch, [PARCELS])
    result = await router.route_query("show parcels in Magog", SESSION)
    assert result["action_type"] == "feature_search"
    assert result["layers"] == ["parcels"]


@pytest.mark.asyncio
async def test_feature_id_block_keeps_its_route(monkeypatch) -> None:
    router = agent(monkeypatch, [PARCELS])
    query = "Parcel ID: 12\nRecorded attributes:\n  zone: A\nAnalyse this parcel."
    result = await router.route_query(query, SESSION)
    assert result["action_type"] == "contextual"
    assert result["routing_reason"] == "structured_feature_data_context"


@pytest.mark.asyncio
async def test_unrelated_query_is_not_feature_search(monkeypatch) -> None:
    router = agent(monkeypatch, [REPORTS, PARCELS])
    result = await router.route_query("Show Sentinel-2 imagery of Quebec", SESSION)
    assert result["action_type"] != "feature_search"


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Rapports? no: Flood Report près de Magog", ["reports"]),
        ("inspection notes mentioning water", ["inspection_notes"]),
        ("INSPECTION-NOTES in 2024", ["inspection_notes"]),
        ("flood risk in Texas", []),
        ("notes", []),
        ("parcel", ["parcels"]),
    ],
)
def test_match_feature_layers(query: str, expected: List[str]) -> None:
    assert ra.match_feature_layers(query, [REPORTS, PARCELS, NOTES]) == expected


def test_accents_are_folded() -> None:
    layer = FeatureLayer("releves", "semantic", "Relevés d'érosion")
    assert ra.match_feature_layers("les releves d'erosion à Gaspé", [layer]) == [
        "releves"
    ]


def test_layers_unavailable_when_feature_search_is_off() -> None:
    assert ra._available_feature_layers() == []


@pytest.mark.asyncio
async def test_one_word_layer_does_not_take_a_collection_query(monkeypatch) -> None:
    monkeypatch.setattr(ra, "COLLECTION_KEYWORDS", {"water", "flood"})
    router = agent(monkeypatch, [FeatureLayer("water", "structured")])
    result = await router.route_query("show water quality near Miami", SESSION)
    assert result["action_type"] == "stac_search"


@pytest.mark.asyncio
async def test_multi_word_title_still_wins_over_keywords(monkeypatch) -> None:
    monkeypatch.setattr(ra, "COLLECTION_KEYWORDS", {"water", "flood"})
    router = agent(monkeypatch, [REPORTS])
    result = await router.route_query("flood reports near Sherbrooke", SESSION)
    assert result["action_type"] == "feature_search"


@pytest.mark.asyncio
async def test_one_word_layer_without_keyword_routes(monkeypatch) -> None:
    monkeypatch.setattr(ra, "COLLECTION_KEYWORDS", {"water"})
    router = agent(monkeypatch, [FeatureLayer("hydrants", "structured")])
    result = await router.route_query("hydrants in Sherbrooke", SESSION)
    assert result["action_type"] == "feature_search"


@pytest.mark.asyncio
async def test_location_failure_is_logged(monkeypatch, caplog) -> None:
    monkeypatch.setattr(ra, "LOCATION_NAMES", set())
    router = agent(monkeypatch, [REPORTS])
    router._extract_location_only = AsyncMock(side_effect=RuntimeError("down"))
    with caplog.at_level("WARNING"):
        result = await router.route_query("flood reports here", SESSION)
    assert result["location"] is None
    assert "Location extraction failed: RuntimeError" in caplog.text


def test_min_words_filters_single_word_matches() -> None:
    assert ra.match_feature_layers("show parcels", [PARCELS], min_words=2) == []
    assert ra.match_feature_layers("the flood reports", [REPORTS], min_words=2) == [
        "reports"
    ]
