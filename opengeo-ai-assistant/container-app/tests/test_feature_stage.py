"""Feature search stage of /api/query: plans, scope, results, answers, failures."""

import asyncio
from typing import Any, Dict, List, Optional

import pytest
from services.query_pipeline import features as stage
from services.query_pipeline.state import QueryState
from services.vector_search.backends.base import BackendUnavailableError, FeatureQuery
from services.vector_search.features import answer, cursor
from services.vector_search.features import index as fi
from services.vector_search.features import ogc as ogc_module
from services.vector_search.features.contract import (
    FeatureHit,
    FeatureHits,
    FeatureLayer,
    FeaturePage,
)
from services.vector_search.features.planner import FeaturePlan
from services.vector_search.features.settings import FeatureSettings
from shapely.geometry import Point

REPORTS = FeatureLayer("reports", "semantic", "Flood reports")
PARCELS = FeatureLayer("parcels", "structured", "Parcels")
SHERBROOKE = [-72.0, 45.3, -71.8, 45.5]


def hit(i: int, layer: str = "reports") -> FeatureHit:
    score = None if layer == "parcels" else 0.9
    return FeatureHit(layer, str(i), Point(-71.9, 45.4), {"name": f"Flood {i}"}, score)


class FakeOgc:
    """Answers structured searches from canned pages."""

    def __init__(self, page: Optional[FeaturePage] = None, error: Any = None) -> None:
        self.page = page or FeaturePage([hit(1, "parcels")])
        self.error = error
        self.calls: List[Dict[str, Any]] = []

    async def queryables(self, layer: str) -> List[str]:
        return ["area_ha", "zoning"]

    async def search_items(self, layer: str, limit: int, **kwargs: Any) -> FeaturePage:
        self.calls.append({"layer": layer, "limit": limit, **kwargs})
        if self.error:
            raise self.error
        return self.page


class FakeIndex(fi.FeatureIndex):
    """A ready feature index with fixed layers and results."""

    def __init__(self, total: int = 3, error: Any = None, ogc: Any = None) -> None:
        settings = FeatureSettings.from_env(
            {
                "VECTOR_FEATURES_URL": "postgresql://db/geo",
                "VECTOR_API_URL": "https://ogc.example.com",
            }
        )
        super().__init__(settings, ogc_layers=self._no_layers, ogc=ogc or FakeOgc())
        self.status = fi.STATUS_READY
        self.structured_available = True
        self.semantic_layers = [REPORTS]
        self.structured_layers = [PARCELS]
        self.total = total
        self.error = error
        self.queries: List[FeatureQuery] = []

    async def _no_layers(self) -> List[FeatureLayer]:
        return []

    async def search(self, query: FeatureQuery) -> FeatureHits:
        self.queries.append(query)
        if self.error:
            raise self.error
        rows = range(query.offset, min(query.offset + query.k, self.total))
        return FeatureHits((hit(i) for i in rows), scanned=len(rows))


def setup(
    monkeypatch: pytest.MonkeyPatch,
    index: FakeIndex,
    plan: Optional[FeaturePlan] = None,
    summary: Any = "Three flood reports were found.",
    bbox: Optional[List[float]] = SHERBROOKE,
) -> Dict[str, Any]:
    """Patch the index, planner, scope and LLM; return what they recorded."""
    seen: Dict[str, Any] = {"prompts": []}
    monkeypatch.setattr(stage, "get_feature_index", lambda: index)

    async def fake_plan(*args: Any, **kwargs: Any) -> FeaturePlan:
        seen["plan_args"] = args
        return plan or FeaturePlan(
            "semantic", ("reports",), "flood", place="Sherbrooke"
        )

    async def fake_scope(place: Optional[str], req_body: Dict[str, Any]) -> Any:
        seen["place"] = place
        return bbox

    async def fake_llm(prompt: str) -> str:
        seen["prompts"].append(prompt)
        if isinstance(summary, Exception):
            raise summary
        return summary

    monkeypatch.setattr(stage, "plan_feature_search", fake_plan)
    monkeypatch.setattr(stage, "resolve_scope", fake_scope)
    monkeypatch.setattr(answer, "_llm_complete", fake_llm)
    return seen


def run_stage(**state: Any) -> Any:
    query = QueryState(
        natural_query=state.pop("query", "find the flood reports near Sherbrooke"),
        intent_type=state.pop("intent", "feature"),
        router_action={"action_type": "feature_search", "layers": ["reports"]},
        **state,
    )
    return asyncio.run(stage.run_feature_search(query)), query


def test_other_intents_are_skipped() -> None:
    response, _ = run_stage(intent="stac")
    assert response is None


def test_semantic_results_in_map_data(monkeypatch) -> None:
    seen = setup(monkeypatch, FakeIndex(total=3))
    response, _ = run_stage()
    data = response["map_data"]
    assert data["type"] == "FeatureCollection"
    assert data["method"] == "semantic" and data["returned"] == 3
    assert data["layers"] == ["reports"]
    assert data["layer_titles"]["reports"] == "Flood reports"
    assert data["next"] is None
    feature = data["features"][0]
    assert feature["properties"]["_layer"] == "reports"
    assert feature["properties"]["_score"] == 0.9
    assert response["response"] == "Three flood reports were found."
    assert seen["place"] == "Sherbrooke"


def test_full_page_gets_a_semantic_cursor(monkeypatch) -> None:
    index = FakeIndex(total=120)
    setup(monkeypatch, index)
    response, _ = run_stage()
    data = response["map_data"]
    assert data["returned"] == 50
    decoded = cursor.decode(data["next"], "", 500, {"reports"})
    assert decoded.offset == 50 and decoded.bbox == SHERBROOKE
    assert decoded.query == "flood" and decoded.layers == ["reports"]


def test_structured_search_with_cql2(monkeypatch) -> None:
    next_url = "https://ogc.example.com/collections/parcels/items?offset=50"
    fake_ogc = FakeOgc(FeaturePage([hit(1, "parcels")], True, next_url))
    plan = FeaturePlan(
        "structured", ("parcels",), "q", cql2="area_ha > 2", datetime="2024-01-01/.."
    )
    setup(monkeypatch, FakeIndex(ogc=fake_ogc), plan=plan)
    response, _ = run_stage(query="parcels larger than 2 ha in Magog")
    call = fake_ogc.calls[0]
    assert call["layer"] == "parcels" and call["limit"] == 50
    assert call["cql2"] == "area_ha > 2" and call["bbox"] == SHERBROOKE
    data = response["map_data"]
    assert data["method"] == "structured"
    decoded = cursor.decode(data["next"], "https://ogc.example.com", 500, {"parcels"})
    assert decoded.url == next_url and decoded.layer == "parcels"
    assert "_score" not in data["features"][0]["properties"]


def test_structured_plan_without_filter_or_bbox_still_searches(monkeypatch) -> None:
    fake_ogc = FakeOgc()
    setup(
        monkeypatch,
        FakeIndex(ogc=fake_ogc),
        plan=FeaturePlan("structured", ("parcels",), "q"),
        bbox=None,
    )
    response, _ = run_stage(query="show parcels")
    assert fake_ogc.calls[0]["cql2"] is None and fake_ogc.calls[0]["bbox"] is None
    assert response["map_data"]["returned"] == 1


def test_no_matches(monkeypatch) -> None:
    seen = setup(monkeypatch, FakeIndex(total=0))
    response, _ = run_stage()
    assert response["map_data"]["features"] == []
    assert response["response"] == answer.no_match_message()
    assert seen["prompts"] == []


def test_store_timeout_gives_unavailable_without_map_data(monkeypatch) -> None:
    setup(monkeypatch, FakeIndex(error=BackendUnavailableError("timed out")))
    response, _ = run_stage()
    assert "map_data" not in response
    assert response["response"] == answer.unavailable_message()
    assert response["success"] is True


def test_unknown_property_lists_filterable_ones(monkeypatch) -> None:
    error = ogc_module.UnknownPropertyError(["owner"], ["area_ha", "zoning"])
    plan = FeaturePlan("structured", ("parcels",), "q", cql2="owner = 'X'")
    setup(monkeypatch, FakeIndex(ogc=FakeOgc(error=error)), plan=plan)
    response, _ = run_stage()
    assert "owner" in response["response"] and "area_ha, zoning" in response["response"]
    assert "map_data" not in response


def test_server_rejects_the_filter(monkeypatch) -> None:
    error = ogc_module.FilterRejectedError("bad filter")
    plan = FeaturePlan("structured", ("parcels",), "q", cql2="zoning = 'A'")
    setup(monkeypatch, FakeIndex(ogc=FakeOgc(error=error)), plan=plan)
    response, _ = run_stage()
    assert response["response"] == stage.CONDITIONS_NOT_APPLIED


def test_llm_failure_gives_the_fixed_message(monkeypatch) -> None:
    setup(monkeypatch, FakeIndex(total=12), summary=RuntimeError("LLM down"))
    response, _ = run_stage()
    assert response["response"] == "Found 12 features in Flood reports."
    assert response["map_data"]["returned"] == 12


def test_unavailable_index(monkeypatch) -> None:
    index = FakeIndex()
    index.status = fi.STATUS_DEGRADED
    index.structured_available = False
    setup(monkeypatch, index)
    response, _ = run_stage()
    assert response["response"] == answer.unavailable_message()


def test_unexpected_error_never_fails_the_request(monkeypatch) -> None:
    setup(monkeypatch, FakeIndex(error=KeyError("boom")))
    response, _ = run_stage()
    assert response["success"] is True
    assert response["response"] == answer.unavailable_message()


def test_prompt_holds_only_properties(monkeypatch) -> None:
    index = FakeIndex(total=1)
    seen = setup(monkeypatch, index)
    run_stage()
    prompt = seen["prompts"][0]
    assert '"properties": {"name": "Flood 0"}' in prompt
    assert "embedding" not in prompt and "text" not in prompt.split("Rules:")[0]


def test_resolve_scope_uses_place_then_map_view(monkeypatch) -> None:
    import location_resolver

    class Resolver:
        async def resolve_location_to_bbox(self, name: str) -> Any:
            return [-72.0, 45.3, -71.8, 45.5] if name == "Sherbrooke" else None

    monkeypatch.setattr(location_resolver, "EnhancedLocationResolver", Resolver)
    bounds = {
        "map_bounds": {"west": -73.6, "south": 45.4, "east": -73.5, "north": 45.6}
    }
    assert asyncio.run(stage.resolve_scope("Sherbrooke", bounds)) == SHERBROOKE
    assert asyncio.run(stage.resolve_scope("Nowhere", bounds)) == [
        -73.6,
        45.4,
        -73.5,
        45.6,
    ]
    assert asyncio.run(stage.resolve_scope(None, {})) is None


def trim_last(count: int) -> Any:
    """Return a simplify_page stand-in that trims the last *count* features."""
    from services.vector_search.features.geometry import to_feature

    def fake(hits: Any, budget: int = 0) -> Any:
        features = [to_feature(h, 1e-6) for h in hits]
        return features[: len(features) - count], count

    return fake


@pytest.mark.parametrize("total, expected_offset", [(120, 45), (30, 25)])
def test_trimmed_semantic_page_resumes_without_skipping(
    monkeypatch, total: int, expected_offset: int
) -> None:
    setup(monkeypatch, FakeIndex(total=total))
    monkeypatch.setattr(stage, "simplify_page", trim_last(5))
    response, _ = run_stage()
    decoded = cursor.decode(response["map_data"]["next"], "", 500, {"reports"})
    assert decoded.offset == expected_offset


def test_structured_pages_are_never_trimmed(monkeypatch) -> None:
    seen: Dict[str, Any] = {}

    def record(hits: Any, budget: int) -> Any:
        seen["budget"] = budget
        return trim_last(0)(hits)

    plan = FeaturePlan("structured", ("parcels",), "q", cql2="area_ha > 2")
    setup(monkeypatch, FakeIndex(), plan=plan)
    monkeypatch.setattr(stage, "simplify_page", record)
    run_stage()
    assert seen["budget"] == stage.UNLIMITED_BYTES


def test_queryables_only_for_hinted_structured_layers() -> None:
    calls: List[str] = []

    class Ogc:
        async def queryables(self, layer: str) -> List[str]:
            calls.append(layer)
            return ["a"]

    index = FakeIndex(ogc=Ogc())
    layers = [REPORTS, PARCELS, FeatureLayer("roads", "structured")]
    found = asyncio.run(stage._queryables(index, layers, ["roads"]))
    assert found == {"roads": ["a"]} and calls == ["roads"]
    calls.clear()
    found = asyncio.run(stage._queryables(index, layers, []))
    assert sorted(calls) == ["parcels", "roads"]


def test_slow_queryables_do_not_block_planning() -> None:
    class SlowOgc:
        async def queryables(self, layer: str) -> List[str]:
            await asyncio.sleep(5)
            return ["a"]

    index = FakeIndex(ogc=SlowOgc())
    index.settings = FeatureSettings.from_env(
        {
            "VECTOR_FEATURES_URL": "postgresql://db/geo",
            "VECTOR_SEARCH_TIMEOUT_SECONDS": "0.1",
        }
    )
    found = asyncio.run(stage._queryables(index, [PARCELS], []))
    assert found == {"parcels": None}


def test_summary_counts_only_the_features_on_the_map(monkeypatch) -> None:
    seen = setup(monkeypatch, FakeIndex(total=120))
    monkeypatch.setattr(stage, "simplify_page", trim_last(5))
    run_stage()
    assert "45 features matched." in seen["prompts"][0]


def test_next_cursor_continues_from_the_start_offset() -> None:
    index = FakeIndex()
    plan = FeaturePlan("semantic", ("reports",), "flood")
    page = FeaturePage([hit(i) for i in range(50)], True)
    value = stage.next_cursor(index, plan, None, page, 0, start=50)
    assert cursor.decode(value, "", 500, {"reports"}).offset == 100
    structured = FeaturePlan("structured", ("parcels",), "")
    link = "https://ogc.example.com/collections/parcels/items?offset=60"
    page = FeaturePage([hit(1, "parcels")] * 10, True, link)
    value = stage.next_cursor(index, structured, None, page, 0, start=50)
    decoded = cursor.decode(value, "https://ogc.example.com", 500, {"parcels"})
    assert decoded.offset == 60
