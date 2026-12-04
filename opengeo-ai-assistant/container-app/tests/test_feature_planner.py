"""Feature search planner: method rules, layers, filters and LLM fallback."""

import asyncio
import json
from typing import Any, List, Optional

import pytest
from services.vector_search.features import planner
from services.vector_search.features.contract import FeatureLayer

REPORTS = FeatureLayer("reports", "semantic", "Flood reports", "Citizen reports")
NOTES = FeatureLayer("inspections", "semantic", "Inspection notes")
PARCELS = FeatureLayer("parcels", "structured", "Parcels", "Cadastre")
BOTH = [REPORTS, NOTES, PARCELS]
QUERYABLES = {"parcels": ["area_ha", "zoning"]}


def answering(payload: Any) -> planner.Complete:
    """Return a fake LLM that answers with *payload* and records prompts."""
    prompts: List[str] = []

    async def complete(prompt: str) -> str:
        prompts.append(prompt)
        if isinstance(payload, Exception):
            raise payload
        return payload if isinstance(payload, str) else json.dumps(payload)

    complete.prompts = prompts  # type: ignore[attr-defined]
    return complete


def plan(
    payload: Any,
    layers: List[FeatureLayer] = BOTH,
    router_layers: tuple = (),
    place_hint: Optional[str] = None,
    question: str = "q",
) -> planner.FeaturePlan:
    return asyncio.run(
        planner.plan_feature_search(
            question, layers, QUERYABLES, router_layers, place_hint, answering(payload)
        )
    )


def test_conditions_go_to_structured() -> None:
    result = plan(
        {
            "method": "structured",
            "layers": ["parcels"],
            "cql2": "area_ha > 2 AND zoning = 'agricole'",
            "place": "Magog",
            "datetime": None,
        }
    )
    assert result.method == "structured"
    assert result.layers == ("parcels",)
    assert result.cql2 == "area_ha > 2 AND zoning = 'agricole'"
    assert result.place == "Magog"


def test_meaning_goes_to_semantic_with_dates() -> None:
    result = plan(
        {
            "method": "semantic",
            "layers": ["inspections"],
            "search_text": "water in basements",
            "datetime": "2024-01-01/2024-12-31",
            "cql2": "ignored = 1",
        }
    )
    assert result.method == "semantic"
    assert result.layers == ("inspections",)
    assert result.search_text == "water in basements"
    assert result.datetime == "2024-01-01/2024-12-31"
    assert result.cql2 is None


def test_structured_without_filter_falls_back_to_semantic() -> None:
    result = plan({"method": "structured", "layers": ["parcels"], "cql2": None})
    assert result.method == "semantic"
    assert result.layers == ()


def test_unavailable_semantic_is_swapped_for_structured() -> None:
    result = plan({"method": "semantic", "layers": ["reports"]}, layers=[PARCELS])
    assert result.method == "structured"
    assert result.layers == ("parcels",)


def test_unavailable_structured_is_swapped_for_semantic() -> None:
    result = plan({"method": "structured", "cql2": "a > 1"}, layers=[REPORTS])
    assert result.method == "semantic"


def test_unknown_layers_are_dropped_and_router_layers_used() -> None:
    result = plan(
        {"method": "semantic", "layers": ["secret"]}, router_layers=("reports",)
    )
    assert result.layers == ("reports",)


def test_invalid_datetime_is_dropped() -> None:
    assert plan({"method": "semantic", "datetime": "last year"}).datetime is None


def test_router_place_is_kept_when_llm_gives_none() -> None:
    assert plan({"method": "semantic"}, place_hint="Sherbrooke").place == "Sherbrooke"


def test_fenced_json_is_accepted() -> None:
    text = '```json\n{"method": "semantic", "search_text": "flood"}\n```'
    assert plan(text).search_text == "flood"


@pytest.mark.parametrize("failure", [RuntimeError("LLM down"), "not json at all"])
def test_llm_error_falls_back_to_semantic(failure: Any) -> None:
    result = plan(
        failure,
        router_layers=("reports",),
        place_hint="Sherbrooke",
        question="flood reports near Sherbrooke",
    )
    assert result == planner.FeaturePlan(
        "semantic", ("reports",), "flood reports near Sherbrooke", place="Sherbrooke"
    )


def test_llm_error_without_semantic_is_unavailable() -> None:
    with pytest.raises(planner.PlanUnavailableError):
        plan(RuntimeError("down"), layers=[PARCELS])


def test_no_layers_is_unavailable() -> None:
    with pytest.raises(planner.PlanUnavailableError):
        plan({"method": "semantic"}, layers=[])


def test_prompt_lists_layers_and_queryables() -> None:
    complete = answering({"method": "semantic"})
    asyncio.run(
        planner.plan_feature_search(
            "find parcels", BOTH, QUERYABLES, (), "Magog", complete
        )
    )
    prompt = complete.prompts[0]  # type: ignore[attr-defined]
    assert "- reports (semantic): Flood reports - Citizen reports" in prompt
    assert (
        "- parcels (structured): Parcels - Cadastre | queryable: area_ha, zoning"
        in prompt
    )
    assert 'The router detected the place "Magog".' in prompt


def test_prompt_keeps_only_a_stated_region() -> None:
    prompt = planner.build_prompt("reports in Magog", BOTH, {}, None)
    assert "Include a region or country" in prompt
    assert "only if the question states one" in prompt
    assert '(e.g. "Sherbrooke, Quebec")' in prompt
