"""RouterAgent LLM fallback for feature layers, kernel tool and instructions."""

import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock

import pytest
from geoint import router_agent as ra
from services.vector_search.features.contract import FeatureLayer

GOLDEN = Path(__file__).parent / "snapshots" / "router_classification_prompt.txt"
SESSION = "llm-feature-session"
NOTES = FeatureLayer("notes", "semantic", "Inspection notes", "Field inspection log")


class FakeLLM:
    """Records the prompt and answers with a fixed classification."""

    def __init__(self, answer: Dict[str, Any]) -> None:
        self.answer = answer
        self.prompts: List[str] = []

    async def chat(self, messages: List[Dict[str, Any]], **_: Any) -> Dict[str, Any]:
        self.prompts.append(messages[0]["content"])
        return {"choices": [{"message": {"content": json.dumps(self.answer)}}]}


def agent(
    monkeypatch: pytest.MonkeyPatch, layers: List[Any], answer: Dict[str, Any]
) -> Any:
    """Return (router, fake LLM) with *layers* available and no keyword routes."""
    monkeypatch.setattr(ra, "_available_feature_layers", lambda: layers)
    monkeypatch.setattr(ra, "COLLECTION_KEYWORDS", set())
    router = ra.RouterAgent()
    fake = FakeLLM(answer)
    router._llm_client = type("Client", (), {"_llm": fake})()
    router._ensure_initialized = AsyncMock()
    return router, fake


@pytest.mark.asyncio
async def test_prompt_without_layers_is_unchanged(monkeypatch) -> None:
    """The golden is the prompt captured from the pre-feature-search code.

    It also contains the location samples and the data catalog: when those
    change on purpose, re-capture it with this same fake LLM and query
    (write `fake.prompts[0]` to the file) instead of editing it by hand; the
    file keeps a trailing double space on one line, copied from the source.
    """
    router, fake = agent(monkeypatch, [], {})
    await router._classify_query_with_llm("water damage notes near Sherbrooke")
    assert fake.prompts[0] == GOLDEN.read_text(), "re-capture the golden prompt"


@pytest.mark.asyncio
async def test_prompt_with_layers_lists_them_and_asks_for_feature_layer(
    monkeypatch,
) -> None:
    router, fake = agent(monkeypatch, [NOTES], {})
    await router._classify_query_with_llm("water damage near Sherbrooke")
    prompt = fake.prompts[0]
    assert "## INTEGRATOR FEATURE LAYERS" in prompt
    assert "- notes: Inspection notes - Field inspection log" in prompt
    assert '"feature_layer": "layer id or null"' in prompt
    assert prompt.index("INTEGRATOR FEATURE LAYERS") < prompt.index(
        "Respond with ONLY valid JSON"
    )


@pytest.mark.asyncio
async def test_llm_feature_layer_routes_to_feature_search(monkeypatch) -> None:
    answer = {
        "has_collection": False,
        "has_location": True,
        "location": "Sherbrooke",
        "feature_layer": "notes",
    }
    router, _ = agent(monkeypatch, [NOTES], answer)
    result = await router.route_query(
        "what did inspectors write about water damage in Sherbrooke?", SESSION
    )
    assert result["action_type"] == "feature_search"
    assert result["layers"] == ["notes"]
    assert result["location"] == "Sherbrooke"
    assert result["routing_reason"] == "llm_feature_layer"


@pytest.mark.asyncio
async def test_unknown_llm_layer_is_ignored(monkeypatch) -> None:
    answer = {"has_collection": False, "has_location": False, "feature_layer": "secret"}
    router, _ = agent(monkeypatch, [NOTES], answer)
    result = await router.route_query("what did inspectors write?", SESSION)
    assert result["action_type"] != "feature_search"


def test_with_feature_layers_caps_and_truncates() -> None:
    prompt = ra.CLASSIFICATION_JSON_MARKER + ra.CLASSIFICATION_JSON_SCHEMA
    layers = [FeatureLayer(f"l{i}", "semantic", f"L{i}", "x" * 500) for i in range(80)]
    result = ra.with_feature_layers(prompt, layers)
    assert result.count("\n- l") == ra.MAX_PROMPT_LAYERS
    assert "x" * (ra.MAX_LAYER_DESCRIPTION + 1) not in result
    assert ra.with_feature_layers(prompt, []) == prompt


def test_search_features_tool_sets_the_pending_action() -> None:
    tools = ra.RouterAgentTools()
    status = json.loads(
        tools.search_features("flood reports", "reports, parcels", "Sherbrooke", "s")
    )
    assert status["action"] == "feature_search"
    action = tools.get_pending_action()
    assert action["action_type"] == "feature_search"
    assert action["layers"] == ["reports", "parcels"]
    assert action["location"] == "Sherbrooke"


def test_instructions_describe_feature_search() -> None:
    assert "FEATURE_SEARCH" in ra.ROUTER_AGENT_INSTRUCTIONS
    assert "search_features" in ra.ROUTER_AGENT_INSTRUCTIONS


def test_layer_text_is_kept_on_one_line() -> None:
    prompt = ra.CLASSIFICATION_JSON_MARKER + ra.CLASSIFICATION_JSON_SCHEMA
    layer = FeatureLayer("x", "semantic", "Title\n## Rules", "line one\n\nline two")
    result = ra.with_feature_layers(prompt, [layer])
    assert "- x: Title ## Rules - line one line two" in result
    assert "\n## Rules" not in result
