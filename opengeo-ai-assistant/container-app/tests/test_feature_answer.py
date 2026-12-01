"""Feature answer: properties-only prompt, truncation and fallbacks."""

import asyncio

from services.vector_search.features import answer
from services.vector_search.features.contract import FeatureHit
from shapely.geometry import Point


def hit(i: int, **props: object) -> FeatureHit:
    return FeatureHit("reports", str(i), Point(0, 0), dict(props), 0.5)


def test_long_values_are_truncated() -> None:
    block = answer.features_block([hit(1, note="x" * 1000)], {})
    assert "x" * 201 not in block and "…" in block


def test_block_is_capped() -> None:
    hits = [hit(i, note="y" * 190) for i in range(50)]
    block = answer.features_block(hits, {})
    assert len(block) <= answer.MAX_BLOCK_CHARS
    assert block.count("\n") < answer.MAX_SUMMARY_HITS


def test_prompt_uses_titles_and_counts() -> None:
    prompt = answer.build_prompt(
        "q?", [hit(1, a=1)], {"reports": "Flood reports"}, True
    )
    assert '"layer": "Flood reports"' in prompt
    assert "1 features matched. More results exist" in prompt
    assert "language of the question" in prompt


def test_summary_and_fallbacks() -> None:
    async def ok(prompt: str) -> str:
        return " Two reports. "

    async def empty(prompt: str) -> str:
        return ""

    hits = [hit(1), hit(2)]
    titles = {"reports": "Flood reports"}
    assert asyncio.run(answer.summarize("q", hits, titles, False, ok)) == "Two reports."
    assert asyncio.run(answer.summarize("q", hits, titles, True, empty)) == (
        "Found 2 features in Flood reports. More results are available."
    )
    assert asyncio.run(answer.summarize("q", [], titles, False, ok)) == (
        answer.no_match_message()
    )
