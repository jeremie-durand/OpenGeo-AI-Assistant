"""Feature search planner: one LLM call turns a question into a search plan."""

import json
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from ..documents import parse_datetime_filter
from .contract import METHOD_SEMANTIC, METHOD_STRUCTURED, FeatureLayer

logger = logging.getLogger(__name__)

MAX_DESCRIPTION_CHARS = 200
MAX_QUERYABLES = 50
Complete = Callable[[str], Awaitable[str]]


class PlanUnavailableError(RuntimeError):
    """No search method can answer this question."""


@dataclass(frozen=True)
class FeaturePlan:
    """What to search: method, layers, the text to embed and the filters."""

    method: str
    layers: Tuple[str, ...]
    search_text: str
    cql2: Optional[str] = None
    datetime: Optional[str] = None
    place: Optional[str] = None


def build_prompt(
    question: str,
    layers: Sequence[FeatureLayer],
    queryables: Dict[str, Optional[List[str]]],
    place_hint: Optional[str],
) -> str:
    """Return the planning prompt for *question* over *layers*."""
    lines = []
    for layer in layers:
        description = layer.description[:MAX_DESCRIPTION_CHARS]
        line = f"- {layer.layer} ({layer.method}): {layer.label}"
        if description:
            line += f" - {description}"
        names = queryables.get(layer.layer)
        if layer.method == METHOD_STRUCTURED and names:
            line += f" | queryable: {', '.join(names[:MAX_QUERYABLES])}"
        lines.append(line)
    hint = f'\nThe router detected the place "{place_hint}".' if place_hint else ""
    return f"""You plan a search over an organisation's own map features.

QUESTION: "{question}"{hint}

AVAILABLE LAYERS (id (method): title - description | queryable properties):
{chr(10).join(lines)}

Rules:
- "structured" is for conditions on attribute values (numbers, categories,
  exact values) of a structured layer. Write them as a CQL2 text filter using
  only that layer's queryable properties, e.g. area_ha > 2 AND zoning = 'A'.
- "semantic" is for questions about meaning or topics (search by similarity).
  search_text is the topic to search for, without place or dates.
- datetime is an RFC 3339 instant or interval with ".." for an open end
  (e.g. "2024-01-01/2024-12-31"), or null.
- place is the place name in the question, or null. Include a region or country
  only if the question states one (e.g. "Sherbrooke, Quebec").

Respond with ONLY valid JSON:
{{"method": "semantic" | "structured", "layers": ["layer id"], "search_text": "...",
"cql2": "filter or null", "datetime": "interval or null", "place": "name or null"}}"""


def _parse_json(text: str) -> Dict[str, Any]:
    """Extract the JSON object from an LLM answer (code fences allowed)."""
    body = text.strip()
    if "```" in body:
        body = body.split("```")[1]
        body = body[4:] if body.startswith("json") else body
    start, end = body.find("{"), body.rfind("}")
    payload = json.loads(body[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("plan is not a JSON object")
    return payload


def _text(value: Any) -> Optional[str]:
    """Return a stripped non-empty string, or None."""
    if isinstance(value, str) and value.strip() and value.strip().lower() != "null":
        return value.strip()
    return None


def _valid_datetime(value: Any) -> Optional[str]:
    """Return *value* when it is a valid RFC 3339 instant or interval."""
    text = _text(value)
    if text is None:
        return None
    try:
        parse_datetime_filter(text)
    except ValueError:
        return None
    return text


def _layer_ids(layers: Sequence[FeatureLayer], method: str) -> List[str]:
    """Return the ids of *layers* searchable with *method*."""
    return [layer.layer for layer in layers if layer.method == method]


def finalize_plan(
    raw: Dict[str, Any],
    question: str,
    layers: Sequence[FeatureLayer],
    router_layers: Sequence[str] = (),
) -> FeaturePlan:
    """Apply the method rules to the LLM's raw plan.

    An unavailable method is swapped for the available one, and structured
    without a filter falls back to semantic when semantic is available.
    """
    semantic = _layer_ids(layers, METHOD_SEMANTIC)
    structured = _layer_ids(layers, METHOD_STRUCTURED)
    method = raw.get("method")
    cql2 = _text(raw.get("cql2"))
    if method not in (METHOD_SEMANTIC, METHOD_STRUCTURED):
        method = METHOD_SEMANTIC if semantic else METHOD_STRUCTURED
    if method == METHOD_STRUCTURED and (not structured or not cql2) and semantic:
        method = METHOD_SEMANTIC
    if method == METHOD_SEMANTIC and not semantic:
        method = METHOD_STRUCTURED
    if method == METHOD_STRUCTURED and not structured:
        raise PlanUnavailableError("No feature search method is available.")
    allowed = semantic if method == METHOD_SEMANTIC else structured
    wanted = raw.get("layers") if isinstance(raw.get("layers"), list) else []
    chosen = [name for name in wanted if name in allowed]
    chosen = chosen or [name for name in router_layers if name in allowed]
    if method == METHOD_STRUCTURED:
        chosen = (chosen or allowed)[:1]
    return FeaturePlan(
        method=method,
        layers=tuple(chosen),
        search_text=_text(raw.get("search_text")) or question,
        cql2=cql2 if method == METHOD_STRUCTURED else None,
        datetime=_valid_datetime(raw.get("datetime")),
        place=_text(raw.get("place")),
    )


def fallback_plan(
    question: str,
    layers: Sequence[FeatureLayer],
    router_layers: Sequence[str] = (),
    place: Optional[str] = None,
) -> FeaturePlan:
    """Return the plan used when the LLM fails: semantic search on the question."""
    semantic = _layer_ids(layers, METHOD_SEMANTIC)
    if not semantic:
        raise PlanUnavailableError("Feature search could not plan this question.")
    chosen = tuple(name for name in router_layers if name in semantic)
    return FeaturePlan(METHOD_SEMANTIC, chosen, question, place=place)


async def _llm_complete(prompt: str) -> str:
    """Ask the configured LLM for a deterministic answer."""
    from llm_client import get_llm_client

    response = await get_llm_client().chat.completions.create(
        messages=[{"role": "user", "content": prompt}], temperature=0
    )
    return response.choices[0].message.content or ""


async def plan_feature_search(
    question: str,
    layers: Sequence[FeatureLayer],
    queryables: Dict[str, Optional[List[str]]],
    router_layers: Sequence[str] = (),
    place_hint: Optional[str] = None,
    complete: Optional[Complete] = None,
) -> FeaturePlan:
    """Plan the search with one LLM call; fall back to semantic on failure."""
    if not layers:
        raise PlanUnavailableError("No feature layers are available.")
    prompt = build_prompt(question, layers, queryables, place_hint)
    try:
        raw = _parse_json(await (complete or _llm_complete)(prompt))
    except Exception as exc:
        logger.warning(f"[FS] feature plan failed: {type(exc).__name__}")
        return fallback_plan(question, layers, router_layers, place_hint)
    plan = finalize_plan(raw, question, layers, router_layers)
    if plan.place is None and place_hint:
        plan = FeaturePlan(**{**plan.__dict__, "place": place_hint})
    return plan
