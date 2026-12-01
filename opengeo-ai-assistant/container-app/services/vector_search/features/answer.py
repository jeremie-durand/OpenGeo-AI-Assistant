"""Chat answer for feature results, built only from the exposed properties."""

import json
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from .contract import FeatureHit

logger = logging.getLogger(__name__)

MAX_SUMMARY_HITS = 10
MAX_VALUE_CHARS = 200
MAX_BLOCK_CHARS = 6000
Complete = Callable[[str], Awaitable[str]]


def no_match_message() -> str:
    """Return the answer when no feature matches."""
    return "No matching features were found."


def unavailable_message() -> str:
    """Return the answer when feature search cannot run."""
    return "Feature search is unavailable right now. Please try again later."


def fallback_message(count: int, titles: Sequence[str], has_more: bool) -> str:
    """Return the fixed answer used when the LLM summary fails."""
    suffix = " More results are available." if has_more else ""
    return f"Found {count} features in {', '.join(titles)}.{suffix}"


def _truncate(value: Any) -> Any:
    """Shorten long strings; keep other JSON values as they are."""
    if isinstance(value, str) and len(value) > MAX_VALUE_CHARS:
        return value[:MAX_VALUE_CHARS] + "…"
    if isinstance(value, dict):
        return {key: _truncate(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_truncate(item) for item in value]
    return value


def features_block(hits: Sequence[FeatureHit], titles: Dict[str, str]) -> str:
    """Return the top hits as JSON lines, capped in size.

    Only `properties` and the layer title are used; `text` and embeddings are
    never part of a hit, so they cannot reach the prompt.
    """
    lines: List[str] = []
    size = 0
    for hit in hits[:MAX_SUMMARY_HITS]:
        line = json.dumps(
            {
                "layer": titles.get(hit.layer, hit.layer),
                "properties": _truncate(hit.properties),
            },
            ensure_ascii=False,
        )
        if size + len(line) > MAX_BLOCK_CHARS:
            break
        lines.append(line)
        size += len(line)
    return "\n".join(lines)


def build_prompt(
    question: str,
    hits: Sequence[FeatureHit],
    titles: Dict[str, str],
    has_more: bool,
) -> str:
    """Return the summary prompt."""
    more = " More results exist beyond these." if has_more else ""
    return f"""Answer the user's question from these map features only.

QUESTION: "{question}"

{len(hits)} features matched.{more} The first ones, as JSON (layer and properties):
{features_block(hits, titles)}

Rules:
- Use only the properties shown; never invent attributes or features.
- Mention how many features matched and summarise the most relevant ones.
- Answer in the language of the question, in a few sentences."""


async def _llm_complete(prompt: str) -> str:
    """Ask the configured LLM for the summary."""
    from llm_client import get_llm_client

    response = await get_llm_client().chat.completions.create(
        messages=[{"role": "user", "content": prompt}], temperature=0.2
    )
    return response.choices[0].message.content or ""


async def summarize(
    question: str,
    hits: Sequence[FeatureHit],
    titles: Dict[str, str],
    has_more: bool,
    complete: Optional[Complete] = None,
) -> str:
    """Return the chat answer; a fixed message when there are no hits or on failure."""
    if not hits:
        return no_match_message()
    layer_titles = sorted({titles.get(hit.layer, hit.layer) for hit in hits})
    try:
        text = await (complete or _llm_complete)(
            build_prompt(question, hits, titles, has_more)
        )
    except Exception as exc:
        logger.warning(f"[FS] feature summary failed: {type(exc).__name__}")
        text = ""
    return text.strip() or fallback_message(len(hits), layer_titles, has_more)
