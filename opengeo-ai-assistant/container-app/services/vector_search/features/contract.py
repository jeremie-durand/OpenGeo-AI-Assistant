"""Feature contract: value types and row parsing shared by every feature source."""

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional

import shapely
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = ("id", "layer", "text", "embedding", "geom", "datetime", "properties")
BBOX_COLUMNS = ("minx", "miny", "maxx", "maxy")
METHOD_SEMANTIC = "semantic"
METHOD_STRUCTURED = "structured"
LAYER_KEY = "_layer"
SCORE_KEY = "_score"


@dataclass(frozen=True)
class FeatureLayer:
    """A layer the router may offer, with the method that can search it."""

    layer: str
    method: str
    title: str = ""
    description: str = ""

    @property
    def label(self) -> str:
        """Return the title, or the layer id when there is none."""
        return self.title or self.layer


@dataclass(frozen=True)
class FeatureHit:
    """One matching feature: identity, geometry and the exposed properties."""

    layer: str
    id: str
    geometry: BaseGeometry = field(repr=False)
    properties: Dict[str, Any] = field(default_factory=dict, repr=False)
    score: Optional[float] = None
    datetime: Optional[str] = None


class FeatureHits(List[FeatureHit]):
    """Hits of one backend page, with how many raw rows the backend scanned.

    Rows with an unusable geometry are dropped, so `scanned` (not `len`) tells
    whether the backend returned a full page.
    """

    def __init__(self, hits: Iterable[Optional[FeatureHit]], scanned: int) -> None:
        super().__init__(hit for hit in hits if hit is not None)
        self.scanned = scanned


@dataclass(frozen=True)
class FeaturePage:
    """One page of hits; `has_more` tells whether a next page exists."""

    hits: List[FeatureHit]
    has_more: bool = False
    next_url: Optional[str] = None


def parse_geometry(value: Any) -> Optional[BaseGeometry]:
    """Decode WKB (bytes or hex) or GeoJSON (dict or JSON text).

    Returns None for unparsable or empty input. A topologically invalid
    geometry is repaired with make_valid, and dropped if that leaves nothing.
    """
    try:
        geometry = _decode(value)
    except Exception as exc:
        logger.debug(f"[FS] unparsable geometry: {type(exc).__name__}")
        return None
    if geometry is None or geometry.is_empty:
        return None
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    return None if geometry.is_empty else geometry


def _decode(value: Any) -> Optional[BaseGeometry]:
    """Return the shapely geometry *value* encodes, or None for no value."""
    if value is None:
        return None
    if isinstance(value, BaseGeometry):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return shapely.from_wkb(bytes(value))
    if isinstance(value, Mapping):
        return shape(value)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{"):
            return shape(json.loads(text))
        return shapely.from_wkb(bytes.fromhex(text))
    raise TypeError(f"unsupported geometry type {type(value).__name__}")


def normalize_properties(value: Any) -> Dict[str, Any]:
    """Return *value* as a JSON-safe object; non-serializable values become text."""
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    if not isinstance(value, Mapping):
        return {}
    return _json_safe(dict(value))


def _json_safe(value: Any) -> Any:
    """Return a strict-JSON form of *value*, converting only unsupported leaves.

    Mappings and sequences are walked; dates become ISO text, NaN and
    infinities become None, and other unsupported values become strings.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _finite(value: Optional[float]) -> Optional[float]:
    """Return *value* as a float, or None when it is missing or not finite."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _log_safe(value: Any) -> str:
    """Return *value* as text without line breaks, for log lines."""
    return str(value).replace("\r", " ").replace("\n", " ")


def format_datetime(value: Any) -> Optional[str]:
    """Return an ISO 8601 string for a datetime value, or None."""
    if value is None or value == "":
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def make_hit(
    layer: Any,
    feature_id: Any,
    geometry: Any,
    properties: Any,
    score: Optional[float] = None,
    when: Any = None,
) -> Optional[FeatureHit]:
    """Build a hit from raw row values; None when the geometry is unusable."""
    parsed = parse_geometry(geometry)
    if parsed is None:
        logger.warning(
            f"[FS] dropped feature {_log_safe(layer)}/{_log_safe(feature_id)}: "
            "bad geometry"
        )
        return None
    return FeatureHit(
        layer=str(layer),
        id=str(feature_id),
        geometry=parsed,
        properties=normalize_properties(properties),
        score=_finite(score),
        datetime=format_datetime(when),
    )
