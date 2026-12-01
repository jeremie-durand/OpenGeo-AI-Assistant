"""Turn a page of hits into compact GeoJSON: simplify, round and fit a byte budget."""

import json
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from .contract import LAYER_KEY, SCORE_KEY, FeatureHit

TOLERANCE_DIVISOR = 2000.0
MIN_TOLERANCE = 1e-6
COORDINATE_DECIMALS = 6
MAX_PAGE_BYTES = 5 * 1024 * 1024
MAX_COARSENING_STEPS = 4
POINT_TYPES = ("Point", "MultiPoint")


def page_tolerance(hits: Sequence[FeatureHit]) -> float:
    """Return the simplification tolerance for the extent of *hits*, in degrees."""
    geometries = [hit.geometry for hit in hits]
    _, miny, _, maxy = shapely.total_bounds(geometries)
    width = _longitude_span(geometries)
    return max(max(width, maxy - miny) / TOLERANCE_DIVISOR, MIN_TOLERANCE)


def _longitude_span(geometries: Sequence[BaseGeometry]) -> float:
    """Return the narrower longitude span, reading across the antimeridian too."""
    bounds = shapely.bounds(geometries)
    west, east = bounds[:, 0], bounds[:, 2]
    direct = float(east.max() - west.min())
    if direct <= 180.0:
        return direct
    shifted_west = np.where(west < 0, west + 360.0, west)
    shifted_east = np.where(east < 0, east + 360.0, east)
    crossing = float(max(shifted_east.max(), shifted_west.max()) - shifted_west.min())
    return min(direct, crossing)


def compact_geometry(geometry: BaseGeometry, tolerance: float) -> BaseGeometry:
    """Simplify lines and polygons (topology kept) and round every coordinate.

    Rounding is skipped when it would make the simplified geometry invalid.
    """
    if geometry.geom_type not in POINT_TYPES:
        simplified = geometry.simplify(tolerance, preserve_topology=True)
        geometry = simplified if not simplified.is_empty else geometry
    rounded = shapely.transform(
        geometry, lambda coords: np.round(coords, COORDINATE_DECIMALS)
    )
    return rounded if rounded.is_valid or not geometry.is_valid else geometry


def to_feature(hit: FeatureHit, tolerance: float) -> Dict[str, Any]:
    """Return *hit* as a GeoJSON Feature with `_layer` (and `_score`) added."""
    properties = dict(hit.properties)
    properties[LAYER_KEY] = hit.layer
    if hit.score is not None:
        properties[SCORE_KEY] = hit.score
    return {
        "type": "Feature",
        "id": hit.id,
        "geometry": mapping(compact_geometry(hit.geometry, tolerance)),
        "properties": properties,
    }


def _size(feature: Dict[str, Any]) -> int:
    """Return the serialized size of *feature* in bytes."""
    return len(json.dumps(feature, separators=(",", ":")).encode()) + 1


def simplify_page(
    hits: Sequence[FeatureHit], budget: int = MAX_PAGE_BYTES
) -> Tuple[List[Dict[str, Any]], int]:
    """Return the page as GeoJSON features and how many were trimmed.

    The tolerance doubles (at most MAX_COARSENING_STEPS times) while the page
    exceeds *budget*; trailing features are then dropped until it fits. The
    first feature is always kept, so a page always makes progress: the next
    page must start `len(hits) - trimmed` rows further on.
    """
    if not hits:
        return [], 0
    tolerance = page_tolerance(hits)
    for _ in range(MAX_COARSENING_STEPS + 1):
        features = [to_feature(hit, tolerance) for hit in hits]
        sizes = [_size(feature) for feature in features]
        if sum(sizes) <= budget:
            return features, 0
        tolerance *= 2
    kept: List[Dict[str, Any]] = []
    total = 0
    for feature, size in zip(features, sizes):
        if kept and total + size > budget:
            break
        kept.append(feature)
        total += size
    return kept, len(features) - len(kept)
