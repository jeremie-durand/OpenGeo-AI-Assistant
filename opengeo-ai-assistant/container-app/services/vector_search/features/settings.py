"""Feature search configuration: where features live and how pages are capped."""

import logging
import os
from dataclasses import dataclass, field
from typing import Mapping, Optional

from ..settings import (
    BACKEND_HTTP,
    BACKEND_MONGODB,
    BACKEND_POSTGRES,
    DEFAULT_TIMEOUT_SECONDS,
    MODE_EXTERNAL,
    VectorSearchSettings,
    mask_url,
)

DEFAULT_FEATURE_COLLECTION = "opengeo_search_features"
DEFAULT_FEATURE_MONGO_INDEX = "opengeo_feature_index"
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
DEFAULT_MAX_RESULTS = 500
MONGODB_MAX_RESULTS = 999
SHARED_BACKENDS = (BACKEND_POSTGRES, BACKEND_MONGODB, BACKEND_HTTP)
logger = logging.getLogger(__name__)
FEATURE_ENV_KEYS = frozenset(
    {
        "VECTOR_FEATURES_URL",
        "VECTOR_FEATURES_COLLECTION",
        "VECTOR_FEATURES_MONGO_INDEX",
        "FEATURE_SEARCH_PAGE_SIZE",
        "FEATURE_SEARCH_MAX_RESULTS",
        "VECTOR_API_URL",
    }
)


@dataclass(frozen=True)
class FeatureSettings:
    """Resolved feature search settings.

    `store` describes the semantic feature store (None when there is none),
    always read-only. `ogc_url` enables structured search when non-empty.
    """

    store: Optional[VectorSearchSettings] = field(default=None, repr=False)
    page_size: int = DEFAULT_PAGE_SIZE
    max_results: int = DEFAULT_MAX_RESULTS
    ogc_url: str = field(default="", repr=False)
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    @property
    def semantic_configured(self) -> bool:
        """Return True when a feature store is configured and vector search is on."""
        return self.store is not None and self.store.enabled

    @property
    def structured_configured(self) -> bool:
        """Return True when an OGC API Features server is configured."""
        return bool(self.ogc_url)

    @property
    def display_url(self) -> Optional[str]:
        """Return the feature store URL with credentials masked."""
        return self.store.display_url if self.store else None

    @property
    def display_ogc_url(self) -> Optional[str]:
        """Return the OGC API Features URL with credentials masked."""
        return mask_url(self.ogc_url) if self.ogc_url else None

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "FeatureSettings":
        """Build settings from *env* (defaults to os.environ); never raises."""
        source = os.environ if env is None else env
        max_results = _positive_int(
            source, "FEATURE_SEARCH_MAX_RESULTS", DEFAULT_MAX_RESULTS
        )
        page_size = _positive_int(source, "FEATURE_SEARCH_PAGE_SIZE", DEFAULT_PAGE_SIZE)
        store = _store_settings(source)
        max_results = _backend_cap(store, max_results)
        return cls(
            store=store,
            page_size=min(page_size, MAX_PAGE_SIZE, max_results),
            max_results=max_results,
            ogc_url=_get(source, "VECTOR_API_URL").rstrip("/"),
            timeout_seconds=VectorSearchSettings.from_env(source).timeout_seconds,
        )


def _backend_cap(store: Optional[VectorSearchSettings], max_results: int) -> int:
    """Lower *max_results* to what the feature backend can page through.

    MongoDB re-ranks at most 999 rows (its `numCandidates` limit), so deeper
    pages could never be served there.
    """
    if store is None or store.backend != BACKEND_MONGODB:
        return max_results
    if max_results > MONGODB_MAX_RESULTS:
        logger.warning(
            f"[FS] FEATURE_SEARCH_MAX_RESULTS={max_results} lowered to "
            f"{MONGODB_MAX_RESULTS} for MongoDB."
        )
        return MONGODB_MAX_RESULTS
    return max_results


def _get(env: Mapping[str, str], key: str) -> str:
    """Return a stripped environment value, or an empty string."""
    return (env.get(key) or "").strip()


def _positive_int(env: Mapping[str, str], key: str, default: int) -> int:
    """Return a positive integer setting, or *default* when unset or invalid."""
    try:
        value = int(_get(env, key))
    except ValueError:
        return default
    return value if value > 0 else default


def _store_settings(env: Mapping[str, str]) -> Optional[VectorSearchSettings]:
    """Resolve the feature store through the collection settings parser.

    VECTOR_FEATURES_URL wins; otherwise VECTOR_SEARCH_URL is shared only when
    it selects PostgreSQL, MongoDB or the HTTP retriever. The store is always
    read-only (external mode).
    """
    features_url = _get(env, "VECTOR_FEATURES_URL")
    if not features_url:
        if VectorSearchSettings.from_env(env).backend not in SHARED_BACKENDS:
            return None
    feature_env = dict(env)
    if features_url:
        feature_env["VECTOR_SEARCH_URL"] = features_url
    feature_env["VECTOR_SEARCH_MODE"] = MODE_EXTERNAL
    feature_env["VECTOR_SEARCH_COLLECTION"] = (
        _get(env, "VECTOR_FEATURES_COLLECTION") or DEFAULT_FEATURE_COLLECTION
    )
    feature_env["VECTOR_SEARCH_MONGO_INDEX"] = (
        _get(env, "VECTOR_FEATURES_MONGO_INDEX") or DEFAULT_FEATURE_MONGO_INDEX
    )
    store = VectorSearchSettings.from_env(feature_env)
    if store.error and features_url:
        return _renamed_error(store)
    return store


def _renamed_error(store: VectorSearchSettings) -> VectorSearchSettings:
    """Name VECTOR_FEATURES_URL instead of VECTOR_SEARCH_URL in the reason."""
    values = {name: getattr(store, name) for name in store.__dataclass_fields__}
    values["error"] = str(store.error).replace(
        "VECTOR_SEARCH_URL", "VECTOR_FEATURES_URL"
    )
    return VectorSearchSettings(**values)
