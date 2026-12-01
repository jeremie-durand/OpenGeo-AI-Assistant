"""FeatureIndex: status, layer lists and searches of the integrator's features."""

import asyncio
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ..backends.base import (
    BackendNotReadyError,
    BackendUnavailableError,
    FeatureBackend,
    FeatureQuery,
)
from ..embedders import Embedder, shared_embedder
from ..settings import mask_url
from .contract import FeatureHits, FeatureLayer
from .ogc import OgcFeaturesClient
from .settings import FeatureSettings

logger = logging.getLogger(__name__)

STATUS_DISABLED = "disabled"
STATUS_BUILDING = "building"
STATUS_READY = "ready"
STATUS_DEGRADED = "degraded"
CHECK_INTERVAL_SECONDS = 5 * 60
URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s'\"<>]+")

OgcLayerSource = Callable[[], Awaitable[List[FeatureLayer]]]


class FeatureIndex:
    """Tracks whether semantic and structured feature search can serve."""

    def __init__(
        self,
        settings: FeatureSettings,
        backend: Optional[FeatureBackend] = None,
        embedder: Optional[Embedder] = None,
        ogc_layers: Optional[OgcLayerSource] = None,
        ogc: Optional[OgcFeaturesClient] = None,
    ) -> None:
        self.settings = settings
        self.ogc = ogc
        if self.ogc is None and settings.structured_configured:
            self.ogc = OgcFeaturesClient(settings.ogc_url, settings.timeout_seconds)
        if ogc_layers is None and self.ogc is not None:
            ogc_layers = self.ogc.collections
        self.status = (
            STATUS_BUILDING if settings.semantic_configured else STATUS_DISABLED
        )
        self.reason: Optional[str] = None
        self.semantic_layers: List[FeatureLayer] = []
        self.structured_layers: List[FeatureLayer] = []
        self.structured_available = False
        self.structured_reason: Optional[str] = None
        self._backend = backend
        self._embedder = embedder
        self._ogc_layers = ogc_layers

    @property
    def semantic_ready(self) -> bool:
        """Return True when semantic feature searches may be served."""
        return self.status == STATUS_READY

    @property
    def available(self) -> bool:
        """Return True when at least one search method can serve."""
        return self.semantic_ready or self.structured_available

    @property
    def layers(self) -> List[FeatureLayer]:
        """Return every searchable layer, semantic first."""
        semantic = self.semantic_layers if self.semantic_ready else []
        structured = self.structured_layers if self.structured_available else []
        return [*semantic, *structured]

    def describe(self) -> Dict[str, Any]:
        """Return the health-check view of feature search (credentials masked)."""
        info: Dict[str, Any] = {
            "status": self.status,
            "structured_available": self.structured_available,
            "layers": [layer.layer for layer in self.layers],
        }
        if self.settings.store is not None:
            info["backend"] = self.settings.store.backend
            info["url"] = self.settings.display_url
        if self.settings.structured_configured:
            info["ogc_url"] = self.settings.display_ogc_url
        if self.reason and self.status != STATUS_READY:
            info["reason"] = scrub_urls(self.reason)
        if self.structured_reason and not self.structured_available:
            info["structured_reason"] = scrub_urls(self.structured_reason)
        return info

    def _ensure_components(self) -> None:
        """Create the read-only backend and the shared embedder on first use."""
        store = self.settings.store
        if store is None:
            return
        if self._backend is None:
            from ..index import create_backend

            self._backend = create_backend(store)
        if self._embedder is None:
            self._embedder = shared_embedder(store)

    async def check(self) -> None:
        """Re-check both methods and refresh their layer lists; never raises."""
        await self._check_semantic()
        await self._check_structured()

    async def _check_semantic(self) -> None:
        """Validate the feature store and read its layers."""
        store = self.settings.store
        if not self.settings.semantic_configured or store is None:
            self._set_status(STATUS_DISABLED)
            return
        if store.error:
            self._set_status(STATUS_DEGRADED, store.error)
            return
        try:
            self._ensure_components()
            dimension = await self._embedder.dimension() if self._embedder else None
            await self._backend.check_features(dimension)
            self.semantic_layers = await self._backend.feature_layers()
        except BackendNotReadyError as exc:
            self._set_status(STATUS_BUILDING, str(exc))
            return
        except Exception as exc:
            logger.warning(f"[FS] feature store check failed: {_reason(exc)}")
            self._set_status(STATUS_DEGRADED, _reason(exc))
            return
        self._set_status(STATUS_READY)

    async def _check_structured(self) -> None:
        """Discover the OGC API Features collections, when configured."""
        if not self.settings.structured_configured or self._ogc_layers is None:
            self.structured_available = False
            return
        try:
            self.structured_layers = await self._ogc_layers()
        except Exception as exc:
            logger.warning(f"[FS] OGC API Features check failed: {_reason(exc)}")
            self.structured_available = False
            self.structured_reason = _reason(exc)
            return
        self.structured_available = True
        self.structured_reason = None

    def _set_status(self, status: str, reason: Optional[str] = None) -> None:
        """Move the semantic side to *status*, logging transitions."""
        if status != self.status or reason != self.reason:
            suffix = f": {reason}" if reason else ""
            logger.info(f"[FS] semantic feature search {status}{suffix}")
        self.status = status
        self.reason = reason

    @property
    def _can_change(self) -> bool:
        """Return True while a periodic check can still change anything."""
        store = self.settings.store
        semantic = self.settings.semantic_configured and not (store and store.error)
        structured = self.settings.structured_configured and bool(self._ogc_layers)
        return semantic or structured

    async def run(self) -> None:
        """Check now, then every 5 minutes while a check can change anything."""
        await self.check()
        while self._can_change:
            await asyncio.sleep(CHECK_INTERVAL_SECONDS)
            await self.check()

    async def search(self, query: FeatureQuery) -> FeatureHits:
        """Embed the text when needed and search, bounded by the timeout.

        Query-time failures never change the status; the periodic check does.
        """
        if not self.semantic_ready or self.settings.store is None:
            raise BackendUnavailableError(self.unavailable_message())
        self._ensure_components()
        try:
            return await asyncio.wait_for(
                self._search(query), timeout=self.settings.store.timeout_seconds
            )
        except asyncio.TimeoutError:
            raise BackendUnavailableError("Feature search timed out.") from None

    async def _search(self, query: FeatureQuery) -> FeatureHits:
        """Unbounded search body."""
        if self._embedder is not None:
            vector = await self._embedder.embed_query(query.text)
            query = FeatureQuery(**{**query.__dict__, "vector": vector})
        return await self._backend.search_features(query)

    def unavailable_message(self) -> str:
        """Return why semantic feature searches are not served right now."""
        if self.status == STATUS_DISABLED:
            return "Semantic feature search is not configured."
        if self.status == STATUS_BUILDING:
            return "The feature search index is not ready yet."
        reason = scrub_urls(self.reason) if self.reason else "unknown reason"
        return f"Feature search is degraded: {reason}"


def scrub_urls(text: str) -> str:
    """Mask credentials and query values of every URL quoted in *text*.

    Only URL-shaped secrets are covered: a key=value DSN quoted in an error,
    or a password with an unencoded `/`, is not recognised.
    """
    return URL_RE.sub(lambda match: mask_url(match.group(0)), text)


def _reason(exc: BaseException) -> str:
    """Return a readable reason for *exc*."""
    return str(exc) or exc.__class__.__name__


_index: Optional[FeatureIndex] = None


def get_feature_index() -> FeatureIndex:
    """Return the process-wide feature index, created from the environment once."""
    global _index
    if _index is None:
        _index = FeatureIndex(FeatureSettings.from_env())
    return _index


def reset_feature_index() -> None:
    """Drop the process-wide feature index (used by tests)."""
    global _index
    _index = None
