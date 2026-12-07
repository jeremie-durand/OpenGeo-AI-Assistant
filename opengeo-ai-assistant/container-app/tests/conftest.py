"""Shared fixtures: env patching and LLM singleton reset.

STAC_API_URL is set before any app module is imported, because some modules
(services/stac_search.py, geoint/mobility_tools.py) read it at import time.
That keeps the tests independent of the STAC_API_URL in the developer's .env.
"""

import os
import sys
from pathlib import Path

import pytest

CONTAINER_APP = Path(__file__).parent.parent
if str(CONTAINER_APP) not in sys.path:
    sys.path.insert(0, str(CONTAINER_APP))

FAKE_ENV = {
    "LLM_PROVIDER": "openai",
    "LLM_API_KEY": "test-key-not-real",
    "LLM_MODEL": "gpt-4",
    "BACKEND_URL": "http://localhost:8000",
    "ENABLE_AUTH": "false",
    "RATE_LIMIT_LLM": "1000/minute",
    "RATE_LIMIT_SEARCH": "1000/minute",
    "STAC_API_URL": "http://localhost:8081",
    "VECTOR_SEARCH_ENABLED": "false",
}
UNSET_ENV = ("VECTOR_FEATURES_URL", "VECTOR_API_URL")
os.environ["STAC_API_URL"] = FAKE_ENV["STAC_API_URL"]


@pytest.fixture(autouse=True)
def patch_env(monkeypatch):
    for key, value in FAKE_ENV.items():
        monkeypatch.setenv(key, value)
    for key in UNSET_ENV:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def reset_llm_singleton():
    import llm_client as _lc

    _lc._global_client = None
    yield
    _lc._global_client = None


@pytest.fixture(autouse=True)
def offline_dashboard_catalog(monkeypatch):
    """Keep the startup catalog warm-up off the network; tests patch their own."""
    import aiohttp
    from services import dashboard_catalog

    async def offline():
        raise aiohttp.ClientConnectionError("network disabled in tests")

    monkeypatch.setattr(dashboard_catalog, "fetch_upstream_collections", offline)


@pytest.fixture(autouse=True)
def reset_vector_index():
    """Rebuild the vector search index from each test's environment."""
    from services.vector_search import index as vector_index
    from services.vector_search.embedders import reset_shared_embedders
    from services.vector_search.features import index as feature_index

    vector_index.reset_index()
    feature_index.reset_feature_index()
    reset_shared_embedders()
    yield
    vector_index.reset_index()
    feature_index.reset_feature_index()
    reset_shared_embedders()
