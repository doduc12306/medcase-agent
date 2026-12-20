from __future__ import annotations

import os
import pytest

from backend.config import get_settings


@pytest.fixture(autouse=True, scope="session")
def _force_mock_runtime_for_unit_tests() -> None:
    """
    Ensure deterministic unit tests always run in `mock` mode (~3s),
    even when executed on Colab/GPU machines whose `.env` sets RUNTIME_MODE=colab.
    """
    prev = os.environ.get("RUNTIME_MODE")
    os.environ["RUNTIME_MODE"] = "mock"
    get_settings.cache_clear()
    yield
    if prev is None:
        os.environ.pop("RUNTIME_MODE", None)
    else:
        os.environ["RUNTIME_MODE"] = prev
    get_settings.cache_clear()
