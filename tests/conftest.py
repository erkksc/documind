import os

os.environ["ENVIRONMENT"] = "development"
os.environ["JWT_SECRET"] = "documind-test-signing-secret-not-for-deployment"
os.environ["GOOGLE_API_KEY"] = ""

import pytest  # noqa: E402

from documind.config import get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_settings():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
