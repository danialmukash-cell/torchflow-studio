import os

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    """Run the same API contract against FastAPI or an external server."""
    url = os.getenv("TORCHFLOW_TEST_API_URL")
    # A crash must show up as the HTTP 500 a browser would get.
    local = TestClient(app, raise_server_exceptions=False)
    with (httpx.Client(base_url=url) if url else local) as api:
        yield api
