import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    os.environ["STEMLINE_DATA"] = str(tmp_path_factory.mktemp("stemline-test-data"))
    import server.app as module
    return module


@pytest.fixture
def client(server):
    with TestClient(server.app) as client:
        yield client


@pytest.fixture
def connected(client, server):
    response = client.post("/api/session", json={"key": server.ACCESS_KEY})
    assert response.status_code == 200
    return client
