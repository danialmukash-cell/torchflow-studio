"""How the API refuses requests it cannot serve."""

import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import GraphNode

from . import fixtures as fx

# A crash must show up as the HTTP 500 a browser would get.
client = TestClient(app, raise_server_exceptions=False)

LONE_SURROGATE = "\ud83d"


def _post(document: dict, path: str = "/api/validate", **extra):
    # json.dumps writes NaN and lone surrogates; httpx refuses to.
    return client.post(
        path,
        content=json.dumps({"document": document, **extra}),
        headers={"Content-Type": "application/json"},
    )


def _relu_chain(layers: int) -> dict:
    doc = fx.identity_document()
    ids = ["in", *(f"r{i}" for i in range(layers)), "out"]
    doc["nodes"][1:1] = [
        {"id": node_id, "type": "relu", "position": {"x": 0, "y": 0}, "params": {}}
        for node_id in ids[1:-1]
    ]
    doc["edges"] = [
        {"id": f"e{i}", "source": source, "target": target}
        for i, (source, target) in enumerate(zip(ids, ids[1:]))
    ]
    return doc


@pytest.mark.parametrize("port", [5173, 4173])
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_cors_accepts_vite_dev_and_preview_origins(host: str, port: int) -> None:
    origin = f"http://{host}:{port}"
    response = client.options(
        "/api/generate",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_integer_too_large_for_a_float_is_an_invalid_param() -> None:
    doc = fx.dropout_document()
    doc["nodes"][2]["params"]["p"] = 10**400
    response = _post(doc)
    assert response.status_code == 200
    assert "must be a finite number" in response.json()["nodeErrors"]["d1"]


@pytest.mark.parametrize("version", [float("nan"), True, "1"])
def test_schema_version_must_be_the_integer_1(version: object) -> None:
    doc = fx.mlp_document()
    doc["schemaVersion"] = version
    response = _post(doc)
    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", "document", "schemaVersion"]
    assert "input" not in error


@pytest.mark.parametrize(
    "collection, field", [("nodes", "id"), ("nodes", "type"), ("edges", "id"),
                          ("edges", "source"), ("edges", "target")]
)
def test_text_that_utf8_cannot_encode_returns_422(collection: str, field: str) -> None:
    doc = fx.mlp_document()
    doc[collection][0][field] = LONE_SURROGATE
    response = _post(doc)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][2:] == [collection, 0, field]


def test_param_name_that_utf8_cannot_encode_returns_422() -> None:
    doc = fx.mlp_document()
    doc["nodes"][0]["params"][LONE_SURROGATE] = 1
    response = _post(doc)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][2:] == ["nodes", 0, "params"]


def test_class_name_that_utf8_cannot_encode_returns_422() -> None:
    response = _post(fx.mlp_document(), "/api/generate", className=LONE_SURROGATE)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "className"]


@pytest.mark.parametrize("name", ["\uff4e\uff4e", "super", "__debug__"])
def test_class_name_that_breaks_the_module_is_rejected(name: str) -> None:
    body = _post(fx.mlp_document(), "/api/generate", className=name).json()
    assert body["valid"] is False
    assert body["code"] is None
    assert body["errors"][0]["code"] == "codegen_error"


def test_largest_accepted_graph_generates_without_comparing_nodes(monkeypatch) -> None:
    def compare(self, other):
        raise AssertionError("comparing nodes makes generation quadratic")

    monkeypatch.setattr(GraphNode, "__eq__", compare)
    response = _post(_relu_chain(998), "/api/generate")
    assert response.status_code == 200
    assert "x = self.layer_998(x)" in response.json()["code"]


def test_too_many_nodes_return_422() -> None:
    response = _post(_relu_chain(999))
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "document", "nodes"]


def test_too_many_edges_return_422() -> None:
    doc = fx.identity_document()
    doc["edges"] = [
        {"id": f"e{i}", "source": "in", "target": "out"} for i in range(2000)
    ]
    assert _post(doc).status_code == 200
    doc["edges"].append({"id": "extra", "source": "in", "target": "out"})
    response = _post(doc)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "document", "edges"]
