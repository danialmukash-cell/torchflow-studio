"""How the API refuses requests it cannot serve."""

import json
import os
import re

import pytest

from app.schemas import GraphNode

from . import fixtures as fx

LONE_SURROGATE = "\ud83d"


def _post(client, document: dict, path: str = "/api/validate", **extra):
    # json.dumps writes NaN and lone surrogates; httpx refuses to.
    return client.post(
        path,
        content=json.dumps({"document": document, **extra}),
        headers={"Content-Type": "application/json"},
    )


def _assert_refused(response, *location: str | int) -> None:
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    if isinstance(detail, str):  # the Rust server names the field in its text
        assert os.getenv("TORCHFLOW_TEST_API_URL"), "FastAPI must answer with a list"
        path = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in location)
        # `.?` stands for an object key it could not read.
        assert re.search(rf"{re.escape(path[1:])}(\.\?)?: ", detail), detail
    else:
        [error] = detail
        assert error["loc"] == ["body", *location]
        assert "input" not in error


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
def test_cors_accepts_vite_dev_and_preview_origins(client, host: str, port: int) -> None:
    origin = f"http://{host}:{port}"
    response = client.options(
        "/api/generate",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_integer_too_large_for_a_float_is_an_invalid_param(client) -> None:
    doc = fx.dropout_document()
    doc["nodes"][2]["params"]["p"] = 10**400
    response = _post(client, doc)
    assert response.status_code == 200
    assert "must be a finite number" in response.json()["nodeErrors"]["d1"]


@pytest.mark.parametrize("version", [float("nan"), True, "1"])
def test_schema_version_must_be_the_integer_1(client, version: object) -> None:
    doc = fx.mlp_document()
    doc["schemaVersion"] = version
    _assert_refused(_post(client, doc), "document", "schemaVersion")


@pytest.mark.parametrize(
    "collection, field", [("nodes", "id"), ("nodes", "type"), ("edges", "id"),
                          ("edges", "source"), ("edges", "target")]
)
def test_text_that_utf8_cannot_encode_returns_422(client, collection: str, field: str) -> None:
    doc = fx.mlp_document()
    doc[collection][0][field] = LONE_SURROGATE
    _assert_refused(_post(client, doc), "document", collection, 0, field)


def test_param_value_that_utf8_cannot_encode_is_an_invalid_param(client) -> None:
    doc = fx.mlp_document()
    doc["nodes"][0]["params"]["features"] = LONE_SURROGATE
    response = _post(client, doc)
    assert response.status_code == 200
    assert "must be an integer, got str" in response.json()["nodeErrors"]["in"]


@pytest.mark.parametrize(
    "location, value",
    [
        (("nodes", 0, "position"), [0, 0]),
        (("nodes", 0, "type"), {"input": None}),
        (("nodes", 0), ["in", "input", {"x": 0, "y": 0}, {"features": 784}]),
        (("edges", 0), ["e1", "in", "l1"]),
    ],
)
def test_lists_do_not_stand_in_for_objects(client, location: tuple, value: object) -> None:
    doc = fx.mlp_document()
    *parents, last = location
    target = doc
    for key in parents:
        target = target[key]
    target[last] = value
    _assert_refused(_post(client, doc), "document", *location)


@pytest.mark.parametrize(
    "collection, field", [("nodes", "id"), ("edges", "id"), ("edges", "source"), ("edges", "target")]
)
def test_empty_ids_return_422(client, collection: str, field: str) -> None:
    doc = fx.mlp_document()
    doc[collection][0][field] = ""
    assert _post(client, doc).status_code == 422


def test_request_and_document_must_be_objects(client) -> None:
    doc = fx.mlp_document()
    for path in ("/api/validate", "/api/generate"):
        _assert_refused(_post(client, list(doc.values()), path), "document")
    assert client.post("/api/validate", json=[doc]).status_code == 422
    assert client.post("/api/generate", json=[doc, "Net"]).status_code == 422


def test_param_name_that_utf8_cannot_encode_returns_422(client) -> None:
    doc = fx.mlp_document()
    doc["nodes"][0]["params"][LONE_SURROGATE] = 1
    _assert_refused(_post(client, doc), "document", "nodes", 0, "params")


def test_class_name_that_utf8_cannot_encode_returns_422(client) -> None:
    response = _post(client, fx.mlp_document(), "/api/generate", className=LONE_SURROGATE)
    _assert_refused(response, "className")


@pytest.mark.parametrize("name", ["nn", "\uff4e\uff4e", "torch", "super", "__debug__"])
def test_class_name_that_breaks_the_module_is_rejected(client, name: str) -> None:
    body = _post(client, fx.mlp_document(), "/api/generate", className=name).json()
    assert body["valid"] is False
    assert body["code"] is None
    assert body["errors"][0]["code"] == "codegen_error"


def test_largest_accepted_graph_generates_without_comparing_nodes(client, monkeypatch) -> None:
    def compare(self, other):
        raise AssertionError("comparing nodes makes generation quadratic")

    monkeypatch.setattr(GraphNode, "__eq__", compare)
    response = _post(client, _relu_chain(998), "/api/generate")
    assert response.status_code == 200
    assert "x = self.layer_998(x)" in response.json()["code"]


def test_too_many_nodes_return_422(client) -> None:
    _assert_refused(_post(client, _relu_chain(999)), "document", "nodes")


def test_too_many_edges_return_422(client) -> None:
    doc = fx.identity_document()
    doc["edges"] = [
        {"id": f"e{i}", "source": "in", "target": "out"} for i in range(2000)
    ]
    assert _post(client, doc).status_code == 200
    doc["edges"].append({"id": "extra", "source": "in", "target": "out"})
    _assert_refused(_post(client, doc), "document", "edges")
