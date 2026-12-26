"""The load-bearing Milestone 2 test.

Compiles the generated code, instantiates the model on CPU, runs a
forward pass, and asserts the output shape. This is the only place
generated code is executed — the server never executes it.

Skipped automatically if torch is not installed.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from . import fixtures as fx  # noqa: E402


def _build_and_load(client, document_dict: dict) -> type:
    """Run the editor's HTTP flow and load the returned Python module."""
    validation = client.post("/api/validate", json={"document": document_dict})
    assert validation.status_code == 200, validation.text
    assert validation.json()["valid"], validation.text

    response = client.post(
        "/api/generate", json={"document": document_dict, "className": "ModelUnderTest"}
    )
    assert response.status_code == 200, response.text
    generated = response.json()
    assert generated["valid"], generated["errors"]
    assert generated["className"] == "ModelUnderTest"
    assert isinstance(generated["code"], str)
    namespace: dict[str, object] = {}
    exec(compile(generated["code"], "<generated>", "exec"), namespace)  # noqa: S102 — test only
    return namespace["ModelUnderTest"]  # type: ignore[return-value]


def _forward_shape(client, document_dict: dict, input_shape: tuple[int, ...]) -> torch.Size:
    torch.manual_seed(0)
    model_cls = _build_and_load(client, document_dict)
    model = model_cls()
    model.eval()
    x = torch.randn(*input_shape)
    with torch.no_grad():
        y = model(x)
    return y.shape


def test_mlp_forward_pass_matches_declared_output(client) -> None:
    document = fx.mlp_document()
    document["nodes"].reverse()  # follow edge order rather than array order
    document["edges"].reverse()
    output = _forward_shape(client, document, (4, 784))
    assert output == (4, 10)


def test_binary_forward_pass(client) -> None:
    output = _forward_shape(client, fx.binary_document(), (8, 20))
    assert output == (8, 1)


def test_identity_forward_pass(client) -> None:
    output = _forward_shape(client, fx.identity_document(), (3, 10))
    assert output == (3, 10)


def test_flatten_forward_pass(client) -> None:
    output = _forward_shape(client, fx.flatten_document(), (2, 784))
    assert output == (2, 784)


def test_dropout_forward_pass_in_eval_mode(client) -> None:
    """In eval() mode, dropout is disabled, so output must be deterministic."""
    torch.manual_seed(0)
    model_cls = _build_and_load(client, fx.dropout_document())
    model = model_cls().eval()
    x = torch.randn(2, 32)
    with torch.no_grad():
        y1 = model(x)
        y2 = model(x)
    assert torch.equal(y1, y2)
    assert y1.shape == (2, 4)


def test_generated_model_has_correct_linear_in_features(client) -> None:
    """Indirectly verified via the forward pass, but assert the parameter
    shapes too — this is what a bad in_features inference would break."""
    model_cls = _build_and_load(client, fx.mlp_document())
    model = model_cls()
    first_linear = model.layer_1  # type: ignore[attr-defined]
    assert isinstance(first_linear, torch.nn.Linear)
    assert first_linear.in_features == 784
    assert first_linear.out_features == 128


@pytest.mark.parametrize(
    "document",
    [pytest.param(doc, id=key) for key, doc in fx.shared_json("example-graphs.json").items()],
)
def test_bundled_example_forward_pass(client, document: dict) -> None:
    params = {node["type"]: node["params"] for node in document["nodes"]}
    output = _forward_shape(client, document, (2, params["input"]["features"]))
    assert output == (2, params["output"]["classes"])
