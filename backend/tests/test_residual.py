"""Check the residual export against a hand-written module through the HTTP API."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from .fixtures import identity_document

client = TestClient(app)


def residual_document():
    doc = identity_document()
    position = {"x": 0, "y": 0}
    doc["nodes"].extend(
        [
            {"id": "sum", "type": "add", "position": position},
            {"id": "relu", "type": "relu", "position": position},
            {
                "id": "proj",
                "type": "linear",
                "params": {"out_features": 10},
                "position": position,
            },
        ]
    )
    pairs = [
        ("sum", "out"),
        ("relu", "sum"),
        ("in", "sum"),
        ("proj", "relu"),
        ("in", "proj"),
    ]
    doc["edges"] = [
        {"id": str(i), "source": a, "target": b} for i, (a, b) in enumerate(pairs)
    ]
    return doc


def test_residual_export_agrees_with_reference():
    torch = pytest.importorskip("torch")

    class Reference(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(10, 10)

        def forward(self, x):
            return x + torch.relu(self.proj(x))

    response = client.post("/api/generate", json={"document": residual_document()})
    assert response.status_code == 200
    export = response.json()
    assert export["valid"], export["errors"]
    scope = {}
    exec(export["code"], scope)
    model = scope[export["className"]]()
    reference = Reference()
    reference.proj.load_state_dict(model.layer_1.state_dict())
    rng = torch.Generator().manual_seed(19)
    for batch in (1, 4, 17):
        x = torch.randn(batch, 10, generator=rng, requires_grad=True)
        other = x.detach().clone().requires_grad_(True)
        actual, expected = model(x), reference(other)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, other.grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    "invalid", ["width", "one parent", "same parent", "three parents", "cycle"]
)
def test_invalid_merge(invalid):
    doc = residual_document()
    if invalid == "width":
        doc["nodes"][-1]["params"]["out_features"] = 1
    elif invalid == "one parent":
        doc["edges"].pop(2)
    elif invalid == "same parent":
        doc["edges"][2]["source"] = "relu"
    elif invalid == "three parents":
        doc["edges"].append({"id": "extra", "source": "proj", "target": "sum"})
    else:
        doc["edges"][-1]["source"] = "sum"
    result = client.post("/api/generate", json={"document": doc}).json()
    assert not result["valid"]
    assert result["code"] is None


def test_cycle_through_add_marks_a_node_of_the_loop():
    doc = residual_document()
    doc["edges"][-1]["source"] = "sum"
    result = client.post("/api/validate", json={"document": doc}).json()
    assert [error["code"] for error in result["errors"]] == ["cycle"]
    assert set(result["nodeErrors"]) <= {"sum", "relu", "proj"}
    assert result["nodeErrors"]
