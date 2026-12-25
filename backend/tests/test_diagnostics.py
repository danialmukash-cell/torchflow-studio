"""Which problems validate_document reports, and on which node."""

import pytest

from app.schemas import GraphDocument
from app.validation import validate_document

from . import fixtures as fx


def _validate(raw: dict):
    return validate_document(GraphDocument(**raw))


@pytest.mark.parametrize(
    "node_index, key", [(0, "features"), (1, "out_features"), (-1, "classes")]
)
def test_sizes_are_capped_at_the_int32_maximum(node_index: int, key: str) -> None:
    doc = fx.mlp_document()
    doc["nodes"][node_index]["params"][key] = 2**31
    errors, _, _ = _validate(doc)
    assert [(e.code, e.nodeId) for e in errors] == [
        ("invalid_param", doc["nodes"][node_index]["id"])
    ]
    assert "must be <= 2147483647" in errors[0].message


def test_largest_size_is_accepted() -> None:
    doc = fx.identity_document()
    doc["nodes"][0]["params"]["features"] = 2**31 - 1
    doc["nodes"][1]["params"]["classes"] = 2**31 - 1
    errors, _, _ = _validate(doc)
    assert errors == []


def _two_linear_layers(first: int, second: int, bias: bool) -> dict:
    """1000 inputs → first → second."""
    doc = fx.mlp_document()
    doc["nodes"][0]["params"]["features"] = 1000
    doc["nodes"][1]["params"] = {"out_features": first, "bias": bias}
    doc["nodes"][3]["params"] = {"out_features": second, "bias": bias}
    doc["nodes"][4]["params"]["classes"] = second
    return doc


def test_model_at_the_parameter_limit_is_valid() -> None:
    # 1000 * 500_000 + 500_000 * 1000 = 1_000_000_000
    errors, _, _ = _validate(_two_linear_layers(500_000, 1000, bias=False))
    assert errors == []


@pytest.mark.parametrize(
    "first, second, bias, node_id",
    [
        (500_000, 1000, True, "l2"),  # only the bias terms exceed the limit
        (1_000_000, 1, True, "l1"),
        (1_000_000, 1_000_000, False, "l2"),
    ],
)
def test_model_over_the_parameter_limit_names_the_layer(
    first: int, second: int, bias: bool, node_id: str
) -> None:
    errors, _, node_errors = _validate(_two_linear_layers(first, second, bias))
    assert [(e.code, e.nodeId) for e in errors] == [("model_too_large", node_id)]
    assert f'"{node_id}"' in node_errors[node_id]
    assert "1,000,000,000" in node_errors[node_id]


def test_param_and_structure_problems_are_reported_together() -> None:
    doc = fx.invalid_no_output()
    doc["nodes"][1]["params"]["out_features"] = 0
    errors, shapes, node_errors = _validate(doc)
    assert {"invalid_param", "missing_output"} <= {e.code for e in errors}
    assert shapes == {}
    assert "l1" in node_errors


def test_every_node_of_a_detached_loop_is_marked() -> None:
    doc = fx.mlp_document()
    for node_id in ("a", "b"):
        doc["nodes"].append(
            {"id": node_id, "type": "relu", "position": {"x": 0, "y": 0}, "params": {}}
        )
    doc["edges"] += [
        {"id": "ab", "source": "a", "target": "b"},
        {"id": "ba", "source": "b", "target": "a"},
    ]
    errors, _, node_errors = _validate(doc)
    assert [(e.code, e.nodeId) for e in errors] == [
        ("disconnected_nodes", "a"),
        ("disconnected_nodes", "b"),
    ]
    assert set(node_errors) == {"a", "b"}
