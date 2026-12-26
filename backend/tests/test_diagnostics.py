"""Which problems the API reports, and on which node."""

import pytest

from . import fixtures as fx


def _validate(client, document: dict) -> tuple[list[tuple[str, str | None]], dict]:
    """Return the (code, nodeId) pairs and the whole response."""
    response = client.post("/api/validate", json={"document": document})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["valid"] is not bool(body["errors"])
    first_messages: dict[str, str] = {}
    for error in body["errors"]:
        if error["nodeId"]:
            first_messages.setdefault(error["nodeId"], error["message"])
    assert body["nodeErrors"] == first_messages
    return [(error["code"], error["nodeId"]) for error in body["errors"]], body


def _changed_mlp(nodes: tuple = (), edges: tuple = (), without: tuple = ()) -> dict:
    """in → l1 → r1 → l2 → out with extra (id, type) nodes and (id, source, target) edges."""
    doc = fx.mlp_document()
    doc["nodes"] = [node for node in doc["nodes"] if node["id"] not in without] + [
        {"id": node_id, "type": kind, "position": {"x": 0, "y": 0}} for node_id, kind in nodes
    ]
    doc["edges"] = [edge for edge in doc["edges"] if edge["id"] not in without] + [
        {"id": edge_id, "source": source, "target": target} for edge_id, source, target in edges
    ]
    return doc


SINGLE_PATH = "Milestone 1/2 support sequential single-path graphs only."


@pytest.mark.parametrize(
    "document, expected",
    [
        ({"schemaVersion": 1}, [("empty_graph", None, "Graph has no nodes.")]),
        (
            _changed_mlp(nodes=(("r1", "relu"),)),
            [("duplicate_node_id", "r1", 'Duplicate node id "r1".')],
        ),
        (
            _changed_mlp(edges=(("e1", "l2", "out"),)),
            [("duplicate_edge_id", "e1", 'Duplicate edge id "e1".')],
        ),
        (
            _changed_mlp(edges=(("x", "r1", "r1"),)),
            [("self_loop", "x", 'Edge "x" connects node "r1" to itself.')],
        ),
        (
            _changed_mlp(edges=(("x", "ghost", "out"), ("y", "in", "ghost"))),
            [
                ("dangling_edge", "x", 'Edge "x" points from nonexistent node "ghost".'),
                ("dangling_edge", "y", 'Edge "y" points to nonexistent node "ghost".'),
            ],
        ),
        (
            _changed_mlp(without=("in", "out", "e1", "e4")),
            [
                ("missing_input", None, "Graph must contain exactly one Input node."),
                ("missing_output", None, "Graph must contain exactly one Output node."),
            ],
        ),
        (
            _changed_mlp(nodes=(("in2", "input"), ("out2", "output"), ("out3", "output"))),
            [
                ("multiple_inputs", None, "Graph has 2 Input nodes; exactly one is required."),
                ("multiple_outputs", None, "Graph has 3 Output nodes; exactly one is required."),
            ],
        ),
        (
            _changed_mlp(edges=(("x", "out", "in"),)),
            [
                (
                    "invalid_connection",
                    "in",
                    'Node "in" (input) cannot have incoming connections, but has 1.',
                ),
                (
                    "invalid_connection",
                    "out",
                    'Node "out" (output) cannot have outgoing connections, but has 1.',
                ),
            ],
        ),
        (
            _changed_mlp(edges=(("x", "l1", "l2"),)),
            [
                ("branching", "l1", f'Node "l1" has 2 outgoing edges. {SINGLE_PATH}'),
                ("branching", "l2", f'Node "l2" has 2 incoming edges. {SINGLE_PATH}'),
            ],
        ),
        (
            _changed_mlp(without=("e4",)),
            [
                (
                    "broken_chain",
                    "l2",
                    'Node "l2" (linear) has no outgoing edge but is not the Output node.',
                )
            ],
        ),
        (
            fx.invalid_disconnected_node(),
            [
                (
                    "disconnected_nodes",
                    "orphan",
                    'Node "orphan" (relu) is not reachable from the Input node.',
                )
            ],
        ),
        (
            fx.invalid_output_size_mismatch(),
            [
                (
                    "shape_error",
                    "out",
                    'Node "out" (output): Output declares 5 classes but the incoming shape is '
                    "[10]. Make the previous Linear layer's out_features equal to 5, or change "
                    "this Output node's classes to 10.",
                )
            ],
        ),
    ],
)
def test_structure_problems_are_described(
    client, document: dict, expected: list[tuple[str, str | None, str]]
) -> None:
    _, body = _validate(client, document)
    issues = [
        (error["code"], error["nodeId"] or error["edgeId"], error["message"])
        for error in body["errors"]
    ]
    assert issues == expected


@pytest.mark.parametrize(
    "node_index, key", [(0, "features"), (1, "out_features"), (-1, "classes")]
)
@pytest.mark.parametrize(
    "size, problem",
    [
        (0, "must be >= 1"),
        (-(10**30), "must be >= 1"),
        (2**31, "must be <= 2147483647"),
        (10**30, "must be <= 2147483647"),  # too large for a 64-bit integer
    ],
)
def test_sizes_outside_the_int32_range_are_invalid(
    client, node_index: int, key: str, size: int, problem: str
) -> None:
    doc = fx.mlp_document()
    node_id = doc["nodes"][node_index]["id"]
    doc["nodes"][node_index]["params"][key] = size
    errors, body = _validate(client, doc)
    assert errors == [("invalid_param", node_id)]
    assert problem in body["nodeErrors"][node_id]


@pytest.mark.parametrize(
    "node_id, key, value, problem",
    [
        ("l1", "out_features", 16.0, "must be an integer, got float"),
        ("l1", "out_features", 1e30, "must be an integer, got float"),
        ("l1", "out_features", "16", "must be an integer, got str"),
        ("l1", "out_features", True, "must be an integer, got bool"),
        ("l1", "out_features", None, "must be an integer, got NoneType"),
        ("l1", "out_features", [16], "must be an integer, got list"),
        # serde_json's own mark for a number
        ("l1", "out_features", {"$serde_json::private::Number": "16"}, "must be an integer, got dict"),
        ("l1", "bias", "no", "must be a boolean, got str"),
        ("l1", "bias", 1, "must be a boolean, got int"),
        ("d1", "p", "0.25", "must be a number, got str"),
        ("d1", "p", False, "must be a number, got bool"),
        ("d1", "p", -0.01, "must be >= 0.0"),
        ("d1", "p", 1, "must be <= 0.99"),
    ],
)
def test_param_of_the_wrong_kind_is_invalid(
    client, node_id: str, key: str, value: object, problem: str
) -> None:
    doc = fx.dropout_document()
    next(node for node in doc["nodes"] if node["id"] == node_id)["params"][key] = value
    errors, body = _validate(client, doc)
    assert errors == [("invalid_param", node_id)]
    assert f'"{key}" {problem}.' in body["nodeErrors"][node_id]


def test_largest_size_is_accepted(client) -> None:
    doc = fx.identity_document()
    doc["nodes"][0]["params"]["features"] = 2**31 - 1
    doc["nodes"][1]["params"]["classes"] = 2**31 - 1
    errors, _ = _validate(client, doc)
    assert errors == []


def _two_linear_layers(first: int, second: int, bias: bool) -> dict:
    """1000 inputs → first → second."""
    doc = fx.mlp_document()
    doc["nodes"][0]["params"]["features"] = 1000
    doc["nodes"][1]["params"] = {"out_features": first, "bias": bias}
    doc["nodes"][3]["params"] = {"out_features": second, "bias": bias}
    doc["nodes"][4]["params"]["classes"] = second
    return doc


def test_model_at_the_parameter_limit_is_valid(client) -> None:
    # 1000 * 500_000 + 500_000 * 1000 = 1_000_000_000
    errors, _ = _validate(client, _two_linear_layers(500_000, 1000, bias=False))
    assert errors == []


@pytest.mark.parametrize(
    "first, second, bias, node_id, total",
    [
        (500_000, 1000, True, "l2", "1,000,501,000"),  # only the bias terms exceed it
        (1_000_000, 1, True, "l1", "1,001,000,000"),
        (1_000_000, 1_000_000, False, "l2", "1,001,000,000,000"),
        (2**31 - 1, 2**31 - 1, True, "l1", "2,149,631,130,647"),
    ],
)
def test_model_over_the_parameter_limit_names_the_layer(
    client, first: int, second: int, bias: bool, node_id: str, total: str
) -> None:
    errors, body = _validate(client, _two_linear_layers(first, second, bias))
    assert errors == [("model_too_large", node_id)]
    message = body["nodeErrors"][node_id]
    assert f'"{node_id}"' in message
    assert f"{total} parameters; the limit is 1,000,000,000." in message
    assert set(body["shapes"]) == {"in", "l1", "r1", "l2", "out"}


def test_wrong_output_size_does_not_hide_an_oversized_model(client) -> None:
    doc = _two_linear_layers(1_000_000, 1, bias=True)
    doc["nodes"][4]["params"]["classes"] = 2
    errors, body = _validate(client, doc)
    assert errors == [("shape_error", "out"), ("model_too_large", "l1")]
    assert set(body["shapes"]) == {"in", "l1", "r1", "l2"}


def test_param_and_structure_problems_are_reported_together(client) -> None:
    doc = fx.invalid_no_output()
    doc["nodes"][1]["params"] = {"out_features": 0, "nonsense": 1}
    errors, body = _validate(client, doc)
    assert errors == [("unknown_param", "l1"), ("invalid_param", "l1"), ("missing_output", None)]
    assert body["shapes"] == {}
    assert body["nodeErrors"] == {"l1": 'Node "l1" (linear): unknown parameter "nonsense".'}


def test_every_node_of_a_detached_loop_is_marked(client) -> None:
    doc = fx.mlp_document()
    for node_id in ("a", "b"):
        doc["nodes"].append(
            {"id": node_id, "type": "relu", "position": {"x": 0, "y": 0}, "params": {}}
        )
    doc["edges"] += [
        {"id": "ab", "source": "a", "target": "b"},
        {"id": "ba", "source": "b", "target": "a"},
    ]
    errors, body = _validate(client, doc)
    assert errors == [("disconnected_nodes", "a"), ("disconnected_nodes", "b")]
    assert set(body["nodeErrors"]) == {"a", "b"}
