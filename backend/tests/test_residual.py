"""Graphs with Add: validation, the exported code and its results in PyTorch."""

import pytest


def _document(nodes: dict[str, tuple[str, dict]], paths: list[str]) -> dict:
    """Build a graph from {id: (type, params)} and "a > b > c" paths."""
    pairs = []
    for path in paths:
        ids = path.split(" > ")
        pairs += zip(ids, ids[1:])
    return {
        "schemaVersion": 1,
        "name": "Residual",
        "nodes": [
            {"id": node_id, "type": kind, "position": {"x": 0, "y": 0}, "params": params}
            for node_id, (kind, params) in nodes.items()
        ],
        "edges": [
            {"id": str(index), "source": source, "target": target}
            for index, (source, target) in enumerate(pairs)
        ],
    }


def _residual_document(width: int = 10, paths: tuple = ("in > sum",)) -> dict:
    """x + relu(proj(x)); neither the nodes nor the edges are listed in execution order."""
    return _document(
        {
            "out": ("output", {"classes": 10}),
            "sum": ("add", {}),
            "relu": ("relu", {}),
            "proj": ("linear", {"out_features": width}),
            "in": ("input", {"features": 10}),
        },
        ["relu > sum > out", *paths, "in > proj > relu"],
    )


def _two_block_document() -> dict:
    """Two blocks: the first has a projection on both paths, the second reuses three results."""
    return _document(
        {
            "in": ("input", {"features": 6}),
            "main": ("linear", {"out_features": 4}),
            "skip": ("linear", {"out_features": 4, "bias": False}),
            "tanh": ("tanh", {}),
            "sum1": ("add", {}),
            "mix": ("linear", {"out_features": 4}),
            "sum2": ("add", {}),
            "sum3": ("add", {}),
            "out": ("output", {"classes": 4}),
        },
        [
            "in > main > tanh > sum1",
            "in > skip > sum1 > mix > sum2 > sum3 > out",
            "sum1 > sum2",
            "skip > sum3",
        ],
    )


def _generate(client, document: dict) -> str:
    response = client.post("/api/generate", json={"document": document})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["valid"], body["errors"]
    return body["code"]


def _issues(client, document: dict) -> list[tuple[str, str, str]]:
    body = client.post("/api/validate", json={"document": document}).json()
    generated = client.post("/api/generate", json={"document": document}).json()
    assert (generated["errors"], generated["code"]) == (body["errors"], None)
    return [(error["code"], error["nodeId"], error["message"]) for error in body["errors"]]


@pytest.mark.parametrize(
    "document, layers, forward",
    [
        (
            _residual_document(),
            ["nn.Linear(10, 10, bias=True)", "nn.ReLU()"],
            [
                "value_1 = self.layer_1(x)",
                "value_2 = self.layer_2(value_1)",
                "value_3 = value_2 + x",
                "return value_3",
            ],
        ),
        (
            _two_block_document(),
            [
                "nn.Linear(6, 4, bias=True)",
                "nn.Linear(6, 4, bias=False)",
                "nn.Tanh()",
                "nn.Linear(4, 4, bias=True)",
            ],
            [
                "value_1 = self.layer_1(x)",
                "value_2 = self.layer_2(x)",
                "value_3 = self.layer_3(value_1)",
                "value_4 = value_3 + value_2",
                "value_5 = self.layer_4(value_4)",
                "value_6 = value_5 + value_4",
                "value_7 = value_6 + value_2",
                "return value_7",
            ],
        ),
    ],
    ids=["residual", "two blocks"],
)
def test_every_result_gets_its_own_variable(
    client, document: dict, layers: list[str], forward: list[str]
) -> None:
    init, body = _generate(client, document).split("    def forward(self, x):\n")
    assert [line.split(" = ")[1] for line in init.splitlines() if " = nn." in line] == layers
    assert [line.strip() for line in body.splitlines()] == forward


def _assert_same_results(client, document: dict, width: int, layers: list[str], build) -> None:
    """Compare outputs and input gradients of the export with a hand-written module."""
    torch = pytest.importorskip("torch")
    scope: dict = {}
    exec(_generate(client, document), scope)  # noqa: S102 — test only
    model = scope["TorchFlowModel"]()
    reference = build(torch)
    for index, name in enumerate(layers, start=1):
        getattr(reference, name).load_state_dict(getattr(model, f"layer_{index}").state_dict())
    rng = torch.Generator().manual_seed(19)
    for batch in (1, 4, 17):
        x = torch.randn(batch, width, generator=rng, requires_grad=True)
        other = x.detach().clone().requires_grad_(True)
        actual, expected = model(x), reference(other)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, other.grad, rtol=0, atol=0)


def test_residual_export_agrees_with_reference(client) -> None:
    def build(torch):
        class Reference(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(10, 10)

            def forward(self, x):
                return x + torch.relu(self.proj(x))

        return Reference()

    _assert_same_results(client, _residual_document(), 10, ["proj"], build)


def test_two_block_export_agrees_with_reference(client) -> None:
    def build(torch):
        class Reference(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.main = torch.nn.Linear(6, 4)
                self.skip = torch.nn.Linear(6, 4, bias=False)
                self.tanh = torch.nn.Tanh()
                self.mix = torch.nn.Linear(4, 4)

            def forward(self, x):
                skip = self.skip(x)
                block = self.tanh(self.main(x)) + skip
                return self.mix(block) + block + skip

        return Reference()

    _assert_same_results(client, _two_block_document(), 6, ["main", "skip", "tanh", "mix"], build)


ADD_INPUTS = 'Node "sum" (add) needs exactly two incoming edges, from two different nodes.'


@pytest.mark.parametrize(
    "document, expected",
    [
        pytest.param(
            _residual_document(width=1),
            [
                (
                    "shape_error",
                    "sum",
                    'Node "sum" (add): Add needs two inputs of the same shape, '
                    'but "relu" gives [1] and "in" gives [10].',
                )
            ],
            id="second is wider",
        ),
        pytest.param(
            _residual_document(width=11),
            [
                (
                    "shape_error",
                    "sum",
                    'Node "sum" (add): Add needs two inputs of the same shape, '
                    'but "relu" gives [11] and "in" gives [10].',
                )
            ],
            id="first is wider",
        ),
        pytest.param(_residual_document(paths=()), [("add_inputs", "sum", ADD_INPUTS)], id="one"),
        pytest.param(
            _residual_document(paths=("relu > sum",)), [("add_inputs", "sum", ADD_INPUTS)], id="same"
        ),
        pytest.param(
            _residual_document(paths=("in > sum", "proj > sum")),
            [("add_inputs", "sum", ADD_INPUTS)],
            id="three",
        ),
        pytest.param(
            _document(
                {
                    "in": ("input", {"features": 10}),
                    "sum": ("add", {}),
                    "out": ("output", {"classes": 10}),
                },
                ["in > out"],
            ),
            [
                ("add_inputs", "sum", ADD_INPUTS),
                (
                    "broken_chain",
                    "sum",
                    'Node "sum" (add) has no outgoing edge but is not the Output node.',
                ),
            ],
            id="none",
        ),
        pytest.param(
            _document(
                {
                    # Listed before the loop, but only waits for it.
                    "out": ("output", {"classes": 10}),
                    "after": ("tanh", {}),
                    "sum": ("add", {}),
                    "relu": ("relu", {}),
                    "proj": ("linear", {"out_features": 10}),
                    "in": ("input", {"features": 10}),
                },
                ["in > sum > relu > proj > sum", "proj > after > out"],
            ),
            [("cycle", "proj", 'Cycle detected involving node "proj".')],
            id="cycle",
        ),
        pytest.param(
            _document(
                {
                    "out": ("output", {"classes": 10}),
                    "join": ("add", {}),
                    "sum1": ("add", {}),
                    "relu": ("relu", {}),
                    "sum2": ("add", {}),
                    "tanh": ("tanh", {}),
                    "in": ("input", {"features": 10}),
                },
                ["in > sum1 > relu > sum1", "in > sum2 > tanh > sum2", "relu > join > out", "tanh > join"],
            ),
            [("cycle", "relu", 'Cycle detected involving node "relu".')],
            id="two cycles",
        ),
        pytest.param(
            _document(
                {
                    "in": ("input", {"features": 10}),
                    "relu": ("relu", {}),
                    "tanh": ("tanh", {}),
                    "sum": ("add", {}),
                    "out": ("output", {"classes": 10}),
                },
                ["in > relu > sum > out", "in > tanh > sum", "relu > in", "tanh > in"],
            ),
            [
                (
                    "invalid_connection",
                    "in",
                    'Node "in" (input) cannot have incoming connections, but has 2.',
                ),
                (
                    "branching",
                    "in",
                    'Node "in" (input) has 2 incoming edges, but only an Add node takes more than one.',
                ),
            ],
            id="back to the input",
        ),
    ],
)
def test_wrong_connections_of_add_are_described(
    client, document: dict, expected: list[tuple[str, str, str]]
) -> None:
    assert _issues(client, document) == expected


def test_parameters_of_every_branch_count_towards_the_limit(client) -> None:
    document = _document(
        {
            "in": ("input", {"features": 1000}),
            "second": ("linear", {"out_features": 600_000, "bias": False}),
            "first": ("linear", {"out_features": 600_000, "bias": False}),
            "sum": ("add", {}),
            "out": ("output", {"classes": 600_000}),
        },
        ["in > first > sum > out", "in > second > sum"],
    )
    assert _issues(client, document) == [
        (
            "model_too_large",
            "second",
            'Node "second" (linear) brings the model to 1,200,000,000 parameters; '
            "the limit is 1,000,000,000.",
        )
    ]


def test_parameters_after_an_add_count_towards_the_limit(client) -> None:
    document = _document(
        {
            "in": ("input", {"features": 40_000}),
            "relu": ("relu", {}),
            "sum": ("add", {}),
            "big": ("linear", {"out_features": 40_000}),
            "out": ("output", {"classes": 40_000}),
        },
        ["in > relu > sum > big > out", "in > sum"],
    )
    assert [issue[:2] for issue in _issues(client, document)] == [("model_too_large", "big")]


def test_a_failed_add_does_not_hide_an_oversized_model(client) -> None:
    document = _document(
        {
            "in": ("input", {"features": 40_000}),
            "big": ("linear", {"out_features": 39_999}),
            "sum": ("add", {}),
            "out": ("output", {"classes": 40_000}),
        },
        ["in > big > sum > out", "in > sum"],
    )
    assert [issue[:2] for issue in _issues(client, document)] == [
        ("shape_error", "sum"),
        ("model_too_large", "big"),
    ]


def test_shapes_after_a_failed_add_are_unknown(client) -> None:
    response = client.post("/api/validate", json={"document": _residual_document(width=1)})
    assert response.json()["shapes"] == {"in": [10], "proj": [1], "relu": [1]}
