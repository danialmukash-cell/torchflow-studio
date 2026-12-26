"""Graph validation and shape inference.

Two phases with different error contracts:

  Phase 1 (structure + params) — no shape inference if this fails.
  Phase 2 (shape inference)    — only on a structurally sound graph.

Both phases are pure functions of the input document. No global state,
no memoisation, no ordering dependence beyond the document itself.
"""

from __future__ import annotations

from typing import Iterable
import math

from .node_specs import NODE_SPECS, NodeSpec
from .schemas import GraphDocument, GraphEdge, GraphNode, ValidationIssue

# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


def _coerce_and_check(spec_param, value: object) -> tuple[bool, object, str | None]:
    """Return (ok, coerced_value, error). Enforces the declared kind and range."""
    kind = spec_param.kind

    if kind == "boolean":
        if not isinstance(value, bool):
            return False, value, f"must be a boolean, got {type(value).__name__}"
        return True, value, None

    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return False, value, f"must be an integer, got {type(value).__name__}"
        if spec_param.min is not None and value < spec_param.min:
            return False, value, f"must be >= {spec_param.min}"
        if spec_param.max is not None and value > spec_param.max:
            return False, value, f"must be <= {spec_param.max}"
        return True, value, None

    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, value, f"must be a number, got {type(value).__name__}"
        try:
            fv = float(value)
        except OverflowError:
            fv = math.inf
        if not math.isfinite(fv):
            return False, value, "must be a finite number"
        if spec_param.min is not None and fv < spec_param.min:
            return False, value, f"must be >= {spec_param.min}"
        if spec_param.max is not None and fv > spec_param.max:
            return False, value, f"must be <= {spec_param.max}"
        return True, fv, None

    # 'select' is reserved for future use; not used by current node types.
    if isinstance(value, str):
        return True, value, None
    return False, value, f"must be a string, got {type(value).__name__}"


def validate_all_params(doc: GraphDocument) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for node in doc.nodes:
        spec = NODE_SPECS[node.type]
        allowed = {p.key for p in spec.params}

        for unknown in node.params:
            if unknown not in allowed:
                issues.append(
                    ValidationIssue(
                        code="unknown_param",
                        message=(
                            f'Node "{node.id}" ({node.type}): '
                            f'unknown parameter "{unknown}".'
                        ),
                        nodeId=node.id,
                    )
                )

        for param_spec in spec.params:
            raw = node.params.get(param_spec.key, param_spec.default)
            ok, _coerced, error = _coerce_and_check(param_spec, raw)
            if not ok:
                issues.append(
                    ValidationIssue(
                        code="invalid_param",
                        message=(
                            f'Node "{node.id}" ({node.type}): '
                            f'parameter "{param_spec.key}" {error}.'
                        ),
                        nodeId=node.id,
                    )
                )

    return issues


# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------


def _build_indexes(
    doc: GraphDocument,
) -> tuple[dict[str, GraphNode], list[ValidationIssue], dict[str, list[GraphEdge]], dict[str, list[GraphEdge]]]:
    issues: list[ValidationIssue] = []

    by_id: dict[str, GraphNode] = {}
    for node in doc.nodes:
        if node.id in by_id:
            issues.append(
                ValidationIssue(
                    code="duplicate_node_id",
                    message=f'Duplicate node id "{node.id}".',
                    nodeId=node.id,
                )
            )
        else:
            by_id[node.id] = node

    outgoing: dict[str, list[GraphEdge]] = {node_id: [] for node_id in by_id}
    incoming: dict[str, list[GraphEdge]] = {node_id: [] for node_id in by_id}
    seen_edge_ids: set[str] = set()

    for edge in doc.edges:
        if edge.id in seen_edge_ids:
            issues.append(
                ValidationIssue(
                    code="duplicate_edge_id",
                    message=f'Duplicate edge id "{edge.id}".',
                    edgeId=edge.id,
                )
            )
            continue
        seen_edge_ids.add(edge.id)

        if edge.source not in by_id:
            issues.append(
                ValidationIssue(
                    code="dangling_edge",
                    message=f'Edge "{edge.id}" points from nonexistent node "{edge.source}".',
                    edgeId=edge.id,
                )
            )
            continue
        if edge.target not in by_id:
            issues.append(
                ValidationIssue(
                    code="dangling_edge",
                    message=f'Edge "{edge.id}" points to nonexistent node "{edge.target}".',
                    edgeId=edge.id,
                )
            )
            continue
        if edge.source == edge.target:
            issues.append(
                ValidationIssue(
                    code="self_loop",
                    message=f'Edge "{edge.id}" connects node "{edge.source}" to itself.',
                    edgeId=edge.id,
                )
            )
            continue

        outgoing[edge.source].append(edge)
        incoming[edge.target].append(edge)

    return by_id, issues, outgoing, incoming


def _check_input_output_counts(
    by_id: dict[str, GraphNode],
) -> tuple[GraphNode | None, GraphNode | None, list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    inputs = [n for n in by_id.values() if n.type == "input"]
    outputs = [n for n in by_id.values() if n.type == "output"]

    if len(inputs) == 0:
        issues.append(
            ValidationIssue(
                code="missing_input",
                message="Graph must contain exactly one Input node.",
            )
        )
    elif len(inputs) > 1:
        issues.append(
            ValidationIssue(
                code="multiple_inputs",
                message=f"Graph has {len(inputs)} Input nodes; exactly one is required.",
            )
        )

    if len(outputs) == 0:
        issues.append(
            ValidationIssue(
                code="missing_output",
                message="Graph must contain exactly one Output node.",
            )
        )
    elif len(outputs) > 1:
        issues.append(
            ValidationIssue(
                code="multiple_outputs",
                message=f"Graph has {len(outputs)} Output nodes; exactly one is required.",
            )
        )

    input_node = inputs[0] if len(inputs) == 1 else None
    output_node = outputs[0] if len(outputs) == 1 else None
    return input_node, output_node, issues


def _check_degrees(
    by_id: dict[str, GraphNode],
    incoming: dict[str, list[GraphEdge]],
    outgoing: dict[str, list[GraphEdge]],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    for node_id, node in by_id.items():
        spec = NODE_SPECS[node.type]

        if not spec.allow_incoming and incoming[node_id]:
            issues.append(
                ValidationIssue(
                    code="invalid_connection",
                    message=(
                        f'Node "{node_id}" ({node.type}) cannot have incoming connections, '
                        f"but has {len(incoming[node_id])}."
                    ),
                    nodeId=node_id,
                )
            )

        if not spec.allow_outgoing and outgoing[node_id]:
            issues.append(
                ValidationIssue(
                    code="invalid_connection",
                    message=(
                        f'Node "{node_id}" ({node.type}) cannot have outgoing connections, '
                        f"but has {len(outgoing[node_id])}."
                    ),
                    nodeId=node_id,
                )
            )

        parents = [edge.source for edge in incoming[node_id]]
        if node.type == "add":
            if len(parents) != 2 or parents[0] == parents[1]:
                issues.append(
                    ValidationIssue(
                        code="add_inputs",
                        message=(
                            f'Node "{node_id}" (add) needs exactly two incoming edges, '
                            "from two different nodes."
                        ),
                        nodeId=node_id,
                    )
                )
        elif len(parents) > 1:
            issues.append(
                ValidationIssue(
                    code="branching",
                    message=(
                        f'Node "{node_id}" ({node.type}) has {len(parents)} incoming '
                        "edges, but only an Add node takes more than one."
                    ),
                    nodeId=node_id,
                )
            )
        elif spec.allow_incoming and not parents:
            issues.append(
                ValidationIssue(
                    code="disconnected_nodes",
                    message=(
                        f'Node "{node_id}" ({node.type}) has no incoming edge '
                        "but is not the Input node."
                    ),
                    nodeId=node_id,
                )
            )

        if spec.allow_outgoing and not outgoing[node_id]:
            issues.append(
                ValidationIssue(
                    code="broken_chain",
                    message=(
                        f'Node "{node_id}" ({node.type}) has no outgoing edge '
                        "but is not the Output node."
                    ),
                    nodeId=node_id,
                )
            )

    return issues


def graph_order(doc: GraphDocument) -> tuple[list[GraphNode], dict[str, list[str]]]:
    """Return the nodes in execution order and the ids of every node's parents.

    A node follows as soon as all its parents are listed. The Rust backend uses
    the same order, so both export the same code. Nodes on a cycle, or after
    one, are left out.
    """
    by_id = {node.id: node for node in doc.nodes}
    parents: dict[str, list[str]] = {node_id: [] for node_id in by_id}
    children: dict[str, list[str]] = {node_id: [] for node_id in by_id}
    for edge in doc.edges:
        parents[edge.target].append(edge.source)
        children[edge.source].append(edge.target)

    waiting_for = {node_id: len(sources) for node_id, sources in parents.items()}
    order = [node_id for node_id, count in waiting_for.items() if count == 0]
    for node_id in order:  # grows during the loop
        for child in children[node_id]:
            waiting_for[child] -= 1
            if waiting_for[child] == 0:
                order.append(child)
    return [by_id[node_id] for node_id in order], parents


def _check_paths(
    doc: GraphDocument,
    by_id: dict[str, GraphNode],
    outgoing: dict[str, list[GraphEdge]],
) -> list[ValidationIssue]:
    """Report nodes that Input does not reach or, if it reaches all, a cycle.

    With degree checks already passed, this proves that every node lies on a
    path from Input to Output.
    """
    reached: set[str] = set()
    pending = [node.id for node in by_id.values() if node.type == "input"]
    while pending:
        node_id = pending.pop()
        if node_id not in reached:
            reached.add(node_id)
            pending.extend(edge.target for edge in outgoing[node_id])

    unreachable = [
        ValidationIssue(
            code="disconnected_nodes",
            message=(
                f'Node "{node.id}" ({node.type}) is not reachable '
                "from the Input node."
            ),
            nodeId=node.id,
        )
        for node in by_id.values()
        if node.id not in reached
    ]
    if unreachable:
        return unreachable

    order, parents = graph_order(doc)
    left_out = by_id.keys() - {node.id for node in order}
    if not left_out:
        return []
    # Each of these nodes has a parent among them, so going from parent to
    # parent ends in the loop.
    node_id = next(key for key in by_id if key in left_out)
    seen: set[str] = set()
    while node_id not in seen:
        seen.add(node_id)
        node_id = next(key for key in parents[node_id] if key in left_out)
    return [
        ValidationIssue(
            code="cycle",
            message=f'Cycle detected involving node "{node_id}".',
            nodeId=node_id,
        )
    ]


def validate_structure(doc: GraphDocument) -> list[ValidationIssue]:
    if not doc.nodes:
        return [
            ValidationIssue(
                code="empty_graph",
                message="Graph has no nodes.",
            )
        ]

    by_id, issues, outgoing, incoming = _build_indexes(doc)
    _, _, count_issues = _check_input_output_counts(by_id)
    issues.extend(count_issues)

    broken = {"duplicate_node_id", "duplicate_edge_id", "dangling_edge", "self_loop"}
    if not any(issue.code in broken for issue in issues):
        issues.extend(_check_degrees(by_id, incoming, outgoing))

    if not issues:
        issues.extend(_check_paths(doc, by_id, outgoing))

    return issues


# ---------------------------------------------------------------------------
# Shape inference
# ---------------------------------------------------------------------------


class ShapeError(Exception):
    """Raised by _apply_shape when a node cannot consume the incoming shape."""


def _apply_shape(node: GraphNode, input_shape: tuple[int, ...]) -> tuple[int, ...]:
    spec: NodeSpec = NODE_SPECS[node.type]

    if node.type == "input":
        return (int(node.params.get("features", spec.params[0].default)),)

    if node.type == "output":
        if len(input_shape) != 1:
            raise ShapeError(
                f"Output expects a 1-D incoming shape, got {list(input_shape)}."
            )
        classes = int(node.params.get("classes", spec.params[0].default))
        if input_shape[0] != classes:
            raise ShapeError(
                f"Output declares {classes} classes but the incoming shape is "
                f"[{input_shape[0]}]. Change this Output node's classes to "
                f"{input_shape[0]}, or put a Linear layer with out_features "
                f"{classes} before it."
            )
        return input_shape

    if node.type == "linear":
        if len(input_shape) != 1:
            raise ShapeError(
                f"Linear expects a 1-D incoming shape, got {list(input_shape)}. "
                "Insert a Flatten node before this Linear."
            )
        return (int(node.params.get("out_features", spec.params[0].default)),)

    if node.type in {"add", "relu", "sigmoid", "tanh", "dropout"}:
        if len(input_shape) < 1:
            raise ShapeError("Add, activation and dropout need a non-empty input shape.")
        return input_shape

    if node.type == "flatten":
        if len(input_shape) < 1:
            raise ShapeError("Flatten needs a non-empty input shape.")
        product = 1
        for dim in input_shape:
            product *= dim
        return (product,)

    raise ShapeError(f"Unknown node type {node.type}.")  # pragma: no cover


def infer_shapes(
    doc: GraphDocument,
) -> tuple[list[ValidationIssue], dict[str, list[int]]]:
    """Infer every node's output after its inputs have been evaluated."""
    issues: list[ValidationIssue] = []
    shapes: dict[str, list[int]] = {}
    order, parents = graph_order(doc)
    for node in order:
        inputs = [tuple(shapes[key]) for key in parents[node.id]]
        try:
            if node.type == "add" and inputs[0] != inputs[1]:
                first, second = (f'"{key}" gives {shapes[key]}' for key in parents[node.id])
                raise ShapeError(
                    f"Add needs two inputs of the same shape, but {first} and {second}."
                )
            output = _apply_shape(node, inputs[0] if inputs else ())
        except ShapeError as exc:
            issues.append(
                ValidationIssue(
                    code="shape_error",
                    message=f'Node "{node.id}" ({node.type}): {exc}',
                    nodeId=node.id,
                )
            )
            break
        shapes[node.id] = list(output)
    return issues, shapes


# About 4 GB of float32 weights.
MAX_PARAMETERS = 1_000_000_000


def check_parameter_count(
    doc: GraphDocument, shapes: dict[str, list[int]]
) -> list[ValidationIssue]:
    """Report the Linear layer that takes the model past MAX_PARAMETERS.

    Expects `shapes` in the order infer_shapes fills it, from Input to Output.
    """
    by_id = {n.id: n for n in doc.nodes}
    parent = {edge.target: edge.source for edge in doc.edges}
    total = 0

    for node_id, shape in shapes.items():
        node = by_id[node_id]
        if node.type != "linear":
            continue
        out_features = shape[0]
        total += shapes[parent[node_id]][0] * out_features
        if node.params.get("bias", True):
            total += out_features
        if total > MAX_PARAMETERS:
            return [
                ValidationIssue(
                    code="model_too_large",
                    message=(
                        f'Node "{node_id}" (linear) brings the model to {total:,} '
                        f"parameters; the limit is {MAX_PARAMETERS:,}."
                    ),
                    nodeId=node_id,
                )
            ]

    return []


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def validate_document(
    doc: GraphDocument,
) -> tuple[list[ValidationIssue], dict[str, list[int]], dict[str, str]]:
    """Return (errors, shapes, nodeErrors). Shapes are only populated for
    nodes whose shape inference succeeded."""
    issues = validate_all_params(doc) + validate_structure(doc)
    if issues:
        return issues, {}, _node_error_map(issues)

    issues, shapes = infer_shapes(doc)
    issues += check_parameter_count(doc, shapes)
    return issues, shapes, _node_error_map(issues)


def _node_error_map(issues: Iterable[ValidationIssue]) -> dict[str, str]:
    out: dict[str, str] = {}
    for issue in issues:
        if issue.nodeId and issue.nodeId not in out:
            out[issue.nodeId] = issue.message
    return out
