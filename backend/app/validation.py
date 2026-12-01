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
from graphlib import CycleError, TopologicalSorter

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
        fv = float(value)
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
            if len(parents) != 2 or len(set(parents)) != 2:
                issues.append(ValidationIssue(code="add_inputs", nodeId=node_id,
                                              message="Add requires two distinct input nodes."))
        elif len(parents) > 1:
            issues.append(ValidationIssue(code="branching", nodeId=node_id,
                                          message="Only Add accepts two incoming edges."))
        elif spec.allow_incoming and not parents:
            issues.append(ValidationIssue(code="disconnected_nodes", nodeId=node_id,
                                          message=f'Node "{node_id}" has no input.'))
        if spec.allow_outgoing and not outgoing[node_id]:
            issues.append(ValidationIssue(code="broken_chain", nodeId=node_id,
                                          message=f'Node "{node_id}" has no path to Output.'))

    return issues


def graph_order(doc: GraphDocument) -> tuple[list[GraphNode], dict[str, list[str]]]:
    parents: dict[str, list[str]] = {node.id: [] for node in doc.nodes}
    for edge in doc.edges:
        parents[edge.target].append(edge.source)
    by_id = {node.id: node for node in doc.nodes}
    return [by_id[key] for key in TopologicalSorter(parents).static_order()], parents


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

    if not any(i.code in {"duplicate_node_id", "dangling_edge", "self_loop"} for i in issues):
        issues.extend(_check_degrees(by_id, incoming, outgoing))

    if not issues:
        try:
            graph_order(doc)
        except CycleError:
            issues.append(ValidationIssue(code="cycle", message="Graph contains a cycle."))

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
                f"[{input_shape[0]}]. Make the previous Linear layer's "
                f"out_features equal to {classes}, or change this Output node's "
                f"classes to {input_shape[0]}."
            )
        return input_shape

    if node.type == "linear":
        if len(input_shape) != 1:
            raise ShapeError(
                f"Linear expects a 1-D incoming shape, got {list(input_shape)}. "
                "Insert a Flatten node before this Linear."
            )
        return (int(node.params.get("out_features", spec.params[0].default)),)

    if node.type in {"relu", "sigmoid", "tanh", "dropout"}:
        if len(input_shape) < 1:
            raise ShapeError("Activation and dropout need a non-empty input shape.")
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
            if node.type == "add":
                if inputs[0] != inputs[1]:
                    raise ShapeError(f"Add requires identical shapes, got {inputs[0]} and {inputs[1]}.")
                output = inputs[0]
            else:
                output = _apply_shape(node, inputs[0] if inputs else ())
        except ShapeError as exc:
            issues.append(ValidationIssue(code="shape_error", message=str(exc), nodeId=node.id))
            break
        shapes[node.id] = list(output)
    return issues, shapes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def validate_document(
    doc: GraphDocument,
) -> tuple[list[ValidationIssue], dict[str, list[int]], dict[str, str]]:
    """Return (errors, shapes, nodeErrors). Shapes are only populated for
    nodes whose shape inference succeeded."""
    param_issues = validate_all_params(doc)
    if param_issues:
        return param_issues, {}, _node_error_map(param_issues)

    structural_issues = validate_structure(doc)
    if structural_issues:
        return structural_issues, {}, _node_error_map(structural_issues)

    shape_issues, shapes = infer_shapes(doc)
    return shape_issues, shapes, _node_error_map(shape_issues)


def _node_error_map(issues: Iterable[ValidationIssue]) -> dict[str, str]:
    out: dict[str, str] = {}
    for issue in issues:
        if issue.nodeId and issue.nodeId not in out:
            out[issue.nodeId] = issue.message
    return out
