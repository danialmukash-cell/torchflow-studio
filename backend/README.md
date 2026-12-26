# TorchFlow Studio — Backend

FastAPI service that validates graphs and generates PyTorch `nn.Module`
code for the TorchFlow Studio frontend.

## What this service is *not*

- It does **not** execute PyTorch. There is no `/train`, `/predict`, or
  `/run` endpoint, and there will not be until a later milestone.
- It does **not** `exec` user-supplied code. It only returns code as a
  string. `exec` appears only in the tests that run generated models to
  prove the generator is correct.

## Setup

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt      # includes torch for tests
uvicorn app.main:app --reload --port 8000
```

The server listens on <http://127.0.0.1:8000>. Interactive docs at
<http://127.0.0.1:8000/docs>.

## Environment

| Variable | Default | Purpose |
| --- | --- | --- |
| `TORCHFLOW_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173` | Comma-separated allowed origins; the defaults cover `npm run dev` and `npm run preview` |

## Endpoints

### `GET /api/health`

```json
{ "status": "ok", "version": "0.2.0" }
```

### `POST /api/validate`

Request body: `{ "document": <GraphDocument schema v1> }`.

Response:
```json
{
  "valid": true,
  "errors": [],
  "shapes": { "input-1": [784], "linear-2": [128], "...": [...] },
  "nodeErrors": {}
}
```

If the document is invalid, `valid` is `false`, `errors` lists the
issues found with `code`, `message`, and optional `nodeId` / `edgeId`, and
`nodeErrors` maps node ids to their first error for canvas badging.
Connection checks are skipped while ids or edges are broken, and shapes
are checked only once everything else passes.

Error codes: `unknown_param`, `invalid_param`, `missing_input`,
`multiple_inputs`, `missing_output`, `multiple_outputs`, `branching`,
`add_inputs`, `dangling_edge`, `self_loop`, `duplicate_node_id`,
`duplicate_edge_id`, `broken_chain`, `disconnected_nodes`, `empty_graph`,
`invalid_connection`, `cycle`, `shape_error`, `model_too_large`. A loop that
Input reaches is reported as `cycle` on one of its nodes, a detached one as
`disconnected_nodes`, one issue per node. An Add node needs edges from two
different nodes (`add_inputs`); any other node takes one (`branching`).

Limits:

- `features`, `out_features` and `classes` go up to 2147483647.
- The Linear layers may hold 1,000,000,000 parameters in total, about 4 GB
  of float32 weights. Beyond that, `model_too_large` names the layer that
  crosses the limit.
- A document may have 1000 nodes and 2000 edges. A larger one gets HTTP 422,
  like any request that does not match the schema.

### `POST /api/generate`

Request body: `{ "document": <GraphDocument>, "className": "TorchFlowModel" }`.

Response on success:
```json
{ "valid": true, "errors": [], "code": "import torch\n...", "className": "TorchFlowModel" }
```

If validation fails, `valid` is `false`, `errors` is populated, and
`code` is `null`. A `className` that Python cannot use, or that would shadow
a name the module needs (`nn`, `torch`, `super`), gives `codegen_error`.

## Test suite

```bash
pytest
```

Covers: health, param validation, structural validation, shape
inference, codegen output, and (with `torch` installed) forward-pass
execution of every bundled example on CPU. The examples and the node table
come from `shared/`, which the frontend tests read as well.

## Adding a node type

Add a `NodeSpec` to `app/node_specs.py`, add the corresponding case to
`_apply_shape` in `app/validation.py`, and add a branch to `_emit_layer_init`
in `app/generator.py`. Mirror the entry in `frontend/src/graph/nodeRegistry.ts`
and `shared/node-specs.json`, and add the type to `Kind` and `Layer` in
`backend-rust/src/graph.rs`; the tests fail if the node tables differ.
Existing schema v1 documents remain valid — a new node type is additive.
