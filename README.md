# TorchFlow Studio

A visual PyTorch IDE. Build a neural network on an infinite canvas, inspect it,
and (soon) train it — without writing boilerplate.

> **Status: Milestone 2 — frontend + PyTorch code generator.** The visual graph editor, local JSON persistence, and example networks are implemented.
> The FastAPI backend now validates graphs, infers tensor shapes, and generates
> template-based PyTorch nn.Module models. Model execution/training is not served by the backend.

## What works today

| Feature | Status |
| --- | --- |
| Infinite canvas with pan / zoom | ✅ |
| Drag-and-drop node creation from palette | ✅ |
| Click-to-append node creation | ✅ |
| Connect nodes by dragging handles | ✅ |
| Delete nodes (Delete key or Inspector button) | ✅ |
| Delete connections (select edge + Delete) | ✅ |
| Duplicate node (Inspector button) | ✅ |
| Edit node parameters (Inspector) | ✅ |
| Rename graph | ✅ |
| Single-path connection rules with error messages | ✅ |
| Autosave to `localStorage` + restore on reload | ✅ |
| Download graph as JSON | ✅ |
| Upload graph JSON (schema-validated) | ✅ |
| Two bundled example networks | ✅ |
| Live graph JSON inspector panel | ✅ |
| Tensor shape propagation | ✅ FastAPI |
| PyTorch code generation | ✅ FastAPI |
| Training / metrics | ❌ Future |

## Requirements

- Node.js 20+ and npm 10+
- Python 3.11+ for the FastAPI backend
- PyTorch for CPU forward-pass tests (not needed to serve the backend)

## Setup

Clone the repository first:

```bash
git clone https://github.com/danialmukash-cell/torchflow-studio.git
cd torchflow-studio
```

Launch backend (one terminal, from the repository root):

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open http://127.0.0.1:8000/docs for the API documentation.

Launch frontend in another terminal, also from the repository root:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>.

## Scripts

| Command | Description |
| --- | --- |
| `npm run dev` | Start the Vite dev server |
| `npm run build` | Type-check, then build to `dist/` |
| `npm run preview` | Serve the production build |
| `npm run typecheck` | `tsc --noEmit` |
| `npm test` | Run the unit tests (Vitest) |

## Backend test suite

```bash
cd backend
pip install -r requirements-dev.txt
pytest -q
```

Includes real generated-code forward-pass tests using PyTorch on CPU.
The application server itself never executes generated code.

## Using the editor

- **Add a node** — drag it from the left palette onto the canvas, or click it to
  append it below the lowest node.
- **Connect** — drag from the right handle of one node to the left handle of
  another.
- **Edit parameters** — click a node; the Inspector on the right shows its
  fields. Edits are applied immediately.
- **Delete** — select a node or a connection and press `Backspace` / `Delete`,
  or use the Inspector button.
- **Save** — the toolbar *Save* button downloads a `.torchflow.json` file.
- **Load** — the toolbar *Load* button opens a file picker and validates the
  file against schema v1 before applying it.
- Every change is also autosaved to `localStorage` (debounced 400 ms) and
  restored when you reload the page. A saved graph that this version cannot open
  is kept under `torchflow-studio.graph.v1.backup`. If the browser has no room
  for that copy, autosave stays off; the bar at the top lets you download the
  graph and then turn autosave on.

## Residual connections

Choose **Residual block (4 → 4)** in the example menu, then select **Validate** and
**Generate PyTorch**. The exported module computes `x + relu(linear(x))`. The CPU
test compares its outputs and input gradients with a hand-written PyTorch module
using identical parameters and batches of 1, 4 and 17.

A graph has one Input and one Output. Nodes can feed multiple downstream layers.
Add takes two distinct inputs of identical shape. Every node must lie on a path
from Input to Output. Validation identifies cycles, missing inputs and width mismatches.

Rejected connections show an explanation in the bottom-center toast.

## Graph JSON schema (v1)

```json
{
  "schemaVersion": 1,
  "name": "MLP classifier",
  "nodes": [
    { "id": "input-1", "type": "input", "position": { "x": 0, "y": 0 },
      "params": { "features": 784 } },
    { "id": "linear-2", "type": "linear", "position": { "x": 0, "y": 110 },
      "params": { "out_features": 128, "bias": true } }
  ],
  "edges": [
    { "id": "edge-1", "source": "input-1", "target": "linear-2" }
  ]
}
```

Allowed `type` values: `input`, `linear`, `relu`, `sigmoid`, `tanh`, `flatten`,
`dropout`, `add`, `output`.

The loader rejects files with an unsupported `schemaVersion`, unknown node
types, invalid parameter values, duplicate ids, edges pointing at missing
nodes, cycles, and excess inputs.

## Repository layout

```
frontend/
  src/types/graph.ts        canonical graph model (no React imports)
  src/graph/nodeRegistry.ts node type definitions, defaults, param schemas
  src/graph/model.ts        pure graph operations
  src/graph/serialization.ts schema v1 parse/serialize
  src/graph/examples.ts     bundled example networks
  src/store/graphStore.ts   Zustand state wiring
  src/components/           UI layer
```

The graph model is deliberately independent of React Flow so it can be reused
by the Python-facing validator and generator in Milestone 2.

## What's new in Milestone 2

- **Validate** checks graph topology, parameters and tensor dimensions via FastAPI.
- **Generate PyTorch** emits a runnable `torch.nn.Module` when the graph is valid.
- **Validation** tab shows errors and tensor shapes (excluding batch dimension).
- **PyTorch** tab displays the generated Python and lets you download `torchflow_model.py`.
- Structural and parameter edits clear cached results. Dragging nodes does not.
- There is no training, inference endpoint, or arbitrary user code execution.

## Known limitations

- Desktop-first layout; there is no mobile layout yet.
- Shape inference currently supports flat feature vectors; CNNs and multi-dimensional tensors are not implemented.
- You can import incomplete graphs to keep editing. Backend validation must pass
  before you can generate Python.
- No undo/redo yet; it is in an open pull request.

## Roadmap

- **Milestone 2 (implemented)** — FastAPI backend: `POST /api/validate`, `POST /api/generate`,
  `GET /api/health`; tensor shape propagation; PyTorch `nn.Module` generation.
- **Milestone 3** — integration tests, generated-code execution checks.
- **Future** — training, loss/accuracy charts, gradient visualization, dataset
  upload, ONNX export.

## Verification

Run `npm install`, `npm run typecheck`, `npm test`, and `npm run build` before declaring this version production-ready.

## Contributing and next step

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [verification log](docs/VERIFICATION.md).

## License

MIT — see [LICENSE](./LICENSE).
