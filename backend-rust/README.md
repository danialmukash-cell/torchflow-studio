# TorchFlow Studio Rust backend

Run `cargo run --locked` from this directory. The server listens on
`127.0.0.1:8000` by default and serves the editor's graph schema v1.

| Endpoint | Input | Output |
| --- | --- | --- |
| `GET /api/health` | — | Status and version |
| `POST /api/validate` | `{ "document": … }` | `valid`, `errors`, `shapes`, `nodeErrors` |
| `POST /api/generate` | `{ "document": …, "className": "MyModel" }` | `valid`, `errors`, `code`, `className` |

`className` defaults to `TorchFlowModel`. It must be a normalized Python
identifier and cannot shadow the generated module's `nn` or `torch` imports.
Malformed JSON or invalid graph schemas return HTTP 422 with a `detail` string;
request bodies over 2 MB return HTTP 413. Well-formed graphs with invalid
connections or parameters return HTTP 200 with `valid: false` and issue codes.
The [issue codes and limits](../backend/README.md#post-apivalidate) are those of
the Python reference server.

Set `TORCHFLOW_BIND` to change the socket address. Set
`TORCHFLOW_CORS_ORIGINS` to a comma-separated list of editor origins. The default
permits `localhost` and `127.0.0.1` on Vite's ports 5173 (`npm run dev`) and 4173
(`npm run preview`). The Python reference server in `backend/` provides the old
Swagger UI; the Rust server exposes the three API routes above.

The server parses the existing graph format, validates parameters and connections,
puts the nodes in execution order, infers each node's feature width, and generates
Python from typed steps. It does not import PyTorch or execute exported source.

## Verify with PyTorch

Start the Rust server, then run the test suite from `backend/`:

```bash
python -m pip install -r requirements-dev.txt
TORCHFLOW_TEST_API_URL=http://127.0.0.1:8000 python -m pytest -q
```

In PowerShell, set `$env:TORCHFLOW_TEST_API_URL = 'http://127.0.0.1:8000'`
first, then run `python -m pytest -q`. Without that variable, the same API tests
use the FastAPI reference implementation. `test_node_specs.py` and
`test_shapes.py` always test the Python code; `cargo test` checks the Rust
parameter rules against the same `shared/node-specs.json`.
