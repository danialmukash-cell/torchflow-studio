# Verification log — 2026-10-20

This project was reconstructed from a DeepSeek-generated source response and reviewed before publishing.

## Executed in preparation

- Extracted 28 fenced source files into the canonical repository structure.
- Typechecked the framework-independent TypeScript graph core locally: PASS.
- Ran 8 Node.js runtime assertions for graph validation and round-trips: PASS.

## Not yet verified

- `npm install`: BLOCKED in local preparation by npm registry DNS error `EAI_AGAIN`.
- `npm run typecheck`, `npm test`, and `npm run build` for the complete frontend: NOT EXECUTED.
- Browser smoke tests: NOT EXECUTED.

The GitHub Actions workflow checks these on publication. This release should not be called production-ready until CI and browser verification pass.

## Changes from original generated response

Fixed JSON download document shadowing, tightened parameter validation and graph imports, prevented duplicate Input/Output nodes, corrected binary classifier example, added tests and docs, and introduced edge selection state.

## Milestone 2 local verification — 2026-10-20

- `cd backend && pytest -q`: 41 passed, including real PyTorch CPU model execution tests.
- `python -m compileall -q backend`: passed.
- The supplied DeepSeek answer was truncated halfway through graphStore.ts; frontend integration was completed separately.
- Frontend npm installation timed out in the local container; rely on GitHub Actions for frontend typecheck/build results.
- Backend only generates source text; it never executes generated code.

## Milestone 3 local verification — 2026-11-09

- Frontend: 29 tests passed, including reset during an in-flight generation;
  TypeScript and the production build passed.
- Backend: 41 tests passed, including CPU forward passes on Python returned by
  `/api/generate` after validation through `/api/validate`.
- Chrome against local Vite and FastAPI: loaded the MLP example, generated and
  downloaded `torchflow_model.py`, and confirmed **New** disabled the previous
  download. The downloaded module accepted a CPU tensor of shape `(3, 784)`
  and returned `(3, 10)`.

## Rust backend migration — 2026-11-09

- Windows: built the Rust server and ran 39 HTTP contract and PyTorch CPU tests
  against it. All 43 tests of the FastAPI reference also passed.
- Compared 16 graph fixtures on both servers: HTTP statuses and successful
  response payloads matched after parsing generated Python into syntax trees.
  Schema rejection messages use the Rust extractor's format.
- Chrome against Vite and the Rust server: loaded the MLP example, generated and
  downloaded `torchflow_model.py`, and confirmed **New** disabled the previous
  download. The downloaded module ran on CPU: `(3, 784)` in, `(3, 10)` out.

## Editor history verification — 2026-11-14

- Frontend: TypeScript check, 36 Vitest tests, and production build passed.
- New regression coverage: node/edge restoration, parameter and name edits,
  imports and New, bounded history, no-op edits, grouped dragging, session
  hydration, and late generation responses after undo/redo.
- Python reference backend: 43 tests passed, including CPU execution of exports.
- Rust: formatting, Clippy with warnings denied, locked offline build and unit test passed; API contract and exported
  PyTorch CPU suite: 39 tests passed against the locally built server.
- Browser smoke check: Undo/Redo buttons, Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y,
  a multi-move node drag restored in one undo step, native text-field undo,
  and generation of the restored MLP through the Rust API passed.
- npm lockfile added; CI installs with `npm ci`.
- History is deliberately limited to 100 document snapshots and is session-local.
  Undo/redo invalidates cached API results; a layout drag itself preserves them.

## Rust rules brought in line with Python — 2026-12-26

- The 125 tests of the Python suite passed on FastAPI and, over HTTP, on the
  locally built Rust server (Windows, Rust 1.101.0), including CPU forward passes
  of the exported models. CI now runs the whole suite against the Rust server.
- Rust formatting, Clippy with warnings denied, the locked build and both unit
  tests passed.
- 47,044 random requests, valid and broken, were sent to both servers. Statuses,
  issues, shapes and the syntax trees of generated code matched, except for
  input the editor does not send: issues about several unknown parameters of one
  node come in another order, Rust refuses a coordinate given as text or a
  boolean, and a dropout of `-0` is written as `-0.0`. Rust also refuses a graph
  name with half of a surrogate pair, which Python accepts.
- Browser against `npm run preview` (port 4173) and the Rust server: two nodes
  left unconnected were marked one by one, a model of 1.57 billion parameters
  named the layer to blame, and the MLP example generated its module.

## Add node in both backends — 2026-12-26

- The 144 tests of the Python suite passed on FastAPI and, over HTTP, on the
  locally built Rust server. Two residual models exported by each server were
  compared with hand-written PyTorch modules on CPU: outputs and input gradients
  are equal for batches of 1, 4 and 17.
- 32,777 random requests were sent to both servers, 13,707 of them with one to eleven
  Add nodes. Statuses, issues, shapes and the syntax trees of generated code
  matched, apart from the differences listed in the previous section.
- Rust formatting, Clippy with warnings denied, the locked build and both unit
  tests passed. Frontend: type check, 94 tests and the production build passed.
- Browser against `npm run preview` (port 4173) and the Rust server: the residual
  example was validated and exported, two inputs of different width were named on
  the Add node, a third connection was refused with an explanation, and one undo
  brought a deleted Add back with its three connections.
