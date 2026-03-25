# trust-lens

## Build & Test
- Build: make build
- Test: make test
- Language: Go

## Instructions
- Read SPEC.md for full requirements
- Implement all functionality described in SPEC.md
- Write real tests that pass
- Run make test before finishing

## Architecture

The codebase is organized into focused packages:

- `main.go` — entry point, calls `cmd.Execute()`
- `cmd/` — Cobra CLI commands: `root.go` (global flags), `analyze.go` (file/stdin scoring), `serve.go` (HTTP server startup)
- `internal/config/` — `Config` struct, JSON file loading, class names loading
- `internal/detect/` — `Detection` struct, YOLO text and JSON parsers, IoU and NMS
- `internal/trust/` — core engine: B-spline activations (`spline.go`), two-layer KAN (`kan.go`), feature extraction (`features.go`), integrated-gradients attribution (`attribution.go`)
- `internal/export/` — `FrameResult`/`DetectionResult` structs, JSON and JSONL writers
- `internal/server/` — HTTP server, `/health` and `/analyze` handlers, logging middleware

Data flow: parse detections → confidence filter → NMS → extract features → KAN forward pass → attribution → export JSON.

## Patterns

- **Error handling:** functions return `(value, error)`; callers check and propagate errors up to the command layer where they are printed and cause non-zero exit.
- **Naming:** exported types use PascalCase, internal helpers use camelCase. Feature names are lowercase snake_case strings matching the `FeatureNames()` slice order.
- **Config:** `config.Default()` provides safe defaults; `config.Load(path)` overlays a JSON file; CLI flags then override specific fields.
- **KAN model:** stored as JSON via `SaveModel`/`LoadModel`; if no model file is provided the default heuristic initialization is used directly.
- **Tests:** table-driven tests with `t.Run`; use `math` comparisons with small epsilon for floating-point assertions.

## Common Tasks

- Add a feature: add the field to `Features` in `internal/trust/features.go`, update `FeatureNames()`, `Vector()`, `Extract()`, and increase `InputDim` in `kan.go`
- Fix a parsing bug: look in `internal/detect/parser.go` (YOLO text) or the JSON branch of `internal/server/rest.go`
- Add an endpoint: add a handler in `internal/server/rest.go` and register it in `New()`
- Change output fields: modify `DetectionResult` or `FrameResult` in `internal/export/json.go`
- Run tests: make test
