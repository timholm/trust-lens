# trust-lens

## Overview

trust-lens is a Go sidecar service and CLI that takes raw YOLO object detection outputs and returns interpretable trust scores using a Kolmogorov-Arnold Network (KAN). Each detection gets a trust score in [0, 1] plus per-feature attributions that explain which geometric and semantic properties (confidence, bounding box size, aspect ratio, edge proximity, overlap density) support or undermine the prediction. It targets safety-critical deployments — autonomous vehicles, robotics — where silent detector failures are unacceptable and regulatory auditability is required.

## Quick Start

```
make build
make test
./bin/trust-lens --help
```

## Key Files

| File | Description |
|------|-------------|
| `main.go` | Entry point; calls `cmd.Execute()` |
| `cmd/root.go` | Cobra root command; global flags: `--config`, `--model`, `--verbose` |
| `cmd/analyze.go` | "analyze" subcommand; reads YOLO text from file or stdin; outputs JSON or JSONL |
| `cmd/serve.go` | "serve" subcommand; starts HTTP server (default port 8080) |
| `internal/config/config.go` | `Config` struct; `Default()`, `Load(path)`, `LoadClassNames(path)` |
| `internal/detect/parser.go` | `Detection` struct; `ParseYOLO()` and `ParseJSON()` for two input formats |
| `internal/detect/nms.go` | `IoU()`, `NMS()`, `MaxIoU()` for Non-Maximum Suppression |
| `internal/trust/features.go` | `Features` struct; `Extract()` and `ExtractAll()` for feature computation |
| `internal/trust/spline.go` | `BSpline` struct; uniform cubic B-spline via de Boor's algorithm |
| `internal/trust/kan.go` | `KAN` struct; two-layer 5→8→1 network; `Forward()`, `SaveModel()`, `LoadModel()`, `DefaultKAN()` |
| `internal/trust/attribution.go` | `Attribution` struct; `Compute()` using integrated-gradients; `TrustCategory()` |
| `internal/export/json.go` | `FrameResult`, `DetectionResult`, `Box`; `BuildResult()`, `WriteJSON()`, `WriteJSONLine()` |
| `internal/server/rest.go` | `Server` struct; `New()`, `ListenAndServe()`; `/health` and `/analyze` handlers |

## How to Extend

**Add a new input feature:**
1. Add a field to `Features` in `internal/trust/features.go`
2. Update `FeatureNames()`, `Vector()`, and `Extract()` in the same file
3. Increase `InputDim` in `DefaultKAN()` in `internal/trust/kan.go`

**Add a new output field:**
1. Add the field to `DetectionResult` in `internal/export/json.go`
2. Populate it in `BuildResult()`

**Add a new HTTP endpoint:**
1. Write a handler method on `*Server` in `internal/server/rest.go`
2. Register it in `New()` via `s.mux.HandleFunc()`

**Support a new detection input format:**
1. Add a parser function in `internal/detect/parser.go`
2. Call it from `cmd/analyze.go` or `internal/server/rest.go`

Follow existing patterns: return `(value, error)`, use `config.Default()` for safe defaults, keep feature names as lowercase snake_case strings matching `FeatureNames()` order.

## Testing

Run all tests:

```
make test
```

Tests live alongside the packages they test (e.g., `internal/trust/kan_test.go`). Use table-driven tests with `t.Run`. For floating-point comparisons use a small epsilon (e.g., `1e-9`) rather than exact equality.

To add a new test:
1. Create or edit `*_test.go` in the relevant package
2. Use `t.Errorf` or `t.Fatalf` to report failures
3. Run `make test` to verify
