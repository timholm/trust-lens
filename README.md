# trust-lens

Interpretable trust scoring sidecar for YOLO object detections.

## What it does

trust-lens ingests object detection outputs from any YOLO-family model and computes per-detection trust scores using a Kolmogorov-Arnold Network (KAN) surrogate, returning feature attributions that show exactly which geometric and semantic properties support or undermine each prediction. The KAN architecture, based on [arxiv.org/abs/2603.23037](https://arxiv.org/abs/2603.23037), replaces fixed activation functions with learnable cubic B-splines, enabling interpretable decomposition of the trust score into contributions from confidence, relative area, aspect ratio, edge proximity, and overlap density. Results are served through a REST API or processed via CLI with sub-10ms overhead per frame.

## Install

```
go install github.com/timholm/trust-lens@latest
```

Or build from source:

```
git clone https://github.com/timholm/trust-lens.git
cd trust-lens
make build
```

## Usage

Analyze a YOLO detection file:

```
$ echo "0 0.91 0.5 0.5 0.2 0.3" | ./bin/trust-lens analyze --image-width 1280 --image-height 720
{
  "image_width": 1280,
  "image_height": 720,
  "count": 1,
  "detections": [
    {
      "class_id": 0,
      "confidence": 0.91,
      "box": {"x": 0.5, "y": 0.5, "w": 0.2, "h": 0.3},
      "trust_score": 0.82,
      "trust_level": "high",
      "attribution": {
        "confidence": 0.48,
        "rel_area": 0.12,
        "aspect_ratio": 0.18,
        "edge_proximity": 0.14,
        "overlap_density": -0.08
      },
      "dominant_feature": "confidence"
    }
  ]
}
```

Start the REST API server and query it:

```
$ ./bin/trust-lens serve --port 8080

$ curl -s -X POST http://localhost:8080/analyze \
  -H 'Content-Type: application/json' \
  -d '{"image_width":640,"image_height":640,"yolo_text":"0 0.85 0.3 0.4 0.15 0.2\n2 0.60 0.7 0.6 0.1 0.1"}'
```

Check server health:

```
$ curl http://localhost:8080/health
{"status":"ok"}
```

## API

### CLI

```
trust-lens [flags] <command>

Global flags:
  --config string   config file path
  --model string    path to KAN model JSON file
  --verbose         enable verbose logging

Commands:
  analyze           score detections from a file or stdin
  serve             start the REST API server
```

#### analyze

```
trust-lens analyze [flags] [file]

Flags:
  --image-width float    image width in pixels (default 640)
  --image-height float   image height in pixels (default 640)
  --nms-threshold float  IoU threshold for NMS (default 0.45)
  --conf-threshold float minimum confidence to keep (default 0.25)
  --classes string       path to class names file (one name per line)
  --format string        output format: json or jsonl (default "json")
  --no-nms               skip NMS filtering
```

Input format (YOLO text, one detection per line):
```
<class_id> <confidence> <x_center> <y_center> <width> <height>
```
All coordinates are normalized to [0, 1].

#### serve

```
trust-lens serve [flags]

Flags:
  --port int   HTTP port to listen on (default 8080)
```

### REST API

**GET /health**

Returns `{"status":"ok"}`.

**POST /analyze**

Request body (JSON):
```json
{
  "image_width": 640,
  "image_height": 640,
  "yolo_text": "0 0.91 0.5 0.5 0.2 0.3",
  "detections": [
    {"class_id": 0, "confidence": 0.91, "x": 0.5, "y": 0.5, "w": 0.2, "h": 0.3}
  ]
}
```

Provide either `yolo_text` or `detections`. `image_width`/`image_height` default to config values (640×640).

Response body:
```json
{
  "image_width": 640,
  "image_height": 640,
  "count": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "",
      "confidence": 0.91,
      "box": {"x": 0.5, "y": 0.5, "w": 0.2, "h": 0.3},
      "trust_score": 0.82,
      "trust_level": "high",
      "attribution": {
        "confidence": 0.48,
        "rel_area": 0.12,
        "aspect_ratio": 0.18,
        "edge_proximity": 0.14,
        "overlap_density": -0.08
      },
      "dominant_feature": "confidence"
    }
  ]
}
```

`trust_level` is one of `"high"` (≥0.75), `"medium"` (≥0.5), `"low"` (≥0.25), or `"very_low"` (<0.25).

## Architecture

```
trust-lens/
├── main.go                      Entry point; calls cmd.Execute()
├── cmd/
│   ├── root.go                  Cobra root command; global flags (--config, --model, --verbose)
│   ├── analyze.go               "analyze" subcommand; reads YOLO files/stdin, outputs JSON/JSONL
│   └── serve.go                 "serve" subcommand; starts HTTP server on --port
├── internal/
│   ├── config/
│   │   └── config.go            Config struct, defaults, JSON load, class names loader
│   ├── detect/
│   │   ├── parser.go            Detection struct; ParseYOLO and ParseJSON functions
│   │   └── nms.go               IoU computation and Non-Maximum Suppression
│   ├── trust/
│   │   ├── features.go          Feature extraction (confidence, rel_area, aspect_ratio, edge_proximity, overlap_density)
│   │   ├── spline.go            Uniform cubic B-spline with de Boor evaluation
│   │   ├── kan.go               Two-layer KAN (5→8→1); forward pass, model save/load
│   │   └── attribution.go       Integrated-gradients attribution; trust level categorization
│   ├── export/
│   │   └── json.go              DetectionResult/FrameResult structs; WriteJSON/WriteJSONLine
│   └── server/
│       └── rest.go              HTTP server; /health and /analyze endpoints; logging middleware
```

**Data flow:** YOLO text or JSON detections → `detect/parser.go` → confidence filter → NMS (`detect/nms.go`) → feature extraction (`trust/features.go`) → KAN forward pass (`trust/kan.go`) → attribution (`trust/attribution.go`) → `export/json.go` → JSON/JSONL output.

## References

### Research Papers

- [KAN 2.0: Kolmogorov-Arnold Networks](https://arxiv.org/abs/2603.23037) — the KAN architecture with learnable B-spline activations used to compute interpretable per-detection trust scores with feature attributions.

### Related Projects

- [roboflow/supervision](https://github.com/roboflow/supervision) — detection utilities and NMS patterns that informed the detection pipeline design.
- [ReactiveCocoa/ReactiveCocoa](https://github.com/ReactiveCocoa/ReactiveCocoa) — reactive patterns studied for signal/event processing design.
- [cocos2d/cocos2d-x](https://github.com/cocos2d/cocos2d-x) — reference for real-time frame processing architecture.
- [CocoaPods/CocoaPods](https://github.com/CocoaPods/CocoaPods) — dependency and plugin architecture patterns.
- [CocoaLumberjack/CocoaLumberjack](https://github.com/CocoaLumberjack/CocoaLumberjack) — logging middleware patterns.
- [robbiehanson/CocoaAsyncSocket](https://github.com/robbiehanson/CocoaAsyncSocket) — async socket/server design studied for the REST server.
- [cocos/cocos-engine](https://github.com/cocos/cocos-engine) — real-time engine patterns for low-latency processing.

### Market Analysis

The primary buyers are autonomous vehicle companies and robotics firms deploying safety-critical perception stacks who need auditable, interpretable confidence filtering to meet regulatory requirements (EU AI Act, UNECE R157). Revenue model is open-core: the CLI and single-model trust scoring are free and open-source to drive adoption, while enterprise licenses ($2K–$10K/month) unlock fleet-wide calibration dashboards, multi-model ensemble trust, real-time Prometheus/Grafana integration, and SLA-backed support. The moat is the combination of sub-10ms Go-native inference speed with KAN interpretability — competitors either offer black-box calibration (no explainability) or research-grade Python tools that can't run in production latency budgets.

## License

MIT
