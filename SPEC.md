# trust-lens

**Language:** Go
**Source:** https://arxiv.org/abs/2603.23037
**Estimated lines:** 5500

## Problem

Safety-critical computer vision systems (autonomous vehicles, robotics, surveillance) deploy object detectors that output confidence scores with no explanation of when those scores are unreliable, leading to silent failures in degraded conditions like blur, occlusion, or low texture.

## Solution

TrustLens is a high-performance sidecar service and CLI that ingests object detection outputs from any YOLO-family model, computes interpretable trust scores using a Kolmogorov-Arnold Network (KAN) surrogate via ONNX inference, and returns per-detection trust attributions showing exactly which geometric and semantic features support or undermine each prediction. It optionally enriches results with BLIP-generated scene captions for multimodal context, all served through a gRPC/REST API with sub-10ms overhead per frame.

## Expected Files

["main.go","cmd/serve.go","cmd/analyze.go","cmd/calibrate.go","internal/trust/kan.go","internal/trust/features.go","internal/trust/spline.go","internal/trust/attribution.go","internal/detect/yolo.go","internal/detect/parser.go","internal/detect/nms.go","internal/caption/blip.go","internal/caption/cache.go","internal/onnx/runtime.go","internal/onnx/session.go","internal/onnx/tensor.go","internal/server/grpc.go","internal/server/rest.go","internal/server/middleware.go","internal/config/config.go","internal/metrics/prometheus.go","internal/export/json.go","internal/export/visualization.go","proto/trustlens.proto","models/README.md","scripts/export_kan.py","scripts/train_kan.py","scripts/benchmark.py","go.mod","go.sum","Dockerfile","Makefile"]

## Research Papers

This product is based on the following research papers. READ these to understand the technique you are implementing:

- 2603.23037


## Reference Implementations

Existing repos that informed this design. STUDY these for prior art and patterns to improve on:

- roboflow/supervision
- https://github.com/roboflow/supervision
- https://github.com/ReactiveCocoa/ReactiveCocoa
- https://github.com/cocos2d/cocos2d-x
- https://github.com/CocoaPods/CocoaPods
- https://github.com/CocoaLumberjack/CocoaLumberjack
- https://github.com/robbiehanson/CocoaAsyncSocket
- https://github.com/cocos/cocos-engine


## Market Analysis

The primary buyers are autonomous vehicle companies and robotics firms deploying safety-critical perception stacks who need auditable, interpretable confidence filtering to meet regulatory requirements (EU AI Act, UNECE R157). Revenue model is open-core: the CLI and single-model trust scoring are free and open-source to drive adoption, while enterprise licenses ($2K-10K/month) unlock fleet-wide calibration dashboards, multi-model ensemble trust, real-time Prometheus/Grafana integration, and SLA-backed support. The moat is the combination of sub-10ms Go-native ONNX inference speed with KAN interpretability — competitors either offer black-box calibration (no explainability) or research-grade Python tools that can't run in production latency budgets.
