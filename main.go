// trust-lens: KAN-based trust scoring sidecar for YOLO object detections.
//
// Install: go install github.com/timholm/trust-lens@latest
//
// Usage:
//   trust-lens analyze detections.txt --image-width 1920 --image-height 1080
//   trust-lens serve --port 8080
package main

import "github.com/timholm/trust-lens/cmd"

func main() {
	cmd.Execute()
}
