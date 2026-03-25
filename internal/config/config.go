// Package config provides configuration loading for trust-lens.
package config

import (
	"encoding/json"
	"fmt"
	"os"
)

// Config holds all runtime configuration.
type Config struct {
	// Model is the path to the KAN model JSON file.
	// If empty, the default heuristic model is used.
	ModelPath string `json:"model_path"`

	// NMSThreshold is the IoU threshold for NMS (default 0.45).
	NMSThreshold float64 `json:"nms_threshold"`

	// ConfidenceThreshold filters detections below this before scoring.
	ConfidenceThreshold float64 `json:"confidence_threshold"`

	// ImageWidth and ImageHeight are used when not provided per-frame.
	ImageWidth  float64 `json:"image_width"`
	ImageHeight float64 `json:"image_height"`

	// ServerPort is the REST server listen port.
	ServerPort int `json:"server_port"`

	// ClassNamesFile is a newline-separated file of class names (index = class ID).
	ClassNamesFile string `json:"class_names_file"`
}

// Default returns a Config with sensible defaults.
func Default() Config {
	return Config{
		NMSThreshold:        0.45,
		ConfidenceThreshold: 0.25,
		ImageWidth:          640,
		ImageHeight:         640,
		ServerPort:          8080,
	}
}

// Load reads config from a JSON file, falling back to defaults for missing fields.
func Load(path string) (Config, error) {
	cfg := Default()
	if path == "" {
		return cfg, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return cfg, fmt.Errorf("read config: %w", err)
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return cfg, fmt.Errorf("parse config: %w", err)
	}
	return cfg, nil
}

// LoadClassNames reads a class names file (one name per line).
func LoadClassNames(path string) (map[int]string, error) {
	if path == "" {
		return nil, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read class names: %w", err)
	}
	names := make(map[int]string)
	i := 0
	start := 0
	for j := 0; j <= len(data); j++ {
		if j == len(data) || data[j] == '\n' {
			line := string(data[start:j])
			// trim \r
			if len(line) > 0 && line[len(line)-1] == '\r' {
				line = line[:len(line)-1]
			}
			if line != "" {
				names[i] = line
				i++
			}
			start = j + 1
		}
	}
	return names, nil
}
