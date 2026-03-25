// Package export provides output formatters for trust analysis results.
package export

import (
	"encoding/json"
	"fmt"
	"io"

	"github.com/timholm/trust-lens/internal/detect"
	"github.com/timholm/trust-lens/internal/trust"
)

// DetectionResult is the JSON-serializable output for a single detection.
type DetectionResult struct {
	ClassID    int     `json:"class_id"`
	ClassName  string  `json:"class_name,omitempty"`
	Confidence float64 `json:"confidence"`
	Box        Box     `json:"box"`
	Trust      float64 `json:"trust_score"`
	TrustLevel string  `json:"trust_level"`
	// Attribution maps feature names to normalized signed contribution [-1, 1].
	Attribution     map[string]float64 `json:"attribution"`
	DominantFeature string             `json:"dominant_feature"`
}

// Box is the bounding box in normalized center format.
type Box struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	W float64 `json:"w"`
	H float64 `json:"h"`
}

// FrameResult is the JSON-serializable output for an entire frame.
type FrameResult struct {
	ImageWidth  float64           `json:"image_width"`
	ImageHeight float64           `json:"image_height"`
	Count       int               `json:"count"`
	Detections  []DetectionResult `json:"detections"`
}

// BuildResult constructs a FrameResult from detections and attributions.
func BuildResult(dets []detect.Detection, attrs []trust.Attribution) FrameResult {
	results := make([]DetectionResult, 0, len(dets))
	for i, d := range dets {
		r := DetectionResult{
			ClassID:    d.ClassID,
			ClassName:  d.ClassName,
			Confidence: d.Confidence,
			Box:        Box{X: d.X, Y: d.Y, W: d.W, H: d.H},
		}
		if i < len(attrs) {
			a := attrs[i]
			r.Trust = a.TrustScore
			r.TrustLevel = a.TrustCategory()
			r.Attribution = a.Scores
			r.DominantFeature = a.Dominant()
		}
		results = append(results, r)
	}
	iw, ih := 0.0, 0.0
	if len(dets) > 0 {
		iw = dets[0].ImageW
		ih = dets[0].ImageH
	}
	return FrameResult{
		ImageWidth:  iw,
		ImageHeight: ih,
		Count:       len(results),
		Detections:  results,
	}
}

// WriteJSON writes a FrameResult as indented JSON to w.
func WriteJSON(w io.Writer, result FrameResult) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(result); err != nil {
		return fmt.Errorf("encode JSON: %w", err)
	}
	return nil
}

// WriteJSONLine writes a FrameResult as a single JSON line to w (JSONL format).
func WriteJSONLine(w io.Writer, result FrameResult) error {
	data, err := json.Marshal(result)
	if err != nil {
		return fmt.Errorf("marshal JSON: %w", err)
	}
	_, err = fmt.Fprintln(w, string(data))
	return err
}
