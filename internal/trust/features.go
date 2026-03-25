// Package trust provides KAN-based trust scoring for object detections.
package trust

import (
	"math"

	"github.com/timholm/trust-lens/internal/detect"
)

// Features holds the normalized feature vector for a detection.
// All values are in [0, 1] unless noted.
type Features struct {
	// Confidence is the raw detector confidence score.
	Confidence float64
	// RelArea is the bounding box area as a fraction of image area.
	RelArea float64
	// AspectRatio is normalized: 0=very elongated, 1=square.
	// Computed as min(w,h)/max(w,h).
	AspectRatio float64
	// EdgeProximity is the minimum distance from any edge of the bounding box
	// to the nearest image border, normalized by image dimension. 0=touching, 1=fully centered.
	EdgeProximity float64
	// OverlapDensity is the max IoU with any other detection. 0=isolated, 1=fully overlapping.
	OverlapDensity float64
}

// FeatureNames returns the ordered list of feature names.
func FeatureNames() []string {
	return []string{"confidence", "rel_area", "aspect_ratio", "edge_proximity", "overlap_density"}
}

// Vector returns features as an ordered float slice (same order as FeatureNames).
func (f Features) Vector() []float64 {
	return []float64{
		f.Confidence,
		f.RelArea,
		f.AspectRatio,
		f.EdgeProximity,
		f.OverlapDensity,
	}
}

// Extract computes trust features for det given all detections in the frame.
func Extract(det detect.Detection, allDets []detect.Detection) Features {
	f := Features{}

	// Confidence: already in [0,1].
	f.Confidence = clamp01(det.Confidence)

	// Relative area: w*h normalized to [0,1].
	// Apply sqrt to make small areas more visible (area is quadratic).
	relArea := det.RelArea()
	f.RelArea = clamp01(math.Sqrt(relArea))

	// Aspect ratio: min(w,h)/max(w,h).
	if det.W > 0 && det.H > 0 {
		w, h := det.W, det.H
		if w > h {
			w, h = h, w
		}
		f.AspectRatio = clamp01(w / h)
	} else {
		f.AspectRatio = 0
	}

	// Edge proximity: how far the box is from any image border.
	// Margins in normalized coords.
	if det.ImageW > 0 && det.ImageH > 0 {
		left := det.X - det.W/2
		right := 1.0 - (det.X + det.W/2)
		top := det.Y - det.H/2
		bottom := 1.0 - (det.Y + det.H/2)
		// Min margin in each dimension, then overall min.
		minMargin := math.Min(math.Min(left, right), math.Min(top, bottom))
		// Normalize: a centered unit box would have ~0.5 margin; clamp to [0, 0.5].
		f.EdgeProximity = clamp01(minMargin / 0.5)
	}

	// Overlap density: max IoU with other detections.
	f.OverlapDensity = detect.MaxIoU(det, allDets)

	return f
}

// ExtractAll extracts features for all detections in a frame.
func ExtractAll(dets []detect.Detection) []Features {
	features := make([]Features, len(dets))
	for i, d := range dets {
		features[i] = Extract(d, dets)
	}
	return features
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
