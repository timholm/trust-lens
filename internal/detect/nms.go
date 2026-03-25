package detect

import "sort"

// IoU computes the Intersection over Union between two detections.
func IoU(a, b Detection) float64 {
	ax1, ay1, ax2, ay2 := a.AbsBox()
	bx1, by1, bx2, by2 := b.AbsBox()

	ix1 := max64(ax1, bx1)
	iy1 := max64(ay1, by1)
	ix2 := min64(ax2, bx2)
	iy2 := min64(ay2, by2)

	if ix2 <= ix1 || iy2 <= iy1 {
		return 0
	}
	intersection := (ix2 - ix1) * (iy2 - iy1)
	aArea := (ax2 - ax1) * (ay2 - ay1)
	bArea := (bx2 - bx1) * (by2 - by1)
	union := aArea + bArea - intersection
	if union <= 0 {
		return 0
	}
	return intersection / union
}

// NMS applies Non-Maximum Suppression to detections.
// iouThreshold: boxes with IoU above this with a higher-confidence box are suppressed.
// classAgnostic: if true, suppresses across all classes; if false, only within the same class.
func NMS(dets []Detection, iouThreshold float64, classAgnostic bool) []Detection {
	if len(dets) == 0 {
		return nil
	}
	// Sort by confidence descending.
	sorted := make([]Detection, len(dets))
	copy(sorted, dets)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Confidence > sorted[j].Confidence
	})

	kept := make([]bool, len(sorted))
	for i := range kept {
		kept[i] = true
	}

	for i := 0; i < len(sorted); i++ {
		if !kept[i] {
			continue
		}
		for j := i + 1; j < len(sorted); j++ {
			if !kept[j] {
				continue
			}
			if !classAgnostic && sorted[i].ClassID != sorted[j].ClassID {
				continue
			}
			if IoU(sorted[i], sorted[j]) > iouThreshold {
				kept[j] = false
			}
		}
	}

	result := make([]Detection, 0, len(sorted))
	for i, d := range sorted {
		if kept[i] {
			result = append(result, d)
		}
	}
	return result
}

// MaxIoU returns the maximum IoU between det and any other detection in the slice.
func MaxIoU(det Detection, others []Detection) float64 {
	maxIoU := 0.0
	for _, o := range others {
		if o == det {
			continue
		}
		if v := IoU(det, o); v > maxIoU {
			maxIoU = v
		}
	}
	return maxIoU
}

func max64(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func min64(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
