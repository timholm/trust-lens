// Package detect provides YOLO detection output parsing and NMS.
package detect

import (
	"bufio"
	"fmt"
	"io"
	"strconv"
	"strings"
)

// Detection represents a single object detection result from a YOLO model.
type Detection struct {
	ClassID    int
	ClassName  string
	Confidence float64
	// Bounding box in normalized image coordinates (center format).
	X, Y float64 // center x, y in [0,1]
	W, H float64 // width, height in [0,1]
	// Absolute pixel dimensions of the source image.
	ImageW, ImageH float64
}

// AbsBox returns the bounding box in absolute pixel coordinates.
func (d Detection) AbsBox() (x1, y1, x2, y2 float64) {
	cx := d.X * d.ImageW
	cy := d.Y * d.ImageH
	hw := (d.W * d.ImageW) / 2
	hh := (d.H * d.ImageH) / 2
	return cx - hw, cy - hh, cx + hw, cy + hh
}

// Area returns the absolute bounding box area in pixels.
func (d Detection) Area() float64 {
	return d.W * d.ImageW * d.H * d.ImageH
}

// RelArea returns the bounding box area as fraction of image area.
func (d Detection) RelArea() float64 {
	if d.ImageW == 0 || d.ImageH == 0 {
		return 0
	}
	return d.W * d.H
}

// ClassNames is an optional mapping from class ID to name.
type ClassNames map[int]string

// ParseYOLO parses detections in YOLO format from a reader.
// Each line: class_id confidence x_center y_center width height
// Values for x,y,w,h are normalized to [0,1].
// imageW and imageH are the source image pixel dimensions.
func ParseYOLO(r io.Reader, imageW, imageH float64, classes ClassNames) ([]Detection, error) {
	var dets []Detection
	scanner := bufio.NewScanner(r)
	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 6 {
			return nil, fmt.Errorf("line %d: expected 6 fields, got %d", lineNum, len(fields))
		}
		classID, err := strconv.Atoi(fields[0])
		if err != nil {
			return nil, fmt.Errorf("line %d: invalid class_id %q: %w", lineNum, fields[0], err)
		}
		vals := make([]float64, 5)
		for i, f := range fields[1:6] {
			v, err := strconv.ParseFloat(f, 64)
			if err != nil {
				return nil, fmt.Errorf("line %d: field %d invalid float %q: %w", lineNum, i+2, f, err)
			}
			vals[i] = v
		}
		name := ""
		if classes != nil {
			name = classes[classID]
		}
		dets = append(dets, Detection{
			ClassID:    classID,
			ClassName:  name,
			Confidence: vals[0],
			X:          vals[1],
			Y:          vals[2],
			W:          vals[3],
			H:          vals[4],
			ImageW:     imageW,
			ImageH:     imageH,
		})
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("scanner error: %w", err)
	}
	return dets, nil
}

// ParseYOLOString is a convenience wrapper around ParseYOLO for string input.
func ParseYOLOString(s string, imageW, imageH float64, classes ClassNames) ([]Detection, error) {
	return ParseYOLO(strings.NewReader(s), imageW, imageH, classes)
}

// ParseJSON parses detections from a JSON-like slice of maps.
// Expected keys: class_id, confidence, x, y, w, h, class_name (optional).
func ParseJSON(items []map[string]interface{}, imageW, imageH float64) ([]Detection, error) {
	dets := make([]Detection, 0, len(items))
	for i, item := range items {
		d := Detection{ImageW: imageW, ImageH: imageH}
		if v, ok := item["class_id"]; ok {
			switch val := v.(type) {
			case float64:
				d.ClassID = int(val)
			case int:
				d.ClassID = val
			}
		}
		if v, ok := item["class_name"]; ok {
			if s, ok := v.(string); ok {
				d.ClassName = s
			}
		}
		floatFields := map[string]*float64{
			"confidence": &d.Confidence,
			"x":          &d.X,
			"y":          &d.Y,
			"w":          &d.W,
			"h":          &d.H,
		}
		for key, ptr := range floatFields {
			if v, ok := item[key]; ok {
				switch val := v.(type) {
				case float64:
					*ptr = val
				case int:
					*ptr = float64(val)
				default:
					return nil, fmt.Errorf("item %d: field %q has unexpected type", i, key)
				}
			}
		}
		dets = append(dets, d)
	}
	return dets, nil
}
