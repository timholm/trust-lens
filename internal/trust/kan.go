package trust

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// KANLayer represents one layer of a Kolmogorov-Arnold Network.
// Each connection from input i to output j has its own learnable spline φ_{ij}.
// Output j = sum_i φ_{ij}(x_i).
type KANLayer struct {
	InputDim  int
	OutputDim int
	GridSize  int
	// Splines[i][j] is the spline for connection input i -> output j.
	Splines [][]*BSpline
}

// NewKANLayer creates a KAN layer with zero-initialized splines.
func NewKANLayer(inputDim, outputDim, gridSize int) *KANLayer {
	splines := make([][]*BSpline, inputDim)
	for i := range splines {
		splines[i] = make([]*BSpline, outputDim)
		for j := range splines[i] {
			splines[i][j] = NewBSpline(gridSize)
		}
	}
	return &KANLayer{
		InputDim:  inputDim,
		OutputDim: outputDim,
		GridSize:  gridSize,
		Splines:   splines,
	}
}

// Forward computes layer output for input x.
// Returns a vector of length OutputDim.
func (l *KANLayer) Forward(x []float64) []float64 {
	out := make([]float64, l.OutputDim)
	for i := 0; i < l.InputDim && i < len(x); i++ {
		for j := 0; j < l.OutputDim; j++ {
			out[j] += l.Splines[i][j].Eval(x[i])
		}
	}
	return out
}

// Contribution returns the per-input contribution to each output.
// result[i][j] = φ_{ij}(x_i)
func (l *KANLayer) Contribution(x []float64) [][]float64 {
	contrib := make([][]float64, l.InputDim)
	for i := 0; i < l.InputDim && i < len(x); i++ {
		contrib[i] = make([]float64, l.OutputDim)
		for j := 0; j < l.OutputDim; j++ {
			contrib[i][j] = l.Splines[i][j].Eval(x[i])
		}
	}
	return contrib
}

// KAN is a 2-layer Kolmogorov-Arnold Network for trust scoring.
// Architecture: inputDim -> hiddenDim -> 1 (single trust score output).
type KAN struct {
	Layer1   *KANLayer
	Layer2   *KANLayer
	GridSize int
}

// NewKAN creates a KAN with the given dimensions and default linear initialization.
// Default weights produce a trust score that emphasizes confidence and penalizes
// high overlap density.
func NewKAN(inputDim, hiddenDim, gridSize int) *KAN {
	k := &KAN{
		Layer1:   NewKANLayer(inputDim, hiddenDim, gridSize),
		Layer2:   NewKANLayer(hiddenDim, 1, gridSize),
		GridSize: gridSize,
	}
	k.initDefaults()
	return k
}

// initDefaults sets the spline coefficients to encode prior knowledge about
// which features should increase or decrease trust.
// Feature order: confidence, rel_area, aspect_ratio, edge_proximity, overlap_density
func (k *KAN) initDefaults() {
	in := k.Layer1.InputDim
	hidden := k.Layer1.OutputDim

	// Layer 1: each input feature maps to hidden nodes.
	// Feature 0 (confidence): positive linear, strong signal.
	// Feature 1 (rel_area): bell-curve — medium area is best.
	// Feature 2 (aspect_ratio): positive linear — square is best.
	// Feature 3 (edge_proximity): positive linear — away from edges is better.
	// Feature 4 (overlap_density): negative linear — high overlap hurts trust.

	for i := 0; i < in && i < len(featureScales); i++ {
		scale, bias := featureScales[i][0], featureScales[i][1]
		for j := 0; j < hidden; j++ {
			if i == 1 {
				// Bell curve for rel_area
				k.Layer1.Splines[i][j] = newBellBSpline(k.GridSize)
			} else {
				k.Layer1.Splines[i][j] = NewLinearBSpline(k.GridSize, scale, bias)
			}
		}
	}

	// Layer 2: map hidden activations to single output.
	for j := 0; j < hidden; j++ {
		k.Layer2.Splines[j][0] = NewLinearBSpline(k.GridSize, 0.5, 0.0)
	}
}

// featureScales encodes (scale, bias) for linear initialization.
// Positive scale = feature increases trust; negative = decreases trust.
var featureScales = [][2]float64{
	{0.8, 0.0},  // confidence: strong positive
	{0.0, 0.3},  // rel_area: bell (handled separately)
	{0.4, 0.0},  // aspect_ratio: moderate positive
	{0.3, 0.0},  // edge_proximity: moderate positive
	{-0.5, 0.5}, // overlap_density: negative (high overlap = low trust)
}

// newBellBSpline creates a spline approximating a bell curve: peaks at 0.5.
func newBellBSpline(gridSize int) *BSpline {
	s := NewBSpline(gridSize)
	n := len(s.Coefficients)
	for i := 0; i < n; i++ {
		t := float64(i) / float64(n-1) // 0..1
		// Bell: gaussian centered at 0.5
		s.Coefficients[i] = math.Exp(-8 * (t - 0.5) * (t - 0.5))
	}
	return s
}

// Forward computes the trust score for a feature vector.
// Returns a value in [0, 1].
func (k *KAN) Forward(features []float64) float64 {
	h := k.Layer1.Forward(features)
	// Apply sigmoid to hidden layer to bound activations.
	for i := range h {
		h[i] = sigmoid(h[i])
	}
	out := k.Layer2.Forward(h)
	return sigmoid(out[0])
}

// Trust computes the trust score from a Features struct.
func (k *KAN) Trust(f Features) float64 {
	return k.Forward(f.Vector())
}

// kanModel is the serializable form of a KAN model.
type kanModel struct {
	InputDim  int           `json:"input_dim"`
	HiddenDim int           `json:"hidden_dim"`
	GridSize  int           `json:"grid_size"`
	Layer1    [][][]float64 `json:"layer1"` // [input][output][coeffs]
	Layer2    [][][]float64 `json:"layer2"`
}

// SaveModel saves the KAN weights to a JSON file.
func (k *KAN) SaveModel(path string) error {
	m := kanModel{
		InputDim:  k.Layer1.InputDim,
		HiddenDim: k.Layer1.OutputDim,
		GridSize:  k.GridSize,
	}
	m.Layer1 = layerToSlices(k.Layer1)
	m.Layer2 = layerToSlices(k.Layer2)

	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal: %w", err)
	}
	return os.WriteFile(path, data, 0644)
}

// LoadModel loads a KAN from a JSON file saved by SaveModel.
func LoadModel(path string) (*KAN, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read: %w", err)
	}
	var m kanModel
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("unmarshal: %w", err)
	}
	k := &KAN{
		Layer1:   NewKANLayer(m.InputDim, m.HiddenDim, m.GridSize),
		Layer2:   NewKANLayer(m.HiddenDim, 1, m.GridSize),
		GridSize: m.GridSize,
	}
	if err := slicesToLayer(k.Layer1, m.Layer1); err != nil {
		return nil, fmt.Errorf("layer1: %w", err)
	}
	if err := slicesToLayer(k.Layer2, m.Layer2); err != nil {
		return nil, fmt.Errorf("layer2: %w", err)
	}
	return k, nil
}

func layerToSlices(l *KANLayer) [][][]float64 {
	result := make([][][]float64, l.InputDim)
	for i := range result {
		result[i] = make([][]float64, l.OutputDim)
		for j := range result[i] {
			coeffs := make([]float64, len(l.Splines[i][j].Coefficients))
			copy(coeffs, l.Splines[i][j].Coefficients)
			result[i][j] = coeffs
		}
	}
	return result
}

func slicesToLayer(l *KANLayer, data [][][]float64) error {
	if len(data) != l.InputDim {
		return fmt.Errorf("input dim mismatch: got %d want %d", len(data), l.InputDim)
	}
	for i, row := range data {
		if len(row) != l.OutputDim {
			return fmt.Errorf("output dim mismatch at input %d: got %d want %d", i, len(row), l.OutputDim)
		}
		for j, coeffs := range row {
			if len(coeffs) != len(l.Splines[i][j].Coefficients) {
				return fmt.Errorf("coeff len mismatch at [%d][%d]", i, j)
			}
			copy(l.Splines[i][j].Coefficients, coeffs)
		}
	}
	return nil
}

// DefaultKAN returns a KAN initialized with default heuristic weights.
// InputDim=5 (confidence, rel_area, aspect_ratio, edge_proximity, overlap_density)
// HiddenDim=8, GridSize=5.
func DefaultKAN() *KAN {
	return NewKAN(5, 8, 5)
}
