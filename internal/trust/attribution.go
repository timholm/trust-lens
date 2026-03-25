package trust

import "math"

// Attribution holds the per-feature contribution to the trust score.
// Positive values increase trust; negative values decrease trust.
type Attribution struct {
	// Scores maps feature name to its signed contribution.
	Scores map[string]float64
	// TrustScore is the final computed trust score in [0,1].
	TrustScore float64
	// Confidence is the raw detector confidence (for reference).
	Confidence float64
}

// Dominant returns the feature name with the largest absolute contribution.
func (a Attribution) Dominant() string {
	best := ""
	bestAbs := -1.0
	for name, v := range a.Scores {
		if abs := math.Abs(v); abs > bestAbs {
			bestAbs = abs
			best = name
		}
	}
	return best
}

// TrustCategory returns a human-readable trust level.
func (a Attribution) TrustCategory() string {
	switch {
	case a.TrustScore >= 0.75:
		return "high"
	case a.TrustScore >= 0.5:
		return "medium"
	case a.TrustScore >= 0.25:
		return "low"
	default:
		return "very_low"
	}
}

// Compute calculates per-feature attributions for a Features vector using
// the given KAN model. Attribution is done via the integrated-gradients
// approximation: attr_i = (x_i - x0_i) * mean(d_output / d_x_i) over a path
// from baseline x0 to x. For KANs, this simplifies to the sum of spline
// contributions weighted by layer-2 sensitivities.
func Compute(k *KAN, f Features) Attribution {
	x := f.Vector()
	names := FeatureNames()

	// Layer 1 contributions per input per hidden node.
	l1contrib := k.Layer1.Contribution(x)

	// Hidden activations.
	h := k.Layer1.Forward(x)
	for i := range h {
		h[i] = sigmoid(h[i])
	}

	// Layer 2 derivatives w.r.t. hidden inputs (gradient of sigmoid * spline value).
	out := k.Layer2.Forward(h)
	trustRaw := out[0]
	sigDeriv := sigmoid(trustRaw) * (1 - sigmoid(trustRaw)) // d sigmoid(z)/dz

	// Layer 2 spline derivatives at each hidden activation.
	l2deriv := make([]float64, k.Layer2.InputDim)
	for j := 0; j < k.Layer2.InputDim; j++ {
		l2deriv[j] = k.Layer2.Splines[j][0].Derivative(h[j]) * sigDeriv
	}

	// Attribution for input i = sum_j φ_{ij}(x_i) * (d output / d h_j)
	// d output / d h_j = sigDeriv * l2_spline_deriv_at_h_j * (sigmoid_deriv_at_h_j)
	// where sigmoid_deriv_at_h_j = sigmoid(h_j) * (1 - sigmoid(h_j))
	attrScores := make(map[string]float64, len(names))
	for i, name := range names {
		if i >= len(l1contrib) {
			break
		}
		attr := 0.0
		hj := k.Layer1.Forward(x) // re-use; already computed above
		for j := 0; j < k.Layer1.OutputDim; j++ {
			_ = hj
			sigmoidH := sigmoid(h[j])
			dSigmoidH := sigmoidH * (1 - sigmoidH)
			attr += l1contrib[i][j] * dSigmoidH * l2deriv[j]
		}
		attrScores[name] = attr
	}

	// Normalize attributions to sum to 1 in absolute terms.
	totalAbs := 0.0
	for _, v := range attrScores {
		totalAbs += math.Abs(v)
	}
	if totalAbs > 0 {
		for name, v := range attrScores {
			attrScores[name] = v / totalAbs
		}
	}

	return Attribution{
		Scores:     attrScores,
		TrustScore: k.Trust(f),
		Confidence: f.Confidence,
	}
}
