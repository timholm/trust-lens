package trust

import "math"

// BSpline implements a uniform cubic B-spline (order 3) for use as a
// learnable activation function in a KAN layer.
// The spline is defined on the interval [0, 1] with a configurable number
// of control points (grid resolution).
type BSpline struct {
	// Coefficients are the control point values; len = GridSize + Order.
	Coefficients []float64
	// GridSize is the number of uniform grid intervals.
	GridSize int
	// Order is the polynomial order (3 = cubic).
	Order int
}

// NewBSpline creates a B-spline with the given grid size and initializes
// coefficients to zero.
func NewBSpline(gridSize int) *BSpline {
	order := 3
	n := gridSize + order // number of basis functions
	return &BSpline{
		Coefficients: make([]float64, n),
		GridSize:     gridSize,
		Order:        order,
	}
}

// NewLinearBSpline creates a B-spline initialized to approximate a linear
// function y = scale*x + bias over [0,1].
func NewLinearBSpline(gridSize int, scale, bias float64) *BSpline {
	s := NewBSpline(gridSize)
	n := len(s.Coefficients)
	for i := 0; i < n; i++ {
		t := float64(i) / float64(n-1)
		s.Coefficients[i] = scale*t + bias
	}
	return s
}

// Eval evaluates the B-spline at x ∈ [0, 1] using de Boor's algorithm
// with a uniform knot vector.
// The knot vector has G + 2*(Order+1) - 1 = G + 2*Order + 1 knots with
// clamped ends (repeated knots at 0 and 1).
func (s *BSpline) Eval(x float64) float64 {
	// Clamp input.
	if x < 0 {
		x = 0
	}
	if x > 1 {
		x = 1
	}

	k := s.Order
	G := s.GridSize
	n := G + k // number of basis functions = len(Coefficients)

	// Build clamped uniform knot vector: k+1 zeros, G-1 interior points, k+1 ones.
	// Total knots = n + k + 1 = G + 2k + 1
	knots := make([]float64, n+k+1)
	for i := 0; i <= k; i++ {
		knots[i] = 0.0
	}
	for i := 1; i < G; i++ {
		knots[k+i] = float64(i) / float64(G)
	}
	for i := n; i <= n+k; i++ {
		knots[i] = 1.0
	}

	// Find knot span index m such that knots[m] <= x < knots[m+1].
	// For x == 1, use the last valid span.
	m := k
	for m < n && knots[m+1] <= x {
		m++
	}
	if m >= n {
		m = n - 1
	}

	// De Boor's algorithm.
	d := make([]float64, k+1)
	for j := 0; j <= k; j++ {
		idx := m - k + j
		if idx >= 0 && idx < len(s.Coefficients) {
			d[j] = s.Coefficients[idx]
		}
	}
	for r := 1; r <= k; r++ {
		for j := k; j >= r; j-- {
			left := m - k + j
			denom := knots[left+k-r+1] - knots[left]
			if denom == 0 {
				continue
			}
			alpha := (x - knots[left]) / denom
			d[j] = (1-alpha)*d[j-1] + alpha*d[j]
		}
	}
	return d[k]
}

// Derivative estimates the derivative of the spline at x using central differences.
func (s *BSpline) Derivative(x float64) float64 {
	eps := 1e-5
	xlo := x - eps
	xhi := x + eps
	if xlo < 0 {
		xlo = 0
		xhi = 2 * eps
	}
	if xhi > 1 {
		xhi = 1
		xlo = 1 - 2*eps
	}
	return (s.Eval(xhi) - s.Eval(xlo)) / (xhi - xlo)
}

// sigmoid computes the logistic sigmoid function.
func sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}
