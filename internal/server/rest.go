// Package server provides the REST API for trust-lens.
package server

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/timholm/trust-lens/internal/config"
	"github.com/timholm/trust-lens/internal/detect"
	"github.com/timholm/trust-lens/internal/export"
	"github.com/timholm/trust-lens/internal/trust"
)

// Server is the REST API server.
type Server struct {
	cfg    config.Config
	kan    *trust.KAN
	mux    *http.ServeMux
}

// New creates a new Server with the given config and KAN model.
func New(cfg config.Config, kan *trust.KAN) *Server {
	s := &Server{cfg: cfg, kan: kan}
	s.mux = http.NewServeMux()
	s.mux.HandleFunc("/health", s.handleHealth)
	s.mux.HandleFunc("/analyze", s.handleAnalyze)
	return s
}

// ListenAndServe starts the HTTP server.
func (s *Server) ListenAndServe(addr string) error {
	log.Printf("trust-lens REST server listening on %s", addr)
	srv := &http.Server{
		Addr:         addr,
		Handler:      loggingMiddleware(s.mux),
		ReadTimeout:  30 * time.Second,
		WriteTimeout: 30 * time.Second,
	}
	return srv.ListenAndServe()
}

// analyzeRequest is the JSON body for POST /analyze.
type analyzeRequest struct {
	ImageWidth  float64                  `json:"image_width"`
	ImageHeight float64                  `json:"image_height"`
	Detections  []map[string]interface{} `json:"detections"`
	// YOLO format string alternative.
	YOLOText string `json:"yolo_text"`
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	fmt.Fprintln(w, `{"status":"ok"}`)
}

func (s *Server) handleAnalyze(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req analyzeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid JSON: %v", err), http.StatusBadRequest)
		return
	}

	iw := req.ImageWidth
	ih := req.ImageHeight
	if iw == 0 {
		iw = s.cfg.ImageWidth
	}
	if ih == 0 {
		ih = s.cfg.ImageHeight
	}

	var dets []detect.Detection
	var err error

	if req.YOLOText != "" {
		dets, err = detect.ParseYOLOString(req.YOLOText, iw, ih, nil)
		if err != nil {
			http.Error(w, fmt.Sprintf("parse YOLO: %v", err), http.StatusBadRequest)
			return
		}
	} else if len(req.Detections) > 0 {
		dets, err = detect.ParseJSON(req.Detections, iw, ih)
		if err != nil {
			http.Error(w, fmt.Sprintf("parse detections: %v", err), http.StatusBadRequest)
			return
		}
	} else {
		http.Error(w, "provide 'detections' or 'yolo_text'", http.StatusBadRequest)
		return
	}

	// Filter by confidence threshold.
	filtered := make([]detect.Detection, 0, len(dets))
	for _, d := range dets {
		if d.Confidence >= s.cfg.ConfidenceThreshold {
			filtered = append(filtered, d)
		}
	}

	// Apply NMS.
	nmsed := detect.NMS(filtered, s.cfg.NMSThreshold, false)

	// Compute trust.
	features := trust.ExtractAll(nmsed)
	attrs := make([]trust.Attribution, len(nmsed))
	for i, f := range features {
		attrs[i] = trust.Compute(s.kan, f)
	}

	result := export.BuildResult(nmsed, attrs)
	w.Header().Set("Content-Type", "application/json")
	if err := export.WriteJSON(w, result); err != nil {
		log.Printf("write response: %v", err)
	}
}

func loggingMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		next.ServeHTTP(w, r)
		log.Printf("%s %s %s", r.Method, r.URL.Path, strings.TrimSpace(time.Since(start).String()))
	})
}
