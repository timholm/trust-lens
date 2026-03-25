package cmd

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"
	"github.com/timholm/trust-lens/internal/config"
	"github.com/timholm/trust-lens/internal/detect"
	"github.com/timholm/trust-lens/internal/export"
	"github.com/timholm/trust-lens/internal/trust"
)

var (
	imageWidth  float64
	imageHeight float64
	nmsThresh   float64
	confThresh  float64
	classFile   string
	outputFmt   string
	noNMS       bool
)

var analyzeCmd = &cobra.Command{
	Use:   "analyze [input-file]",
	Short: "Analyze a YOLO detection file and compute trust scores",
	Long: `Reads YOLO format detections (class_id confidence cx cy w h per line),
computes per-detection trust scores and feature attributions using a KAN model,
and outputs results as JSON.

If no input file is provided, reads from stdin.

Example:
  trust-lens analyze detections.txt --image-width 1920 --image-height 1080
  cat detections.txt | trust-lens analyze --image-width 640 --image-height 640`,
	RunE: runAnalyze,
}

func init() {
	analyzeCmd.Flags().Float64Var(&imageWidth, "image-width", 640, "source image width in pixels")
	analyzeCmd.Flags().Float64Var(&imageHeight, "image-height", 640, "source image height in pixels")
	analyzeCmd.Flags().Float64Var(&nmsThresh, "nms-threshold", 0.45, "IoU threshold for NMS")
	analyzeCmd.Flags().Float64Var(&confThresh, "conf-threshold", 0.25, "minimum confidence threshold")
	analyzeCmd.Flags().StringVar(&classFile, "classes", "", "path to class names file (one name per line)")
	analyzeCmd.Flags().StringVar(&outputFmt, "format", "json", "output format: json or jsonl")
	analyzeCmd.Flags().BoolVar(&noNMS, "no-nms", false, "skip NMS (use all detections)")
	rootCmd.AddCommand(analyzeCmd)
}

func runAnalyze(cmd *cobra.Command, args []string) error {
	// Load config.
	cfg, err := config.Load(cfgFile)
	if err != nil {
		return fmt.Errorf("load config: %w", err)
	}
	// CLI flags override config.
	cfg.ImageWidth = imageWidth
	cfg.ImageHeight = imageHeight
	cfg.NMSThreshold = nmsThresh
	cfg.ConfidenceThreshold = confThresh
	if modelPath != "" {
		cfg.ModelPath = modelPath
	}
	if classFile != "" {
		cfg.ClassNamesFile = classFile
	}

	// Load class names.
	var classes detect.ClassNames
	if cfg.ClassNamesFile != "" {
		classes, err = config.LoadClassNames(cfg.ClassNamesFile)
		if err != nil {
			return err
		}
	}

	// Open input.
	var input *os.File
	if len(args) > 0 {
		input, err = os.Open(args[0])
		if err != nil {
			return fmt.Errorf("open input: %w", err)
		}
		defer input.Close()
	} else {
		input = os.Stdin
	}

	// Parse detections.
	dets, err := detect.ParseYOLO(input, cfg.ImageWidth, cfg.ImageHeight, classes)
	if err != nil {
		return fmt.Errorf("parse detections: %w", err)
	}

	// Filter by confidence.
	filtered := make([]detect.Detection, 0, len(dets))
	for _, d := range dets {
		if d.Confidence >= cfg.ConfidenceThreshold {
			filtered = append(filtered, d)
		}
	}

	// Apply NMS.
	var final []detect.Detection
	if noNMS {
		final = filtered
	} else {
		final = detect.NMS(filtered, cfg.NMSThreshold, false)
	}

	// Load KAN model.
	var kan *trust.KAN
	if cfg.ModelPath != "" {
		kan, err = trust.LoadModel(cfg.ModelPath)
		if err != nil {
			return fmt.Errorf("load model: %w", err)
		}
	} else {
		kan = trust.DefaultKAN()
	}

	// Compute trust scores.
	features := trust.ExtractAll(final)
	attrs := make([]trust.Attribution, len(final))
	for i, f := range features {
		attrs[i] = trust.Compute(kan, f)
	}

	if verbose {
		fmt.Fprintf(os.Stderr, "detections: raw=%d filtered=%d after-nms=%d\n",
			len(dets), len(filtered), len(final))
	}

	// Output results.
	result := export.BuildResult(final, attrs)
	switch outputFmt {
	case "jsonl":
		return export.WriteJSONLine(os.Stdout, result)
	default:
		return export.WriteJSON(os.Stdout, result)
	}
}
