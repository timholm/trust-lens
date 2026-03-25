package cmd

import (
	"fmt"

	"github.com/spf13/cobra"
	"github.com/timholm/trust-lens/internal/config"
	"github.com/timholm/trust-lens/internal/server"
	"github.com/timholm/trust-lens/internal/trust"
)

var (
	serverPort int
)

var serveCmd = &cobra.Command{
	Use:   "serve",
	Short: "Start the trust-lens REST API server",
	Long: `Starts an HTTP server that accepts POST /analyze requests with YOLO detections
and returns trust scores with KAN attributions.

POST /analyze body (JSON):
  {
    "image_width": 1920,
    "image_height": 1080,
    "yolo_text": "0 0.9 0.5 0.5 0.1 0.2\n..."
  }

Or with structured detections:
  {
    "image_width": 1920,
    "image_height": 1080,
    "detections": [
      {"class_id": 0, "confidence": 0.9, "x": 0.5, "y": 0.5, "w": 0.1, "h": 0.2}
    ]
  }

GET /health returns {"status":"ok"}.`,
	RunE: runServe,
}

func init() {
	serveCmd.Flags().IntVar(&serverPort, "port", 8080, "server listen port")
	rootCmd.AddCommand(serveCmd)
}

func runServe(cmd *cobra.Command, args []string) error {
	cfg, err := config.Load(cfgFile)
	if err != nil {
		return fmt.Errorf("load config: %w", err)
	}
	cfg.ServerPort = serverPort
	if modelPath != "" {
		cfg.ModelPath = modelPath
	}

	var kan *trust.KAN
	if cfg.ModelPath != "" {
		kan, err = trust.LoadModel(cfg.ModelPath)
		if err != nil {
			return fmt.Errorf("load model: %w", err)
		}
	} else {
		kan = trust.DefaultKAN()
	}

	srv := server.New(cfg, kan)
	addr := fmt.Sprintf(":%d", cfg.ServerPort)
	return srv.ListenAndServe(addr)
}
