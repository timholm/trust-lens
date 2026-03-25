// Package cmd implements the trust-lens CLI.
package cmd

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"
)

var (
	cfgFile   string
	modelPath string
	verbose   bool
)

var rootCmd = &cobra.Command{
	Use:   "trust-lens",
	Short: "KAN-based trust scoring sidecar for YOLO object detections",
	Long: `trust-lens computes interpretable trust scores for YOLO object detections
using a Kolmogorov-Arnold Network (KAN). Each detection receives a trust score
in [0,1] along with per-feature attributions explaining which geometric and
semantic properties support or undermine the detection's reliability.`,
}

// Execute runs the root command.
func Execute() {
	if err := rootCmd.Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func init() {
	rootCmd.PersistentFlags().StringVar(&cfgFile, "config", "", "config file (JSON)")
	rootCmd.PersistentFlags().StringVar(&modelPath, "model", "", "KAN model file (JSON); uses default heuristic if empty")
	rootCmd.PersistentFlags().BoolVarP(&verbose, "verbose", "v", false, "verbose output")
}
