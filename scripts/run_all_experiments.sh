#!/bin/bash

set -e

echo "=========================================================="
echo " Starting PointNet Progressive IMP Double Sparsity Suite"
echo " (12 Trajectories x 4 Rounds = 48 Training Cycles)"
echo " Environment: $(python --version 2>&1 || echo 'Python not found')"
echo " Working Dir: $(pwd)"
echo "=========================================================="

# Run all 12 progressive IMP trajectories with automatic checkpoint recovery
python scripts/run_experiment.py --device cuda

echo ""
echo "=========================================================="
echo " All 48 experiment cycles finished successfully!"
echo " Computing Two-Way ANOVA, Tukey HSD, and TOST Equivalence..."
echo "=========================================================="

python scripts/evaluate.py --results outputs/results.csv --output outputs/statistical_report.md

echo "Done! Statistical report generated at outputs/statistical_report.md"
