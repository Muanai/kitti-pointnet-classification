#!/bin/bash

set -e

echo "=========================================================="
echo " Starting PointNet Double Sparsity Experiments (48 Runs)"
echo " Environment: $(python --version 2>&1 || echo 'Python not found')"
echo " Working Dir: $(pwd)"
echo "=========================================================="

SEEDS=(42 1337 2026)
DATA_POINTS=(1024 512 256 128)
MODEL_SPARSITIES=(100 80 50 20)

TOTAL_RUNS=48
CURRENT_RUN=0

for SEED in "${SEEDS[@]}"; do
  for POINTS in "${DATA_POINTS[@]}"; do
    for SPARSITY in "${MODEL_SPARSITIES[@]}"; do
      CURRENT_RUN=$((CURRENT_RUN + 1))
      RUN_ID="data${POINTS}_model${SPARSITY}_seed${SEED}"

      echo ""
      echo "----------------------------------------------------------"
      echo "[$CURRENT_RUN / $TOTAL_RUNS] Executing isolated process: $RUN_ID"
      echo "----------------------------------------------------------"

      # Execute as an independent Python process
      python scripts/run_experiment.py --single-run "$RUN_ID"

    done
  done
done

echo ""
echo "=========================================================="
echo " All 48 experiments finished successfully!"
echo " Computing Two-Way ANOVA and Tukey HSD statistics..."
echo "=========================================================="

python scripts/evaluate.py --results outputs/results.csv --output outputs/statistical_report.md

echo "Done! Statistical report generated at outputs/statistical_report.md"
