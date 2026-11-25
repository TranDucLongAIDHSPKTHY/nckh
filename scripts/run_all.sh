#!/usr/bin/env bash
# Runs the whole frozen workflow, in the order of section 12 of protocol/PROTOCOL.md.
# Datasets, models and seeds are read from configs/experiment.json; models with a parameter sweep
# (`tuning` in configs/<Model>.txt, enabled) are tuned first. The log and result folders come from
# config_path/config_path.py: <repo>/log and <repo>/results unless TAXSEM_LOG_ROOT / TAXSEM_RESULT_ROOT are set.
# Safe to run again after an interruption: finished runs, controls and sweep rows are skipped; an interrupted training
# run resumes from last_model.pt. The test split is opened only after the selection of every dataset is finished.
# The taxonomy sensitivity taxonomies (python -m taxsem.experiments.build_sensitivity_taxonomy) are built before the freeze.
# The companion confirmation (python -m taxsem.experiments.companion_confirmation, protocol section 10) is optional and is
# NOT run here: it needs the companion study's sealed test file, after that study has opened its test.
#
#   mkdir -p "${TAXSEM_LOG_ROOT:-log}" && bash scripts/run_all.sh >> "${TAXSEM_LOG_ROOT:-log}/run_all.log" 2>&1
#                                                      # the real run (both protocol stages must be frozen)
#   DRY_RUN=1 bash scripts/run_all.sh                    # print the commands only, run nothing
#   DEVICE=cpu bash scripts/run_all.sh                   # device: auto (default: GPU if available, otherwise CPU)
set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-auto}"
DRY_RUN="${DRY_RUN:-0}"
config() { python -c "import json; c = json.load(open('configs/$1.json', encoding='utf-8')); $2" | tr -d '\r'; }
read -r -a DATASETS <<< "$(config experiment "print(' '.join(c['datasets']))")"
read -r -a MODELS <<< "$(config experiment "print(' '.join(c['models']))")"
read -r -a SEEDS <<< "$(config experiment "print(' '.join(str(s) for s in c['seeds']))")"
read -r -a TUNED <<< "$(python -c "import sys; from taxsem import common; print(' '.join(m for m in sys.argv[1:] if (common.load_model_config(m).get('tuning') or {}).get('enabled')))" "${MODELS[@]}" | tr -d '')"
LOG_DIR="$(python -c "from taxsem import common; print(common.LOG_DIR.as_posix())" | tr -d '')"
RESULT_DIR="$(python -c "from taxsem import common; print(common.RESULT_DIR.as_posix())" | tr -d '')"

step() { echo "$(date '+%Y-%m-%d %H:%M:%S') | INFO | run_all | $*"; }
run() {
  if [ "$DRY_RUN" = "1" ]; then echo "    $*"; else "$@"; fi
}
is_tuned() { local m; for m in "${TUNED[@]}"; do [ "$m" = "$1" ] && return 0; done; return 1; }

step "Start Workflow: datasets=${DATASETS[*]} models=${MODELS[*]} seeds=${SEEDS[*]} tuned=${TUNED[*]:-none} device=$DEVICE dry_run=$DRY_RUN"
for stage in base full; do
  if ! python -c "import sys; from taxsem.protocol import freeze; sys.exit(0 if freeze.is_frozen('$stage') else 1)"; then
    if [ "$DRY_RUN" = "1" ]; then
      step "Warning: stage $stage is not frozen (a real run would stop here)"
    else
      step "Stop: stage $stage is not frozen or has changed"; exit 1
    fi
  fi
done

# 1. Base models
for ds in "${DATASETS[@]}"; do
  for model in "${MODELS[@]}"; do
    if is_tuned "$model" && [ ! -f "$LOG_DIR/$model/$ds/tuning.json" ]; then
      step "Tune: dataset=$ds model=$model"
      run python -m taxsem.training.tune --dataset "$ds" --model "$model" --device "$DEVICE"
    fi
    for seed in "${SEEDS[@]}"; do
      step "Train: dataset=$ds model=$model seed=$seed"
      run python -m taxsem.training.train --dataset "$ds" --model "$model" --seed "$seed" --device "$DEVICE"
    done
  done
done

# 2. K-means controls (the main taxonomy, then the taxonomy sensitivity variants and their coverage placebos)
step "Build Controls"
run python -m taxsem.experiments.build_controls
step "Build Controls: taxonomy sensitivity"
run python -m taxsem.experiments.build_controls --sensitivity

# 3. Validation sweep and selection
for ds in "${DATASETS[@]}"; do
  step "Sweep: dataset=$ds"
  run python -m taxsem.experiments.sweep --datasets "$ds" --device "$DEVICE"
  step "Sweep: dataset=$ds (taxonomy sensitivity)"
  run python -m taxsem.experiments.sweep --datasets "$ds" --sensitivity --device "$DEVICE"
done
step "Select Configurations"
run python -m taxsem.experiments.select_configs
step "Select Configurations: taxonomy sensitivity"
run python -m taxsem.experiments.select_configs --sensitivity

# 4. Test, opened once per dataset (the taxonomy sensitivity variant and its placebos are scored in the same opening)
for ds in "${DATASETS[@]}"; do
  if [ -f "$RESULT_DIR/$ds/test_manifest.json" ]; then
    step "Skip Test: dataset=$ds (already opened)"
  else
    step "Test: dataset=$ds"
    run python -m taxsem.experiments.final_test --dataset "$ds" --device "$DEVICE"
  fi
done

# 5. Statistics
step "Statistics"
run python -m taxsem.experiments.analyze
step "Workflow Finished"
