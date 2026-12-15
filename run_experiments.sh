#!/usr/bin/env bash
# Run every experiment for the revised manuscript, then build the report.
#
#   bash run_experiments.sh              # all stages
#   STAGES="3 4" bash run_experiments.sh # only some stages
#
# Stages (each one is resumable: finished models are skipped if the job is resubmitted)
#   0  data summary (Table 1)
#   1  computational complexity: parameters, FLOPs, GPU and CPU inference time (Table 5)
#   2  segment-level hold-out, 19 channels, original training setting (Table 3, Figs. 6-7)
#   3  subject-wise 5-fold CV, main configuration (EEG only + regularisation)
#   4  leave-one-subject-out, main configuration (Table 4)
#   5  ECG ablation: subject-wise 5-fold with all 19 channels (compare with stage 3)
#   6  seed repeats (1, 2, 3) of the 1D-CNN-GRU and 1D-CNN-LSTM LOSO (run-to-run variability)
#   7  optional: regularised LOSO (dropout 0.3, weight decay 1e-4), EEG only -- not in the default list
#   8  nested Optuna hyperparameter tuning (outer subject-wise 5-fold, inner 3-fold, TRIALS per fold, default 20),
#      EEG only, 1D-CNN-GRU and 1D-CNN-LSTM
#   R  report (tables, figures, MANUSCRIPT_NUMBERS.md) -- always run at the end
set -uo pipefail
cd "$(dirname "$0")"
source activate_env.sh 2>/dev/null || true

# QUICK=1 checks the whole chain in a few minutes (2 epochs, 1D-CNN-GRU only, separate folders)
if [ "${QUICK:-0}" = "1" ]; then
  OUT=${OUT:-results_quick}; STAGES=${STAGES:-"0 1 2 3 8"}; MODELS=${MODELS:-1D-CNN-GRU}; TUNE_MODELS=${TUNE_MODELS:-1D-CNN-GRU}
  EPOCHS=2; HOLDOUT_EPOCHS=2; PATIENCE=0; REPORT_DIR=report_quick; CX_RUNS=20; TRIALS=2; WORKERS=${WORKERS:-2}
fi
DATA=${DATA:-data/CUK-IMHANS}
OUT=${OUT:-results}
STAGES=${STAGES:-"0 1 2 3 4 5 6 8"}
MODELS=${MODELS:-"LSTM GRU 1D-CNN-LSTM 1D-CNN-GRU"}

# ---- main configuration (subject-wise experiments) -------------------------------
DROPOUT=${DROPOUT:-0}            # dropout after the recurrent layer and after FC1 (0 = architecture as in the paper)
WD=${WD:-0}                      # AdamW weight decay (0 = plain Adam)
LR=${LR:-1e-3}
BATCH=${BATCH:-32}
EPOCHS=${EPOCHS:-100}
PATIENCE=${PATIENCE:-25}         # early stopping: stop after 25 epochs without val-loss improvement
TRIALS=${TRIALS:-20}             # stage 8: Optuna trials per outer fold
WORKERS=${WORKERS:-4}            # parallel training processes sharing the GPU (1 = sequential)
TUNE_MODELS=${TUNE_MODELS:-"1D-CNN-GRU 1D-CNN-LSTM"}
SEEDS=${SEEDS:-"1 2 3"}          # stage 6 (with the main run, seed 42, this gives 4 runs per model)
# ---- original setting for the segment-level hold-out (stage 2) -------------------
HOLDOUT_EPOCHS=${HOLDOUT_EPOCHS:-100}   # fixed epochs, no early stopping (the hold-out set is the test set)

REPORT_DIR=${REPORT_DIR:-report}
CX_RUNS=${CX_RUNS:-200}
mkdir -p "$OUT" logs
COMMON="--data-dir $DATA --out $OUT --lr $LR --batch $BATCH"
SUBJ="$COMMON --epochs $EPOCHS --patience $PATIENCE --dropout $DROPOUT --weight-decay $WD"
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/progress.log; }

# run SCRIPT ARGS... in $WORKERS parallel processes (each takes a share of the folds),
# then once more without sharding to combine the fold checkpoints into results.json
par() {
  local script=$1; shift
  local tag="stage${S}"
  if [ "$WORKERS" -gt 1 ]; then
    local pids=()
    for i in $(seq 0 $((WORKERS - 1))); do
      python "$script" "$@" --shard "$i" --nshards "$WORKERS" >> "logs/${tag}_worker${i}.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || log "a worker exited with an error (see logs/${tag}_worker*.log)"; done
  fi
  python "$script" "$@"
}
python - <<'EOF' | tee -a logs/progress.log
import torch; print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
                    "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
EOF

for S in $STAGES; do
  case $S in
    0) log "stage 0: data summary"
       python data.py --summary "$DATA"            | tee logs/stage0_summary_19ch.txt
       python data.py --summary "$DATA" --eeg-only | tee logs/stage0_summary_18ch.txt ;;
    1) log "stage 1: complexity"
       python complexity.py --channels 18 --runs $CX_RUNS --out-prefix "$OUT/complexity_18ch" | tee logs/stage1_complexity_18ch.txt
       python complexity.py --channels 19 --runs $CX_RUNS --out-prefix "$OUT/complexity_19ch" | tee logs/stage1_complexity_19ch.txt ;;
    2) log "stage 2: hold-out (19 ch, original setting)"
       par train_eval.py $COMMON --mode holdout --epochs $HOLDOUT_EPOCHS --patience 0 --models $MODELS --save-models \
           | tee logs/stage2_holdout.txt ;;
    3) log "stage 3: 5-fold subject-wise (EEG only, main config)"
       par train_eval.py $SUBJ --mode gkfold --folds 5 --eeg-only --models $MODELS | tee logs/stage3_gkfold5.txt ;;
    4) log "stage 4: LOSO (EEG only, main config)"
       par train_eval.py $SUBJ --mode loso --eeg-only --models $MODELS | tee logs/stage4_loso.txt ;;
    5) log "stage 5: ECG ablation, 5-fold with all 19 channels"
       par train_eval.py $SUBJ --mode gkfold --folds 5 --models $MODELS | tee logs/stage5_gkfold5_19ch.txt ;;
    6) log "stage 6: seed repeats, hybrid models, LOSO (EEG only)"
       for sd in $SEEDS; do
         par train_eval.py $SUBJ --mode loso --eeg-only --models 1D-CNN-GRU 1D-CNN-LSTM --seed $sd | tee logs/stage6_loso_seed$sd.txt
       done ;;
    7) log "stage 7: regularised LOSO (dropout 0.3, wd 1e-4)"
       par train_eval.py $COMMON --epochs $EPOCHS --patience $PATIENCE --dropout 0.3 --weight-decay 1e-4 \
           --mode loso --eeg-only --models $MODELS | tee logs/stage7_loso_reg.txt ;;
    8) log "stage 8: nested Optuna tuning ($TRIALS trials per outer fold)"
       par tune_optuna.py --data-dir "$DATA" --out "$OUT" --eeg-only --models $TUNE_MODELS \
           --trials $TRIALS --epochs $EPOCHS --patience $PATIENCE | tee logs/stage8_optuna.txt ;;
    *) echo "unknown stage $S" ;;
  esac
done

log "report"
python make_report.py --results "$OUT" --out "$REPORT_DIR" | tee -a logs/progress.log
log "done. Copy the '$REPORT_DIR' folder (and optionally 'results') back and send it for the manuscript update."
