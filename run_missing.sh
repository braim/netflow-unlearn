#!/usr/bin/env bash
# Runs every experiment that still has no result, one after another. EXPERIMENTS.md
# says what each one is for and how long it takes. On the DGX, inside tmux:
#
#     bash run_missing.sh
#
# If it stops for any reason, start it again: finished experiments are skipped,
# optional stages continue where they stopped, and an unfinished main run is
# renamed and repeated. Nothing is deleted and no finished result changes. Only
# the tables in V2_2M/random_deletion get extra rows; the old ones are kept in
# V2_2M/random_deletion/old_tables.
#
# After every experiment it packs all tables into results_for_mac.tgz.

cd "$(dirname "$0")" || exit 1
[ -f .venv/bin/activate ] && . .venv/bin/activate
set -u
export PYTHONUNBUFFERED=1  # show progress at once

results=artifacts/netflow_unlearning
big_run=$results/V2_2M
log=$results/run_missing.log
methods="retain_finetune retain_finetune_timed ssd_canonical dc_ssd scrub_r"
steps=13
step=0
failed=""

stop() {
  echo "STOPPED: $*"
  exit 1
}

gpu_works() {
  python -c "import sys, torch; sys.exit(not torch.cuda.is_available())"
}

experiment() {  # TITLE COMMAND...  A failure does not stop the experiments after it.
  step=$((step + 1))
  echo
  echo "=== $step of $steps: $1 (started $(date '+%a %d %b %H:%M'))"
  shift
  gpu_works || stop "the GPU does not answer any more. Restart the DGX, then start this again."
  "$@" || {
    echo "=== $step of $steps FAILED, going on with the next one"
    failed="$failed $step"
  }
  pack
}

pack() {  # Tables and the log. The models stay on the DGX.
  local names="" name
  for name in V2_2M V2_2M_short{1,2,5} large_250K split_{1..5}; do
    [ -e "$results/$name/completed.json" ] && names="$names $name"
  done
  cp "$log" "$results/run_log.txt"
  tar -czf results_for_mac.tmp --exclude='*.pt' --exclude='*.npz' \
    -C "$results" run_log.txt $names && mv results_for_mac.tmp results_for_mac.tgz
}

missing() {  # Results on the list in EXPERIMENTS.md that do not exist yet.
  local name file
  while read -r name file; do
    [ -e "$file" ] || echo "$name"
  done < <(grep -E '^([a-f]|large)-[a-z0-9-]+ +artifacts/' EXPERIMENTS.md)
}

main_run() {  # NAME "STAGES" OPTIONS...
  local folder=$results/$1 stages=$2
  shift 2
  if [ -e "$folder/completed.json" ]; then
    netflow-unlearn extras "$folder" $stages  # skips the finished ones
    return
  fi
  if [ -e "$folder" ]; then  # a main run cannot continue after an interruption
    mv "$folder" "${folder}_unfinished_$(date +%Y%m%d_%H%M%S)" || return 1
  fi
  netflow-unlearn run "$@" --run-dir "$folder" --extras $stages
}

settings() {  # FILE CHANGE OPTIONS...
  local file=$1 change=$2
  shift 2
  netflow-unlearn config "$file" --mode full --data-dir datasets "$@" &&
    python -c "import json; c = json.load(open('$file')); $change; json.dump(c, open('$file', 'w'), indent=2)"
}

short_retraining() {  # EPOCHS
  settings "short_$1.json" "c['training']['epochs'] = $1" \
    --methods rollback_repair --ssd-alpha-sweep --scrub-lr-sweep &&
    main_run "V2_2M_short$1" "false-alarms retrain-noise" --config "short_$1.json"
}

new_split() {  # NUMBER
  settings "split_$1.json" \
    "c['data']['seed'] = $1; c['training']['seeds'] = [$1]; c['data']['strict_protocol'] = c['training']['strict_unlearning_protocol'] = False" \
    --methods $methods --ssd-alpha-sweep 2 --scrub-lr-sweep &&
    main_run "split_$1" "false-alarms sum-detector separate-models" --config "split_$1.json"
}

conversation_control() {
  local folder=$big_run/random_deletion
  if [ -e "$folder/completed.json" ] && ! grep -q conversations "$folder/completed.json"; then
    # Keep the tables of the first two controls, and let the stage open again.
    mkdir -p "$folder/old_tables" &&
      cp -p "$folder"/*.csv "$folder/old_tables/" &&
      mv "$folder/settings.json" "$folder/completed.json" "$folder/old_tables/" || return 1
  fi
  netflow-unlearn extras "$big_run" random-deletion --controls random class-matched conversations
}

sisa() {  # RUNS...  A run that fails does not stop the others.
  local name status=0
  for name in "$@"; do
    echo "--- $name"
    netflow-unlearn extras "$results/$name" separate-models sisa || status=1
  done
  return $status
}

main() {
  command -v netflow-unlearn > /dev/null || stop "netflow-unlearn is not installed here."
  gpu_works || stop "no NVIDIA GPU here. Run this on the DGX, not on the Mac."
  [ -n "${TMUX:-}" ] || stop "type tmux first. Otherwise the run ends when your connection drops."
  if pgrep -f "bin/netflow-unlearn (run|extras|sequence)" > /dev/null; then
    stop "another netflow-unlearn command is running. Wait for it, or the timings are not valid."
  fi
  python -c "import os, sys, netflow_unlearning.sisa as m
sys.exit(not os.path.samefile(m.__file__, 'src/netflow_unlearning/sisa.py'))" 2> /dev/null ||
    stop "netflow-unlearn does not use the new code in this folder. Unpack code_for_dgx.tgz again."
  [ -e "$big_run/completed.json" ] || stop "the finished run $big_run is not here."

  exec > >(tee -a "$log") 2>&1
  trap 'stop "by you. Start it again at any time."' INT
  local todo=$(missing | xargs)
  echo "Still to run: ${todo:-nothing}"
  echo "Everything else has a result and is skipped."
  echo "Checking that the datasets are the ones of $big_run (a few minutes)"
  python -c "from netflow_unlearning.stage import FinishedRun; FinishedRun.open('$big_run').prepared" ||
    stop "the datasets are missing, or differ from those of $big_run."

  experiment "sums detector and one model per network" \
    netflow-unlearn extras "$big_run" sum-detector separate-models
  for epochs in 1 2 5; do
    experiment "short retraining, $epochs of 20 epochs" short_retraining "$epochs"
  done
  experiment "conversation control" conversation_control
  experiment "large models" \
    main_run large_250K "false-alarms retrain-noise sum-detector" \
    --mode full --model-scale large --sample-rows 250000 --data-dir datasets \
    --methods $methods --ssd-alpha-sweep 2 --scrub-lr-sweep
  for number in 1 2 3 4 5; do
    experiment "new data split $number of 5" new_split "$number"
  done
  experiment "SISA on the 2M run and the five splits, about 40 minutes" \
    sisa V2_2M split_{1..5}
  experiment "one model per network and SISA with the large models, about 1.5 hours" \
    sisa large_250K

  echo
  todo=$(missing | xargs)
  if [ -n "$failed$todo" ]; then
    stop "not everything worked. Missing results: ${todo:-none}. Failed steps:${failed:- none}. Start this again once. If it happens again, give Claude results_for_mac.tgz"
  fi
  echo "ALL DONE. Now give Claude the file results_for_mac.tgz"
}

main
exit
