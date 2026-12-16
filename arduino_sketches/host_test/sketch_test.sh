#!/bin/bash
# End-to-end test of window_fl.ino on the PC (built by `make sketch-test`):
#   1. board A trains, then runs live inference on a real recording played
#      through the stubbed PDM mic + IMU; detections are listed next to labels
#   2. boards A and B (two processes) run FedAvg over a simulated BLE link and
#      must end every round with the identical global model.
set -euo pipefail
cd "$(dirname "$0")"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

REC=${REC:-../Data/dataset_peng/20261207_230657_win1_s01_open_close_2}
DUR=$(python3 -c "import wave;w=wave.open('$REC/audio.wav');print(w.getnframes()/w.getframerate())")

echo "=== 1. board A: train, then live inference on $(basename "$REC") (${DUR}s) ==="
printf '0 train 40\n0.01 infer\n%s stop\n' "$DUR" > "$TMP/a_live.txt"
./sketch_sim_a --script "$TMP/a_live.txt" --rec "$REC" --max-s 1000 > "$TMP/a_live.log"
grep -E "Validation set|FINAL test set|Done in|-> |stopped" "$TMP/a_live.log"
echo "--- ground-truth labels (window t = end of the 1 s window; last 25% of this recording is held out) ---"
tail -n +2 "$REC/labels.csv" | awk -F, '{printf "  %7.2f - %7.2f  %s\n", $1, $2, $3}'

echo
echo "=== 2. FedAvg between board A and board B over simulated BLE ==="
printf '0 fed\n' > "$TMP/b.txt"
printf '0 reset\n0 fed 5 2\n' > "$TMP/a.txt"
./sketch_sim_b --script "$TMP/b.txt" --sock "$TMP/ble.sock" --max-s 1e12 > "$TMP/b.log" &
BPID=$!
sleep 0.5
./sketch_sim_a --script "$TMP/a.txt" --sock "$TMP/ble.sock" > "$TMP/a.log"
wait $BPID
echo "--- board A ---"; grep -E "^round|Connected|finished|Validation set|FINAL test set" "$TMP/a.log"
echo "--- board B ---"; grep -E "^round|Connected|finished|Validation set|idle" "$TMP/b.log"

FA=$(grep -o "model [0-9a-f]\{8\}" "$TMP/a.log" | awk '{print $2}' | tr '\n' ' ')
FB=$(grep -o "model [0-9a-f]\{8\}" "$TMP/b.log" | awk '{print $2}' | tr '\n' ' ')
echo
if [[ -n "$FA" && "$FA" == "$FB" ]]; then
  echo "PASS: both boards hold the identical global model after every round ($FA)"
else
  echo "FAIL: model fingerprints differ"; echo "  A: $FA"; echo "  B: $FB"; exit 1
fi
