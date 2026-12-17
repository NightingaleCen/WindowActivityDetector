# On-device training and federated learning

Arduino sketch (`window_fl/`) for the Nano 33 BLE Sense that trains a small 3-8-4 MLP on the board, runs live inference, supports on-device updates (`learn`), and runs FedAvg with a second board over BLE. The feature extraction and training code (`features.c`, `train.c`) is plain C99 shared with the PC test harness in `host_test/`.

## Structure

```text
arduino_sketches/
├── window_fl/                 Arduino sketch (open in Arduino IDE)
│   ├── window_fl.ino          Serial commands, live sensing, BLE FedAvg
│   ├── features.c/.h          Streaming feature extractor
│   ├── train.c/.h             MLP, SGD, local normalization, FedAvg
│   ├── ble_protocol.h         BLE message format
│   ├── perf.h                 Cycle counter, memory stats, stack probe
│   ├── wad_config.h           Window size, selected features, hidden units
│   ├── wad_dataset_a/b.h      Exported train/val features per board
│   └── wad_final_a.h          Optional final test set for board A
└── host_test/                 PC unit tests, simulation, and dataset export
```

## Setup and flashing

1. In Arduino IDE 2, install **Arduino Mbed OS Nano Boards** (Boards Manager) and **ArduinoBLE** + **Arduino_LSM9DS1** (Library Manager). For a Rev2 board, install **Arduino_BMI270_BMM150** and set `BOARD_REV 2` at the top of `window_fl.ino`.
2. Close any capture script holding the serial port, open `arduino_sketches/window_fl/window_fl.ino`, set `#define BOARD_ID 'A'` (or `'B'` for the second board), and upload to **Arduino Nano 33 BLE**.
3. Open Serial Monitor at **115200 baud** with **Newline** line ending.

## Serial commands

- `train`: 40 epochs of SGD on the board's training set, then prints validation accuracy and confusion matrix.
- `eval` / `eval test`: evaluate on validation set (or `wad_final_a.h` on board A).
- `infer` / `infer all` / `stop`: live classification (1 s window every 0.25 s, majority vote over 3). LED colors: green = open, blue = close, red = knock, off = background.
- `learn <open|close|knock|background>`: during `infer`, trains on the strongest recent window from the last 3 s.
- `fed [rounds epochs]`: run BLE FedAvg (default 20 rounds, 2 local epochs). Start `fed` on board B first, then `reset` and `fed` on board A within 30 s. Matching `model xxxxxxxx` hashes confirm both boards hold the same weights.
- `bench [reps]` / `mem`: timing (DWT cycle counter) and Mbed OS stack/heap stats.
- `status`, `weights`, `reset`: print model info, dump weights, or re-initialize weights.

Weights are kept in RAM, so resetting or unplugging the board clears them. For two boards at once on macOS, `screen /dev/cu.usbmodemXXXX 115200` works alongside the IDE Serial Monitor (quit with `Ctrl-A`, `K`, `y`).

## Benchmark logging

`host/bench_log.py` logs `BENCH,`, `MEM,`, `FED,`, and `FEDB,` serial lines to CSV under `data/bench/` (close Serial Monitor first):

```bash
uv run python -m host.bench_log --port /dev/ttyACM0 --board A --cmd "bench 200" --cmd mem
uv run python -m host.bench_log --port /dev/ttyACM1 --board B --cmd fed --idle 0 --max-time 900
uv run python -m host.bench_log --port /dev/ttyACM0 --board A --cmd reset --cmd "fed 20 2" --idle 60
```

## PC tests and dataset export

```bash
cd arduino_sketches/host_test
make test          # C unit tests (gradients, FedAvg, normalizer, features)
make run           # Local vs FedAvg vs centralized comparison on recorded data
make sketch-test   # Compiles window_fl.ino against PC stubs and runs 2-board BLE FedAvg
make export        # Regenerate window_fl/wad_dataset_{a,b}.h
```

To evaluate or export a separate final test set (e.g. `data/dataset_diego_test/`):

```bash
make final-eval FINAL=dataset_diego_test
make final-export FINAL=dataset_diego_test
```

After re-exporting headers, re-upload the sketch to the boards.

## Model notes

- 1.0 s window, 0.25 s stride, 3 features (`imu_log_peak`, `aud_log_rms_mean`, `aud_zcr`).
- 3 -> 8 (ReLU) -> 4 (softmax) MLP, 68 parameters (272 bytes), trained with class-weighted SGD. Z-score normalization stays local to each board.
- If `wad_config.h` changes, re-run `make export` so the dataset headers match.
