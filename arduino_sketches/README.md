# On-device training + federated learning

One Arduino sketch, `window_fl/`, for the Nano 33 BLE Sense. It trains a tiny window-event classifier on the board, classifies live sensor data, learns new labelled examples, and runs federated averaging (FedAvg) with a second board over BLE. The training and feature code is portable C99 and is shared with a PC test harness (`host_test/`), so what is tested on the PC is what runs on the board.

```text
arduino_sketches/
├── window_fl/                 ← open this folder in the Arduino IDE
│   ├── window_fl.ino          serial commands, live sensing, BLE FedAvg
│   ├── features.c/.h          streaming feature extractor (1.7 KB RAM)
│   ├── train.c/.h             MLP, SGD step, local normaliser, FedAvg merge
│   ├── ble_protocol.h         BLE message format between the boards
│   ├── wad_config.h           window size, chosen features, hidden units
│   └── wad_dataset_a/b.h      generated: each board's train/test features
├── host_test/                 PC tests (make test / run / sketch-test / export)
└── Data/                      recordings (git-ignored)
```

## Using the sketch

### 1. One-time setup (Arduino IDE 2)
1. **Boards Manager**: install **Arduino Mbed OS Nano Boards**.
2. **Library Manager**: install **ArduinoBLE** and **Arduino_LSM9DS1**. That IMU library is for the Rev1 board, which is what the data was captured with. On a Rev2 board, install **Arduino_BMI270_BMM150** instead and set `BOARD_REV 2` at the top of the sketch.
3. Close the capture tool (or anything else holding the serial port) before you upload.

### 2. Flash board A
1. Open `arduino_sketches/window_fl/window_fl.ino`.
2. Check that the top of the file has `#define BOARD_ID 'A'`.
3. **Tools → Board → Arduino Nano 33 BLE**, then **Tools → Port** → your board (`/dev/cu.usbmodem…`).
4. Click **Upload**.
5. Open **Tools → Serial Monitor** at **115200 baud**, with line ending set to **Newline**.

The board prints its dataset and model info, the score of the untrained model, and the list of commands.

### 3. Train and test on one board

| Type | What happens |
|---|---|
| `train` | 40 epochs on the board's training windows (LED cyan). It prints loss and µs/step, then accuracy and a confusion matrix on the held-out test windows. Expect about 0.90 accuracy / 0.85 macro-F1 on board A. |
| `eval` | runs the test-set evaluation again |
| `infer` | live classification from the mic and accelerometer: one 1 s window every 0.25 s, with a majority vote over the last 3. It prints a line when the detected class changes, and the LED shows the class: **green = open, blue = close, red = knock, off = background**. `infer all` prints every window. |
| `learn open` | right after you open the window during `infer`: trains on the window from the last 3 s that looked most like an event. The same works for `close`, `knock` and `background`. |
| `stop` | ends `infer` |
| `status`, `weights`, `reset` | model info / print the weights / re-initialise the weights |

Weights live in RAM, so a reset or power cycle starts from scratch. Type `train` again; it takes a few seconds.

### 4. Federated learning with two boards
1. Flash the second board with `#define BOARD_ID 'B'`. Set it back to `'A'` afterwards so you don't flash the wrong role by accident.
2. You need a serial terminal for each board. The IDE's Serial Monitor can serve one board; for the other, use the macOS Terminal:
   ```sh
   ls /dev/cu.usbmodem*                     # find the second board's port
   screen /dev/cu.usbmodemXXXX 115200       # quit with Ctrl-A, then K, then y
   ```
   `screen` doesn't show what you type, but the board echoes each command back as `> cmd`.
3. On **board B** type `fed`. Its LED turns magenta while it waits.
4. Within 30 s, on **board A** type `reset` and then `fed` (default 20 rounds × 2 local epochs; `fed 10 3` gives 10 rounds × 3 epochs).
5. Each round, both boards print the global model's score on their own test set, followed by `model xxxxxxxx`. That fingerprint must be **the same on A and B** every round; matching fingerprints prove they hold an identical model.
6. Afterwards, `infer` on either board uses the federated model.

How it works: A connects to B, sends its starting weights, and then each round both boards train locally. A pulls B's 272-byte weight vector in 18 BLE messages of 20 bytes each, averages it with its own weights (weighted by the number of training windows on each board), and sends the result back. Raw data and feature scaling never leave a board.

### Troubleshooting
- **`WARNING: IMU init failed`**: wrong `BOARD_REV` or a missing library.
- **`Board B not found`**: type `fed` on B first, keep the boards within a few metres of each other, and retry. If BLE gets stuck, press reset on both boards (the weights are then lost, so `train`/`fed` again).
- **`dataset header was exported with a different feature set`**: you changed `wad_config.h`. Run `make export` in `host_test/`.
- **Live predictions are poor**: each board scales features using its own dataset, so live inference works best when the board's dataset comes from the window it is mounted on. Board A is Peng + Diego by default. To give a board your own window's data, re-export the datasets (step 1 under "Regenerate the board datasets" below), e.g. `--a dataset_martijn --b dataset_peng,dataset_diego,dataset_alberto`.

## PC tests (`host_test/`)

```sh
cd arduino_sketches/host_test
make test          # unit tests: gradient check, FedAvg, normaliser, streaming extractor
make run           # local-only vs FedAvg vs centralised on the recorded data
make sketch-test   # the real window_fl.ino on the PC: live inference on a recording
                   # + 2-board FedAvg over a simulated BLE link (checks identical models)
make export        # regenerate window_fl/wad_dataset_{a,b}.h
```

`sketch-test` compiles the unmodified `.ino` against stub Arduino, PDM, IMU and BLE libraries (`arduino_stubs/`, `sketch_sim.cpp`). It checks the sketch's logic and the BLE protocol, not the real radio or the real timing.

### Regenerate the board datasets
1. Run `./sim_train --a … --b … --export ../window_fl` (or `make export` for the default split).
2. Re-upload the sketch to both boards.

## Model and results

- **Input**: 1.0 s window, re-evaluated every 0.25 s.
- **3 features**: `imu_log_peak`, `aud_log_rms_mean` and `aud_zcr`, chosen as the best of all 55 pairs and 165 triples of the 11-feature pool.
- **Network**: 3 → 8 ReLU → 4 softmax, which is **68 parameters (272 bytes)**. Training is per-sample SGD with inverse-frequency class weights. Feature scaling (z-score) stays local to each board.

Test macro-F1 for seeds 1/2/3 (board A = Peng + Diego, board B = Martijn + Alberto):

| model | board A | board B |
|---|---|---|
| local A only | 0.85 / 0.86 / 0.83 | 0.63 / 0.56 / 0.71 |
| local B only | 0.59 / 0.50 / 0.49 | 0.73 / 0.75 / 0.70 |
| FedAvg A+B | 0.84 / 0.83 / 0.79 | 0.70 / 0.75 / 0.81 |
| centralised | 0.82 / 0.82 / 0.81 | 0.77 / 0.80 / 0.78 |

The features were selected using the test split, so these numbers are somewhat optimistic.
