# Window Activity Detector: final test and on-device cost

*2026-12-16 · Diego*

We recorded a fresh test set after the model was frozen, and the board gets about 83% accuracy (macro-F1 0.70) on it. Federated learning ends up roughly tied with training on board A alone, and everything runs comfortably in real time.

## How we tested

The model is tiny: three features per one-second window go into a 3 → 8 → 4 network (68 weights), trained with SGD on the board for 40 epochs. For federated learning, board A (Peng and Diego's data, 1769 training windows) and board B (Martijn and Alberto's, 1019 windows) run FedAvg over Bluetooth for 20 rounds of 2 epochs.

All the tuning was done on the validation sets. Once that was frozen, Diego recorded 75 new clips on his window in two mounting positions: 15 each of open, close, knock, open-then-close and background noise. That gives 1303 one-second windows. Labels were suggested automatically from the audio and then checked by hand. The set is compiled into board A, which scores it itself, and we only looked at it once.

## Results on the final test

| Model | Validation (board A) | Final test (on the board) |
| --- | --- | --- |
| Trained on board A only | 0.907 / 0.850 | 0.826 / 0.694 |
| FedAvg, boards A + B | 0.895 / 0.830 | 0.830 / 0.699 |

Numbers are accuracy / macro-F1. The PC simulation agrees: across three seeds it gives macro-F1 0.69–0.78 for board A alone and 0.71–0.78 for FedAvg, against 0.80–0.84 if all data were pooled on one device.

- **Validation was optimistic.** Macro-F1 drops by 0.13 to 0.16 on the fresh recordings, which is exactly why the extra test set was worth recording.
- **Background is easy.** 97% of quiet or noisy windows are classified correctly, so only about 3.4% of background windows trigger a false event.
- **Open and knock get mixed up.** This is where most errors come from (FedAvg confusion matrix below, rows are the true class).

| True \ predicted | background | open | close | knock |
| --- | --- | --- | --- | --- |
| background | 780 | 10 | 0 | 18 |
| open | 9 | 75 | 21 | 67 |
| close | 0 | 3 | 131 | 18 |
| knock | 2 | 70 | 4 | 95 |

- **FedAvg mostly moves errors around.** Compared with board A alone, knocks taken for opens drop from 98 to 70 windows, but opens taken for knocks rise from 55 to 67. Its real advantage is that one shared model also works on board B's window (0.823 / 0.732 on B's validation set).
- **Mounting matters.** The same model scores macro-F1 0.77–0.83 in one position and 0.61–0.73 in the other.

## Speed and memory

Classifying a live window takes 3.2 ms, about 1.3% of the 250 ms between windows. Almost all of that is feature extraction; the network itself takes 85 µs. Times were measured with the CPU's cycle counter over 200 runs.

| Task | Normal | Right after FedAvg (Bluetooth on) |
| --- | --- | --- |
| One live window | 3.22 ms | 5.25 ms |
| Network only | 85 µs | 147 µs |
| One SGD step | 134 µs | 211 µs |
| One epoch (1769 windows) | 234 ms | 381 ms |

A full training run of 40 epochs takes 9.4 s on the board. With Bluetooth active everything is about 1.6 times slower, but still far from the real-time limit.

![Time spent in each part of a FedAvg round](fedavg_round_time.png)

*Board A serial log, FedAvg run on 2026-12-16, mean of 20 rounds.*

A FedAvg session of 20 rounds takes about 49 s. Most of each round is spent sending the 276-byte model back and forth over Bluetooth; the actual averaging takes 16 µs.

Memory is not a concern either. The program uses 42% of flash (420 KB) and 32% of RAM (86 KB), and only about 15 KB of that RAM is our learning code. During training the main thread never goes above 2.8 KB of its 32 KB stack, and the heap stays under 3 KB until Bluetooth starts, which brings it to about 25 KB.

## Limitations

- The final test only covers Diego's window, so for board B we only have validation numbers.
- The test clips are new sessions on a window that was already in the training data, not a new window or a new person.
- Performance depends on where the board is mounted, so a real deployment would need data or calibration per position.
- The weights live in RAM, so after a power cut the board has to retrain (9 s) or rerun FedAvg (50 s).

The commands to reproduce everything are in [`arduino_sketches/README.md`](../arduino_sketches/README.md).
