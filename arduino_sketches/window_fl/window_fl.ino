/*
 * window_fl.ino - Window Activity Detector for the Arduino Nano 33 BLE Sense
 *
 *   - trains a tiny MLP on this board's window dataset (wad_dataset_a/b.h)
 *   - classifies live 1 s windows from the PDM mic + accelerometer
 *   - learns from new live examples you label over Serial
 *   - federated averaging (FedAvg) with a second board over BLE
 *   - latency and memory measurements (`bench`, `mem`, per-round FedAvg timing)
 *
 * Everything is driven by text commands in the Serial Monitor (115200 baud,
 * line ending "Newline"). Type `help` to list them.
 *
 * Flash the SAME sketch on both boards, only changing BOARD_ID:
 *   'A' -> uses wad_dataset_a.h, BLE central, aggregates the models
 *   'B' -> uses wad_dataset_b.h, BLE peripheral
 *
 * Libraries (Library Manager): ArduinoBLE, plus Arduino_LSM9DS1 (Rev1) or
 * Arduino_BMI270_BMM150 (Rev2). PDM ships with the "Arduino Mbed OS Nano
 * Boards" core.
 */

// ============================ per-board settings ===========================
#ifndef BOARD_ID
#define BOARD_ID 'A' /* 'A' or 'B' */
#endif
#ifndef BOARD_REV
#define BOARD_REV 1  /* 1 = LSM9DS1 IMU (same as the data capture), 2 = BMI270 */
#endif
// ===========================================================================

#if BOARD_REV == 1
#include <Arduino_LSM9DS1.h>
#elif BOARD_REV == 2
#include <Arduino_BMI270_BMM150.h>
#else
#error "BOARD_REV must be 1 or 2"
#endif
#include <ArduinoBLE.h>
#include <PDM.h>
#include <string.h>

#include "ble_protocol.h"
#include "features.h"
#include "perf.h"
#include "train.h"

#if BOARD_ID == 'A'
#include "wad_dataset_a.h"
#elif BOARD_ID == 'B'
#include "wad_dataset_b.h"
#else
#error "BOARD_ID must be 'A' or 'B'"
#endif
static_assert(WAD_DATASET_FEATURES == WAD_NUM_FEATURES,
              "dataset header was exported with a different feature set: run `make export` in host_test");
/* Board A's final test set: new recordings that were never used for training
 * or tuning (made with `make final-export`). Note the *_TEST_* arrays above are
 * really the validation set we tuned on. */
#if BOARD_ID == 'A' && defined(__has_include)
#if __has_include("wad_final_a.h")
#include "wad_final_a.h"
#define WAD_HAS_FINAL 1
static_assert(WAD_FINAL_FEATURES == WAD_NUM_FEATURES,
              "wad_final_a.h was exported with a different feature set: run `make final-export` in host_test");
#endif
#endif
#ifndef WAD_HAS_FINAL
#define WAD_HAS_FINAL 0
#endif

// ------------------------------- training ---------------------------------
static constexpr float kLr = 0.02f;      /* same as host_test/sim_train */
static constexpr float kLrDecay = 0.05f;
static constexpr uint32_t kSeed = 1;     /* identical init on both boards */
static constexpr int kDefaultEpochs = 40;
static constexpr int kDefaultRounds = 20;
static constexpr int kDefaultLocalEpochs = 2;
static constexpr int kLearnSteps = 10;   /* SGD steps per `learn` example */
static constexpr int kDefaultBenchReps = 100;

static const char *const kClassNames[WAD_NUM_CLASSES] = {"background", "open", "close", "knock"};

static wad_params_t model;
static wad_norm_t norm;
static float classW[WAD_NUM_CLASSES];
static uint16_t order[WAD_TRAIN_N];
static uint32_t rng = 0x1234567u;
static int epochsDone = 0; /* drives the learning-rate decay */
static uint32_t liveLearned = 0;

// ------------------------------ live sensing ------------------------------
static constexpr int kPdmChunk = 256;                 /* 16 ms */
static constexpr uint32_t kSlots = 16;                /* 256 ms buffer, power of 2 */
static constexpr uint32_t kHopSamples = WAD_AUDIO_RATE_HZ / 4; /* classify every 0.25 s */
static constexpr int kRecent = 12;                    /* remember the last 3 s of windows */

struct AudioSlot { int16_t s[kPdmChunk]; uint16_t n; };
static AudioSlot audioRing[kSlots];
static volatile uint32_t audioW = 0, audioR = 0, audioDropped = 0;
static volatile bool liveOn = false;
static int16_t pdmDiscard[kPdmChunk];

static wad_fx_t fx;
static bool inferOn = false, inferVerbose = false;
static uint32_t hopCount = 0, hopIndex = 0; /* hopIndex * 0.25 s = time since `infer` */
static uint8_t hist[3];
static int histN = 0, smoothed = 0;
static float recentX[kRecent][WAD_NUM_FEATURES];
static float recentEvent[kRecent]; /* 1 - P(background) */
static uint32_t recentWin[kRecent];
static int recentHead = 0, recentCount = 0;
static PerfStat liveStat; /* per-window compute time during `infer` */

// --------------------------------- BLE ------------------------------------
static BLEService wadService(WAD_SVC_UUID);
static BLECharacteristic a2bChar(WAD_A2B_UUID, BLEWrite, sizeof(WadMsg), true);
static BLECharacteristic b2aChar(WAD_B2A_UUID, BLERead, sizeof(WadMsg), true);
static bool bleStarted = false, bleServiceAdded = false;
static bool sensorsOk = false;

/* board B federated state (set from the BLE write handler, used in loop) */
static bool fedWaiting = false;
static uint8_t rxBuf[WAD_PAYLOAD_BUF], txBuf[WAD_PAYLOAD_BUF];
static volatile bool pendingTrain = false, pendingCommit = false, pendingDone = false;
static uint8_t pendingRound = 0, pendingEpochs = 0;
static uint32_t lastLocalTrainMs = 0;            /* board B: local training time of the round */
static uint32_t bleMsgsSent = 0, bleMsgsRead = 0; /* board A: 20-byte messages, all rounds */

// =============================== helpers ==================================
static void setRgb(bool r, bool g, bool b)
{
  digitalWrite(LEDR, r ? LOW : HIGH); /* the RGB LED is active-low */
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

static void showClassLed(int c)
{
  switch (c) {
    case 1: setRgb(false, true, false); break; /* open  = green */
    case 2: setRgb(false, false, true); break; /* close = blue  */
    case 3: setRgb(true, false, false); break; /* knock = red   */
    default: setRgb(false, false, false);      /* background = off */
  }
}

/* FNV-1a over the weights: equal fingerprints on A and B = identical model */
static uint32_t modelFingerprint()
{
  const uint8_t *b = (const uint8_t *)&model;
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < sizeof(model); i++) { h ^= b[i]; h *= 16777619u; }
  return h;
}

static void printFingerprint()
{
  char buf[16];
  snprintf(buf, sizeof buf, "%08lx", (unsigned long)modelFingerprint());
  Serial.print(buf);
}

static int classFromName(const char *s)
{
  for (int c = 0; c < WAD_NUM_CLASSES; c++)
    if (!strcmp(s, kClassNames[c])) return c;
  return -1;
}

static void printProbs(const float *pr)
{
  for (int c = 0; c < WAD_NUM_CLASSES; c++) {
    Serial.print(c ? "  " : "");
    Serial.print(kClassNames[c]);
    Serial.print(' ');
    Serial.print(pr[c], 2);
  }
}

// ============================ memory report ===============================
/* prints MEM,<phase>,<item>,<bytes> (host/bench_log.py picks these up) */
static void memLine(const char *phase, const char *item, uint32_t bytes)
{
  Serial.print("MEM,"); Serial.print(phase); Serial.print(',');
  Serial.print(item); Serial.print(','); Serial.println(bytes);
}

/* Stack and heap use from Mbed OS. Almost all heap is the BLE stack, the
 * sketch never mallocs. withStatic also lists our own buffers; the total
 * static RAM is in the compiler's "Global variables use ..." line. */
static void printMemory(const char *phase, bool withStatic)
{
  PerfMem m = perfMemory();
  if (m.ok) {
    memLine(phase, "main_stack_peak", m.mainStackMax);
    memLine(phase, "main_stack_reserved", m.mainStackReserved);
    memLine(phase, "all_threads_stack_peak", m.allStackMax);
    memLine(phase, "all_threads_stack_reserved", m.allStackReserved);
    memLine(phase, "heap_in_use", m.heapCur);
    memLine(phase, "heap_peak", m.heapMax);
    memLine(phase, "heap_reserved", m.heapReserved);
  } else {
    Serial.println("(Mbed OS memory statistics are not available on this build)");
  }
  if (withStatic) {
    memLine("static_ram", "model_weights", sizeof(model));
    memLine("static_ram", "normaliser_and_class_weights", sizeof(norm) + sizeof(classW));
    memLine("static_ram", "feature_extractor", sizeof(fx));
    memLine("static_ram", "audio_ring", sizeof(audioRing) + sizeof(pdmDiscard));
    memLine("static_ram", "shuffle_index", sizeof(order));
    memLine("static_ram", "live_history",
            sizeof(recentX) + sizeof(recentEvent) + sizeof(recentWin) + sizeof(hist));
    memLine("static_ram", "fed_buffers", sizeof(rxBuf) + sizeof(txBuf));
    memLine("flash", "dataset",
            sizeof(wad_train_x) + sizeof(wad_train_y) + sizeof(wad_test_x) + sizeof(wad_test_y));
#if WAD_HAS_FINAL
    memLine("flash", "final_test_set", sizeof(wad_final_x) + sizeof(wad_final_y));
#endif
  }
}

// ============================ training / eval =============================
static void fitNormaliser()
{
  uint32_t counts[WAD_NUM_CLASSES] = {0};
  wad_norm_reset(&norm);
  for (int i = 0; i < WAD_TRAIN_N; i++) {
    wad_norm_update(&norm, wad_train_x[i]);
    counts[wad_train_y[i]]++;
  }
  wad_class_weights_from_counts(counts, classW);
}

static void resetModel()
{
  wad_params_init(&model, kSeed);
  epochsDone = 0;
  liveLearned = 0;
}

/* Train on this board's dataset; returns the mean loss of the last epoch. */
static float trainEpochs(int epochs, bool verbose)
{
  wad_train_cfg_t cfg;
  memcpy(cfg.class_w, classW, sizeof(cfg.class_w));
  float meanLoss = 0.0f;
  for (int ep = 0; ep < epochs; ep++) {
    cfg.lr = kLr / (1.0f + kLrDecay * (float)epochsDone);
    for (int i = WAD_TRAIN_N; i > 1; i--) { /* Fisher-Yates shuffle */
      int j = (int)(wad_rand(&rng) % (uint32_t)i);
      uint16_t t = order[i - 1]; order[i - 1] = order[j]; order[j] = t;
    }
    uint32_t t0 = micros();
    float loss = 0.0f;
    for (int i = 0; i < WAD_TRAIN_N; i++) {
      float xn[WAD_NUM_FEATURES];
      wad_norm_apply(&norm, wad_train_x[order[i]], xn);
      loss += wad_train_step(&model, &cfg, xn, wad_train_y[order[i]]);
    }
    uint32_t dt = micros() - t0;
    epochsDone++;
    meanLoss = loss / (float)WAD_TRAIN_N;
    if (verbose && (ep == 0 || ep == epochs - 1 || (ep + 1) % 10 == 0)) {
      Serial.print("  epoch "); Serial.print(epochsDone);
      Serial.print("  loss "); Serial.print(meanLoss, 4);
      Serial.print("  lr "); Serial.print(cfg.lr, 4);
      Serial.print("  "); Serial.print(dt / 1000.0f, 1); Serial.print(" ms/epoch (");
      Serial.print((float)dt / WAD_TRAIN_N, 1); Serial.println(" us/step)");
    }
  }
  return meanLoss;
}

/* Evaluate on n windows (xs: n rows of WAD_NUM_FEATURES); returns macro-F1. */
static float evaluateSet(const char *title, const float *xs, const uint8_t *ys, int n,
                         bool printMatrix, float *accOut)
{
  uint32_t cm[WAD_NUM_CLASSES][WAD_NUM_CLASSES] = {{0}};
  uint32_t t0 = micros();
  for (int i = 0; i < n; i++) {
    float xn[WAD_NUM_FEATURES];
    wad_norm_apply(&norm, xs + i * WAD_NUM_FEATURES, xn);
    cm[ys[i]][wad_predict(&model, xn, nullptr)]++;
  }
  uint32_t dt = micros() - t0;

  uint32_t ok = 0;
  float f1sum = 0.0f;
  int ncls = 0;
  for (int c = 0; c < WAD_NUM_CLASSES; c++) {
    uint32_t row = 0, col = 0;
    for (int k = 0; k < WAD_NUM_CLASSES; k++) { row += cm[c][k]; col += cm[k][c]; }
    ok += cm[c][c];
    if (!row) continue;
    float p = col ? (float)cm[c][c] / col : 0.0f, r = (float)cm[c][c] / row;
    f1sum += (p + r) > 0 ? 2 * p * r / (p + r) : 0.0f;
    ncls++;
  }
  float acc = n ? (float)ok / n : 0.0f, f1 = ncls ? f1sum / ncls : 0.0f;
  if (accOut) *accOut = acc;

  if (printMatrix) {
    Serial.print(title); Serial.print(" ("); Serial.print(n); Serial.print(" windows): accuracy ");
    Serial.print(acc, 3); Serial.print(", macro-F1 "); Serial.print(f1, 3);
    Serial.print("  ["); Serial.print(n ? (float)dt / n : 0.0f, 1); Serial.println(" us/inference]");
    Serial.println("  true\\pred    background   open  close  knock");
    for (int r = 0; r < WAD_NUM_CLASSES; r++) {
      char line[64];
      snprintf(line, sizeof line, "  %-12s %10lu %6lu %6lu %6lu", kClassNames[r],
               (unsigned long)cm[r][0], (unsigned long)cm[r][1], (unsigned long)cm[r][2],
               (unsigned long)cm[r][3]);
      Serial.println(line);
    }
  }
  return f1;
}

/* validation set: what the features and hyperparameters were tuned on */
static float evaluate(bool printMatrix, float *accOut)
{
  return evaluateSet("Validation set", &wad_test_x[0][0], wad_test_y, WAD_TEST_N, printMatrix, accOut);
}

/* final test set (board A only): look at it once, after everything is fixed */
static void evaluateFinal()
{
#if WAD_HAS_FINAL
  evaluateSet("FINAL test set", &wad_final_x[0][0], wad_final_y, WAD_FINAL_N, true, nullptr);
#else
  Serial.println("No final test set on this board (board A only, after `make final-export`).");
#endif
}

// ============================== live sensing ==============================
static void onPDMdata()
{
  int avail = PDM.available();
  while (avail >= 2) {
    int bytes = avail < kPdmChunk * 2 ? avail : kPdmChunk * 2;
    bytes &= ~1;
    if (!liveOn || (audioW - audioR) >= kSlots) {
      PDM.read(pdmDiscard, bytes);
      if (liveOn) audioDropped++;
    } else {
      AudioSlot &slot = audioRing[audioW & (kSlots - 1)];
      int got = PDM.read(slot.s, bytes);
      if (got <= 0) break;
      slot.n = (uint16_t)(got / 2);
      audioW++;
    }
    avail = PDM.available();
  }
}

static void startInfer(bool verbose)
{
  wad_fx_reset(&fx);
  hopCount = hopIndex = 0;
  histN = smoothed = 0;
  recentHead = recentCount = 0;
  liveStat = PerfStat();
  inferVerbose = verbose;
  noInterrupts();
  audioR = audioW; /* drop stale audio */
  audioDropped = 0;
  liveOn = true;
  interrupts();
  inferOn = true;
  showClassLed(0);
  Serial.println("Live inference started (1 s window, every 0.25 s). Type `stop` to end,");
  Serial.println("`learn <class>` right after an event to teach it that example.");
}

static void stopInfer()
{
  liveOn = false;
  inferOn = false;
  setRgb(false, false, false);
  Serial.print("Live inference stopped. Audio chunks dropped: ");
  Serial.println(audioDropped);
  if (liveStat.n) {
    /* features + normalisation + prediction of each 1 s window; budget = 0.25 s hop */
    Serial.print("Per-window compute: mean "); Serial.print(liveStat.meanUs(), 1);
    Serial.print(" us, max "); Serial.print(liveStat.maxUs(), 1);
    Serial.print(" us over "); Serial.print(liveStat.n);
    Serial.print(" windows (");
    Serial.print(100.0f * liveStat.meanUs() / 250000.0f, 3);
    Serial.println(" % of the 250 ms hop)");
    Serial.print("BENCH,live_window,"); Serial.print(liveStat.n); Serial.print(',');
    Serial.print(liveStat.minUs(), 2); Serial.print(','); Serial.print(liveStat.meanUs(), 2);
    Serial.print(','); Serial.print(liveStat.maxUs(), 2); Serial.print(',');
    Serial.print(liveStat.meanCycles(), 0); Serial.println(",,");
  }
}

static void classifyWindow()
{
  float pool[WAD_POOL_SIZE], x[WAD_NUM_FEATURES], xn[WAD_NUM_FEATURES], pr[WAD_NUM_CLASSES];
  uint32_t c0 = perfCycles();
  wad_fx_compute_pool(&fx, pool);
  wad_fx_select(pool, x);
  wad_norm_apply(&norm, x, xn);
  int c = wad_predict(&model, xn, pr);
  liveStat.add(perfCycles() - c0);

  memcpy(recentX[recentHead], x, sizeof(x));
  recentEvent[recentHead] = 1.0f - pr[0];
  recentWin[recentHead] = hopIndex;
  recentHead = (recentHead + 1) % kRecent;
  if (recentCount < kRecent) recentCount++;

  /* majority vote over the last 3 windows suppresses single-window flicker */
  hist[histN % 3] = (uint8_t)c;
  histN++;
  int vote = smoothed;
  if (histN >= 3) {
    for (int k = 0; k < 3; k++) {
      int same = 0;
      for (int m = 0; m < 3; m++) same += hist[m] == hist[k];
      if (same >= 2) { vote = hist[k]; break; }
    }
  } else {
    vote = c;
  }

  float tSec = hopIndex * 0.25f; /* end of the 1 s window */
  if (inferVerbose) {
    Serial.print("t="); Serial.print(tSec, 2); Serial.print("s  raw ");
    Serial.print(kClassNames[c]); Serial.print("  |  ");
    printProbs(pr);
    Serial.println();
  }
  if (vote != smoothed) {
    smoothed = vote;
    showClassLed(vote);
    if (!inferVerbose) {
      Serial.print("t="); Serial.print(tSec, 2); Serial.print("s  -> ");
      Serial.print(kClassNames[vote]); Serial.print("   (");
      printProbs(pr);
      Serial.println(")");
    }
  }
}

static void serviceLive()
{
  /* accelerometer: ~119 Hz, poll every loop */
  if (IMU.accelerationAvailable()) {
    float ax, ay, az;
    IMU.readAcceleration(ax, ay, az);
    wad_fx_push_imu(&fx, ax, ay, az);
  }
  /* audio: drain chunks queued by the PDM callback */
  while (audioR != audioW) {
    AudioSlot &slot = audioRing[audioR & (kSlots - 1)];
    wad_fx_push_audio(&fx, slot.s, slot.n);
    hopCount += slot.n;
    audioR++;
    if (hopCount >= kHopSamples) {
      hopCount -= kHopSamples;
      hopIndex++;
      if (wad_fx_ready(&fx)) classifyWindow();
    }
  }
}

/* `learn <class>`: one labelled example from the last 3 s, a few SGD steps. */
static void learnLive(int label)
{
  if (!recentCount) { Serial.println("No live windows yet: run `infer` first."); return; }
  /* event classes: the window that looked most like an event; background: latest */
  int best = (recentHead + kRecent - 1) % kRecent;
  if (label != 0) {
    for (int k = 0; k < recentCount; k++) {
      int i = (recentHead + kRecent - 1 - k) % kRecent;
      if (recentEvent[i] > recentEvent[best]) best = i;
    }
  }
  float xn[WAD_NUM_FEATURES], before[WAD_NUM_CLASSES], after[WAD_NUM_CLASSES];
  wad_norm_apply(&norm, recentX[best], xn);
  wad_predict(&model, xn, before);
  wad_train_cfg_t cfg = {0.01f, {1.0f, 1.0f, 1.0f, 1.0f}};
  uint32_t c0 = perfCycles();
  for (int k = 0; k < kLearnSteps; k++) wad_train_step(&model, &cfg, xn, label);
  uint32_t dc = perfCycles() - c0;
  wad_predict(&model, xn, after);
  liveLearned++;
  Serial.print("Learned '"); Serial.print(kClassNames[label]);
  Serial.print("' from window t="); Serial.print(recentWin[best] * 0.25f, 2);
  Serial.print("s: P("); Serial.print(kClassNames[label]); Serial.print(") ");
  Serial.print(before[label], 2); Serial.print(" -> "); Serial.print(after[label], 2);
  Serial.print("  ("); Serial.print(dc / kCyclesPerUs, 1); Serial.println(" us)");
}

// ======================= federated averaging over BLE ======================
static bool ensureBle()
{
  if (bleStarted) return true;
  if (!BLE.begin()) { Serial.println("BLE.begin() failed"); return false; }
  bleStarted = true;
  return true;
}

static void packPayload(uint8_t *buf)
{
  WadPayload p;
  p.params = model;
  p.n_train = WAD_TRAIN_N;
  memset(buf, 0, WAD_PAYLOAD_BUF);
  memcpy(buf, &p, sizeof(p));
}

/* ---- board B: peripheral ------------------------------------------------ */
static void setState(uint8_t round, uint8_t state)
{
  WadMsg m = {};
  m.op = OP_STATE;
  m.round = round;
  m.arg = state;
  b2aChar.writeValue((const uint8_t *)&m, sizeof(m));
}

static void onA2BWritten(BLEDevice, BLECharacteristic c)
{
  WadMsg m = {};
  int len = c.valueLength();
  memcpy(&m, c.value(), len < (int)sizeof(m) ? len : (int)sizeof(m));
  switch (m.op) {
    case OP_SET:
      if (m.idx < WAD_NUM_CHUNKS) memcpy(rxBuf + m.idx * WAD_CHUNK_DATA, m.data, WAD_CHUNK_DATA);
      break;
    case OP_COMMIT:
      pendingRound = m.round;
      pendingCommit = true;
      break;
    case OP_TRAIN:
      pendingRound = m.round;
      pendingEpochs = m.arg;
      pendingTrain = true;
      setState(m.round, STATE_TRAINING);
      break;
    case OP_GET: {
      WadMsg out = {};
      out.op = OP_CHUNK;
      out.round = m.round;
      out.idx = m.idx;
      if (m.idx < WAD_NUM_CHUNKS) memcpy(out.data, txBuf + m.idx * WAD_CHUNK_DATA, WAD_CHUNK_DATA);
      b2aChar.writeValue((const uint8_t *)&out, sizeof(out));
      break;
    }
    case OP_DONE:
      pendingDone = true;
      break;
  }
}

[[maybe_unused]] static void startFedPeripheral()
{
  if (!ensureBle()) return;
  if (!bleServiceAdded) {
    wadService.addCharacteristic(a2bChar);
    wadService.addCharacteristic(b2aChar);
    BLE.addService(wadService);
    a2bChar.setEventHandler(BLEWritten, onA2BWritten);
    bleServiceAdded = true;
  }
  BLE.setLocalName(WAD_BLE_NAME);
  BLE.setAdvertisedService(wadService);
  setState(0, STATE_IDLE);
  pendingTrain = pendingCommit = pendingDone = false;
  BLE.advertise();
  fedWaiting = true;
  setRgb(true, false, true); /* magenta: waiting for board A */
  Serial.println("Board B advertising as " WAD_BLE_NAME ". Now type `fed` on board A. (`stop` to cancel)");
}

static void stopFedPeripheral(const char *why)
{
  BLE.stopAdvertise();
  BLEDevice central = BLE.central();
  if (central) central.disconnect();
  fedWaiting = false;
  setRgb(false, false, false);
  Serial.println(why);
}

static void serviceFedPeripheral()
{
  BLE.poll();
  if (pendingCommit) {
    pendingCommit = false;
    memcpy(&model, rxBuf, sizeof(model)); /* adopt the global model */
    if (pendingRound == 0) { epochsDone = 0; Serial.println("Connected: received initial model from board A."); }
    setState(pendingRound, STATE_COMMITTED);
    if (pendingRound > 0) {
      float acc, f1 = evaluate(false, &acc);
      Serial.print("round "); Serial.print(pendingRound);
      Serial.print(": global model on board B validation set  acc "); Serial.print(acc, 3);
      Serial.print("  macro-F1 "); Serial.print(f1, 3);
      Serial.print("  model "); printFingerprint(); Serial.println();
      Serial.print("FEDB,"); Serial.print(pendingRound); Serial.print(',');
      Serial.print(pendingEpochs); Serial.print(','); Serial.println(lastLocalTrainMs);
    }
  }
  if (pendingTrain) {
    pendingTrain = false;
    setRgb(false, true, true); /* cyan: training */
    uint32_t t0 = millis();
    trainEpochs(pendingEpochs, false);
    lastLocalTrainMs = millis() - t0;
    packPayload(txBuf);
    setState(pendingRound, STATE_TRAINED);
    setRgb(true, false, true);
  }
  if (pendingDone) {
    pendingDone = false;
    Serial.println("Federated training finished. Final global model on board B:");
    evaluate(true, nullptr);
    printMemory("after_fed", false);
    stopFedPeripheral("Back to idle. Type `infer` to try the federated model live.");
  }
}

/* ---- board A: central + aggregator -------------------------------------- */
static bool sendMsg(BLECharacteristic &ch, const WadMsg &m)
{
  bleMsgsSent++;
  return ch.writeValue((const uint8_t *)&m, sizeof(m));
}

static bool readMsg(BLECharacteristic &ch, WadMsg &m)
{
  bleMsgsRead++;
  if (!ch.read()) return false;
  int len = ch.valueLength();
  if (len < (int)sizeof(m)) return false;
  memcpy(&m, ch.value(), sizeof(m));
  return true;
}

static bool sendGlobal(BLECharacteristic &a2b, uint8_t round)
{
  uint8_t buf[WAD_PAYLOAD_BUF];
  packPayload(buf);
  WadMsg m = {};
  m.op = OP_SET;
  m.round = round;
  for (int i = 0; i < WAD_NUM_CHUNKS; i++) {
    m.idx = (uint8_t)i;
    memcpy(m.data, buf + i * WAD_CHUNK_DATA, WAD_CHUNK_DATA);
    if (!sendMsg(a2b, m)) return false;
  }
  WadMsg c = {};
  c.op = OP_COMMIT;
  c.round = round;
  return sendMsg(a2b, c);
}

static bool waitState(BLEDevice &peer, BLECharacteristic &b2a, uint8_t round, uint8_t state)
{
  uint32_t t0 = millis();
  while (millis() - t0 < 30000) {
    if (!peer.connected()) return false;
    WadMsg m;
    if (readMsg(b2a, m) && m.op == OP_STATE && m.round == round && m.arg == state) return true;
    BLE.poll();
    delay(20);
  }
  return false;
}

static bool fetchRemote(BLECharacteristic &a2b, BLECharacteristic &b2a, uint8_t round, WadPayload &out)
{
  uint8_t buf[WAD_PAYLOAD_BUF];
  for (int i = 0; i < WAD_NUM_CHUNKS; i++) {
    bool ok = false;
    for (int attempt = 0; attempt < 5 && !ok; attempt++) {
      WadMsg req = {};
      req.op = OP_GET;
      req.round = round;
      req.idx = (uint8_t)i;
      WadMsg rsp;
      if (sendMsg(a2b, req) && readMsg(b2a, rsp) && rsp.op == OP_CHUNK && rsp.idx == i && rsp.round == round) {
        memcpy(buf + i * WAD_CHUNK_DATA, rsp.data, WAD_CHUNK_DATA);
        ok = true;
      } else {
        delay(10);
      }
    }
    if (!ok) return false;
  }
  memcpy(&out, buf, sizeof(out));
  return true;
}

[[maybe_unused]] static void runFedCentral(int rounds, int localEpochs)
{
  if (rounds < 1 || rounds > 250 || localEpochs < 1 || localEpochs > 250) {
    Serial.println("rounds and epochs must be 1..250");
    return;
  }
  if (!ensureBle()) return;
  Serial.println("Scanning for board B (" WAD_BLE_NAME ")... make sure you typed `fed` on board B.");
  setRgb(true, false, true);
  BLE.scanForUuid(WAD_SVC_UUID);
  BLEDevice peer;
  uint32_t t0 = millis();
  while (millis() - t0 < 30000) {
    BLE.poll();
    peer = BLE.available();
    if (peer) break;
  }
  BLE.stopScan();
  if (!peer) { Serial.println("Board B not found (30 s timeout)."); setRgb(false, false, false); return; }
  Serial.print("Found "); Serial.print(peer.address()); Serial.println(", connecting...");
  if (!peer.connect() || !peer.discoverAttributes()) {
    Serial.println("Connection / service discovery failed. Try again.");
    peer.disconnect();
    setRgb(false, false, false);
    return;
  }
  BLECharacteristic a2b = peer.characteristic(WAD_A2B_UUID);
  BLECharacteristic b2a = peer.characteristic(WAD_B2A_UUID);
  if (!a2b || !b2a) { Serial.println("Board B does not expose the WAD service."); peer.disconnect(); return; }

  /* round 0: both boards start from A's current weights */
  epochsDone = 0;
  if (!sendGlobal(a2b, 0) || !waitState(peer, b2a, 0, STATE_COMMITTED)) {
    Serial.println("Failed to send the initial model.");
    peer.disconnect();
    return;
  }
  Serial.print("Connected. FedAvg: "); Serial.print(rounds); Serial.print(" rounds x ");
  Serial.print(localEpochs); Serial.println(" local epochs");

  uint32_t tStart = millis();
  bool ok = true;
  /* time per round (ms): local training, waiting for B, pulling B's model,
   * sending the merged model back; the merge itself is in us */
  uint32_t sumTrain = 0, sumWait = 0, sumFetch = 0, sumSend = 0, sumMergeUs = 0, sumRound = 0;
  uint32_t sumSent = 0, sumRead = 0;
  int roundsDone = 0;
  bleMsgsSent = bleMsgsRead = 0;
  Serial.println("FED,round,train_a_ms,wait_b_ms,fetch_ms,merge_us,send_ms,round_ms,msgs_sent,msgs_read");
  for (int r = 1; r <= rounds && ok; r++) {
    uint32_t tr = millis();
    uint32_t sent0 = bleMsgsSent, read0 = bleMsgsRead;
    WadMsg cmd = {};
    cmd.op = OP_TRAIN;
    cmd.round = (uint8_t)r;
    cmd.arg = (uint8_t)localEpochs;
    setRgb(false, true, true);
    ok = sendMsg(a2b, cmd);
    uint32_t t1 = millis();
    if (ok) trainEpochs(localEpochs, false);           /* A trains while B trains */
    uint32_t t2 = millis();
    if (ok) ok = waitState(peer, b2a, (uint8_t)r, STATE_TRAINED);
    uint32_t t3 = millis();
    WadPayload remote;
    if (ok) ok = fetchRemote(a2b, b2a, (uint8_t)r, remote);
    uint32_t t4 = millis();
    if (!ok) break;
    uint32_t c0 = perfCycles();
    wad_fedavg_merge(&model, WAD_TRAIN_N, &remote.params, remote.n_train);
    uint32_t mergeUs = (uint32_t)((perfCycles() - c0) / kCyclesPerUs);
    uint32_t t5 = millis();
    ok = sendGlobal(a2b, (uint8_t)r) && waitState(peer, b2a, (uint8_t)r, STATE_COMMITTED);
    uint32_t t6 = millis();
    setRgb(true, false, true);

    Serial.print("FED,"); Serial.print(r); Serial.print(',');
    Serial.print(t2 - t1); Serial.print(','); Serial.print(t3 - t2); Serial.print(',');
    Serial.print(t4 - t3); Serial.print(','); Serial.print(mergeUs); Serial.print(',');
    Serial.print(t6 - t5); Serial.print(','); Serial.print(t6 - tr); Serial.print(',');
    Serial.print(bleMsgsSent - sent0); Serial.print(','); Serial.println(bleMsgsRead - read0);
    sumTrain += t2 - t1; sumWait += t3 - t2; sumFetch += t4 - t3;
    sumMergeUs += mergeUs; sumSend += t6 - t5; sumRound += t6 - tr;
    sumSent += bleMsgsSent - sent0; sumRead += bleMsgsRead - read0;
    roundsDone++;

    float acc, f1 = evaluate(false, &acc);
    Serial.print("round "); Serial.print(r);
    Serial.print(": global model on board A validation set  acc "); Serial.print(acc, 3);
    Serial.print("  macro-F1 "); Serial.print(f1, 3);
    Serial.print("   (n_A "); Serial.print(WAD_TRAIN_N); Serial.print(", n_B "); Serial.print(remote.n_train);
    Serial.print(", "); Serial.print(millis() - tr); Serial.print(" ms)  model "); printFingerprint();
    Serial.println();
  }

  if (ok) {
    WadMsg done = {};
    done.op = OP_DONE;
    sendMsg(a2b, done);
    delay(200);
    Serial.print("Federated training finished in "); Serial.print((millis() - tStart) / 1000.0f, 1);
    Serial.println(" s. Final global model on board A:");
    evaluate(true, nullptr);
    if (WAD_HAS_FINAL) evaluateFinal();
    if (roundsDone) {
      float n = (float)roundsDone;
      Serial.print("Mean per round: "); Serial.print(sumRound / n, 0); Serial.print(" ms = local training A ");
      Serial.print(sumTrain / n, 0); Serial.print(" + waiting for B "); Serial.print(sumWait / n, 0);
      Serial.print(" + pulling B's model "); Serial.print(sumFetch / n, 0);
      Serial.print(" + merge "); Serial.print(sumMergeUs / n / 1000.0f, 3);
      Serial.print(" + sending global model "); Serial.print(sumSend / n, 0); Serial.println(" ms");
      Serial.print("Model payload "); Serial.print((int)sizeof(WadPayload)); Serial.print(" B = ");
      Serial.print(WAD_NUM_CHUNKS); Serial.print(" x "); Serial.print((int)sizeof(WadMsg));
      Serial.print("-byte messages each way; BLE messages per round: ");
      Serial.print(sumSent / n, 1); Serial.print(" sent, "); Serial.print(sumRead / n, 1);
      Serial.println(" read (includes status polls and retries)");
    }
    printMemory("after_fed", false);
  } else {
    Serial.println("Federated session aborted (link lost or timeout). Board A keeps its last model.");
  }
  peer.disconnect();
  setRgb(false, false, false);
}

// ============================== benchmark =================================
static float benchNoise(uint32_t *r, float amp)
{
  return amp * (2.0f * ((float)(wad_rand(r) >> 8) / 16777216.0f) - 1.0f);
}

/* `bench [reps]`: time and stack of every stage, run on a copy of the model */
static void runBench(int reps)
{
  if (inferOn) stopInfer();
  if (reps < 1) reps = kDefaultBenchReps;
  int slowReps = reps < 3 ? reps : 3; /* full epoch / full validation set */
  Serial.print("Benchmark: "); Serial.print(reps); Serial.print(" repetitions (");
  Serial.print(slowReps); Serial.print(" for epoch and validation set), timer: ");
  Serial.println(perfDwt ? "DWT cycle counter @ 64 MHz" : "micros() (no cycle counter)");
  Serial.println("Trains a copy of the model, so the weights are unchanged. The live buffer is refilled with noise.");
  printMemory("before_bench", false);

  /* fill a whole 1 s window with noise so feature extraction does real work */
  uint32_t r = 0xC0FFEEu;
  int16_t chunk[kPdmChunk];
  wad_fx_reset(&fx);
  while (!wad_fx_ready(&fx)) {
    for (int i = 0; i < kPdmChunk; i++) chunk[i] = (int16_t)benchNoise(&r, 3000.0f);
    wad_fx_push_audio(&fx, chunk, kPdmChunk);
    wad_fx_push_imu(&fx, benchNoise(&r, 0.05f), benchNoise(&r, 0.05f), 1.0f + benchNoise(&r, 0.05f));
  }

  wad_params_t m = model;
  wad_train_cfg_t cfg;
  cfg.lr = kLr;
  memcpy(cfg.class_w, classW, sizeof(cfg.class_w));
  wad_train_cfg_t learnCfg = {0.01f, {1.0f, 1.0f, 1.0f, 1.0f}};
  float pool[WAD_POOL_SIZE], x[WAD_NUM_FEATURES], xn[WAD_NUM_FEATURES], pr[WAD_NUM_CLASSES];
  uint8_t payload[WAD_PAYLOAD_BUF];
  volatile int sink = 0; /* stop the compiler from optimising the calls away */
  int k = 0;

  Serial.println("BENCH,name,n,min_us,mean_us,max_us,mean_cycles,micros_mean_us,stack_bytes");
  /* inference: everything done for one live 1 s window */
  benchRun("features", reps, [&] { wad_fx_compute_pool(&fx, pool); });
  benchRun("select_normalise", reps, [&] { wad_fx_select(pool, x); wad_norm_apply(&norm, x, xn); });
  benchRun("predict", reps, [&] { sink = wad_predict(&m, xn, pr); });
  PerfStat win = benchRun("window_total", reps, [&] {
    wad_fx_compute_pool(&fx, pool);
    wad_fx_select(pool, x);
    wad_norm_apply(&norm, x, xn);
    sink = wad_predict(&m, xn, pr);
  });
  benchRun("eval_validation", slowReps, [&] {
    for (int i = 0; i < WAD_TEST_N; i++) {
      float v[WAD_NUM_FEATURES];
      wad_norm_apply(&norm, wad_test_x[i], v);
      sink = wad_predict(&m, v, nullptr);
    }
  });
  printMemory("after_inference_bench", false);

  /* training */
  PerfStat step = benchRun("train_step", reps, [&] {
    float v[WAD_NUM_FEATURES];
    wad_norm_apply(&norm, wad_train_x[k], v);
    wad_train_step(&m, &cfg, v, wad_train_y[k]);
    k = (k + 1) % WAD_TRAIN_N;
  });
  benchRun("learn_example", reps, [&] {
    for (int j = 0; j < kLearnSteps; j++) wad_train_step(&m, &learnCfg, xn, 1);
  });
  PerfStat epoch = benchRun("epoch", slowReps, [&] {
    for (int i = 0; i < WAD_TRAIN_N; i++) {
      float v[WAD_NUM_FEATURES];
      wad_norm_apply(&norm, wad_train_x[i], v);
      wad_train_step(&m, &cfg, v, wad_train_y[i]);
    }
  });
  benchRun("fedavg_merge", reps, [&] { wad_fedavg_merge(&m, WAD_TRAIN_N, &model, WAD_TRAIN_N); });
  benchRun("pack_payload", reps, [&] { packPayload(payload); });
  printMemory("after_training_bench", false);

  /* sensing: work done per incoming sample / PDM chunk */
  benchRun("imu_push", reps, [&] {
    wad_fx_push_imu(&fx, benchNoise(&r, 0.05f), benchNoise(&r, 0.05f), 1.0f + benchNoise(&r, 0.05f));
  });
  PerfStat aud = benchRun("audio_push_chunk", reps, [&] { wad_fx_push_audio(&fx, chunk, kPdmChunk); });
  (void)sink;

  Serial.print("Real-time budget: one window "); Serial.print(win.meanUs(), 1); Serial.print(" us = ");
  Serial.print(100.0f * win.meanUs() / 250000.0f, 3); Serial.print(" % of the 250 ms hop; one PDM chunk ");
  Serial.print(aud.meanUs(), 1); Serial.print(" us = ");
  Serial.print(100.0f * aud.meanUs() / 16000.0f, 2); Serial.println(" % of its 16 ms");
  Serial.print("Training: "); Serial.print(step.meanUs(), 1); Serial.print(" us per sample, one epoch of ");
  Serial.print(WAD_TRAIN_N); Serial.print(" windows "); Serial.print(epoch.meanUs() / 1000.0f, 1);
  Serial.println(" ms");
  wad_fx_reset(&fx);
}

// ============================== commands ==================================
static void printHelp()
{
  Serial.println();
  Serial.println("Commands:");
  Serial.println("  help                   this list");
  Serial.println("  status                 dataset, model and memory info");
  Serial.println("  train [epochs]         train on this board's dataset (default 40), then evaluate");
  Serial.println("  eval                   accuracy + confusion matrix on the validation windows");
  Serial.println("  eval test              same on the final test set (board A; use once, at the end)");
  Serial.println("  reset                  re-initialise the weights (same seed on both boards)");
  Serial.println("  infer [all]            live classification; prints changes ('all' = every window)");
  Serial.println("  learn <class>          during infer: teach the last event (background|open|close|knock)");
  Serial.println("  stop                   stop infer / stop waiting for federated training");
#if BOARD_ID == 'A'
  Serial.println("  fed [rounds] [epochs]  FedAvg with board B (default 20 x 2). Type `fed` on B first");
#else
  Serial.println("  fed                    wait for board A to run federated training");
#endif
  Serial.println("  weights                print the weight vector");
  Serial.println("  bench [reps]           latency + stack of each stage (default 100 reps)");
  Serial.println("  mem                    RAM: stack / heap peaks and the sketch's buffers");
  Serial.println();
}

static void printStatus()
{
  Serial.print("Board "); Serial.print((char)BOARD_ID);
  Serial.print(" | train windows "); Serial.print(WAD_TRAIN_N);
  Serial.print(" | validation windows "); Serial.print(WAD_TEST_N);
  Serial.print(" | final test windows ");
#if WAD_HAS_FINAL
  Serial.println(WAD_FINAL_N);
#else
  Serial.println("none");
#endif
  Serial.print("Features:");
  for (int k = 0; k < WAD_NUM_FEATURES; k++) { Serial.print(' '); Serial.print(wad_feature_names[wad_selected_features[k]]); }
  Serial.println();
  Serial.print("Model: "); Serial.print(WAD_NUM_FEATURES); Serial.print(" -> "); Serial.print(WAD_HIDDEN);
  Serial.print(" -> "); Serial.print(WAD_NUM_CLASSES); Serial.print(" = "); Serial.print(WAD_NUM_PARAMS);
  Serial.print(" params ("); Serial.print(sizeof(wad_params_t)); Serial.println(" bytes)");
  Serial.print("Model fingerprint: "); printFingerprint();
  Serial.print(" | epochs trained: "); Serial.print(epochsDone);
  Serial.print(" | live examples learned: "); Serial.println(liveLearned);
  Serial.print("RAM: extractor "); Serial.print(sizeof(wad_fx_t));
  Serial.print(" B, audio ring "); Serial.print(sizeof(audioRing));
  Serial.print(" B, shuffle index "); Serial.print(sizeof(order)); Serial.println(" B");
  Serial.print("Class weights:");
  for (int c = 0; c < WAD_NUM_CLASSES; c++) { Serial.print(' '); Serial.print(classW[c], 2); }
  Serial.println();
}

static void printWeights()
{
  for (int k = 0; k < WAD_NUM_PARAMS; k++) {
    Serial.print(model.flat[k], 5);
    Serial.print((k % 8 == 7) ? "\n" : ", ");
  }
  Serial.println();
}

static void handleCommand(char *line)
{
  char cmd[16] = {0}, arg[16] = {0};
  int n1 = -1, n2 = -1;
  int got = sscanf(line, "%15s %15s", cmd, arg);
  if (got <= 0) return;
  sscanf(line, "%*s %d %d", &n1, &n2);

  if (!strcmp(cmd, "help")) printHelp();
  else if (!strcmp(cmd, "status")) printStatus();
  else if (!strcmp(cmd, "weights")) printWeights();
  else if (!strcmp(cmd, "reset")) { resetModel(); Serial.println("Weights re-initialised."); }
  else if (!strcmp(cmd, "eval")) {
    if (!strcmp(arg, "test")) evaluateFinal();
    else evaluate(true, nullptr);
  }
  else if (!strcmp(cmd, "train")) {
    int epochs = n1 > 0 ? n1 : kDefaultEpochs;
    if (inferOn) stopInfer();
    Serial.print("Training "); Serial.print(epochs); Serial.print(" epochs on ");
    Serial.print(WAD_TRAIN_N); Serial.println(" windows...");
    setRgb(false, true, true);
    uint32_t t0 = millis();
    trainEpochs(epochs, true);
    Serial.print("Done in "); Serial.print((millis() - t0) / 1000.0f, 2); Serial.println(" s.");
    setRgb(false, false, false);
    evaluate(true, nullptr);
    printMemory("after_train", false);
  }
  else if (!strcmp(cmd, "bench")) runBench(n1);
  else if (!strcmp(cmd, "mem")) printMemory("now", true);
  else if (!strcmp(cmd, "infer")) {
    if (!sensorsOk) Serial.println("Sensors failed to start; live inference unavailable.");
    else startInfer(!strcmp(arg, "all"));
  }
  else if (!strcmp(cmd, "stop")) {
    if (inferOn) stopInfer();
    else if (fedWaiting) stopFedPeripheral("Stopped waiting for board A.");
  }
  else if (!strcmp(cmd, "learn")) {
    int c = classFromName(arg);
    if (c < 0) Serial.println("usage: learn background|open|close|knock");
    else learnLive(c);
  }
  else if (!strcmp(cmd, "fed")) {
    if (inferOn) stopInfer();
#if BOARD_ID == 'A'
    runFedCentral(n1 > 0 ? n1 : kDefaultRounds, n2 > 0 ? n2 : kDefaultLocalEpochs);
#else
    startFedPeripheral();
#endif
  }
  else { Serial.print("Unknown command: "); Serial.print(cmd); Serial.println(" (type `help`)"); }
}

static void pollSerial()
{
  static char buf[64];
  static int len = 0;
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\r' || ch == '\n') {
      if (len) {
        buf[len] = 0;
        Serial.print("> "); Serial.println(buf);
        handleCommand(buf);
        len = 0;
      }
    } else if (len < (int)sizeof(buf) - 1) {
      buf[len++] = ch;
    }
  }
}

// ============================ setup / loop ================================
void setup()
{
  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
  setRgb(true, false, true);

  Serial.begin(115200);
  perfInit();
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 4000) {} /* also runs without USB */

  bool imuOk = IMU.begin();
  PDM.onReceive(onPDMdata);
  bool pdmOk = PDM.begin(1, WAD_AUDIO_RATE_HZ); /* default gain, as in data capture */
  sensorsOk = imuOk && pdmOk;

  for (int i = 0; i < WAD_TRAIN_N; i++) order[i] = (uint16_t)i;
  fitNormaliser();
  resetModel();

  Serial.println();
  Serial.print("=== Window Activity Detector, board "); Serial.print((char)BOARD_ID); Serial.println(" ===");
  if (!imuOk) Serial.println("WARNING: IMU init failed (check BOARD_REV) - live inference disabled");
  if (!pdmOk) Serial.println("WARNING: PDM microphone init failed - live inference disabled");
  printStatus();
  Serial.print("Untrained model on the validation set:");
  float acc, f1 = evaluate(false, &acc);
  Serial.print("  acc "); Serial.print(acc, 3); Serial.print("  macro-F1 "); Serial.println(f1, 3);
  printMemory("boot", false);
  printHelp();
  setRgb(false, false, false);
}

void loop()
{
  pollSerial();
  if (inferOn) serviceLive();
  if (fedWaiting) serviceFedPeripheral();
}
