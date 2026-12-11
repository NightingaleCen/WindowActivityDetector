/*
 * wad_config.h - Shared compile-time configuration for the Window Activity
 * Detector (WAD). Included by the Arduino firmware and by the PC test harness,
 * so both run exactly the same feature extraction and training code.
 */
#ifndef WAD_CONFIG_H
#define WAD_CONFIG_H

/* ---- Classes (order matches host/data DEFAULT_CLASSES) ------------------ */
#define WAD_NUM_CLASSES 4 /* 0 background, 1 open, 2 close, 3 knock */

/* ---- Sensors / windowing (see notebooks/feature_study.ipynb) ------------ */
#define WAD_AUDIO_RATE_HZ 16000
#define WAD_AUDIO_FRAME 512       /* 32 ms streaming RMS frame            */
#define WAD_AUD_FRAMES 31         /* 1.0 s window = 31 full 32 ms frames  */
#define WAD_IMU_WIN 120           /* 1.0 s of accel at ~119-120 Hz        */

/* ---- Feature selection -------------------------------------------------- *
 * The extractor always computes a small pool of cheap time-domain features
 * (see features.h). The model only consumes the WAD_NUM_FEATURES selected
 * here. Override from the compiler command line to try other subsets, e.g.
 *   -DWAD_NUM_FEATURES=2 -DWAD_SELECTED_FEATURES="{WAD_F_IMU_CREST, WAD_F_AUD_LOG_RMS_MAX}"
 */
#ifndef WAD_NUM_FEATURES
#define WAD_NUM_FEATURES 3
#endif
/* Chosen by evaluating all 55 pairs and 165 triples of the pool with the C
 * model (host_test, FedAvg, 2 seeds): best triple ~0.78 mean macro-F1 vs
 * ~0.72 for the best pair. Vibration strength + loudness + audio "texture". */
#ifndef WAD_SELECTED_FEATURES
#define WAD_SELECTED_FEATURES \
    { WAD_F_IMU_LOG_PEAK, WAD_F_AUD_LOG_RMS_MEAN, WAD_F_AUD_ZCR }
#endif

/* ---- Model -------------------------------------------------------------- */
#ifndef WAD_HIDDEN
#define WAD_HIDDEN 8 /* hidden ReLU units of the tiny MLP */
#endif

#endif /* WAD_CONFIG_H */
