/*
 * train.h - On-device training of a tiny MLP window-event classifier, plus
 * the pieces needed for federated averaging (FedAvg) between two boards.
 *
 *   x (WAD_NUM_FEATURES) -> z-score (local) -> Dense(WAD_HIDDEN, ReLU)
 *                        -> Dense(WAD_NUM_CLASSES) -> softmax
 *
 * Design for federated learning:
 *   - wad_params_t is a flat float vector (WAD_NUM_PARAMS floats). This is
 *     what the boards exchange over BLE and what FedAvg averages.
 *   - wad_norm_t (feature mean/std) is kept LOCAL to each board and is never
 *     averaged: each window/room has its own loudness and vibration levels,
 *     and per-board z-scoring is what made cross-window transfer work in the
 *     feature study.
 *   - Both boards must start from the same initial weights: use the same
 *     seed in wad_params_init(), or send board A's initial weights to B.
 */
#ifndef WAD_TRAIN_H
#define WAD_TRAIN_H

#include <stdint.h>
#include "wad_config.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WAD_NUM_PARAMS                                                       \
    (WAD_HIDDEN * WAD_NUM_FEATURES + WAD_HIDDEN +                            \
     WAD_NUM_CLASSES * WAD_HIDDEN + WAD_NUM_CLASSES)

typedef union {
    struct {
        float w1[WAD_HIDDEN][WAD_NUM_FEATURES];
        float b1[WAD_HIDDEN];
        float w2[WAD_NUM_CLASSES][WAD_HIDDEN];
        float b2[WAD_NUM_CLASSES];
    } l;
    float flat[WAD_NUM_PARAMS]; /* serialisation / FedAvg view */
} wad_params_t;

/* Running (Welford) feature statistics -> z-score normalisation. */
typedef struct {
    uint32_t n;
    float mean[WAD_NUM_FEATURES];
    float m2[WAD_NUM_FEATURES];
} wad_norm_t;

typedef struct {
    float lr;                          /* SGD learning rate             */
    float class_w[WAD_NUM_CLASSES];    /* loss weight per class          */
} wad_train_cfg_t;

/* ---- normalisation ----------------------------------------------------- */
void wad_norm_reset(wad_norm_t *nm);
void wad_norm_update(wad_norm_t *nm, const float x[WAD_NUM_FEATURES]);
void wad_norm_apply(const wad_norm_t *nm, const float x[WAD_NUM_FEATURES],
                    float xn[WAD_NUM_FEATURES]);

/* ---- model ------------------------------------------------------------- */
void wad_params_init(wad_params_t *p, uint32_t seed);

/* Forward pass on a normalised input; returns argmax, fills probs if given. */
int wad_predict(const wad_params_t *p, const float xn[WAD_NUM_FEATURES],
                float probs[WAD_NUM_CLASSES]);

/* One SGD step on one normalised, labelled example; returns the CE loss. */
float wad_train_step(wad_params_t *p, const wad_train_cfg_t *cfg,
                     const float xn[WAD_NUM_FEATURES], int label);

/* Inverse-frequency class weights (clipped to [0.2, 5]) so the abundant
 * background class does not dominate the loss. */
void wad_class_weights_from_counts(const uint32_t counts[WAD_NUM_CLASSES],
                                   float class_w[WAD_NUM_CLASSES]);

/* ---- federated averaging ---------------------------------------------- */
/* local <- (n_local * local + n_remote * remote) / (n_local + n_remote) */
void wad_fedavg_merge(wad_params_t *local, uint32_t n_local,
                      const wad_params_t *remote, uint32_t n_remote);

/* Small deterministic PRNG (xorshift32) for init and shuffling. */
uint32_t wad_rand(uint32_t *state);

#ifdef __cplusplus
}
#endif

#endif /* WAD_TRAIN_H */
