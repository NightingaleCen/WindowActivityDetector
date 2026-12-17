/* On-device MLP training and FedAvg helpers (local z-score normalization + 3-8-4 MLP). */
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

void wad_norm_reset(wad_norm_t *nm);
void wad_norm_update(wad_norm_t *nm, const float x[WAD_NUM_FEATURES]);
void wad_norm_apply(const wad_norm_t *nm, const float x[WAD_NUM_FEATURES],
                    float xn[WAD_NUM_FEATURES]);

void wad_params_init(wad_params_t *p, uint32_t seed);
int wad_predict(const wad_params_t *p, const float xn[WAD_NUM_FEATURES],
                float probs[WAD_NUM_CLASSES]);
float wad_train_step(wad_params_t *p, const wad_train_cfg_t *cfg,
                     const float xn[WAD_NUM_FEATURES], int label);
void wad_class_weights_from_counts(const uint32_t counts[WAD_NUM_CLASSES],
                                   float class_w[WAD_NUM_CLASSES]);

void wad_fedavg_merge(wad_params_t *local, uint32_t n_local,
                      const wad_params_t *remote, uint32_t n_remote);
uint32_t wad_rand(uint32_t *state);

#ifdef __cplusplus
}
#endif

#endif /* WAD_TRAIN_H */
