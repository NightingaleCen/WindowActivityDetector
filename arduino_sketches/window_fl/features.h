/*
 * features.h - Streaming feature extraction for 1 s audio + IMU windows.
 *
 * Mirrors the time-domain features of notebooks/feature_study.ipynb, but in a
 * streaming form suitable for the Nano 33 BLE Sense:
 *   - audio is reduced on the fly to one RMS/ZCR value per 32 ms frame, so no
 *     raw PCM is buffered (31 frames = 1 s window, ~250 bytes);
 *   - accelerometer samples are kept in a 120-sample ring (1 s, ~1.4 KB).
 * Feed samples with wad_fx_push_*() and call wad_fx_compute_pool() whenever a
 * window should be classified (e.g. every 0.25 s for a sliding window).
 */
#ifndef WAD_FEATURES_H
#define WAD_FEATURES_H

#include <stdint.h>
#include "wad_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Candidate feature pool (all cheap, no FFT). */
enum {
    WAD_F_IMU_LOG_RMS = 0,  /* log10 RMS of dynamic accel magnitude (g)     */
    WAD_F_IMU_LOG_PEAK,     /* log10 peak of dynamic accel magnitude (g)    */
    WAD_F_IMU_CREST,        /* peak / RMS: high for sharp impacts (knock)   */
    WAD_F_IMU_ACTIVE,       /* fraction of samples > max(5 mg, 25% peak)    */
    WAD_F_IMU_HALF,         /* log10(E 2nd half / E 1st half)               */
    WAD_F_AUD_LOG_RMS_MEAN, /* log10 mean of 32 ms frame RMS                */
    WAD_F_AUD_LOG_RMS_MAX,  /* log10 max of 32 ms frame RMS                 */
    WAD_F_AUD_CREST,        /* max / mean frame RMS                         */
    WAD_F_AUD_ACTIVE,       /* fraction of frames > max(0.002, 25% max)     */
    WAD_F_AUD_HALF,         /* log10(E 2nd half / E 1st half)               */
    WAD_F_AUD_ZCR,          /* mean zero-crossing rate per frame            */
    WAD_POOL_SIZE
};

extern const char *const wad_feature_names[WAD_POOL_SIZE];
extern const uint8_t wad_selected_features[WAD_NUM_FEATURES];

typedef struct {
    /* accelerometer ring buffer (g) */
    float ax[WAD_IMU_WIN], ay[WAD_IMU_WIN], az[WAD_IMU_WIN];
    uint16_t imu_head, imu_count;

    /* per-32 ms-frame audio summaries ring buffer */
    float frame_rms[WAD_AUD_FRAMES], frame_zcr[WAD_AUD_FRAMES];
    uint16_t frame_head, frame_count;

    /* accumulators of the audio frame currently being filled */
    float acc_sumsq;
    uint16_t acc_n, acc_zc;
    int16_t acc_prev;
} wad_fx_t;

void wad_fx_reset(wad_fx_t *fx);
void wad_fx_push_imu(wad_fx_t *fx, float ax_g, float ay_g, float az_g);
void wad_fx_push_audio(wad_fx_t *fx, const int16_t *samples, uint32_t n);

/* Non-zero once a full 1 s window of both sensors has been seen. */
int wad_fx_ready(const wad_fx_t *fx);

/* Compute the full candidate pool from the current window contents. */
void wad_fx_compute_pool(const wad_fx_t *fx, float pool[WAD_POOL_SIZE]);

/* Pick the WAD_NUM_FEATURES model inputs out of the pool. */
void wad_fx_select(const float pool[WAD_POOL_SIZE], float x[WAD_NUM_FEATURES]);

#ifdef __cplusplus
}
#endif

#endif /* WAD_FEATURES_H */
