/*
 * features.c - Streaming feature extraction (see features.h).
 * Plain C99, float-only, no heap: builds unchanged for Arduino and the PC.
 */
#include "features.h"

#include <math.h>
#include <string.h>

#define WAD_EPS 1e-9f
#define WAD_LOG_FLOOR 1e-6f

const char *const wad_feature_names[WAD_POOL_SIZE] = {
    "imu_log_rms", "imu_log_peak", "imu_crest", "imu_active", "imu_half",
    "aud_log_rms_mean", "aud_log_rms_max", "aud_crest", "aud_active",
    "aud_half", "aud_zcr",
};

const uint8_t wad_selected_features[WAD_NUM_FEATURES] = WAD_SELECTED_FEATURES;

void wad_fx_reset(wad_fx_t *fx) { memset(fx, 0, sizeof(*fx)); }

void wad_fx_push_imu(wad_fx_t *fx, float ax_g, float ay_g, float az_g)
{
    fx->ax[fx->imu_head] = ax_g;
    fx->ay[fx->imu_head] = ay_g;
    fx->az[fx->imu_head] = az_g;
    fx->imu_head = (uint16_t)((fx->imu_head + 1) % WAD_IMU_WIN);
    if (fx->imu_count < WAD_IMU_WIN) fx->imu_count++;
}

static void close_audio_frame(wad_fx_t *fx)
{
    fx->frame_rms[fx->frame_head] = sqrtf(fx->acc_sumsq / (float)WAD_AUDIO_FRAME);
    fx->frame_zcr[fx->frame_head] = (float)fx->acc_zc / (float)(WAD_AUDIO_FRAME - 1);
    fx->frame_head = (uint16_t)((fx->frame_head + 1) % WAD_AUD_FRAMES);
    if (fx->frame_count < WAD_AUD_FRAMES) fx->frame_count++;
    fx->acc_sumsq = 0.0f;
    fx->acc_n = 0;
    fx->acc_zc = 0;
}

void wad_fx_push_audio(wad_fx_t *fx, const int16_t *samples, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        int16_t s = samples[i];
        float f = (float)s * (1.0f / 32768.0f);
        fx->acc_sumsq += f * f;
        /* zero crossings counted inside a frame only, like the notebook */
        if (fx->acc_n > 0 &&
            ((s > 0 && fx->acc_prev < 0) || (s < 0 && fx->acc_prev > 0)))
            fx->acc_zc++;
        fx->acc_prev = s;
        if (++fx->acc_n == WAD_AUDIO_FRAME) close_audio_frame(fx);
    }
}

int wad_fx_ready(const wad_fx_t *fx)
{
    return fx->imu_count >= WAD_IMU_WIN && fx->frame_count >= WAD_AUD_FRAMES;
}

/* Median by partial insertion sort into a scratch copy (n <= 120). */
static float median_of(const float *ring, uint16_t head, uint16_t count, uint16_t cap)
{
    float tmp[WAD_IMU_WIN];
    for (uint16_t i = 0; i < count; i++) {
        float v = ring[(head + cap - count + i) % cap];
        int j = (int)i - 1;
        while (j >= 0 && tmp[j] > v) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = v;
    }
    if (count == 0) return 0.0f;
    return (count & 1) ? tmp[count / 2]
                       : 0.5f * (tmp[count / 2 - 1] + tmp[count / 2]);
}

static float safe_log10(float v) { return log10f(v + WAD_LOG_FLOOR); }

static void imu_features(const wad_fx_t *fx, float *pool)
{
    uint16_t n = fx->imu_count;
    if (n < 2) {
        pool[WAD_F_IMU_LOG_RMS] = pool[WAD_F_IMU_LOG_PEAK] = safe_log10(0.0f);
        pool[WAD_F_IMU_CREST] = pool[WAD_F_IMU_ACTIVE] = pool[WAD_F_IMU_HALF] = 0.0f;
        return;
    }
    /* Gravity baseline = per-window median of each axis (rotation-invariant
     * dynamic magnitude, as in host/data WindowSample). */
    float bx = median_of(fx->ax, fx->imu_head, n, WAD_IMU_WIN);
    float by = median_of(fx->ay, fx->imu_head, n, WAD_IMU_WIN);
    float bz = median_of(fx->az, fx->imu_head, n, WAD_IMU_WIN);

    float dyn[WAD_IMU_WIN];
    float sumsq = 0.0f, peak = 0.0f, e1 = 0.0f, e2 = 0.0f;
    uint16_t mid = n / 2;
    for (uint16_t i = 0; i < n; i++) {
        uint16_t k = (uint16_t)((fx->imu_head + WAD_IMU_WIN - n + i) % WAD_IMU_WIN);
        float dx = fx->ax[k] - bx, dy = fx->ay[k] - by, dz = fx->az[k] - bz;
        float d2 = dx * dx + dy * dy + dz * dz;
        float d = sqrtf(d2);
        dyn[i] = d;
        sumsq += d2;
        if (d > peak) peak = d;
        if (i < mid) e1 += d2; else e2 += d2;
    }
    float rms = sqrtf(sumsq / (float)n);
    float thr = fmaxf(0.005f, 0.25f * peak);
    uint16_t active = 0;
    for (uint16_t i = 0; i < n; i++) active += dyn[i] > thr;
    e1 /= (float)mid;
    e2 /= (float)(n - mid);

    pool[WAD_F_IMU_LOG_RMS] = safe_log10(rms);
    pool[WAD_F_IMU_LOG_PEAK] = safe_log10(peak);
    pool[WAD_F_IMU_CREST] = peak / (rms + WAD_EPS);
    pool[WAD_F_IMU_ACTIVE] = (float)active / (float)n;
    pool[WAD_F_IMU_HALF] = log10f((e2 + WAD_EPS) / (e1 + WAD_EPS));
}

static void audio_features(const wad_fx_t *fx, float *pool)
{
    uint16_t n = fx->frame_count;
    if (n < 2) {
        pool[WAD_F_AUD_LOG_RMS_MEAN] = pool[WAD_F_AUD_LOG_RMS_MAX] = safe_log10(0.0f);
        pool[WAD_F_AUD_CREST] = pool[WAD_F_AUD_ACTIVE] = 0.0f;
        pool[WAD_F_AUD_HALF] = pool[WAD_F_AUD_ZCR] = 0.0f;
        return;
    }
    float sum = 0.0f, mx = 0.0f, zcr = 0.0f, e1 = 0.0f, e2 = 0.0f;
    uint16_t mid = n / 2;
    for (uint16_t i = 0; i < n; i++) {
        uint16_t k = (uint16_t)((fx->frame_head + WAD_AUD_FRAMES - n + i) % WAD_AUD_FRAMES);
        float r = fx->frame_rms[k];
        sum += r;
        if (r > mx) mx = r;
        zcr += fx->frame_zcr[k];
        if (i < mid) e1 += r * r; else e2 += r * r;
    }
    float mean = sum / (float)n;
    float thr = fmaxf(0.002f, 0.25f * mx);
    uint16_t active = 0;
    for (uint16_t i = 0; i < n; i++) active += fx->frame_rms[i] > thr;
    e1 /= (float)mid;
    e2 /= (float)(n - mid);

    pool[WAD_F_AUD_LOG_RMS_MEAN] = safe_log10(mean);
    pool[WAD_F_AUD_LOG_RMS_MAX] = safe_log10(mx);
    pool[WAD_F_AUD_CREST] = mx / (mean + WAD_EPS);
    pool[WAD_F_AUD_ACTIVE] = (float)active / (float)n;
    pool[WAD_F_AUD_HALF] = log10f((e2 + WAD_EPS) / (e1 + WAD_EPS));
    pool[WAD_F_AUD_ZCR] = zcr / (float)n;
}

void wad_fx_compute_pool(const wad_fx_t *fx, float pool[WAD_POOL_SIZE])
{
    imu_features(fx, pool);
    audio_features(fx, pool);
}

void wad_fx_select(const float pool[WAD_POOL_SIZE], float x[WAD_NUM_FEATURES])
{
    for (int i = 0; i < WAD_NUM_FEATURES; i++) x[i] = pool[wad_selected_features[i]];
}
