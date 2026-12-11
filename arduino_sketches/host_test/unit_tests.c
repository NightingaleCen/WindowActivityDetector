/* unit_tests.c - correctness checks for features.c and train.c. */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../window_fl/features.h"
#include "../window_fl/train.h"

static int g_fail;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                       printf(__VA_ARGS__); printf("\n"); }           \
    } while (0)

static float loss_of(const wad_params_t *p, const float *xn, int y, float cw)
{
    float pr[WAD_NUM_CLASSES];
    wad_predict(p, xn, pr);
    return -cw * logf(pr[y] + 1e-12f);
}

/* Analytic gradient (recovered from one SGD step) vs central differences. */
static void test_gradient(void)
{
    wad_params_t p0;
    wad_params_init(&p0, 7);
    for (int k = 0; k < WAD_NUM_PARAMS; k++) p0.flat[k] += 0.01f * (float)(k % 5); /* non-zero biases */
    float xn[WAD_NUM_FEATURES];
    for (int i = 0; i < WAD_NUM_FEATURES; i++) xn[i] = 0.7f - 0.45f * (float)i;
    int y = 2;
    wad_train_cfg_t cfg = {.lr = 1e-3f, .class_w = {1.0f, 1.3f, 0.8f, 2.0f}};

    wad_params_t p1 = p0;
    wad_train_step(&p1, &cfg, xn, y);
    double max_err = 0;
    int checked = 0;
    for (int k = 0; k < WAD_NUM_PARAMS; k++) {
        float g_an = (p0.flat[k] - p1.flat[k]) / cfg.lr;
        wad_params_t pp = p0, pm = p0;
        float h = 1e-3f;
        pp.flat[k] += h;
        pm.flat[k] -= h;
        float g_num = (loss_of(&pp, xn, y, cfg.class_w[y]) - loss_of(&pm, xn, y, cfg.class_w[y])) / (2 * h);
        double err = fabs((double)g_an - (double)g_num) / fmax(1e-2, fabs((double)g_num));
        if (err > max_err) max_err = err;
        checked++;
    }
    CHECK(max_err < 2e-2, "gradient mismatch, max rel err %.4f", max_err);
    printf("gradient check: %d params, max rel err %.2e\n", checked, max_err);
}

static void test_fedavg(void)
{
    wad_params_t a, b;
    for (int k = 0; k < WAD_NUM_PARAMS; k++) { a.flat[k] = 1.0f; b.flat[k] = 4.0f; }
    wad_fedavg_merge(&a, 200, &b, 100); /* (200*1 + 100*4)/300 = 2 */
    int ok = 1;
    for (int k = 0; k < WAD_NUM_PARAMS; k++) ok &= fabsf(a.flat[k] - 2.0f) < 1e-6f;
    CHECK(ok, "weighted FedAvg wrong");
    CHECK(sizeof(wad_params_t) == WAD_NUM_PARAMS * sizeof(float), "params not a flat float vector");
    printf("fedavg merge: ok (%d params, %zu bytes)\n", WAD_NUM_PARAMS, sizeof(wad_params_t));
}

static void test_norm(void)
{
    wad_norm_t nm;
    wad_norm_reset(&nm);
    float x[WAD_NUM_FEATURES];
    for (int s = 0; s < 1000; s++) {
        for (int i = 0; i < WAD_NUM_FEATURES; i++) x[i] = (float)i * 10.0f + (float)(s % 2 ? 2 : -2);
        wad_norm_update(&nm, x);
    }
    float xn[WAD_NUM_FEATURES];
    for (int i = 0; i < WAD_NUM_FEATURES; i++) x[i] = (float)i * 10.0f + 2.0f;
    wad_norm_apply(&nm, x, xn);
    int ok = 1;
    for (int i = 0; i < WAD_NUM_FEATURES; i++) ok &= fabsf(xn[i] - 1.0f) < 1e-2f;
    CHECK(ok, "z-score wrong: %f", (double)xn[0]);
    printf("normaliser: ok\n");
}

/* deterministic synthetic signals */
static void synth_window(wad_fx_t *fx, int knock, int chunk)
{
    static int16_t audio[WAD_AUDIO_RATE_HZ];
    uint32_t s = 12345;
    for (int i = 0; i < WAD_AUDIO_RATE_HZ; i++) {
        float noise = (float)((int)(wad_rand(&s) % 200) - 100);
        float burst = (knock && i > 8000 && i < 8800) ? 8000.0f * sinf(0.3f * (float)i) : 0.0f;
        audio[i] = (int16_t)(noise + burst);
    }
    for (int i = 0; i < WAD_AUDIO_RATE_HZ; i += chunk)
        wad_fx_push_audio(fx, audio + i, (uint32_t)(WAD_AUDIO_RATE_HZ - i < chunk ? WAD_AUDIO_RATE_HZ - i : chunk));
    for (int i = 0; i < WAD_IMU_WIN; i++) {
        float spike = (knock && i == 60) ? 0.2f : 0.0f;
        float jitter = 0.0005f * (float)((int)(wad_rand(&s) % 3) - 1);
        wad_fx_push_imu(fx, 0.01f + jitter, -0.02f, 1.0f + spike);
    }
}

static void test_features(void)
{
    static wad_fx_t a, b, q;
    float pa[WAD_POOL_SIZE], pb[WAD_POOL_SIZE], pq[WAD_POOL_SIZE];

    /* chunking must not change the result (streaming == batch) */
    wad_fx_reset(&a); synth_window(&a, 1, WAD_AUDIO_RATE_HZ);
    wad_fx_reset(&b); synth_window(&b, 1, 37);
    wad_fx_compute_pool(&a, pa);
    wad_fx_compute_pool(&b, pb);
    int same = 1;
    for (int k = 0; k < WAD_POOL_SIZE; k++) same &= fabsf(pa[k] - pb[k]) < 1e-5f;
    CHECK(same, "feature values depend on audio chunk size");
    CHECK(wad_fx_ready(&a), "window should be ready after 1 s");

    /* a knock must look sharper/louder than quiet background */
    wad_fx_reset(&q); synth_window(&q, 0, 256);
    wad_fx_compute_pool(&q, pq);
    CHECK(pa[WAD_F_IMU_CREST] > pq[WAD_F_IMU_CREST] + 2, "IMU crest knock %.2f vs quiet %.2f",
          (double)pa[WAD_F_IMU_CREST], (double)pq[WAD_F_IMU_CREST]);
    CHECK(pa[WAD_F_AUD_LOG_RMS_MAX] > pq[WAD_F_AUD_LOG_RMS_MAX] + 1, "audio peak not higher");
    CHECK(pa[WAD_F_IMU_LOG_PEAK] > pq[WAD_F_IMU_LOG_PEAK] + 1, "IMU peak not higher");
    for (int k = 0; k < WAD_POOL_SIZE; k++)
        CHECK(isfinite(pa[k]) && isfinite(pq[k]), "non-finite feature %s", wad_feature_names[k]);

    /* ring buffer: pushing 2 s keeps only the last 1 s */
    {   /* 1 s = 31 frames + 128 leftover samples: pad to a frame boundary so the
         * second window's frames line up with a freshly reset extractor */
        static const int16_t pad[WAD_AUDIO_FRAME - (WAD_AUDIO_RATE_HZ % WAD_AUDIO_FRAME)];
        wad_fx_reset(&b); synth_window(&b, 0, 512);
        wad_fx_push_audio(&b, pad, (uint32_t)(sizeof pad / sizeof pad[0]));
        synth_window(&b, 1, 512);
    }
    wad_fx_compute_pool(&b, pb);
    same = 1;
    for (int k = 0; k < WAD_POOL_SIZE; k++) same &= fabsf(pa[k] - pb[k]) < 1e-4f * (1 + fabsf(pa[k]));
    CHECK(same, "sliding ring buffer does not keep exactly the last window");
    printf("feature extractor: ok (state %zu bytes)\n", sizeof(wad_fx_t));
}

/* Model must learn a simple 4-class toy problem. */
static void test_convergence(void)
{
    wad_params_t p;
    wad_params_init(&p, 3);
    wad_train_cfg_t cfg = {.lr = 0.05f, .class_w = {1, 1, 1, 1}};
    uint32_t s = 99;
    float x[WAD_NUM_FEATURES];
    for (int it = 0; it < 20000; it++) {
        int y = (int)(wad_rand(&s) % WAD_NUM_CLASSES);
        for (int i = 0; i < WAD_NUM_FEATURES; i++)
            x[i] = (i == (y % WAD_NUM_FEATURES) ? (y < WAD_NUM_FEATURES ? 2.0f : -2.0f) : 0.0f) +
                   0.3f * ((float)(wad_rand(&s) % 1000) / 500.0f - 1.0f);
        wad_train_step(&p, &cfg, x, y);
    }
    int ok = 0;
    for (int it = 0; it < 1000; it++) {
        int y = (int)(wad_rand(&s) % WAD_NUM_CLASSES);
        for (int i = 0; i < WAD_NUM_FEATURES; i++)
            x[i] = (i == (y % WAD_NUM_FEATURES) ? (y < WAD_NUM_FEATURES ? 2.0f : -2.0f) : 0.0f) +
                   0.3f * ((float)(wad_rand(&s) % 1000) / 500.0f - 1.0f);
        ok += wad_predict(&p, x, NULL) == y;
    }
    CHECK(ok > 950, "toy accuracy only %d/1000", ok);
    printf("toy convergence: %d/1000 correct\n", ok);
}

int main(void)
{
    test_gradient();
    test_fedavg();
    test_norm();
    test_features();
    test_convergence();
    printf(g_fail ? "\n%d CHECK(S) FAILED\n" : "\nall unit tests passed\n", g_fail);
    return g_fail != 0;
}
