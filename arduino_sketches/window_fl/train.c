/*
 * train.c - Tiny MLP with per-sample SGD and FedAvg merge (see train.h).
 * Plain C99, float-only, no heap: builds unchanged for Arduino and the PC.
 */
#include "train.h"

#include <math.h>
#include <string.h>

/* ---- PRNG -------------------------------------------------------------- */
uint32_t wad_rand(uint32_t *state)
{
    uint32_t x = *state ? *state : 0x9E3779B9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rand_uniform(uint32_t *state, float a)
{
    /* uniform in [-a, a] */
    return a * (2.0f * ((float)(wad_rand(state) >> 8) / 16777216.0f) - 1.0f);
}

/* ---- normalisation ----------------------------------------------------- */
void wad_norm_reset(wad_norm_t *nm) { memset(nm, 0, sizeof(*nm)); }

void wad_norm_update(wad_norm_t *nm, const float x[WAD_NUM_FEATURES])
{
    nm->n++;
    for (int i = 0; i < WAD_NUM_FEATURES; i++) {
        float d = x[i] - nm->mean[i];
        nm->mean[i] += d / (float)nm->n;
        nm->m2[i] += d * (x[i] - nm->mean[i]);
    }
}

void wad_norm_apply(const wad_norm_t *nm, const float x[WAD_NUM_FEATURES],
                    float xn[WAD_NUM_FEATURES])
{
    for (int i = 0; i < WAD_NUM_FEATURES; i++) {
        float var = nm->n > 1 ? nm->m2[i] / (float)(nm->n - 1) : 1.0f;
        float sd = sqrtf(var);
        if (sd < 1e-6f) sd = 1e-6f;
        xn[i] = (x[i] - nm->mean[i]) / sd;
    }
}

/* ---- model ------------------------------------------------------------- */
void wad_params_init(wad_params_t *p, uint32_t seed)
{
    uint32_t s = seed ? seed : 1u;
    float a1 = sqrtf(6.0f / (float)WAD_NUM_FEATURES);              /* He   */
    float a2 = sqrtf(6.0f / (float)(WAD_HIDDEN + WAD_NUM_CLASSES)); /* Glorot */
    memset(p, 0, sizeof(*p));
    for (int h = 0; h < WAD_HIDDEN; h++)
        for (int i = 0; i < WAD_NUM_FEATURES; i++)
            p->l.w1[h][i] = rand_uniform(&s, a1);
    for (int c = 0; c < WAD_NUM_CLASSES; c++)
        for (int h = 0; h < WAD_HIDDEN; h++)
            p->l.w2[c][h] = rand_uniform(&s, a2);
}

static void forward(const wad_params_t *p, const float *xn, float *z1,
                    float *h, float *probs)
{
    for (int j = 0; j < WAD_HIDDEN; j++) {
        float z = p->l.b1[j];
        for (int i = 0; i < WAD_NUM_FEATURES; i++) z += p->l.w1[j][i] * xn[i];
        z1[j] = z;
        h[j] = z > 0.0f ? z : 0.0f;
    }
    float zmax = -1e30f;
    for (int c = 0; c < WAD_NUM_CLASSES; c++) {
        float z = p->l.b2[c];
        for (int j = 0; j < WAD_HIDDEN; j++) z += p->l.w2[c][j] * h[j];
        probs[c] = z;
        if (z > zmax) zmax = z;
    }
    float sum = 0.0f;
    for (int c = 0; c < WAD_NUM_CLASSES; c++) {
        probs[c] = expf(probs[c] - zmax);
        sum += probs[c];
    }
    for (int c = 0; c < WAD_NUM_CLASSES; c++) probs[c] /= sum;
}

int wad_predict(const wad_params_t *p, const float xn[WAD_NUM_FEATURES],
                float probs[WAD_NUM_CLASSES])
{
    float z1[WAD_HIDDEN], h[WAD_HIDDEN], pr[WAD_NUM_CLASSES];
    forward(p, xn, z1, h, pr);
    int best = 0;
    for (int c = 1; c < WAD_NUM_CLASSES; c++)
        if (pr[c] > pr[best]) best = c;
    if (probs) memcpy(probs, pr, sizeof(pr));
    return best;
}

float wad_train_step(wad_params_t *p, const wad_train_cfg_t *cfg,
                     const float xn[WAD_NUM_FEATURES], int label)
{
    float z1[WAD_HIDDEN], h[WAD_HIDDEN], pr[WAD_NUM_CLASSES];
    forward(p, xn, z1, h, pr);

    float cw = cfg->class_w[label];
    float lr = cfg->lr;

    /* dL/dz2 for weighted softmax cross-entropy */
    float dz2[WAD_NUM_CLASSES];
    for (int c = 0; c < WAD_NUM_CLASSES; c++)
        dz2[c] = cw * (pr[c] - (c == label ? 1.0f : 0.0f));

    /* backprop into hidden layer (before W2 is modified) */
    float dz1[WAD_HIDDEN];
    for (int j = 0; j < WAD_HIDDEN; j++) {
        float g = 0.0f;
        for (int c = 0; c < WAD_NUM_CLASSES; c++) g += p->l.w2[c][j] * dz2[c];
        dz1[j] = z1[j] > 0.0f ? g : 0.0f;
    }

    for (int c = 0; c < WAD_NUM_CLASSES; c++) {
        for (int j = 0; j < WAD_HIDDEN; j++) p->l.w2[c][j] -= lr * dz2[c] * h[j];
        p->l.b2[c] -= lr * dz2[c];
    }
    for (int j = 0; j < WAD_HIDDEN; j++) {
        for (int i = 0; i < WAD_NUM_FEATURES; i++) p->l.w1[j][i] -= lr * dz1[j] * xn[i];
        p->l.b1[j] -= lr * dz1[j];
    }
    return -cw * logf(pr[label] + 1e-12f);
}

void wad_class_weights_from_counts(const uint32_t counts[WAD_NUM_CLASSES],
                                   float class_w[WAD_NUM_CLASSES])
{
    uint32_t total = 0;
    int present = 0;
    for (int c = 0; c < WAD_NUM_CLASSES; c++) {
        total += counts[c];
        present += counts[c] > 0;
    }
    for (int c = 0; c < WAD_NUM_CLASSES; c++) {
        float w = counts[c] ? (float)total / ((float)present * (float)counts[c]) : 1.0f;
        if (w < 0.2f) w = 0.2f;
        if (w > 5.0f) w = 5.0f;
        class_w[c] = w;
    }
}

/* ---- federated averaging ---------------------------------------------- */
void wad_fedavg_merge(wad_params_t *local, uint32_t n_local,
                      const wad_params_t *remote, uint32_t n_remote)
{
    uint32_t n = n_local + n_remote;
    if (n == 0) return;
    float wl = (float)n_local / (float)n, wr = (float)n_remote / (float)n;
    for (int k = 0; k < WAD_NUM_PARAMS; k++)
        local->flat[k] = wl * local->flat[k] + wr * remote->flat[k];
}
