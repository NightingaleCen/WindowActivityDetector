/*
 * sim_train.c - PC test harness for the on-device training code.
 *
 * Runs the exact same features.c / train.c that go on the Arduino, on the
 * recorded dataset (audio.wav + imu.csv + labels.csv per recording):
 *   1. slices every recording into 1.0 s windows with 0.25 s stride and labels
 *      them with the same overlap rule as host/data (OverlapLabelRule);
 *   2. streams each window through the wad_fx_* extractor;
 *   3. splits into train/validation (whole recordings, or time-block for long
 *      ones). The features and hyperparameters were chosen on this
 *      validation split, so it is not a clean test (the exported headers and
 *      the code still call it "test");
 *   4. simulates two boards ("clients" A and B) and compares
 *        - local-only training on each board,
 *        - federated averaging (FedAvg) between the two boards,
 *        - centralised training on the pooled data (upper bound);
 *   5. optionally dumps all pool features to CSV and exports per-board
 *      feature headers that the Arduino training sketch can compile in.
 *
 * Final test set (--final): recordings that were never used for training or
 * tuning. All their windows belong to board A's window and are only scored
 * once at the end. With --headers, train/validation windows come from the
 * already exported wad_dataset_a.h / wad_dataset_b.h instead of recordings, so
 * the original recordings are not needed.
 *
 * Usage: see `./sim_train --help`.
 */
#include <ctype.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "../window_fl/features.h"
#include "../window_fl/train.h"

/* ------------------------------------------------------------------------ */
/* Small utilities                                                          */
/* ------------------------------------------------------------------------ */
#define MAX_COLLECTORS 16
#define MAX_RECORDINGS 1024
#define MAX_INTERVALS 256
#define WINDOW_S 1.0
#define STRIDE_S 0.25
#define LONG_RECORDING_S 30.0 /* longer recordings use a time-block split */
#define TEST_FRACTION 0.25

static const char *CLASS_NAMES[WAD_NUM_CLASSES] = {"background", "open", "close", "knock"};
enum { LBL_IGNORE = WAD_NUM_CLASSES, LBL_COUNT };

static void die(const char *msg, const char *arg)
{
    fprintf(stderr, "error: %s%s%s\n", msg, arg ? " " : "", arg ? arg : "");
    exit(1);
}

static void *xrealloc(void *p, size_t n)
{
    void *q = realloc(p, n);
    if (!q) die("out of memory", NULL);
    return q;
}

static int file_exists(const char *path)
{
    struct stat st;
    return stat(path, &st) == 0;
}

/* ------------------------------------------------------------------------ */
/* Recording loading                                                        */
/* ------------------------------------------------------------------------ */
typedef struct { double start, end; int label; } interval_t;

typedef struct {
    int16_t *audio;
    size_t n_audio;
    int sample_rate;
    double *imu_t;
    float *ax, *ay, *az;
    size_t n_imu;
    interval_t iv[MAX_INTERVALS];
    int n_iv;
} recording_t;

static void free_recording(recording_t *r)
{
    free(r->audio); free(r->imu_t); free(r->ax); free(r->ay); free(r->az);
    memset(r, 0, sizeof(*r));
}

static int label_from_string(const char *s)
{
    if (!strcmp(s, "open")) return 1;
    if (!strcmp(s, "close")) return 2;
    if (!strcmp(s, "knock")) return 3;
    if (!strcmp(s, "ignore")) return LBL_IGNORE;
    fprintf(stderr, "warning: unknown label '%s' treated as ignore\n", s);
    return LBL_IGNORE;
}

/* Returns 0 if labels.csv is missing (unlabeled recording -> skipped). */
static int load_labels(const char *dir, recording_t *r)
{
    char path[1024], line[512];
    snprintf(path, sizeof path, "%s/labels.csv", dir);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    r->n_iv = 0;
    int first = 1;
    while (fgets(line, sizeof line, f)) {
        if (first) { first = 0; continue; } /* header */
        double a, b;
        char lbl[64] = {0};
        if (sscanf(line, "%lf,%lf,%63[^,\r\n]", &a, &b, lbl) != 3) continue;
        char *p = lbl;
        while (isspace((unsigned char)*p)) p++;
        if (!*p) continue;
        if (r->n_iv >= MAX_INTERVALS) die("too many intervals in", path);
        r->iv[r->n_iv++] = (interval_t){a, b, label_from_string(p)};
    }
    fclose(f);
    return 1;
}

static void load_wav(const char *dir, recording_t *r)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/audio.wav", dir);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    unsigned char hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4))
        die("not a RIFF/WAVE file:", path);
    int channels = 0, bits = 0;
    for (;;) {
        unsigned char ch[8];
        if (fread(ch, 1, 8, f) != 8) die("no data chunk in", path);
        uint32_t sz = ch[4] | ch[5] << 8 | ch[6] << 16 | (uint32_t)ch[7] << 24;
        if (!memcmp(ch, "fmt ", 4)) {
            unsigned char fmt[40];
            size_t take = sz < sizeof fmt ? sz : sizeof fmt;
            if (fread(fmt, 1, take, f) != take) die("bad fmt chunk in", path);
            if (sz > take) fseek(f, (long)(sz - take), SEEK_CUR);
            channels = fmt[2] | fmt[3] << 8;
            r->sample_rate = (int)(fmt[4] | fmt[5] << 8 | fmt[6] << 16 | (uint32_t)fmt[7] << 24);
            bits = fmt[14] | fmt[15] << 8;
        } else if (!memcmp(ch, "data", 4)) {
            if (channels != 1 || bits != 16) die("expected mono 16-bit PCM:", path);
            r->n_audio = sz / 2;
            r->audio = xrealloc(NULL, r->n_audio * sizeof(int16_t));
            r->n_audio = fread(r->audio, 2, r->n_audio, f); /* little-endian host */
            break;
        } else {
            fseek(f, (long)(sz + (sz & 1)), SEEK_CUR);
        }
    }
    fclose(f);
    if (r->sample_rate != WAD_AUDIO_RATE_HZ) die("unexpected audio sample rate in", path);
}

static void load_imu(const char *dir, recording_t *r)
{
    char path[1024], line[512];
    snprintf(path, sizeof path, "%s/imu.csv", dir);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open", path);
    size_t cap = 0;
    int first = 1;
    while (fgets(line, sizeof line, f)) {
        if (first) { first = 0; continue; }
        double t;
        long us;
        float ax, ay, az;
        if (sscanf(line, "%lf,%ld,%f,%f,%f", &t, &us, &ax, &ay, &az) != 5) continue;
        if (r->n_imu == cap) {
            cap = cap ? cap * 2 : 1024;
            r->imu_t = xrealloc(r->imu_t, cap * sizeof(double));
            r->ax = xrealloc(r->ax, cap * sizeof(float));
            r->ay = xrealloc(r->ay, cap * sizeof(float));
            r->az = xrealloc(r->az, cap * sizeof(float));
        }
        r->imu_t[r->n_imu] = t;
        r->ax[r->n_imu] = ax; r->ay[r->n_imu] = ay; r->az[r->n_imu] = az;
        r->n_imu++;
    }
    fclose(f);
}

/* ------------------------------------------------------------------------ */
/* Window labelling (port of host/data OverlapLabelRule defaults)           */
/* ------------------------------------------------------------------------ */
/* Returns class id, or -1 if the window must be dropped. */
static int label_window(const recording_t *r, double s, double e)
{
    double ov[LBL_COUNT] = {0}, cov[LBL_COUNT] = {0};
    for (int i = 0; i < r->n_iv; i++) {
        const interval_t *iv = &r->iv[i];
        double o = fmin(e, iv->end) - fmax(s, iv->start);
        if (o <= 0) continue;
        ov[iv->label] += o;
        double c = o / fmax(iv->end - iv->start, 1e-6);
        if (c > cov[iv->label]) cov[iv->label] = c;
    }
    if (ov[LBL_IGNORE] > 0) return -1;
    int best = -1;
    for (int c = 1; c < WAD_NUM_CLASSES; c++)
        if (ov[c] > 0 && (best < 0 || ov[c] > ov[best])) best = c;
    if (best < 0) return 0; /* background */
    if (ov[best] / (e - s) >= 0.4 || cov[best] >= 0.6) return best;
    return -1; /* ambiguous partial overlap */
}

/* ------------------------------------------------------------------------ */
/* Window samples                                                           */
/* ------------------------------------------------------------------------ */
enum { SPLIT_TRAIN = 0, SPLIT_TEST = 1 /* validation */, SPLIT_FINAL = 2 };

typedef struct {
    float pool[WAD_POOL_SIZE];
    float x[WAD_NUM_FEATURES];
    int8_t label, split, client, collector;
    int16_t rec;
    float start_s;
} sample_t;

static sample_t *g_samples;
static size_t g_n, g_cap;
static char g_rec_names[MAX_RECORDINGS][160];
static int g_n_recs;

static void add_window(const recording_t *r, double s, double e, int label,
                       int split, int client, int collector, int rec)
{
    static wad_fx_t fx;
    wad_fx_reset(&fx);
    /* audio: exactly WINDOW_S of samples, zero-padded at the end */
    size_t a0 = (size_t)llround(s * r->sample_rate);
    size_t na = (size_t)llround((e - s) * r->sample_rate);
    int16_t buf[512];
    for (size_t off = 0; off < na; off += 512) {
        size_t m = na - off < 512 ? na - off : 512;
        for (size_t k = 0; k < m; k++) {
            size_t idx = a0 + off + k;
            buf[k] = idx < r->n_audio ? r->audio[idx] : 0;
        }
        wad_fx_push_audio(&fx, buf, (uint32_t)m);
    }
    /* IMU: samples with s <= t <= e (ring keeps the last WAD_IMU_WIN) */
    for (size_t i = 0; i < r->n_imu; i++)
        if (r->imu_t[i] >= s && r->imu_t[i] <= e)
            wad_fx_push_imu(&fx, r->ax[i], r->ay[i], r->az[i]);

    if (g_n == g_cap) {
        g_cap = g_cap ? g_cap * 2 : 4096;
        g_samples = xrealloc(g_samples, g_cap * sizeof(sample_t));
    }
    sample_t *sm = &g_samples[g_n++];
    wad_fx_compute_pool(&fx, sm->pool);
    wad_fx_select(sm->pool, sm->x);
    sm->label = (int8_t)label;
    sm->split = (int8_t)split;
    sm->client = (int8_t)client;
    sm->collector = (int8_t)collector;
    sm->rec = (int16_t)rec;
    sm->start_s = (float)s;
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

/* Load every labelled recording of one collector directory. */
static int g_force_split = -1; /* >= 0: every window of the next collector goes there */

static void load_collector(const char *data_root, const char *name, int client, int collector)
{
    char dir[1024];
    snprintf(dir, sizeof dir, "%s/%s", data_root, name);
    DIR *d = opendir(dir);
    if (!d) die("cannot open collector directory", dir);
    char *names[MAX_RECORDINGS];
    int n = 0;
    struct dirent *de;
    while ((de = readdir(d))) {
        if (de->d_name[0] == '.') continue;
        if (n >= MAX_RECORDINGS) die("too many recordings in", dir);
        names[n++] = strdup(de->d_name);
    }
    closedir(d);
    qsort(names, (size_t)n, sizeof(char *), cmp_str);

    int short_idx = 0;
    for (int i = 0; i < n; i++) {
        char rdir[1200];
        snprintf(rdir, sizeof rdir, "%s/%s", dir, names[i]);
        char wav[1300];
        snprintf(wav, sizeof wav, "%s/audio.wav", rdir);
        recording_t r;
        memset(&r, 0, sizeof r);
        if (!file_exists(wav) || !load_labels(rdir, &r)) { free(names[i]); continue; }
        load_wav(rdir, &r);
        load_imu(rdir, &r);

        if (g_n_recs >= MAX_RECORDINGS) die("too many recordings", NULL);
        int rec = g_n_recs++;
        snprintf(g_rec_names[rec], sizeof g_rec_names[rec], "%s/%s", name, names[i]);

        double total = (double)r.n_audio / r.sample_rate;
        int long_rec = total >= LONG_RECORDING_S;
        /* short recordings: every 4th one (in time order) goes to test */
        int rec_split = (!long_rec && (short_idx++ % 4) == 3) ? SPLIT_TEST : SPLIT_TRAIN;
        double cut = total * (1.0 - TEST_FRACTION);

        for (double s = 0.0; s + WINDOW_S <= total + 1e-9; s += STRIDE_S) {
            double e = s + WINDOW_S;
            int label = label_window(&r, s, e);
            if (label < 0) continue;
            int split = rec_split;
            if (g_force_split >= 0) {
                split = g_force_split;
            } else if (long_rec) {
                if (e <= cut) split = SPLIT_TRAIN;
                else if (s >= cut + WINDOW_S) split = SPLIT_TEST; /* embargo gap */
                else continue;
            }
            add_window(&r, s, e, label, split, client, collector, rec);
        }
        free_recording(&r);
        free(names[i]);
    }
}


/* Load the train / validation windows of one board from an exported
 * wad_dataset_<a|b>.h (same order as when it was exported, so training with
 * the same seed reproduces the original run up to float printing precision). */
static void load_header(const char *dir, int client, int collector)
{
    char path[1024], line[4096];
    snprintf(path, sizeof path, "%s/wad_dataset_%c.h", dir, 'a' + client);
    FILE *f = fopen(path, "r");
    if (!f) die("cannot open", path);
    if (g_n_recs == 0) { snprintf(g_rec_names[0], sizeof g_rec_names[0], "(header)"); g_n_recs = 1; }
    size_t first[2] = {0, 0}, nx[2] = {0, 0}, ny[2] = {0, 0}, declared[2] = {0, 0};
    int features = -1, mode = -1, is_y = 0; /* mode: split being read */
    while (fgets(line, sizeof line, f)) {
        unsigned long v;
        if (sscanf(line, "#define WAD_DATASET_FEATURES %lu", &v) == 1) { features = (int)v; continue; }
        if (sscanf(line, "#define WAD_TRAIN_N %lu", &v) == 1) { declared[0] = v; continue; }
        if (sscanf(line, "#define WAD_TEST_N %lu", &v) == 1) { declared[1] = v; continue; }
        if (strstr(line, "wad_train_x[")) { mode = 0; is_y = 0; continue; }
        if (strstr(line, "wad_test_x[")) { mode = 1; is_y = 0; continue; }
        if (strstr(line, "wad_train_y[")) { mode = 0; is_y = 1; }
        else if (strstr(line, "wad_test_y[")) { mode = 1; is_y = 1; }
        if (mode < 0) continue;
        if (!is_y) {
            const char *p = strchr(line, '{');
            if (!p) { if (strstr(line, "};")) mode = -1; continue; }
            if (features != WAD_NUM_FEATURES)
                die("header was exported with a different feature set:", path);
            if (g_n == g_cap) {
                g_cap = g_cap ? g_cap * 2 : 4096;
                g_samples = xrealloc(g_samples, g_cap * sizeof(sample_t));
            }
            sample_t *sm = &g_samples[g_n];
            memset(sm, 0, sizeof *sm);
            char *end;
            p++;
            for (int k = 0; k < WAD_NUM_FEATURES; k++) {
                sm->x[k] = strtof(p, &end);
                if (end == p) die("cannot parse a feature row in", path);
                p = end;
                while (*p == ',' || *p == 'f' || *p == ' ') p++;
            }
            sm->split = (int8_t)mode;
            sm->client = (int8_t)client;
            sm->collector = (int8_t)collector;
            if (nx[mode] == 0) first[mode] = g_n;
            nx[mode]++;
            g_n++;
        } else {
            const char *p = strchr(line, '{');
            p = p ? p + 1 : line;
            for (;;) {
                while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') p++;
                if (*p == '}' || !*p) break;
                char *end;
                long lab = strtol(p, &end, 10);
                if (end == p) break;
                if (ny[mode] >= nx[mode]) die("more labels than feature rows in", path);
                if (lab < 0 || lab >= WAD_NUM_CLASSES) die("bad label in", path);
                g_samples[first[mode] + ny[mode]++].label = (int8_t)lab;
                p = end;
            }
            if (strstr(line, "};")) mode = -1;
        }
    }
    fclose(f);
    for (int sp = 0; sp < 2; sp++)
        if (nx[sp] != declared[sp] || ny[sp] != declared[sp])
            die("row / label counts do not match WAD_*_N in", path);
}

/* ------------------------------------------------------------------------ */
/* Training / evaluation                                                    */
/* ------------------------------------------------------------------------ */
typedef struct {
    int epochs, rounds, local_epochs;
    float lr, lr_decay;
    uint32_t seed;
} opts_t;

typedef struct { uint32_t cm[WAD_NUM_CLASSES][WAD_NUM_CLASSES]; } confusion_t;

/* indices of samples matching (client mask, split) */
static size_t select_idx(int client_mask, int split, uint32_t *out)
{
    size_t k = 0;
    for (size_t i = 0; i < g_n; i++)
        if ((client_mask >> g_samples[i].client & 1) && g_samples[i].split == split)
            out[k++] = (uint32_t)i;
    return k;
}

static void fit_norm(wad_norm_t *nm, const uint32_t *idx, size_t n)
{
    wad_norm_reset(nm);
    for (size_t i = 0; i < n; i++) wad_norm_update(nm, g_samples[idx[i]].x);
}

static void class_weights(const uint32_t *idx, size_t n, float w[WAD_NUM_CLASSES])
{
    uint32_t counts[WAD_NUM_CLASSES] = {0};
    for (size_t i = 0; i < n; i++) counts[g_samples[idx[i]].label]++;
    wad_class_weights_from_counts(counts, w);
}

/* norms[c] is the normaliser of client c (each board normalises locally). */
static void train_epochs(wad_params_t *p, const wad_norm_t *norms, uint32_t *idx,
                         size_t n, const float cw[WAD_NUM_CLASSES], int epochs,
                         int epoch_offset, const opts_t *o, uint32_t *rng)
{
    wad_train_cfg_t cfg;
    memcpy(cfg.class_w, cw, sizeof cfg.class_w);
    for (int ep = 0; ep < epochs; ep++) {
        cfg.lr = o->lr / (1.0f + o->lr_decay * (float)(ep + epoch_offset));
        for (size_t i = n; i > 1; i--) { /* Fisher-Yates shuffle */
            size_t j = wad_rand(rng) % i;
            uint32_t t = idx[i - 1]; idx[i - 1] = idx[j]; idx[j] = t;
        }
        for (size_t i = 0; i < n; i++) {
            const sample_t *s = &g_samples[idx[i]];
            float xn[WAD_NUM_FEATURES];
            wad_norm_apply(&norms[(int)s->client], s->x, xn);
            wad_train_step(p, &cfg, xn, s->label);
        }
    }
}

static void evaluate(const wad_params_t *p, const wad_norm_t *norm, const uint32_t *idx,
                     size_t n, confusion_t *cm)
{
    memset(cm, 0, sizeof *cm);
    for (size_t i = 0; i < n; i++) {
        const sample_t *s = &g_samples[idx[i]];
        float xn[WAD_NUM_FEATURES];
        wad_norm_apply(norm, s->x, xn);
        cm->cm[(int)s->label][wad_predict(p, xn, NULL)]++;
    }
}

static void metrics(const confusion_t *cm, double *acc, double *macro_f1)
{
    uint32_t tot = 0, ok = 0;
    double f1sum = 0;
    int ncls = 0;
    for (int c = 0; c < WAD_NUM_CLASSES; c++) {
        uint32_t tp = cm->cm[c][c], row = 0, col = 0;
        for (int k = 0; k < WAD_NUM_CLASSES; k++) { row += cm->cm[c][k]; col += cm->cm[k][c]; }
        tot += row;
        ok += tp;
        if (row == 0) continue; /* class absent from this test set */
        double prec = col ? (double)tp / col : 0, rec = (double)tp / row;
        f1sum += (prec + rec) > 0 ? 2 * prec * rec / (prec + rec) : 0;
        ncls++;
    }
    *acc = tot ? (double)ok / tot : 0;
    *macro_f1 = ncls ? f1sum / ncls : 0;
}

static void print_cm(const char *title, const confusion_t *cm)
{
    double acc, f1;
    metrics(cm, &acc, &f1);
    printf("  %s  (acc %.3f, macro-F1 %.3f)\n", title, acc, f1);
    printf("    %-11s", "true\\pred");
    for (int c = 0; c < WAD_NUM_CLASSES; c++) printf("%11s", CLASS_NAMES[c]);
    printf("\n");
    for (int r = 0; r < WAD_NUM_CLASSES; r++) {
        printf("    %-11s", CLASS_NAMES[r]);
        for (int c = 0; c < WAD_NUM_CLASSES; c++) printf("%11u", cm->cm[r][c]);
        printf("\n");
    }
}

/* ------------------------------------------------------------------------ */
/* Exports                                                                  */
/* ------------------------------------------------------------------------ */
static void dump_csv(const char *path, char **collector_names)
{
    FILE *f = fopen(path, "w");
    if (!f) die("cannot write", path);
    fprintf(f, "collector,recording,client,split,start_s,label");
    for (int k = 0; k < WAD_POOL_SIZE; k++) fprintf(f, ",%s", wad_feature_names[k]);
    fprintf(f, "\n");
    for (size_t i = 0; i < g_n; i++) {
        const sample_t *s = &g_samples[i];
        fprintf(f, "%s,%s,%c,%s,%.2f,%s", collector_names[(int)s->collector],
                g_rec_names[s->rec], 'A' + s->client,
                s->split == SPLIT_TRAIN ? "train" : s->split == SPLIT_TEST ? "test" : "final",
                (double)s->start_s, CLASS_NAMES[(int)s->label]);
        for (int k = 0; k < WAD_POOL_SIZE; k++) fprintf(f, ",%.6g", (double)s->pool[k]);
        fprintf(f, "\n");
    }
    fclose(f);
    printf("Wrote %zu windows x %d pool features to %s\n", g_n, WAD_POOL_SIZE, path);
}

/* Per-board feature header the Arduino sketch can #include to train on. */
static void export_header(const char *dir, int client, const char *desc)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/wad_dataset_%c.h", dir, 'a' + client);
    FILE *f = fopen(path, "w");
    if (!f) die("cannot write", path);
    size_t n[3] = {0, 0, 0};
    for (size_t i = 0; i < g_n; i++)
        if (g_samples[i].client == client) n[(int)g_samples[i].split]++;
    fprintf(f, "/* Auto-generated by host_test/sim_train --export. Do not edit.\n"
               " * Board %c: %s\n * Features:", 'A' + client, desc);
    for (int k = 0; k < WAD_NUM_FEATURES; k++)
        fprintf(f, " %s", wad_feature_names[wad_selected_features[k]]);
    fprintf(f, "\n */\n#pragma once\n#include <stdint.h>\n\n");
    fprintf(f, "#define WAD_DATASET_FEATURES %d\n", WAD_NUM_FEATURES);
    const char *split_name[2] = {"TRAIN", "TEST"};
    const char *lower[2] = {"train", "test"};
    for (int sp = 0; sp < 2; sp++) {
        fprintf(f, "#define WAD_%s_N %zu\n", split_name[sp], n[sp]);
        fprintf(f, "static const float wad_%s_x[%zu][%d] = {\n", lower[sp], n[sp] ? n[sp] : 1,
                WAD_NUM_FEATURES);
        for (size_t i = 0; i < g_n; i++) {
            const sample_t *s = &g_samples[i];
            if (s->client != client || s->split != sp) continue;
            fprintf(f, "  {");
            for (int k = 0; k < WAD_NUM_FEATURES; k++) fprintf(f, "%s%#.7gf", k ? ", " : "", (double)s->x[k]); /* # keeps the "." so 0 -> 0.000000f */
            fprintf(f, "},\n");
        }
        fprintf(f, "};\nstatic const uint8_t wad_%s_y[%zu] = {", lower[sp], n[sp] ? n[sp] : 1);
        size_t col = 0;
        for (size_t i = 0; i < g_n; i++) {
            const sample_t *s = &g_samples[i];
            if (s->client != client || s->split != sp) continue;
            fprintf(f, "%s%d,", (col++ % 40) ? "" : "\n  ", s->label);
        }
        fprintf(f, "\n};\n\n");
    }
    fclose(f);
    printf("Wrote %s (%zu train / %zu test windows, %.1f KB flash)\n", path, n[0], n[1],
           (double)(n[0] + n[1]) * (WAD_NUM_FEATURES * 4 + 1) / 1024.0);
}


/* Board A's final test set: compiled into the sketch for `eval test` only. */
static void export_final_header(const char *dir, const char *desc)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/wad_final_a.h", dir);
    size_t n = 0;
    for (size_t i = 0; i < g_n; i++) n += g_samples[i].split == SPLIT_FINAL;
    if (!n) die("no final-test windows to export", NULL);
    FILE *f = fopen(path, "w");
    if (!f) die("cannot write", path);
    fprintf(f, "/* Auto-generated by host_test/sim_train --export-final. Do not edit.\n"
               " * Final test set of board A: %s\n"
               " * Recordings never used for training or tuning: score them once, at the end.\n"
               " * Features:", desc);
    for (int k = 0; k < WAD_NUM_FEATURES; k++)
        fprintf(f, " %s", wad_feature_names[wad_selected_features[k]]);
    fprintf(f, "\n */\n#pragma once\n#include <stdint.h>\n\n");
    fprintf(f, "#define WAD_FINAL_FEATURES %d\n#define WAD_FINAL_N %zu\n", WAD_NUM_FEATURES, n);
    fprintf(f, "static const float wad_final_x[%zu][%d] = {\n", n, WAD_NUM_FEATURES);
    for (size_t i = 0; i < g_n; i++) {
        const sample_t *s = &g_samples[i];
        if (s->split != SPLIT_FINAL) continue;
        fprintf(f, "  {");
        for (int k = 0; k < WAD_NUM_FEATURES; k++) fprintf(f, "%s%#.7gf", k ? ", " : "", (double)s->x[k]);
        fprintf(f, "},\n");
    }
    fprintf(f, "};\nstatic const uint8_t wad_final_y[%zu] = {", n);
    size_t col = 0;
    for (size_t i = 0; i < g_n; i++) {
        const sample_t *s = &g_samples[i];
        if (s->split != SPLIT_FINAL) continue;
        fprintf(f, "%s%d,", (col++ % 40) ? "" : "\n  ", s->label);
    }
    fprintf(f, "\n};\n");
    fclose(f);
    printf("Wrote %s (%zu final-test windows, %.1f KB flash)\n", path, n,
           (double)n * (WAD_NUM_FEATURES * 4 + 1) / 1024.0);
}

/* ------------------------------------------------------------------------ */
/* main                                                                     */
/* ------------------------------------------------------------------------ */
static void usage(void)
{
    printf("usage: sim_train [options]\n"
           "  --data DIR          dataset root (default ../Data)\n"
           "  --a LIST            collectors on board A (default dataset_peng,dataset_diego)\n"
           "  --b LIST            collectors on board B (default dataset_martijn,dataset_alberto)\n"
           "  --epochs N          local / centralised epochs (default 40)\n"
           "  --rounds N          FedAvg rounds (default 20)\n"
           "  --local-epochs N    epochs per FedAvg round (default 2)\n"
           "  --lr X              initial learning rate (default 0.02)\n"
           "  --seed N            PRNG seed (default 1)\n"
           "  --dump FILE.csv     write all pool features per window\n"
           "  --export DIR        write wad_dataset_a.h / wad_dataset_b.h\n"
           "  --headers DIR       take train/validation windows from DIR/wad_dataset_{a,b}.h\n"
           "                      instead of recordings (no --a/--b/--dump/--export)\n"
           "  --final LIST        collectors under --data that form board A's final test set\n"
           "  --export-final DIR  write DIR/wad_final_a.h from the --final windows\n"
           "  --quiet             only print the summary table\n");
}

int main(int argc, char **argv)
{
    const char *data_root = "../Data";
    char list_a[512] = "dataset_peng,dataset_diego";
    char list_b[512] = "dataset_martijn,dataset_alberto";
    const char *dump = NULL, *export_dir = NULL;
    const char *headers_dir = NULL, *export_final_dir = NULL;
    char list_final[512] = "";
    int quiet = 0;
    opts_t o = {.epochs = 40, .rounds = 20, .local_epochs = 2, .lr = 0.02f,
                .lr_decay = 0.05f, .seed = 1};

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define ARG(name) (!strcmp(a, name) && v && (i++, 1))
        if (ARG("--data")) data_root = v;
        else if (ARG("--a")) snprintf(list_a, sizeof list_a, "%s", v);
        else if (ARG("--b")) snprintf(list_b, sizeof list_b, "%s", v);
        else if (ARG("--epochs")) o.epochs = atoi(v);
        else if (ARG("--rounds")) o.rounds = atoi(v);
        else if (ARG("--local-epochs")) o.local_epochs = atoi(v);
        else if (ARG("--lr")) o.lr = (float)atof(v);
        else if (ARG("--seed")) o.seed = (uint32_t)atoi(v);
        else if (ARG("--dump")) dump = v;
        else if (ARG("--export")) export_dir = v;
        else if (ARG("--headers")) headers_dir = v;
        else if (ARG("--final")) snprintf(list_final, sizeof list_final, "%s", v);
        else if (ARG("--export-final")) export_final_dir = v;
        else if (!strcmp(a, "--quiet")) quiet = 1;
        else { usage(); return strcmp(a, "--help") ? 1 : 0; }
#undef ARG
    }

    /* ---- load data -------------------------------------------------- */
    char *collector_names[MAX_COLLECTORS];
    int n_coll = 0;
    char *lists[2] = {list_a, list_b};
    clock_t t0 = clock();
    if (headers_dir) {
        if (dump || export_dir) die("--dump / --export need the recordings, not --headers", NULL);
        for (int c = 0; c < 2; c++) {
            snprintf(lists[c], 512, "%s/wad_dataset_%c.h", headers_dir, 'a' + c);
            collector_names[n_coll] = strdup(lists[c]);
            load_header(headers_dir, c, n_coll);
            n_coll++;
        }
    } else {
        for (int c = 0; c < 2; c++) {
            char tmp[512];
            snprintf(tmp, sizeof tmp, "%s", lists[c]);
            for (char *tok = strtok(tmp, ","); tok; tok = strtok(NULL, ",")) {
                if (n_coll >= MAX_COLLECTORS) die("too many collectors", NULL);
                collector_names[n_coll] = strdup(tok);
                load_collector(data_root, tok, c, n_coll);
                n_coll++;
            }
        }
    }
    if (list_final[0]) { /* board A's window, never trained or tuned on */
        char tmp[512];
        snprintf(tmp, sizeof tmp, "%s", list_final);
        g_force_split = SPLIT_FINAL;
        for (char *tok = strtok(tmp, ","); tok; tok = strtok(NULL, ",")) {
            if (n_coll >= MAX_COLLECTORS) die("too many collectors", NULL);
            collector_names[n_coll] = strdup(tok);
            load_collector(data_root, tok, 0, n_coll);
            n_coll++;
        }
        g_force_split = -1;
    }
    if (export_final_dir && !list_final[0]) die("--export-final needs --final", NULL);
    double t_load = (double)(clock() - t0) / CLOCKS_PER_SEC;

    printf("Model: %d features [", WAD_NUM_FEATURES);
    for (int k = 0; k < WAD_NUM_FEATURES; k++)
        printf("%s%s", k ? ", " : "", wad_feature_names[wad_selected_features[k]]);
    printf("] -> %d hidden -> %d classes = %d params (%zu bytes to exchange per FedAvg round)\n",
           WAD_HIDDEN, WAD_NUM_CLASSES, WAD_NUM_PARAMS, sizeof(wad_params_t));
    printf("Extractor state: %zu bytes RAM | loaded %d recordings, %zu windows in %.1fs\n\n",
           sizeof(wad_fx_t), g_n_recs, g_n, t_load);

    printf("%-6s %-34s %6s %6s %6s   background/open/close/knock (train | final)\n", "board",
           "collectors", "train", "val", "final");
    for (int c = 0; c < 2; c++) {
        uint32_t cnt[3] = {0, 0, 0}, per[WAD_NUM_CLASSES] = {0}, perf[WAD_NUM_CLASSES] = {0};
        for (size_t i = 0; i < g_n; i++)
            if (g_samples[i].client == c) {
                cnt[(int)g_samples[i].split]++;
                if (g_samples[i].split == SPLIT_TRAIN) per[(int)g_samples[i].label]++;
                if (g_samples[i].split == SPLIT_FINAL) perf[(int)g_samples[i].label]++;
            }
        printf("%-6c %-34s %6u %6u %6u   %u/%u/%u/%u", 'A' + c, lists[c], cnt[0], cnt[1], cnt[2],
               per[0], per[1], per[2], per[3]);
        if (cnt[2]) printf(" | %u/%u/%u/%u", perf[0], perf[1], perf[2], perf[3]);
        printf("\n");
    }
    if (list_final[0]) printf("final test set (board A): %s\n", list_final);
    printf("\n");

    if (dump) dump_csv(dump, collector_names);
    if (export_dir) {
        export_header(export_dir, 0, list_a);
        export_header(export_dir, 1, list_b);
    }
    if (export_final_dir) export_final_header(export_final_dir, list_final);

    /* ---- per-board train/test index sets and local normalisers ------- */
    uint32_t *tr[2], *te[2], *pooled = xrealloc(NULL, g_n * sizeof(uint32_t));
    size_t ntr[2], nte[2];
    wad_norm_t norm[2];
    float cw[2][WAD_NUM_CLASSES];
    for (int c = 0; c < 2; c++) {
        tr[c] = xrealloc(NULL, g_n * sizeof(uint32_t));
        te[c] = xrealloc(NULL, g_n * sizeof(uint32_t));
        ntr[c] = select_idx(1 << c, SPLIT_TRAIN, tr[c]);
        nte[c] = select_idx(1 << c, SPLIT_TEST, te[c]);
        if (!ntr[c] || !nte[c]) die("a board has no train or test windows", NULL);
        fit_norm(&norm[c], tr[c], ntr[c]);
        class_weights(tr[c], ntr[c], cw[c]);
    }

    enum { LOCAL_A, LOCAL_B, FEDAVG, CENTRAL, N_EXP };
    const char *exp_names[N_EXP] = {"local A only", "local B only", "FedAvg A+B", "centralised A+B"};
    wad_params_t model[N_EXP];
    uint32_t rng = o.seed * 2654435761u + 1u;

    /* local-only boards */
    for (int c = 0; c < 2; c++) {
        wad_params_init(&model[c], o.seed);
        clock_t ts = clock();
        train_epochs(&model[c], norm, tr[c], ntr[c], cw[c], o.epochs, 0, &o, &rng);
        if (!quiet)
            printf("local %c: %d epochs x %zu windows in %.3fs (%.2f us/step on PC)\n", 'A' + c,
                   o.epochs, ntr[c], (double)(clock() - ts) / CLOCKS_PER_SEC,
                   1e6 * (double)(clock() - ts) / CLOCKS_PER_SEC / ((double)o.epochs * ntr[c]));
    }

    /* FedAvg: same init, each round both boards train locally from the
     * global model, then exchange weights and average by sample count. */
    {
        wad_params_t global, local[2];
        wad_params_init(&global, o.seed);
        for (int r = 0; r < o.rounds; r++) {
            for (int c = 0; c < 2; c++) {
                local[c] = global;
                train_epochs(&local[c], norm, tr[c], ntr[c], cw[c], o.local_epochs,
                             r * o.local_epochs, &o, &rng);
            }
            /* on hardware: A sends local[0] to B, B sends local[1] to A,
             * and both run the same merge -> identical global model */
            global = local[0];
            wad_fedavg_merge(&global, (uint32_t)ntr[0], &local[1], (uint32_t)ntr[1]);
            if (!quiet) {
                confusion_t ca, cb;
                double aa, fa, ab, fb;
                evaluate(&global, &norm[0], te[0], nte[0], &ca);
                evaluate(&global, &norm[1], te[1], nte[1], &cb);
                metrics(&ca, &aa, &fa);
                metrics(&cb, &ab, &fb);
                printf("FedAvg round %2d: validation macro-F1  A %.3f  B %.3f\n", r + 1, fa, fb);
            }
        }
        model[FEDAVG] = global;
    }

    /* centralised upper bound: pooled data, still per-board normalisation */
    {
        size_t np = 0;
        for (int c = 0; c < 2; c++) {
            memcpy(pooled + np, tr[c], ntr[c] * sizeof(uint32_t));
            np += ntr[c];
        }
        float cwp[WAD_NUM_CLASSES];
        class_weights(pooled, np, cwp);
        wad_params_init(&model[CENTRAL], o.seed);
        train_epochs(&model[CENTRAL], norm, pooled, np, cwp, o.epochs, 0, &o, &rng);
    }

    /* ---- report ------------------------------------------------------ */
    if (!quiet) {
        printf("\n=== Confusion matrices (validation windows) ===\n");
        for (int e = 0; e < N_EXP; e++) {
            printf("[%s]\n", exp_names[e]);
            for (int c = 0; c < 2; c++) {
                confusion_t cm;
                char title[64];
                evaluate(&model[e], &norm[c], te[c], nte[c], &cm);
                snprintf(title, sizeof title, "validation on board %c", 'A' + c);
                print_cm(title, &cm);
            }
        }
    }

    printf("\n=== Summary (seed %u): validation accuracy / macro-F1 per board ===\n", o.seed);
    printf("%-18s %16s %16s\n", "model", "board A", "board B");
    for (int e = 0; e < N_EXP; e++) {
        printf("%-18s", exp_names[e]);
        for (int c = 0; c < 2; c++) {
            confusion_t cm;
            double acc, f1;
            evaluate(&model[e], &norm[c], te[c], nte[c], &cm);
            metrics(&cm, &acc, &f1);
            printf("      %.3f/%.3f", acc, f1);
        }
        printf("\n");
    }

    /* ---- final test: board A's window, scored once ------------------- */
    uint32_t *fi = xrealloc(NULL, g_n * sizeof(uint32_t));
    size_t nfi = select_idx(1 << 0, SPLIT_FINAL, fi);
    if (nfi) {
        if (!quiet) {
            printf("\n=== Confusion matrices (final test, board A window, %zu windows) ===\n", nfi);
            for (int e = 0; e < N_EXP; e++) {
                confusion_t cm;
                evaluate(&model[e], &norm[0], fi, nfi, &cm);
                print_cm(exp_names[e], &cm);
            }
        }
        printf("\n=== FINAL TEST (seed %u, board A window, %zu windows): accuracy / macro-F1 ===\n",
               o.seed, nfi);
        for (int e = 0; e < N_EXP; e++) {
            confusion_t cm;
            double acc, f1;
            evaluate(&model[e], &norm[0], fi, nfi, &cm);
            metrics(&cm, &acc, &f1);
            printf("%-18s      %.3f/%.3f\n", exp_names[e], acc, f1);
        }
    }
    return 0;
}
