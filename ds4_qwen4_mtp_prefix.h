/* Causal stopping rule for the experimental Qwen4 MTP verifier.
 * Index 0 is the mandatory target row. Rows 1,2 are optional drafts.
 * This module has no model, device, timer or persistent global state. */
#ifndef DS4_QWEN4_MTP_PREFIX_H
#define DS4_QWEN4_MTP_PREFIX_H
#include <math.h>
#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef enum { Q4_PREFIX_OFF, Q4_PREFIX_BETA, Q4_PREFIX_LOGISTIC, Q4_PREFIX_GUARDED,
               Q4_PREFIX_COLLECT0, Q4_PREFIX_COLLECT1, Q4_PREFIX_COLLECT2,
               Q4_PREFIX_FIT, Q4_PREFIX_TAIL } q4_prefix_mode;

static inline bool q4_prefix_needs_confidence(q4_prefix_mode mode) {
    return mode >= Q4_PREFIX_COLLECT0;
}

static inline q4_prefix_mode q4_prefix_parse(const char *v) {
    if (v && !strcmp(v, "beta")) return Q4_PREFIX_BETA;
    if (v && !strcmp(v, "logistic")) return Q4_PREFIX_LOGISTIC;
    if (v && !strcmp(v, "guarded")) return Q4_PREFIX_GUARDED;
    if (v && !strcmp(v, "collect0")) return Q4_PREFIX_COLLECT0;
    if (v && !strcmp(v, "collect1")) return Q4_PREFIX_COLLECT1;
    if (v && !strcmp(v, "collect2")) return Q4_PREFIX_COLLECT2;
    if (v && !strcmp(v, "fit")) return Q4_PREFIX_FIT;
    if (v && !strcmp(v, "tail")) return Q4_PREFIX_TAIL;
    return Q4_PREFIX_OFF;
}

typedef struct {
    double hits, trials, recent, w[5];
} q4_prefix_accept;

typedef struct {
    double ms, h2d, file, wait;
    double variance;
    unsigned samples, last;
} q4_prefix_cost;

typedef struct {
    q4_prefix_accept model[2];
    q4_prefix_cost cost[3];
    unsigned cycles, last_anchor;
} q4_prefix_state;

typedef struct {
    double h2d[3], file[3], overlap[3]; /* marginal bytes and expected last-route overlap */
    double x[2][5], q[2], threshold[2], ms[3];
    double prob, gap, target_ms;
    int token, draft;
    unsigned age, limit, chosen;
    bool probe, observed_first, first_matched;
} q4_prefix_trial;

static inline double q4_prefix_clip(double x, double lo, double hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

/* Offline calibration. Width costs are whole-cycle milliseconds, including
 * overlap, rollback and preparation of the NEXT draft. The last row is a
 * separate, independently timed target-only reference. */
typedef struct {
    double margin;
    double accept[2][9], cost[6][7];
    double copy_ref[3], file_ref[3];
    bool hardware;
} q4_prefix_fit;

static inline bool q4_prefix_read(const char *path, q4_prefix_fit *fit) {
    FILE *f = path && *path ? fopen(path, "r") : NULL;
    if (!f) return false;
    q4_prefix_fit tmp = {0};
    char magic[8] = {0};
    bool ok = fscanf(f, "%7s %lf", magic, &tmp.margin) == 2 && tmp.margin >= 0 && tmp.margin <= 1;
    tmp.hardware = !strcmp(magic, "Q4FIT2");
    ok = ok && (tmp.hardware || !strcmp(magic, "Q4FIT1"));
    for (unsigned i = 0; ok && i < (tmp.hardware ? 8u : 6u); ++i) {
        double *p = i < 2 ? tmp.accept[i] : tmp.cost[i-2];
        for (unsigned j = 0; ok && j < (i < 2 ? 9u : 7u); ++j)
            ok = fscanf(f, "%lf", &p[j]) == 1 && isfinite(p[j]) && fabs(p[j]) <= 1e6;
    }
    for (unsigned i = 0; ok && tmp.hardware && i < 3; ++i) {
        ok = fscanf(f, "%lf %lf", &tmp.copy_ref[i], &tmp.file_ref[i]) == 2 &&
             isfinite(tmp.copy_ref[i]) && isfinite(tmp.file_ref[i]) &&
             tmp.copy_ref[i] > 0 && tmp.file_ref[i] >= 0;
    }
    char extra;
    ok = ok && fscanf(f, " %c", &extra) == EOF && !ferror(f);
    fclose(f);
    if (ok) *fit = tmp;
    return ok;
}

static inline double q4_prefix_dot(const double *x, const double *w, unsigned n) {
    double y = 0;
    for (unsigned j = 0; j < n; ++j) y += x[j] * w[j];
    return y;
}

static inline unsigned q4_prefix_fitted(const q4_prefix_fit *fit, bool tool, q4_prefix_trial *t) {
    double h = 0, f = 0;
    for (unsigned k = 0; k <= t->limit; ++k) {
        h += t->h2d[k] / 1e9;
        f += t->file[k] / 1e9;
        const double x[] = {1, tool, h, f, t->overlap[k]/320, t->age/32.0, t->prob};
        t->ms[k] = q4_prefix_dot(x, fit->cost[k], 7);
        if (!k) {
            t->target_ms = q4_prefix_dot(x, fit->cost[3], 7);
            continue;
        }
        const double a[] = {1, t->prob, fmin(10, t->gap)/10, tool, t->age/32.0,
                            t->overlap[k]/320, t->h2d[k]/1e9, t->file[k]/1e9, t->x[k-1][1]};
        const double z = q4_prefix_dot(a, fit->accept[k-1], 9);
        t->q[k-1] = 1 / (1 + exp(-q4_prefix_clip(z, -12, 12)));
    }
    /* A skip with refresh can cost more than an ordinary forward. Require
     * the first proposal to beat both references. Never bypass a failed row. */
    if (!(t->target_ms > 0) || !(t->ms[0] > 0)) return t->chosen = 0;
    const double base = fmin(t->target_ms, t->ms[0]);
    double n = 1, survival = 1, prev = base;
    for (unsigned i = 0; i < t->limit; ++i) {
        const double next = t->ms[i+1];
        if (!(next > 0)) return t->chosen = i;
        t->threshold[i] = ((1 + fit->margin) * next - prev) * n / (prev * survival);
        if (!(t->q[i] > t->threshold[i])) return t->chosen = i;
        survival *= t->q[i];
        n += survival;
        prev = next;
    }
    return t->chosen = t->limit;
}

/* An exposed cost correction from observed cycles. Learn after a completed
 * verification, so the current choice never sees its own service time. */
typedef struct {
    double copy_ratio, file_ratio, residual_ms;
    unsigned samples, copy_samples, file_samples;
} q4_prefix_feedback;

static inline double q4_prefix_scale(double observed, unsigned count, double reference) {
    if (!count || !(reference > 0)) return 1;
    const double weight = (double)count / (count + 16.0);
    return 1 + weight * (q4_prefix_clip(observed/reference, 0.25, 4) - 1);
}

static inline void q4_prefix_feedback_update(q4_prefix_feedback *f, double ms, double estimate,
                                             double predicted_copy, double predicted_file,
                                             double actual_copy, double actual_file) {
    if (!isfinite(ms) || !isfinite(estimate) || !(ms > 0) || !(estimate > 0)) return;
    const double a = 0.125;
    const double error = q4_prefix_clip(ms-estimate, -estimate/2, estimate/2);
    f->residual_ms += (f->samples ? a : 1) * (error-f->residual_ms);
    if (f->samples < 256) f->samples++;
    if (predicted_copy > 0) {
        const double ratio = q4_prefix_clip(actual_copy/predicted_copy, 0, 4);
        f->copy_ratio += (f->copy_samples ? a : 1) * (ratio-f->copy_ratio);
        if (f->copy_samples < 256) f->copy_samples++;
    }
    if (predicted_file > 0) {
        const double ratio = q4_prefix_clip(actual_file/predicted_file, 0, 4);
        f->file_ratio += (f->file_samples ? a : 1) * (ratio-f->file_ratio);
        if (f->file_samples < 256) f->file_samples++;
    }
}

static inline double q4_prefix_hw_latency(const q4_prefix_fit *fit, unsigned k,
        const q4_prefix_feedback *f, double x[7]) {
    const unsigned width = k > 2 ? 0 : k;
    x[2] *= q4_prefix_scale(f->copy_ratio, f->copy_samples, fit->copy_ref[width]);
    x[3] *= q4_prefix_scale(f->file_ratio, f->file_samples, fit->file_ref[width]);
    const double model_ms = q4_prefix_dot(x, fit->cost[k], 7);
    return model_ms + f->residual_ms * f->samples / (f->samples + 32.0);
}

static inline unsigned q4_prefix_hardware(const q4_prefix_fit *fit, const q4_prefix_feedback f[3],
                                           bool tool, q4_prefix_trial *t) {
    double h = 0, disk = 0, a_ms[3] = {0};
    for (unsigned k = 0; k <= t->limit; ++k) {
        h += t->h2d[k] / 1e9;
        disk += t->file[k] / 1e9;
        double x[] = {1, tool, h, disk, t->overlap[k]/320, t->age/32.0, t->prob};
        t->ms[k] = q4_prefix_hw_latency(fit, k, &f[k], x);
        /* Actual ordinary cycles after acceptance have their own fitted
         * cost. Their forecast uses bytes incremental to earlier rows. */
        double ordinary[] = {1, tool, t->h2d[k]/1e9, t->file[k]/1e9,
                             t->overlap[k]/320, t->age/32.0, t->prob};
        a_ms[k] = q4_prefix_hw_latency(fit, 3+k, &f[0], ordinary);
        if (k) {
            const double a[] = {1, t->prob, fmin(10, t->gap)/10, tool, t->age/32.0,
                    t->overlap[k]/320, t->h2d[k]/1e9, t->file[k]/1e9, t->x[k-1][1]};
            const double z = q4_prefix_dot(a, fit->accept[k-1], 9);
            t->q[k-1] = 1 / (1 + exp(-q4_prefix_clip(z, -12, 12)));
        }
    }
    t->target_ms = a_ms[0];
    double prev = fmin(t->target_ms, t->ms[0]), survival = 1;
    if (!(prev > 0)) return t->chosen = 0;
    for (unsigned i = 0; i < t->limit; ++i) {
        if (!(a_ms[i+1] > 0) || !(t->ms[i+1] > 0)) return t->chosen = i;
        t->threshold[i] = ((1 + fit->margin)*t->ms[i+1] - prev) / (survival*a_ms[i+1]);
        if (!(t->q[i] > t->threshold[i])) return t->chosen = i;
        survival *= t->q[i];
        prev = (1 + fit->margin)*t->ms[i+1];
    }
    return t->chosen = t->limit;
}

/* Learned wall time for this width already includes NextN, missed drafts
 * and rollback. Correct around its own average predicted working set.
 * Do not add transfer time to measured wall time a second time. */
static inline double q4_prefix_predict_ms(const q4_prefix_cost *c, double h2d, double file) {
    if (!c->samples) return 0;
    const double wait = fmin(c->ms, c->wait);
    const double dma_ratio = c->h2d > 0 ? h2d / c->h2d : 1;
    const double read_ratio = c->file > 0 ? file / c->file : 1;
    const double change = (c->ms - wait) * (dma_ratio - 1) + wait * (read_ratio - 1);
    /* Shrink the correction since some compute and DMA overlap. */
    return c->ms + 0.5 * q4_prefix_clip(change, -c->ms, c->ms);
}

static inline double q4_prefix_probability(const q4_prefix_accept *m, q4_prefix_mode mode,
                                            const double *x) {
    const double beta = (1 + m->hits) / (2 + m->trials);
    if (mode != Q4_PREFIX_LOGISTIC) return beta;
    double z = log(beta / (1 - beta));
    for (unsigned j = 0; j < 5; ++j) z += m->w[j] * x[j];
    return 1.0 / (1.0 + exp(-q4_prefix_clip(z, -12, 12)));
}

/* Compare expected time per committed token. Stop at the first unprofitable
 * extension, even if a later row happens to have a lower marginal cost. */
static inline unsigned q4_prefix_stop(q4_prefix_trial *t, double margin) {
    double n = 1, survival = 1;
    for (unsigned i = 0; i < t->limit; ++i) {
        if (survival <= 0 || !(t->ms[i] > 0)) return i;
        t->threshold[i] = ((1 + margin) * t->ms[i+1] - t->ms[i]) * n / (t->ms[i] * survival);
        if (!(t->q[i] > t->threshold[i])) return i;
        survival *= t->q[i];
        n += survival;
    }
    return t->limit;
}

static inline unsigned q4_prefix_choose(const q4_prefix_state *s, q4_prefix_mode mode,
                                        q4_prefix_trial *t, double margin) {
    double h2d = 0, file = 0;
    for (unsigned i = 0; i <= t->limit; ++i) {
        h2d += t->h2d[i];
        file += t->file[i];
        t->ms[i] = q4_prefix_predict_ms(&s->cost[i], h2d, file);
        if (!i) continue;
        const q4_prefix_accept *m = &s->model[i-1];
        double *x = t->x[i-1];
        x[0] = 1;
        x[1] = m->trials ? 2 * m->recent - 1 : 0;
        x[2] = t->overlap[i] / 320.0;
        x[3] = h2d ? t->h2d[i] / h2d : 0;
        x[4] = t->h2d[i] ? t->file[i] / t->h2d[i] : 0;
        t->q[i-1] = q4_prefix_probability(m, mode, x);
    }
    if (mode >= Q4_PREFIX_COLLECT0) {
        const unsigned k = mode - Q4_PREFIX_COLLECT0;
        return t->chosen = k < t->limit ? k : t->limit;
    }
    if (mode == Q4_PREFIX_GUARDED) {
        /* Start with the one-draft verifier. Sample alternatives only when
         * the acceptance history makes them plausible. The first cold
         * observations at different widths are not a paired experiment. */
        if (!t->limit) return t->chosen = 0;
        if (s->cost[1].samples < 6) return t->chosen = 1;
        const bool shorter = t->q[0] < 0.70;
        const bool longer = t->limit == 2 && t->q[0] > 0.80;
        const unsigned alt = shorter ? 0 : 2;
        if (!shorter && !longer) return t->chosen = 1;
        if (s->last_anchor + 3 <= s->cycles) {
            t->probe = true;
            return t->chosen = 1;
        }
        const q4_prefix_cost *other = &s->cost[alt];
        if (other->samples < 3 || s->cycles - other->last >= 24) {
            t->probe = true;
            return t->chosen = alt;
        }
        /* Require evidence against the one-draft reference. Penalize the
         * alternative by one estimated standard error (EWMA, capped n).
         * This is a conservative heuristic, not a confidence guarantee. */
        t->ms[alt] += sqrt(fmax(0, other->variance) / fmin(8.0, other->samples));
        if (shorter) {
            t->threshold[0] = t->ms[1] / ((1 + margin) * t->ms[0]) - 1;
            return t->chosen = t->q[0] < t->threshold[0] ? 0 : 1;
        }
        t->threshold[1] = ((1 + margin) * t->ms[2] - t->ms[1]) *
                          (1 + t->q[0]) / (t->ms[1] * t->q[0]);
        return t->chosen = t->q[1] > t->threshold[1] ? 2 : 1;
    }
    /* Interleave three observations per legal width. Occasional fresh
     * measurements bound the time a previously losing width stays stale. */
    for (unsigned k = 0; k <= t->limit; ++k) {
        const unsigned i = (s->cycles + k) % (t->limit + 1);
        if (s->cost[i].samples < 3) {
            t->probe = true;
            return t->chosen = i;
        }
    }
    if (s->cycles && !(s->cycles % 32)) {
        t->probe = true;
        return t->chosen = (s->cycles / 32) % (t->limit + 1);
    }
    return t->chosen = q4_prefix_stop(t, margin);
}

static inline void q4_prefix_learn(q4_prefix_state *s, q4_prefix_mode mode,
                                   const q4_prefix_trial *t, unsigned confirmed,
                                   double ms, double wait_ms) {
    if (!confirmed || confirmed > t->chosen + 1 || !(ms > 0) || !isfinite(ms)) return;
    q4_prefix_cost *c = &s->cost[t->chosen];
    const double a = c->samples < 7 ? 1.0 / (1 + c->samples) : 0.125;
    double h2d = 0, file = 0;
    for (unsigned r = 0; r <= t->chosen; ++r) {
        h2d += t->h2d[r];
        file += t->file[r];
    }
    const double residual = ms - c->ms;
    c->variance = (1 - a) * (c->variance + a * residual * residual);
    c->ms += a * residual;
    c->wait += a * (q4_prefix_clip(wait_ms, 0, ms) - c->wait);
    c->h2d += a * (h2d - c->h2d);
    c->file += a * (file - c->file);
    ++c->samples;
    c->last = ++s->cycles;
    if (t->chosen == 1) s->last_anchor = s->cycles;
    /* A rejected ancestor censors the remaining labels. With one target
     * row, its greedy argmax still labels the already-produced first draft. */
    const bool shadow = (mode == Q4_PREFIX_GUARDED || mode >= Q4_PREFIX_COLLECT0) && !t->chosen && t->observed_first;
    for (unsigned i = 0; i < (shadow ? 1u : t->chosen) && i < confirmed; ++i) {
        q4_prefix_accept *m = &s->model[i];
        const double y = shadow ? t->first_matched : confirmed > i + 1;
        if (mode == Q4_PREFIX_LOGISTIC) {
            for (unsigned j = 0; j < 5; ++j)
                m->w[j] = 0.998 * m->w[j] + 0.18 * (y - t->q[i]) * t->x[i][j];
        }
        m->recent = m->trials ? m->recent + 0.25 * (y - m->recent) : y;
        m->hits = 0.97 * m->hits + y;
        m->trials = 0.97 * m->trials + 1;
    }
}
#endif
