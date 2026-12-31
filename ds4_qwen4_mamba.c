/* CPU reference for the frozen Qwen4 Mamba-2 SSD-L predictor.
 * The caller owns weights, input history and the output buffer. */
#include "ds4_qwen4_mamba.h"
#include "ds4_qwen4_mamba_weights.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static void linear(const float *x, unsigned input, const float *matrix,
                   const float *bias, unsigned output, float *y) {
    for (unsigned i = 0; i < output; ++i) {
        float sum = 0.0f;
        const float *row = matrix + (size_t)i * input;
        for (unsigned j = 0; j < input; ++j) sum += x[j] * row[j];
        y[i] = sum + bias[i];
    }
}

static void norm(const float *x, unsigned n, const float *scale,
                 const float *bias, float *y) {
    float mean = 0.0f, var = 0.0f;
    for (unsigned i = 0; i < n; ++i) mean += x[i];
    mean /= (float)n;
    for (unsigned i = 0; i < n; ++i) {
        const float diff = x[i] - mean;
        var += diff * diff;
    }
    const float inv = 1.0f / sqrtf(var / (float)n + 1e-5f);
    for (unsigned i = 0; i < n; ++i) y[i] = (x[i] - mean) * inv * scale[i] + bias[i];
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float silu(float x) {
    return x * sigmoid(x);
}

static void softmax(float *x, unsigned n) {
    float max = -INFINITY, sum = 0.0f;
    for (unsigned i = 0; i < n; ++i) if (x[i] > max) max = x[i];
    for (unsigned i = 0; i < n; ++i) {
        x[i] = expf(x[i] - max);
        sum += x[i];
    }
    for (unsigned i = 0; i < n; ++i) x[i] /= sum;
}

enum { WIDTH = 512, RANK = 64, PATCHES = 26, PROJECTED = 2120, CONV = 1088,
       INNER = 1024, HEADS = 8, STATE = 32, LAYERS = 40, EXPERTS = 256,
       ROUTED = 8, EMBED = 2048, WINDOW = 201, CYCLES = 51, DEPTH = 4,
       LAYER_RANKS = LAYERS * RANK, LOGITS = LAYERS * EXPERTS, HORIZON = 120 };

#define W(name) (weights + MAMBA_##name)

static void project_experts(const float *weights, const float *pooled, float *out) {
    float normalized[LAYER_RANKS];
    norm(pooled, LAYER_RANKS, W(EXPERT_0_WEIGHT), W(EXPERT_0_BIAS), normalized);
    linear(normalized, LAYER_RANKS, W(EXPERT_1_WEIGHT), W(EXPERT_1_BIAS), WIDTH, out);
}

static bool encode_patches(const float *weights, const uint8_t *routes, const uint8_t *visible,
        const float *features, const uint8_t *depth, float patches[PATCHES][WIDTH],
        float base[LOGITS], float recent[LOGITS], ds4_qwen4_mamba_history *history,
        uint32_t origin) {
    uint8_t latest[LOGITS] = {0};
    unsigned counts[LOGITS] = {0};
    float route_patch[LAYER_RANKS] = {0};
    unsigned visible_rows = 0;
    for (unsigned pos = 0; pos < WINDOW; ++pos) {
        float mtp[WIDTH] = {0};
        if (visible[pos]) {
            const unsigned slot = (origin % WINDOW + pos) % WINDOW;
            const size_t bytes = LAYERS * ROUTED;
            const uint8_t *row = routes + pos * bytes;
            const bool hit = history && history->valid[slot] &&
                             !memcmp(history->routes[slot], row, bytes);
            float pooled[LAYER_RANKS], local[LAYER_RANKS];
            if (!hit) memset(pooled, 0, sizeof(pooled));
            for (unsigned l = 0; l < LAYERS; ++l) {
                for (unsigned j = 0; j < ROUTED; ++j) {
                    const unsigned id = row[l * ROUTED + j];
                    const unsigned flat = l * EXPERTS + id;
                    if (latest[flat] == pos + 1) return false;
                    latest[flat] = (uint8_t)(pos + 1);
                    ++counts[flat];
                    if (hit) continue;
                    const float *embedding = W(TABLE_WEIGHT) + flat * RANK;
                    for (unsigned k = 0; k < RANK; ++k)
                        pooled[l * RANK + k] += embedding[k];
                }
            }
            float *normalized = history ? history->normalized[slot] : local;
            if (!hit) {
                norm(pooled, LAYER_RANKS, W(EXPERT_0_WEIGHT), W(EXPERT_0_BIAS), normalized);
                if (history) {
                    memcpy(history->routes[slot], row, bytes);
                    history->valid[slot] = 1;
                }
            }
            const float scale = pos == WINDOW - 1 ? 1.0f : 0.125f;
            for (unsigned i = 0; i < LAYER_RANKS; ++i) route_patch[i] += scale * normalized[i];
            ++visible_rows;
        }
        const unsigned n = pos < WINDOW - CYCLES ? 0 : depth[pos - (WINDOW - CYCLES)];
        if (n > DEPTH) return false;
        if (n) {
            float projected[DEPTH][WIDTH], pool[DEPTH], normalized[EMBED];
            for (unsigned j = 0; j < n; ++j) {
                const float *g = features + ((pos - (WINDOW - CYCLES)) * DEPTH + j) * EMBED;
                for (unsigned k = 0; k < EMBED; ++k) if (!isfinite(g[k])) return false;
                norm(g, EMBED, W(SHARED_0_WEIGHT), W(SHARED_0_BIAS), normalized);
                linear(normalized, EMBED, W(SHARED_1_WEIGHT), W(SHARED_1_BIAS), WIDTH, projected[j]);
                for (unsigned k = 0; k < WIDTH; ++k)
                    projected[j][k] = silu(projected[j][k]) + W(INNER)[j * WIDTH + k];
                linear(projected[j], WIDTH, W(POOL_WEIGHT), W(POOL_BIAS), 1, &pool[j]);
            }
            softmax(pool, n);
            for (unsigned j = 0; j < n; ++j)
                for (unsigned k = 0; k < WIDTH; ++k) mtp[k] += pool[j] * projected[j][k];
        }
        for (unsigned i = 0; i < WIDTH; ++i) {
            const float signal = (visible[pos] ? W(SIGNALS_WEIGHT)[i * 2] : 0.0f)
                + (n ? W(SIGNALS_WEIGHT)[i * 2 + 1] : 0.0f);
            const float value = mtp[i] + signal;
            if (pos == WINDOW - 1) patches[PATCHES - 1][i] = value + W(EMPTY)[i];
            else patches[pos / 8][i] += value / 8.0f;
        }
        const bool singleton = pos == WINDOW - 1;
        if ((pos % 8 == 7 || singleton) && visible_rows) {
            /* The affine projection commutes with the masked patch mean
             * after each row's independent LayerNorm. */
            float route[WIDTH];
            const float missing = singleton ? 0.0f : 1.0f - 0.125f * visible_rows;
            linear(route_patch, LAYER_RANKS, W(EXPERT_1_WEIGHT), W(EXPERT_1_BIAS), WIDTH, route);
            for (unsigned i = 0; i < WIDTH; ++i)
                patches[pos / 8][i] += route[i] - missing * W(EXPERT_1_BIAS)[i];
            memset(route_patch, 0, sizeof(route_patch));
            visible_rows = 0;
        }
    }
    for (unsigned i = 0; i < LOGITS; ++i) {
        base[i] = logf((float)counts[i] + 16 * W(PRIOR)[i]);
        recent[i] = latest[i] ? expf(((float)latest[i] - WINDOW) / 16.0f) : 0.0f;
    }
    return true;
}

/* Reuse each weight row across independent time steps. The four dot
 * products have the same reduction order as the single-row linear(). */
static void patch_linear(const float *x, unsigned input, const float *matrix,
                         const float *bias, unsigned output, float *y) {
    for (unsigned i = 0; i < output; ++i) {
        const float *row = matrix + (size_t)i * input;
        unsigned t = 0;
        for (; t + 4 <= PATCHES; t += 4) {
            const float *a = x + t * input;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (unsigned j = 0; j < input; ++j) {
                s0 += a[j] * row[j];
                s1 += a[input+j] * row[j];
                s2 += a[2*input+j] * row[j];
                s3 += a[3*input+j] * row[j];
            }
            y[t*output+i] = s0 + bias[i];
            y[(t+1)*output+i] = s1 + bias[i];
            y[(t+2)*output+i] = s2 + bias[i];
            y[(t+3)*output+i] = s3 + bias[i];
        }
        for (; t < PATCHES; ++t) {
            float sum = 0;
            for (unsigned j = 0; j < input; ++j) sum += x[t*input+j] * row[j];
            y[t*output+i] = sum + bias[i];
        }
    }
}

static void ssd(const float *block, float x[PATCHES][WIDTH]) {
    /* Explicit row and flat views keep row reductions intact while allowing
     * contiguous batches without stepping outside a C subarray. */
    union { float rows[PATCHES][WIDTH], data[PATCHES * WIDTH]; } norm_buf;
    union { float rows[PATCHES][PROJECTED], data[PATCHES * PROJECTED]; } proj_buf;
    float u[PATCHES][CONV];
    float acc[HEADS][PATCHES], dt[HEADS][PATCHES];
    for (unsigned t = 0; t < PATCHES; ++t)
        norm(x[t], WIDTH, block + MAMBA_SSD_NORM_WEIGHT, block + MAMBA_SSD_NORM_BIAS, norm_buf.rows[t]);
    patch_linear(norm_buf.data, WIDTH, block + MAMBA_SSD_PROJECT_WEIGHT,
                 block + MAMBA_SSD_PROJECT_BIAS, PROJECTED, proj_buf.data);
    for (unsigned t = 0; t < PATCHES; ++t) {
        for (unsigned j = 0; j < CONV; ++j) {
            float value = block[MAMBA_SSD_CONV_BIAS + j];
            for (unsigned tap = 0; tap < 4; ++tap) {
                if (t + tap >= 3)
                    value += proj_buf.rows[t + tap - 3][INNER + j] * block[MAMBA_SSD_CONV_WEIGHT + j * 4 + tap];
            }
            u[t][j] = silu(value);
        }
        for (unsigned h = 0; h < HEADS; ++h) {
            const float step = proj_buf.rows[t][INNER + CONV + h] + block[MAMBA_SSD_DT_BIAS + h];
            dt[h][t] = fmaxf(step, 0) + log1pf(expf(-fabsf(step)));
            acc[h][t] = (t ? acc[h][t-1] : 0) - expf(block[MAMBA_SSD_LOG_A+h]) * dt[h][t];
        }
    }
    for (unsigned t = 0; t < PATCHES; ++t) {
        /* Earlier projected rows are dead once u and dt have been built. */
        float y[INNER];
        for (unsigned h = 0; h < HEADS; ++h) {
            const unsigned start = h * (INNER / HEADS);
            for (unsigned d = start; d < start + INNER / HEADS; ++d)
                y[d] = u[t][d] * block[MAMBA_SSD_SKIP + h];
            for (unsigned j = 0; j <= t; ++j) {
                float cb = 0.0f;
                for (unsigned k = 0; k < STATE; ++k) cb += u[t][INNER + STATE + k] * u[j][INNER + k];
                const float coefficient = cb * expf(fminf(acc[h][t] - acc[h][j], 0)) * dt[h][j];
                for (unsigned d = start; d < start + INNER / HEADS; ++d)
                    y[d] += coefficient * u[j][d];
            }
        }
        float square = 0.0f;
        for (unsigned i = 0; i < INNER; ++i) {
            y[i] *= silu(proj_buf.rows[t][i]);
            square += y[i] * y[i];
        }
        const float inv = 1.0f / sqrtf(square / INNER + 0x1p-23f);
        for (unsigned i = 0; i < INNER; ++i) y[i] *= inv * block[MAMBA_SSD_OUT_0_WEIGHT + i];
        memcpy(proj_buf.data + t * INNER, y, sizeof(y));
    }
    patch_linear(proj_buf.data, INNER, block + MAMBA_SSD_OUT_1_WEIGHT,
                 block + MAMBA_SSD_OUT_1_BIAS, WIDTH, norm_buf.data);
    for (unsigned t = 0; t < PATCHES; ++t)
        for (unsigned i = 0; i < WIDTH; ++i) x[t][i] += norm_buf.rows[t][i];
}

static void head(const float *weights, const float *state, const float *base, const float *recent,
                 unsigned h, float *out) {
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        float x[RANK], query[RANK];
        for (unsigned k = 0; k < RANK; ++k) x[k] = state[layer * RANK + k] + W(H_WEIGHT)[h * RANK + k];
        norm(x, RANK, W(NORM_WEIGHT), W(NORM_BIAS), query);
        for (unsigned expert = 0; expert < EXPERTS; ++expert) {
            const unsigned i = layer * EXPERTS + expert;
            const float *embedding = W(TABLE_WEIGHT) + i * RANK;
            float dot = 0.0f;
            for (unsigned k = 0; k < RANK; ++k) dot += query[k] * embedding[k];
            out[i] = W(STRENGTH)[h] * base[i] + W(GAIN)[h] * (dot / 8.0f)
                + W(RECENT)[h] * recent[i] + W(BIAS)[i];
        }
    }
}

static void advance(const float *weights, float *boundary, float *hidden) {
    float pooled[LAYER_RANKS] = {0}, input[WIDTH], xi[WIDTH * 3], hi[WIDTH * 3];
    for (unsigned layer = 0; layer < LAYERS; ++layer) {
        float *p = boundary + layer * EXPERTS;
        softmax(p, EXPERTS);
        for (unsigned e = 0; e < EXPERTS; ++e) {
            const float *embedding = W(TABLE_WEIGHT) + (layer * EXPERTS + e) * RANK;
            for (unsigned k = 0; k < RANK; ++k) pooled[layer * RANK + k] += p[e] * embedding[k];
        }
    }
    project_experts(weights, pooled, input);
    linear(input, WIDTH, W(CELL_WEIGHT_IH), W(CELL_BIAS_IH), WIDTH * 3, xi);
    linear(hidden, WIDTH, W(CELL_WEIGHT_HH), W(CELL_BIAS_HH), WIDTH * 3, hi);
    for (unsigned i = 0; i < WIDTH; ++i) {
        const float reset = sigmoid(xi[i] + hi[i]);
        const float update = sigmoid(xi[WIDTH + i] + hi[WIDTH + i]);
        const float candidate = tanhf(xi[2 * WIDTH + i] + reset * hi[2 * WIDTH + i]);
        hidden[i] = (1 - update) * candidate + update * hidden[i];
    }
}

static int score(const float *weights, size_t weight_count, const uint8_t *routes,
        const uint8_t *visible, const float *features, const uint8_t *depth,
        const unsigned *horizons, size_t queries, float *output,
        ds4_qwen4_mamba_history *history, uint32_t origin) {
    if (!weights || weight_count != MAMBA_FLOATS || !routes || !visible || !features ||
        !depth || !horizons || !queries || queries > HORIZON || !output) return 0;
    unsigned last = 0;
    for (size_t i = 0; i < queries; ++i) {
        if (!horizons[i] || horizons[i] > HORIZON) return 0;
        if (horizons[i] > last) last = horizons[i];
    }
    float patches[PATCHES][WIDTH] = {{0}}, base[LOGITS], recent[LOGITS];
    if (!encode_patches(weights, routes, visible, features, depth, patches, base, recent, history, origin)) return 0;
    for (unsigned i = 0; i < 4; ++i)
        ssd(W(TEMPORAL_0_LOG_A) + i * MAMBA_SSD_FLOATS, patches);

    float *hidden = patches[PATCHES - 1];
    float state[LAYER_RANKS], normalized[WIDTH], boundary[LOGITS];
    for (unsigned start = 1; start <= last; start += 8) {
        norm(hidden, WIDTH, W(TO_LAYERS_0_WEIGHT), W(TO_LAYERS_0_BIAS), normalized);
        linear(normalized, WIDTH, W(TO_LAYERS_1_WEIGHT), W(TO_LAYERS_1_BIAS), LAYER_RANKS, state);
        const float *last_row = NULL;
        for (size_t q = 0; q < queries; ++q) {
            if (horizons[q] < start || horizons[q] >= start+8) continue;
            head(weights, state, base, recent, horizons[q]-1, output + q * LOGITS);
            if (horizons[q] == start+7) last_row = output + q * LOGITS;
        }
        if (start + 8 <= last) {
            /* advance applies softmax in place. Preserve the requested raw logits. */
            if (last_row) memcpy(boundary, last_row, sizeof(boundary));
            else head(weights, state, base, recent, start+6, boundary);
            advance(weights, boundary, hidden);
        }
    }
    return 1;
}

int ds4_qwen4_mamba_score(const float *weights, size_t weight_count, const uint8_t *routes,
        const uint8_t *visible, const float *features, const uint8_t *depth,
        const unsigned *horizons, size_t queries, float *output) {
    return score(weights, weight_count, routes, visible, features, depth, horizons, queries,
                 output, NULL, 0);
}

int ds4_qwen4_mamba_reuse(const float *weights, size_t weight_count, const uint8_t *routes,
        const uint8_t *visible, float *scratch, float *output) {
    return ds4_qwen4_mamba_reuse_window(weights, weight_count, routes, visible, scratch, output,
                                         HORIZON / 8, NULL, 0);
}

int ds4_qwen4_mamba_reuse_window(const float *weights, size_t weight_count, const uint8_t *routes,
        const uint8_t *visible, float *scratch, float *output, unsigned blocks,
        ds4_qwen4_mamba_history *history, uint32_t origin) {
    enum { BLOCK = 8 };
    if (!scratch || !output || !blocks || blocks > HORIZON / BLOCK) return 0;
    unsigned horizons[HORIZON];
    for (unsigned i = 0; i < blocks * BLOCK; ++i) horizons[i] = i + 1u;
    /* No MTP row is visible. encode_patches reads features only at positive depth. */
    const uint8_t depth[CYCLES] = {0};
    const float unused = 0;
    if (!score(weights, weight_count, routes, visible, &unused, depth,
               horizons, blocks * BLOCK, scratch, history, origin)) return 0;
    /* Discount the first predicted use. The independent draws approximate
     * occupancy only and never replace the model's actual top-k routing. */
    for (unsigned b = blocks; b-- > 0;) {
        float *value = output + b * LOGITS;
        memset(value, 0, LOGITS * sizeof(float));
        for (unsigned t = 0; t < BLOCK; ++t) {
            float *row = scratch + (b * BLOCK + t) * LOGITS;
            for (unsigned l = 0; l < LAYERS; ++l) softmax(row + l * EXPERTS, EXPERTS);
            for (unsigned i = 0; i < LOGITS; ++i) {
                if (!isfinite(row[i])) return 0;
                value[i] += log1pf(-fminf(row[i], 1.0f - 1e-6f));
            }
        }
        for (unsigned i = 0; i < LOGITS; ++i) {
            const float survive = expf(ROUTED * value[i]);
            const float later = b + 1u < blocks ? value[LOGITS + i] : 0;
            value[i] = (1.0f - survive) + 0.875f * survive * later;
        }
    }
    return 1;
}
