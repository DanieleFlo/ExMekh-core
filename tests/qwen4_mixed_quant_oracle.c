/* Optional CUDA qualification against the pinned external ggml library.
 * The Q8_0 backbone path is the only argument. It need not map on GPU. */
#include "ds4_gpu.h"
#include "ggml.h"
#include "gguf.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

enum { EXPERTS = 9, SLOTS = 8, EMBED = 2048, FF = 512, TOKENS = 40 };
enum { ARENA_BYTES = 64 * 1024 * 1024 };

typedef struct {
    const struct ggml_type_traits *trait;
    enum ggml_type type;
    uint64_t offset, row_bytes;
    uint32_t cols, rows;
} matrix;

typedef struct {
    uint8_t *map;
    uint64_t used;
} arena;

static void check(int ok, const char *label) {
    if (!ok) {
        fprintf(stderr, "%s failed\n", label);
        exit(1);
    }
}

static float next_value(uint32_t *state) {
    *state = 1664525u * *state + 1013904223u;
    return (float)((int32_t)(*state >> 16) - 32768) / 32768.0f;
}

static matrix make_matrix(arena *weights, enum ggml_type type, uint32_t cols, uint32_t rows) {
    const struct ggml_type_traits *trait = ggml_get_type_traits(type);
    const uint64_t row_bytes = ggml_row_size(type, cols);
    const uint64_t offset = (weights->used + 63) & ~UINT64_C(63);
    weights->used = offset + row_bytes * rows * EXPERTS;
    check(weights->used <= ARENA_BYTES && trait && trait->to_float, "weight arena");
    return (matrix){trait, type, offset, row_bytes, cols, rows};
}

static void fill_matrix(const arena *a, matrix m, uint32_t *seed) {
    float row[EMBED];
    check(m.trait->from_float_ref != NULL, "ggml reference quantizer");
    for (uint32_t r = 0; r < EXPERTS * m.rows; r++) {
        for (uint32_t c = 0; c < m.cols; c++) row[c] = 0.06f * next_value(seed);
        m.trait->from_float_ref(row, a->map + m.offset + r * m.row_bytes, m.cols);
    }
}

static void read_experts(const arena *a, matrix m, const struct gguf_context *gguf,
                         FILE *file, const char *name) {
    const int64_t t = gguf_find_tensor(gguf, name);
    check(t >= 0, name);
    const int64_t *ne = gguf_get_tensor_ne(gguf, t);
    check(gguf_get_tensor_type(gguf, t) == m.type && ne[0] == m.cols && ne[1] == m.rows
          && ne[2] == 256, name);
    const int selected[EXPERTS] = {7, 29, 51, 83, 107, 129, 165, 193, 239};
    const uint64_t bytes = m.row_bytes * m.rows;
    const uint64_t base = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, t);
    for (uint32_t i = 0; i < EXPERTS; i++) {
        check(fseeko(file, (off_t)(base + selected[i] * bytes), SEEK_SET) == 0, name);
        check(fread(a->map + m.offset + i * bytes, 1, bytes, file) == bytes, name);
    }
}

static double row_dot(const arena *a, matrix m, uint32_t row, const float *input) {
    float values[EMBED];
    m.trait->to_float(a->map + m.offset + row * m.row_bytes, values, m.cols);
    double sum = 0;
    for (uint32_t c = 0; c < m.cols; c++) sum += (double)values[c] * input[c];
    return sum;
}

static void expect(const char *label, float actual, double expected, double *peak) {
    const double delta = fabs(actual - expected);
    if (!isfinite(actual) || delta > 0.001 + 0.00005 * fabs(expected)) {
        fprintf(stderr, "%s expected %.9g, got %.9g\n", label, expected, actual);
        exit(1);
    }
    if (delta > *peak) *peak = delta;
}

static ds4_gpu_tensor *buffer(uint64_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    check(t != NULL, "allocate CUDA buffer");
    return t;
}

static void verify(const struct gguf_context *gguf, FILE *file, enum ggml_type mid_type,
                   enum ggml_type down_type, const char *prefix) {
    arena a = {mmap(NULL, ARENA_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0), 0};
    check(a.map != MAP_FAILED, "map test weights");
    const matrix gate = make_matrix(&a, mid_type, EMBED, FF);
    const matrix up = make_matrix(&a, mid_type, EMBED, FF);
    const matrix down = make_matrix(&a, down_type, FF, EMBED);
    uint32_t seed = 443;
    if (file) {
        char name[96];
        snprintf(name, sizeof(name), "%s.ffn_gate_exps.weight", prefix);
        read_experts(&a, gate, gguf, file, name);
        snprintf(name, sizeof(name), "%s.ffn_up_exps.weight", prefix);
        read_experts(&a, up, gguf, file, name);
        snprintf(name, sizeof(name), "%s.ffn_down_exps.weight", prefix);
        read_experts(&a, down, gguf, file, name);
    } else {
        fill_matrix(&a, gate, &seed);
        fill_matrix(&a, up, &seed);
        fill_matrix(&a, down, &seed);
    }
    check(ds4_gpu_init() && ds4_gpu_set_model_map(a.map, a.used), "configure CUDA arena");
    float *inputs = malloc((size_t)TOKENS * EMBED * sizeof(float));
    float *host = malloc((size_t)TOKENS * SLOTS * EMBED * sizeof(float));
    float *reference_mid = malloc((size_t)TOKENS * SLOTS * FF * sizeof(float));
    int32_t ids[TOKENS * SLOTS];
    check(inputs && host && reference_mid, "allocate oracle");
    for (unsigned i = 0; i < TOKENS * EMBED; i++) inputs[i] = next_value(&seed);
    for (unsigned i = 0; i < TOKENS * SLOTS; i++) ids[i] = (2 * i + i / SLOTS) % EXPERTS;
    for (unsigned i = 0; i < TOKENS * SLOTS; i++) {
        const float *input = inputs + i / SLOTS * EMBED;
        for (unsigned r = 0; r < FF; r++) {
            const double g = row_dot(&a, gate, ids[i] * FF + r, input);
            const double u = row_dot(&a, up, ids[i] * FF + r, input);
            reference_mid[i * FF + r] = (float)(g / (1 + exp(-g)) * u);
        }
    }

    ds4_gpu_tensor *x = buffer((size_t)TOKENS * EMBED * sizeof(float));
    ds4_gpu_tensor *sel = buffer(sizeof(ids));
    ds4_gpu_tensor *mid = buffer((size_t)TOKENS * SLOTS * FF * sizeof(float));
    ds4_gpu_tensor *out = buffer((size_t)TOKENS * SLOTS * EMBED * sizeof(float));
    ds4_gpu_tensor *lists = buffer((size_t)EXPERTS * TOKENS * sizeof(int32_t));
    ds4_gpu_tensor *counts = buffer(EXPERTS * sizeof(int32_t));
    check(ds4_gpu_tensor_write(x, 0, inputs, (size_t)TOKENS * EMBED * sizeof(float)) &&
          ds4_gpu_tensor_write(sel, 0, ids, sizeof(ids)), "upload oracle input");
    double dense_peak = 0, gate_peak = 0, down_peak = 0;
    for (unsigned t = 1; t <= TOKENS; t += TOKENS - 1) {
        check(ds4_gpu_qwen4_dense_mm_tensor(out, x, a.map, a.used, gate.offset,
              mid_type, t, EMBED, FF), "dense projection");
        check(ds4_gpu_tensor_read(out, 0, host, (size_t)t * FF * sizeof(float)), "read dense projection");
        for (unsigned i = 0; i < t; i++)
            for (unsigned r = 0; r < FF; r++)
                expect("dense", host[i * FF + r], row_dot(&a, gate, r, inputs + i * EMBED), &dense_peak);
        if (t == 1) {
            check(ds4_gpu_qwen4_moe_mid_tensor(mid, x, sel, a.map, a.used, gate.offset, up.offset,
                  mid_type, EXPERTS, t, SLOTS, EMBED, FF, 0, 0, UINT32_MAX), "routed decode gate/up");
            check(ds4_gpu_qwen4_moe_down_tensor(out, mid, sel, a.map, a.used, down.offset,
                  down_type, EXPERTS, t, SLOTS, FF, EMBED, 0, UINT32_MAX), "routed decode down");
        } else {
            check(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, sel, t, SLOTS, EXPERTS, t), "build routes");
            check(ds4_gpu_qwen4_moe_mm_mid_tensor(mid, x, lists, counts, a.map, a.used, gate.offset, up.offset,
                  mid_type, EXPERTS, t, SLOTS, SLOTS, EMBED, FF, t), "routed grouped gate/up");
            check(ds4_gpu_qwen4_moe_mm_down_tensor(out, mid, lists, counts, a.map, a.used, down.offset,
                  down_type, EXPERTS, t, SLOTS, SLOTS, FF, EMBED, t), "routed grouped down");
        }
        check(ds4_gpu_tensor_read(mid, 0, host, (size_t)t * SLOTS * FF * sizeof(float)), "read gate/up");
        for (unsigned i = 0; i < t * SLOTS * FF; i++) expect("gate/up", host[i], reference_mid[i], &gate_peak);
        check(ds4_gpu_tensor_read(out, 0, host, (size_t)t * SLOTS * EMBED * sizeof(float)), "read routed down");
        for (unsigned i = 0; i < t * SLOTS; i++)
            for (unsigned r = 0; r < EMBED; r++)
                expect("down", host[i * EMBED + r],
                       row_dot(&a, down, ids[i] * EMBED + r, reference_mid + i * FF), &down_peak);
    }
    printf("%s %s/%s: dense %.8g, gate/up %.8g, down %.8g (max absolute error)\n",
           prefix, gate.trait->type_name, down.trait->type_name, dense_peak, gate_peak, down_peak);
    ds4_gpu_tensor_free(counts);
    ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup();
    free(reference_mid);
    free(host);
    free(inputs);
    munmap(a.map, ARENA_BYTES);
}

int main(int argc, char **argv) {
    check(argc == 2, "provide the Q8_0 backbone");
    FILE *file = fopen(argv[1], "rb");
    struct gguf_context *gguf = gguf_init_from_file(argv[1], (struct gguf_init_params){true, NULL});
    check(file && gguf, "open Q8_0 backbone");
    verify(gguf, file, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "blk.0");
    verify(gguf, file, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "blk.40");
    fclose(file);
    gguf_free(gguf);
    verify(NULL, NULL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K, "synthetic");
    verify(NULL, NULL, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, "synthetic");
    verify(NULL, NULL, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_K, "synthetic");
    verify(NULL, NULL, GGML_TYPE_BF16, GGML_TYPE_BF16, "synthetic");
    return 0;
}
