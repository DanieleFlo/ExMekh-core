#include "ds4_qwen4_cpu_internal.h"

void ds4_qwen4_cpu_expert_run(const uint8_t *gate, const uint8_t *up,
        const uint8_t *down, unsigned gu_type, unsigned down_type,
        const float *x, unsigned E, unsigned F, float *mid, float *out) {
    ds4_qwen4_cpu_expert(gate, up, down, gu_type, down_type, x, E, F, mid, out);
}

/* Dequantize once for shared routed rows; retain CUDA's four values per
 * warp lane and fused FP32 accumulation order. */
static void dot_rows(unsigned type, const uint8_t *row, const float *const *x,
                     unsigned rows, unsigned n, float *out) {
    float values[256];
#if defined(__AVX2__) && defined(__FMA__)
    __m256 packed[4][4];
    const __m256i indices = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned s = 0; s < 4u; ++s) packed[r][s] = _mm256_setzero_ps();
#else
    float acc[4][32] = {{0}};
#endif
    for (unsigned b = 0; b < (n + 255u) / 256u; b++) {
        ds4_qwen4_cpu_block(type, row + (uint64_t)b * (type == 16 ? 66u : 84u), values);
        const unsigned width = n - b * 256u < 256u ? n - b * 256u : 256u;
        for (unsigned j = 0; j < width; j += 128u) {
#if defined(__AVX2__) && defined(__FMA__)
            for (unsigned s = 0; s < 4u && j + s * 32u < width; ++s)
                for (unsigned k = 0; k < 4u; ++k) {
                    const unsigned i = j + s * 32u + k;
                    const __m256 w = _mm256_i32gather_ps(values + i, indices, 4);
                    for (unsigned r = 0; r < rows; ++r)
                        packed[r][s] = _mm256_fmadd_ps(w,
                            _mm256_i32gather_ps(x[r] + b * 256u + i, indices, 4), packed[r][s]);
                }
#else
            for (unsigned lane = 0; lane < 32u && j + lane * 4u < width; ++lane)
                for (unsigned k = 0; k < 4u; ++k) {
                    const unsigned i = j + lane * 4u + k;
                    for (unsigned r = 0; r < rows; ++r)
                        acc[r][lane] = fmaf(values[i], x[r][b * 256u + i], acc[r][lane]);
                }
#endif
        }
    }
    for (unsigned r = 0; r < rows; r++) {
#if defined(__AVX2__) && defined(__FMA__)
        float acc[32];
        for (unsigned s = 0; s < 4u; ++s) _mm256_storeu_ps(acc + s * 8u, packed[r][s]);
        for (unsigned d = 16; d; d >>= 1)
            for (unsigned lane = 0; lane < d; ++lane) acc[lane] += acc[lane + d];
        out[r] = acc[0];
#else
        for (unsigned d = 16; d; d >>= 1)
            for (unsigned lane = 0; lane < d; ++lane) acc[r][lane] += acc[r][lane + d];
        out[r] = acc[r][0];
#endif
    }
}

void ds4_qwen4_cpu_expert_rows_run(const uint8_t *gate, const uint8_t *up,
        const uint8_t *down, unsigned gu_type, unsigned down_type,
        const float *const *x, unsigned rows, unsigned E, unsigned F,
        float *mid, float *const *out) {
    if (!rows || rows > 4) return;
    const uint64_t gr = ds4_qwen4_cpu_row_bytes(gu_type, E), dr = ds4_qwen4_cpu_row_bytes(down_type, F);
    const float *mx[4];
    for (unsigned r = 0; r < rows; r++) mx[r] = mid + (uint64_t)r * F;
    for (unsigned f = 0; f < F; f++) {
        float g[4], u[4];
        dot_rows(gu_type, gate + f * gr, x, rows, E, g);
        dot_rows(gu_type, up + f * gr, x, rows, E, u);
        for (unsigned r = 0; r < rows; r++) mid[(uint64_t)r * F + f] = ds4_qwen4_cpu_silu(g[r]) * u[r];
    }
    for (unsigned d = 0; d < E; d++) {
        float values[4]; dot_rows(down_type, down + d * dr, mx, rows, F, values);
        for (unsigned r = 0; r < rows; r++) out[r][d] = values[r];
    }
}

void ds4_qwen4_cpu_gate_up_rows_run(const uint8_t *gate, const uint8_t *up,
        unsigned type, const float *const *x, unsigned rows, unsigned E, unsigned F,
        float *const *gate_out, float *const *up_out) {
    if (!rows || rows > 4u) return;
    const uint64_t bytes = ds4_qwen4_cpu_row_bytes(type, E);
    for (unsigned f = 0; f < F; ++f) {
        float g[4], u[4];
        dot_rows(type, gate + f * bytes, x, rows, E, g);
        dot_rows(type, up + f * bytes, x, rows, E, u);
        for (unsigned r = 0; r < rows; ++r) { gate_out[r][f] = g[r]; up_out[r][f] = u[r]; }
    }
}

void ds4_qwen4_cpu_down_rows_run(const uint8_t *down, unsigned type,
        const float *const *mid, unsigned rows, unsigned E, unsigned F, float *const *out) {
    if (!rows || rows > 4u) return;
    const uint64_t bytes = ds4_qwen4_cpu_row_bytes(type, F);
    for (unsigned d = 0; d < E; ++d) {
        float values[4]; dot_rows(type, down + d * bytes, mid, rows, F, values);
        for (unsigned r = 0; r < rows; ++r) out[r][d] = values[r];
    }
}

float ds4_qwen4_cpu_silu_run(float x) { return ds4_qwen4_cpu_silu(x); }

/* CUDA dot<8> gives warp lane i elements i, i + 32, ... and fuses
 * (scale * q) * x into the sum of the lane, then folds lanes 16, 8, 4, 2, 1. */
void ds4_qwen4_cpu_q8_rows_run(const uint8_t *w, const float *const *x, unsigned rows,
        unsigned n, unsigned first, unsigned last, float *const *out) {
    if (!rows || rows > 4u || n % 32u) return;
    const uint64_t bytes = ds4_qwen4_cpu_row_bytes(8, n);
    for (unsigned m = first; m < last; ++m) {
        const uint8_t *row = w + m * bytes;
        float acc[4][32] = {{0}};
#if defined(__AVX2__) && defined(__FMA__)
        __m256 sum[4][4];
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned s = 0; s < 4u; ++s) sum[r][s] = _mm256_setzero_ps();
        for (unsigned b = 0; b < n / 32u; ++b, row += 34) {
            uint16_t half;
            memcpy(&half, row, sizeof(half));
            _mm_prefetch((const char *)row + 1024, _MM_HINT_T0);
            const __m256 scale = _mm256_set1_ps(ds4_qwen4_cpu_half(half));
            for (unsigned s = 0; s < 4u; ++s) {
                const __m256 q = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                    _mm_loadl_epi64((const __m128i *)(row + 2 + s * 8u)))));
                for (unsigned r = 0; r < rows; ++r)
                    sum[r][s] = _mm256_fmadd_ps(q, _mm256_loadu_ps(x[r] + b * 32u + s * 8u), sum[r][s]);
            }
        }
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned s = 0; s < 4u; ++s) _mm256_storeu_ps(acc[r] + s * 8u, sum[r][s]);
#else
        for (unsigned b = 0; b < n / 32u; ++b, row += 34) {
            uint16_t half;
            memcpy(&half, row, sizeof(half));
            const float scale = ds4_qwen4_cpu_half(half);
            for (unsigned i = 0; i < 32u; ++i) {
                const float q = scale * (float)(int8_t)row[2 + i];
                for (unsigned r = 0; r < rows; ++r) acc[r][i] = fmaf(q, x[r][b * 32u + i], acc[r][i]);
            }
        }
#endif
        for (unsigned r = 0; r < rows; ++r) {
            for (unsigned d = 16; d; d >>= 1)
                for (unsigned lane = 0; lane < d; ++lane) acc[r][lane] += acc[r][lane + d];
            out[r][m] = acc[r][0];
        }
    }
}

static float bf16_value(uint16_t bits) {
    const uint32_t wide = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &wide, sizeof(value));
    return value;
}

void ds4_qwen4_cpu_bf16_dot(const uint16_t *a, const uint16_t *b,
        const float *x, unsigned n, float *ra, float *rb) {
    float sa = 0, sb = 0;
    unsigned i = 0;
#if defined(__AVX2__) && defined(__FMA__)
#define BF16_LOAD(p) _mm256_castsi256_ps(_mm256_slli_epi32( \
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p))), 16))
    __m256 va[4], vb[4];
    for (unsigned k = 0; k < 4u; ++k) va[k] = vb[k] = _mm256_setzero_ps();
    for (; i + 32u <= n; i += 32u) {
        for (unsigned k = 0; k < 4u; ++k) {
            const __m256 xv = _mm256_loadu_ps(x + i + k * 8u);
            va[k] = _mm256_fmadd_ps(BF16_LOAD(a + i + k * 8u), xv, va[k]);
            if (b) vb[k] = _mm256_fmadd_ps(BF16_LOAD(b + i + k * 8u), xv, vb[k]);
        }
    }
#undef BF16_LOAD
    float lanes[8];
    _mm256_storeu_ps(lanes, _mm256_add_ps(_mm256_add_ps(va[0], va[1]), _mm256_add_ps(va[2], va[3])));
    for (unsigned k = 0; k < 8u; ++k) sa += lanes[k];
    _mm256_storeu_ps(lanes, _mm256_add_ps(_mm256_add_ps(vb[0], vb[1]), _mm256_add_ps(vb[2], vb[3])));
    for (unsigned k = 0; k < 8u; ++k) sb += lanes[k];
#endif
    for (; i < n; ++i) {
        sa += bf16_value(a[i]) * x[i];
        if (b) sb += bf16_value(b[i]) * x[i];
    }
    *ra = sa;
    if (b) *rb = sb;
}
