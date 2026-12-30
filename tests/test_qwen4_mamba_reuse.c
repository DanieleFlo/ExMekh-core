#include "ds4_qwen4_mamba.h"
#include "ds4_qwen4_mamba_weights.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

/* A synthetic predictor with known probabilities, no model files or GPU. */
int main(void) {
    static float weights[MAMBA_FLOATS], scratch[DS4_QWEN4_MAMBA_REUSE_SCRATCH];
    static float scores[15 * 40 * 256];
    static uint8_t routes[201 * 40 * 8], visible[201];
    for (unsigned i = 0; i < 40 * 256; ++i) weights[MAMBA_PRIOR + i] = 1.0f / 16;
    for (unsigned i = 0; i < 120; ++i) weights[MAMBA_STRENGTH + i] = (i / 8) % 2;
    visible[200] = 1;
    for (unsigned i = 0; i < 40 * 8; ++i) routes[200 * 40 * 8 + i] = i % 8;
    assert(ds4_qwen4_mamba_reuse(weights, MAMBA_FLOATS, routes, visible, scratch, scores));
    for (unsigned i = 0; i < 40 * 256; ++i) {
        double value = 0;
        for (int b = 14; b >= 0; --b) {
            /* Alternate a uniform prior and twice the mass on the eight observed IDs. */
            const double p = b % 2 ? (i % 256 < 8 ? 2.0 : 1.0) / 264.0 : 1.0 / 256.0;
            const double survive = pow(1.0 - p, 64);
            value = (1 - survive) + 0.875 * survive * value;
            assert(fabs(scores[b * 40 * 256 + i] - value) < 2e-6);
        }
    }
    assert(!ds4_qwen4_mamba_reuse(weights, MAMBA_FLOATS - 1, routes, visible, scratch, scores));
    routes[200 * 40 * 8 + 1] = 0;
    assert(!ds4_qwen4_mamba_reuse(weights, MAMBA_FLOATS, routes, visible, scratch, scores));
    puts("Qwen4 native Mamba reuse: 120 horizons, discount and input guards passed.");
    return 0;
}
