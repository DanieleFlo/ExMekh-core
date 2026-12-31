#include "ds4_qwen4_mamba.h"
#include "ds4_qwen4_mamba_weights.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* A synthetic predictor with known probabilities, no model files or GPU. */
int main(void) {
    static float weights[MAMBA_FLOATS], scratch[DS4_QWEN4_MAMBA_REUSE_SCRATCH + 1];
    enum { S = 40 * 256 };
    static float scores[15 * S + 1], expected[15 * S];
    static ds4_qwen4_mamba_history history;
    static uint8_t routes[201 * 40 * 8], visible[201];
    for (unsigned i = 0; i < 40 * 256; ++i) weights[MAMBA_PRIOR + i] = 1.0f / 16;
    for (unsigned i = 0; i < 120; ++i) weights[MAMBA_STRENGTH + i] = (i / 8) % 2;
    visible[200] = 1;
    for (unsigned i = 0; i < 40 * 8; ++i) routes[200 * 40 * 8 + i] = i % 8;
    assert(ds4_qwen4_mamba_reuse(weights, MAMBA_FLOATS, routes, visible, scratch, expected));
    const unsigned blocks[] = {1, 2, 4, 15, 0, 16};
    for (unsigned k = 0; k < sizeof(blocks)/sizeof(blocks[0]); ++k) {
        const unsigned n = blocks[k];
        if (!n || n > 15) {
            assert(!ds4_qwen4_mamba_reuse_window(weights, MAMBA_FLOATS, routes, visible,
                                                 scratch, scores, n, NULL, 0));
            continue;
        }
        scratch[n * 8 * S] = scores[n * S] = -1;
        assert(ds4_qwen4_mamba_reuse_window(weights, MAMBA_FLOATS, routes, visible,
                                            scratch, scores, n, &history, 201));
        assert(scratch[n * 8 * S] == -1 && scores[n * S] == -1);
        if (n == 15) assert(!memcmp(expected, scores, sizeof(expected)));
        for (unsigned i = 0; i < 40 * 256; ++i) {
            double value = 0;
            for (int b = (int)n - 1; b >= 0; --b) {
                /* Alternate a uniform prior and twice the mass on the eight observed IDs. */
                const double p = b % 2 ? (i % 256 < 8 ? 2.0 : 1.0) / 264.0 : 1.0 / 256.0;
                const double survive = pow(1.0 - p, 64);
                value = (1 - survive) + 0.875 * survive * value;
                assert(fabs(scores[b * 40 * 256 + i] - value) < 2e-6);
            }
        }
    }
    // Same physical slot after rewind. A change to even one ID invalidates it.
    assert(history.valid[200]);
    routes[200 * 40 * 8] = 9;
    assert(ds4_qwen4_mamba_reuse_window(weights, MAMBA_FLOATS, routes, visible,
                                        scratch, scores, 1, &history, 0));
    assert(history.routes[200][0] == 9);
    routes[200 * 40 * 8] = 0;
    assert(!ds4_qwen4_mamba_reuse(weights, MAMBA_FLOATS - 1, routes, visible, scratch, scores));
    routes[200 * 40 * 8 + 1] = 0;
    assert(!ds4_qwen4_mamba_reuse(weights, MAMBA_FLOATS, routes, visible, scratch, scores));
    assert(!ds4_qwen4_mamba_reuse_window(weights, MAMBA_FLOATS, routes, visible,
                                         scratch, scores, 1, &history, 201));
    puts("Qwen4 native Mamba reuse: 120 horizons, discount and input guards passed.");
    return 0;
}
