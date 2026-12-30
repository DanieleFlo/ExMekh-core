#ifndef DS4_QWEN4_MAMBA_H
#define DS4_QWEN4_MAMBA_H

#include <stddef.h>
#include <stdint.h>

/* Frozen CPU reference. Inputs in row-major order:
 * routes[201][40][8], visible[201], features[51][4][2048], depth[51].
 * Features have the same FP16 round-trip as the training corpus stored in F32.
 * Return 1 on success. Query positions are one-based, up to 120.
 * The output has shape [queries][40][256]. */
int ds4_qwen4_mamba_score(const float *weights, size_t weight_count, const uint8_t *routes,
        const uint8_t *visible, const float *features, const uint8_t *depth,
        const unsigned *horizons, size_t queries, float *output);

/* Route-only equivalent of Predictor.forward in qwen4_mamba_gpu_worker.py.
 * The caller budgets the scratch buffer in floats. Output is [15][40][256]. */
enum { DS4_QWEN4_MAMBA_REUSE_SCRATCH = 120 * 40 * 256 };
int ds4_qwen4_mamba_reuse(const float *weights, size_t weight_count, const uint8_t *routes,
        const uint8_t *visible, float *scratch, float *output);

#endif
