#ifndef DS4_QWEN4_REUSE_COST_H
#define DS4_QWEN4_REUSE_COST_H

/* Only the residence estimator uses these scores. The target still routes
 * eight distinct experts per token. Exclude the whole in-progress block. */
enum { Q4_COST_SKIP = 8, Q4_COST_ROWS = 32, Q4_COST_BLOCKS = 5 };

/* Two-state Bernoulli HMM. Cold and hot emit a hit with probabilities
 * 1/128 and 1/8. Stationary hot probability 1/5 gives the uniform 8/256
 * marginal. Each step retains the state with probability 15/16, otherwise
 * resamples from the stationary distribution. These are unfitted priors. */
static inline float q4_hot_update(float hot, int hit) {
    const float prior = hot * (15.0f / 16) + 0.2f / 16;
    const float a = prior * (hit ? 16 : 112);
    return a / (a + (1 - prior) * (hit ? 1 : 127));
}

static inline float q4_hot_count(float hot) {
    float count = 0;
    for (unsigned i = 0; i < Q4_COST_SKIP + Q4_COST_ROWS; ++i) {
        hot = hot * (15.0f / 16) + 0.2f / 16;
        if (i >= Q4_COST_SKIP) count += (1 + 15 * hot) / 128;
    }
    return count;
}

/* Return the number of CPU pairs needed to pay for a byte. A missing
 * link measurement bootstraps on an eligible exchange. */
static inline double q4_pair_price(double seconds_per_byte, double cpu_wait, double pairs) {
    if (!(seconds_per_byte > 0)) return 0;
    if (!(cpu_wait > 0 && pairs > 0)) return 1;
    return seconds_per_byte * pairs / cpu_wait;
}

#endif
