#ifndef DS4_LIFECYCLE_CAPS_H
#define DS4_LIFECYCLE_CAPS_H

#include "ds4.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Unified memory-lifecycle capability descriptor derived from model family,
 * backend, and deployment topology. Used by ds4_lifecycle.inc and verified
 * exhaustively across every ds4_model_family in CPU contract tests. */
typedef struct {
    bool can_trim_cache;
    bool can_park_session;
    bool can_release_weights;
    bool uses_elastic_cache;
    bool lazy_vision;
} ds4_lifecycle_caps;

typedef struct {
    ds4_backend backend;
    ds4_model_family family;
    bool rocm_build;
    bool no_gpu_build;
    bool qwen_q4_k_s;
    bool ssd_streaming;
    bool tiered_cuda;
    bool single_device_local; /* 1 GPU, !multi_tier, !cuda_tp, !tp, !distributed */
} ds4_lifecycle_caps_input;

static inline ds4_lifecycle_caps ds4_lifecycle_caps_compute(
        const ds4_lifecycle_caps_input *in) {
    ds4_lifecycle_caps caps = {.lazy_vision = true};
    if (!in || in->no_gpu_build)
        return caps;
    /* Any SSD-streamed or tiered-CUDA model expands its weight/expert cache
     * into free device memory and benefits when idle suite adapters yield. */
    caps.uses_elastic_cache = in->ssd_streaming || in->tiered_cuda;
    if (in->rocm_build || !in->single_device_local)
        return caps;

    /* Exhaustive switch over all model families (intentionally no default) so
     * adding a new ds4_model_family triggers a compile warning until its
     * lifecycle capabilities are explicitly declared. */
    switch (in->family) {
    case DS4_MODEL_FAMILY_QWEN35:
        if (in->qwen_q4_k_s &&
            (in->backend == DS4_BACKEND_METAL ||
             (in->backend == DS4_BACKEND_CUDA && !in->ssd_streaming))) {
            caps.can_release_weights = true;
            caps.can_park_session = true;
        }
        break;
    case DS4_MODEL_FAMILY_QWEN4_EXP:
        if (in->backend == DS4_BACKEND_METAL && in->ssd_streaming) {
            caps.can_trim_cache = true;
            caps.can_release_weights = true;
            caps.can_park_session = true;
        } else if (in->backend == DS4_BACKEND_CUDA && !in->ssd_streaming && in->tiered_cuda) {
            caps.can_park_session = true;
        }
        break;
    case DS4_MODEL_FAMILY_DEEPSEEK4:
    case DS4_MODEL_FAMILY_DEEPSEEK41:
    case DS4_MODEL_FAMILY_GLM_DSA:
        /* Vision stays lazy on demand (caps.lazy_vision = true); full session
         * checkpoint/weight-release adapters are enabled once qualified. */
        break;
    }
    return caps;
}

/* Headroom-aware suite-to-chat handoff policy (pure, hardware-adaptive).
 * Returns true when an idle suite adapter holding resident_bytes should
 * release its GPU weights before chat resumes. */
static inline bool ds4_suite_chat_should_release_adapter(
        bool llm_tiered_or_streamed,
        bool budget_known,
        uint64_t free_device_bytes,
        uint64_t resident_bytes) {
    if (!resident_bytes) return false;
    /* Tiered/streamed LLMs turn every freed GiB into hotter expert/weight
     * residency and faster decode/prefill throughput. */
    if (llm_tiered_or_streamed) return true;
    /* Without a live device headroom reading, release conservatively so chat
     * and vision always recover the full budget. */
    if (!budget_known) return true;
    /* Retain small idle adapters as reclaimable cache only when genuine
     * multi-model hardware surplus exists (>= 8 GiB free and <= 50% of free). */
    const uint64_t surplus_floor = UINT64_C(8) * 1024 * 1024 * 1024;
    return free_device_bytes < surplus_floor || resident_bytes > free_device_bytes / 2;
}

#ifdef __cplusplus
}
#endif

#endif
