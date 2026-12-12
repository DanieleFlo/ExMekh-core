/* CPU-only contract tests for unified lifecycle capabilities and headroom-aware
 * suite handoff across ALL model families and backends in the repository. */
#include "ds4_lifecycle_caps.h"
#include <assert.h>
#include <stdio.h>

static const uint64_t GIB = UINT64_C(1024) * 1024 * 1024;
static const uint64_t MIB = UINT64_C(1024) * 1024;

static void check_all_families_lazy_vision(void) {
    static const ds4_model_family families[] = {
        DS4_MODEL_FAMILY_DEEPSEEK4,
        DS4_MODEL_FAMILY_GLM_DSA,
        DS4_MODEL_FAMILY_QWEN35,
        DS4_MODEL_FAMILY_DEEPSEEK41,
        DS4_MODEL_FAMILY_QWEN4_EXP,
    };
    static const ds4_backend backends[] = {
        DS4_BACKEND_METAL,
        DS4_BACKEND_CUDA,
        DS4_BACKEND_CPU,
    };
    for (size_t f = 0; f < sizeof(families) / sizeof(families[0]); f++) {
        for (size_t b = 0; b < sizeof(backends) / sizeof(backends[0]); b++) {
            for (int streamed = 0; streamed <= 1; streamed++) {
                for (int tiered = 0; tiered <= 1; tiered++) {
                    ds4_lifecycle_caps_input in = {
                        .backend = backends[b],
                        .family = families[f],
                        .qwen_q4_k_s = true,
                        .ssd_streaming = streamed != 0,
                        .tiered_cuda = tiered != 0,
                        .single_device_local = true,
                    };
                    ds4_lifecycle_caps c = ds4_lifecycle_caps_compute(&in);
                    /* Vision MUST stay lazy across every family, backend, and mode. */
                    assert(c.lazy_vision);
                    /* Elastic cache reflects SSD streaming or tiered CUDA across all families. */
                    assert(c.uses_elastic_cache == (streamed || tiered));
                    /* Release-weights implies park-session invariant. */
                    if (c.can_release_weights)
                        assert(c.can_park_session);
                    /* Trim-cache only on Metal streamed Qwen4. */
                    if (c.can_trim_cache)
                        assert(backends[b] == DS4_BACKEND_METAL &&
                               families[f] == DS4_MODEL_FAMILY_QWEN4_EXP &&
                               streamed);
                }
            }
        }
    }
}

static void check_specific_family_capabilities(void) {
    /* Qwen3.8-27B Q4_K_S CUDA resident: park + weight release. */
    ds4_lifecycle_caps qwen27_cuda = ds4_lifecycle_caps_compute(&(ds4_lifecycle_caps_input){
        .backend = DS4_BACKEND_CUDA,
        .family = DS4_MODEL_FAMILY_QWEN35,
        .qwen_q4_k_s = true,
        .single_device_local = true,
    });
    assert(qwen27_cuda.can_park_session && qwen27_cuda.can_release_weights &&
           !qwen27_cuda.can_trim_cache && !qwen27_cuda.uses_elastic_cache);

    /* Qwen3.8-27B Metal streamed: park + weight release + elastic weight cache. */
    ds4_lifecycle_caps qwen27_metal = ds4_lifecycle_caps_compute(&(ds4_lifecycle_caps_input){
        .backend = DS4_BACKEND_METAL,
        .family = DS4_MODEL_FAMILY_QWEN35,
        .qwen_q4_k_s = true,
        .ssd_streaming = true,
        .single_device_local = true,
    });
    assert(qwen27_metal.can_park_session && qwen27_metal.can_release_weights &&
           qwen27_metal.uses_elastic_cache);

    /* Qwen4-35B and Flash Next CUDA tiered: park session + elastic expert cache. */
    ds4_lifecycle_caps qwen4_cuda = ds4_lifecycle_caps_compute(&(ds4_lifecycle_caps_input){
        .backend = DS4_BACKEND_CUDA,
        .family = DS4_MODEL_FAMILY_QWEN4_EXP,
        .tiered_cuda = true,
        .single_device_local = true,
    });
    assert(qwen4_cuda.can_park_session && !qwen4_cuda.can_release_weights &&
           qwen4_cuda.uses_elastic_cache && qwen4_cuda.lazy_vision);

    /* Flash Next Metal SSD-streamed: trim cache + park + weight release + elastic cache. */
    ds4_lifecycle_caps flash_metal = ds4_lifecycle_caps_compute(&(ds4_lifecycle_caps_input){
        .backend = DS4_BACKEND_METAL,
        .family = DS4_MODEL_FAMILY_QWEN4_EXP,
        .ssd_streaming = true,
        .single_device_local = true,
    });
    assert(flash_metal.can_trim_cache && flash_metal.can_park_session &&
           flash_metal.can_release_weights && flash_metal.uses_elastic_cache);

    /* Multi-GPU / distributed / ROCm / no-GPU builds: safe conservative false (except lazy_vision). */
    ds4_lifecycle_caps mgpu = ds4_lifecycle_caps_compute(&(ds4_lifecycle_caps_input){
        .backend = DS4_BACKEND_CUDA,
        .family = DS4_MODEL_FAMILY_QWEN35,
        .qwen_q4_k_s = true,
        .single_device_local = false,
    });
    assert(!mgpu.can_park_session && !mgpu.can_release_weights && mgpu.lazy_vision);

    ds4_lifecycle_caps rocm = ds4_lifecycle_caps_compute(&(ds4_lifecycle_caps_input){
        .backend = DS4_BACKEND_CUDA,
        .family = DS4_MODEL_FAMILY_QWEN35,
        .qwen_q4_k_s = true,
        .rocm_build = true,
        .single_device_local = true,
    });
    assert(!rocm.can_park_session && !rocm.can_release_weights && rocm.lazy_vision);
}

static void check_suite_handoff_policy(void) {
    /* Zero resident bytes -> no release work needed. */
    assert(!ds4_suite_chat_should_release_adapter(true, true, 1 * GIB, 0));
    assert(!ds4_suite_chat_should_release_adapter(false, false, 0, 0));

    /* Tiered/streamed MoE LLM (Qwen4-35B / Flash): ALWAYS release idle adapters
     * regardless of free VRAM so experts reclaim every available GiB. */
    assert(ds4_suite_chat_should_release_adapter(true, true, 20 * GIB, 640 * MIB));
    assert(ds4_suite_chat_should_release_adapter(true, true, 2 * GIB, 640 * MIB));

    /* Dense resident LLM on 24 GiB GPU (~3.5 GiB free < 8 GiB): release BOTH Gemma and Image. */
    assert(ds4_suite_chat_should_release_adapter(false, true, 3500 * MIB, 640 * MIB));

    /* Unknown device budget (CPU test / unrefreshed): release conservatively. */
    assert(ds4_suite_chat_should_release_adapter(false, false, 0, 640 * MIB));

    /* Dense resident LLM on 80 GiB H100 / 128 GiB Mac Studio (40 GiB free):
     * small idle adapter (0.64 GiB) stays warm; huge 28 GiB adapter still yields. */
    assert(!ds4_suite_chat_should_release_adapter(false, true, 40 * GIB, 640 * MIB));
    assert(ds4_suite_chat_should_release_adapter(false, true, 40 * GIB, 28 * GIB));
}

int main(void) {
    check_all_families_lazy_vision();
    check_specific_family_capabilities();
    check_suite_handoff_policy();
    puts("Memory policy contracts: PASS exhaustive family capabilities, lazy vision, and symmetric suite handoff");
    return 0;
}
