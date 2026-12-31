/* Stable, complete expert placement. Inspired by Strata's per-layer cache
 * quotas and host complement; no kernels or quantization are changed. */
struct stable_expert_layer {
    ds4_gpu_qwen4_expert_layout layout;
    unsigned quota;
    bool selected = false;
    std::vector<uint64_t> counts;
    std::vector<unsigned> order;
};
static std::vector<stable_expert_layer> stable_layers;
static std::unordered_map<uint64_t, size_t> stable_layer_by_gate;
static std::unordered_map<uint64_t, bool> stable_offsets;
static bool stable_prefill = true;
/* The active scores are borrowed only during one layer of a graph forward. */
static const float *reuse_scores, *reuse_classic;
#include "ds4_qwen4_reuse_cost.h"
static bool reuse_cost;
static double reuse_price;
struct reuse_cpu_sample { double wait, pairs; };
static reuse_cpu_sample reuse_cpu[DS4_QWEN4_WORKLOAD_COUNT];
static bool reuse_retain_ranked;
static uint64_t reuse_history_epoch, reuse_last_history_epoch;
static uint32_t reuse_origin, reuse_last_origin, reuse_position;
static unsigned reuse_managed_layer = UINT_MAX;
static unsigned reuse_admitted[DS4_QWEN4_REUSE_LAYERS];
static unsigned reuse_window_limit = 1;
static bool reuse_direct, reuse_ahead;
static uint64_t reuse_anticipated;
static uint64_t reuse_filtered;
static uint64_t reuse_evaluations, reuse_promotions, reuse_bypasses;

static unsigned mtp_resident_layers;
static bool mtp_resident_loaded;

static bool stable_requested(void) {
    return expert_eviction_policy_current() == EXPERT_POLICY_STABLE;
}

static void stable_reset(void) {
    stable_layers.clear(); stable_layer_by_gate.clear(); stable_offsets.clear(); stable_prefill = true;
    if (reuse_evaluations)
        fprintf(stderr, "ds4: Qwen reuse evaluated=%llu promotions=%llu bypasses=%llu\n",
            (unsigned long long)reuse_evaluations, (unsigned long long)reuse_promotions,
            (unsigned long long)reuse_bypasses);
    if (reuse_evaluations && ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
        fprintf(stderr, "ds4: Qwen reuse policy=%s filtered=%llu anticipated=%llu\n",
                reuse_direct ? "direct" : "evaluated", (unsigned long long)reuse_filtered,
                (unsigned long long)reuse_anticipated);
    reuse_ahead = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_AHEAD", 0);
    reuse_anticipated = 0;
    reuse_direct = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_DIRECT", 0);
    reuse_filtered = 0;
    reuse_scores = reuse_classic = NULL;
    reuse_cost = false;
    reuse_price = 0;
    memset(reuse_cpu, 0, sizeof(reuse_cpu));
    reuse_history_epoch = reuse_last_history_epoch = 0;
    reuse_origin = reuse_last_origin = reuse_position = 0;
    reuse_managed_layer = UINT_MAX;
    reuse_evaluations = reuse_promotions = reuse_bypasses = 0;
    std::fill_n(reuse_admitted, DS4_QWEN4_REUSE_LAYERS, 0u);
    const char *limit = getenv("DS4_QWEN4_MAMBA_PROMOTIONS_PER_WINDOW");
    reuse_window_limit = limit && !strcmp(limit, "4") ? 4u :
                         limit && !strcmp(limit, "2") ? 2u : 1u;
    mtp_resident_layers = 0; mtp_resident_loaded = false;
}

static void stable_observe(uint64_t gate, unsigned NE, unsigned T, unsigned NS, const int *ids) {
    if (T) stable_prefill = tuning_phase(T) == DS4_QWEN4_WORKLOAD_PREFILL;
    const auto found = stable_layer_by_gate.find(gate);
    if (found == stable_layer_by_gate.end()) return;
    auto &layer = stable_layers[found->second];
    if (layer.selected || NE != layer.layout.experts) return;
    for (uint64_t i = 0; i < (uint64_t)T * NS; i++)
        if (ids[i] >= 0 && (unsigned)ids[i] < NE) layer.counts[ids[i]]++;
    /* A loaded profile seeds the ranking; otherwise use the entire first
     * routed chunk, not just the last 128 rows of the recent-policy window. */
    const auto &p = layer.layout;
    const uint64_t gb = expert_row_bytes(p.gu_type, p.embd) * p.ff;
    const uint64_t db = expert_row_bytes(p.down_type, p.ff) * p.embd;
    std::sort(layer.order.begin(), layer.order.end(), [&](unsigned a, unsigned b) {
        const uint64_t pa = profile_frequency(p.gate + (uint64_t)a * gb, 0, 0);
        const uint64_t pb = profile_frequency(p.gate + (uint64_t)b * gb, 0, 0);
        if (pa != pb) return pa > pb;
        return layer.counts[a] != layer.counts[b] ? layer.counts[a] > layer.counts[b] : a < b;
    });
    for (unsigned i = 0; i < layer.quota; i++) {
        const unsigned e = layer.order[i];
        stable_offsets[p.gate + (uint64_t)e * gb] = true;
        stable_offsets[p.up + (uint64_t)e * gb] = true;
        stable_offsets[p.down + (uint64_t)e * db] = true;
    }
    layer.selected = true;
}

static uint64_t expert_placement_budget(void) {
    return expert_vram_budget_bytes(true);
}

/* Reserve the draft's complete experts inside the existing quota. No extra
 * model copy or VRAM budget: the remaining layers share the remainder. */
static void stable_prepare(const ds4_gpu_qwen4_expert_layout *layers, unsigned count, unsigned nextn) {
    if (!stable_layers.empty() || mtp_resident_loaded) return;
    const uint64_t budget = expert_placement_budget();
    uint64_t draft_bytes = 0;
    if (nextn && ds4_env_flag_enabled("DS4_CUDA_QWEN4_MTP_RESIDENT", 0)) {
        for (unsigned l = count - nextn; l < count; l++) {
            const auto &p = layers[l];
            draft_bytes += (2u * expert_row_bytes(p.gu_type, p.embd) * p.ff +
                expert_row_bytes(p.down_type, p.ff) * p.embd) * p.experts;
        }
        if (draft_bytes <= budget) mtp_resident_layers = nextn;
        else {
            fprintf(stderr, "ds4: Qwen NextN resident experts need %.2f GiB, quota %.2f GiB; bounded routing retained\n",
                draft_bytes / 1073741824.0, budget / 1073741824.0);
            draft_bytes = 0;
        }
    }
    if (!stable_requested()) return;
    uint64_t model_bytes = 0;
    for (unsigned l = 0; l < count; l++) {
        const auto &p = layers[l];
        model_bytes += (2u * expert_row_bytes(p.gu_type, p.embd) * p.ff +
            expert_row_bytes(p.down_type, p.ff) * p.embd) * p.experts;
    }
    const uint64_t other_bytes = model_bytes - draft_bytes;
    const double fraction = other_bytes ? std::min(1.0, (double)(budget - draft_bytes) / other_bytes) : 0;
    uint64_t reserved = 0, complete = 0;
    stable_layers.reserve(count); stable_layer_by_gate.reserve(count);
    for (unsigned l = 0; l < count; l++) {
        const auto &p = layers[l];
        const unsigned quota = l >= count - mtp_resident_layers ? p.experts : (unsigned)(fraction * p.experts);
        stable_expert_layer layer;
        layer.layout = p; layer.quota = quota;
        layer.counts.assign(p.experts, 0); layer.order.resize(p.experts);
        for (unsigned e = 0; e < p.experts; e++) layer.order[e] = e;
        stable_layer_by_gate[p.gate] = l;
        stable_layers.push_back(std::move(layer));
        if (l >= count - mtp_resident_layers) {
            const uint64_t gb = expert_row_bytes(p.gu_type, p.embd) * p.ff;
            const uint64_t db = expert_row_bytes(p.down_type, p.ff) * p.embd;
            for (unsigned e = 0; e < p.experts; e++) {
                stable_offsets[p.gate + (uint64_t)e * gb] = true;
                stable_offsets[p.up + (uint64_t)e * gb] = true;
                stable_offsets[p.down + (uint64_t)e * db] = true;
            }
            stable_layers.back().selected = true;
        }
        reserved += quota * (2u * expert_row_bytes(p.gu_type, p.embd) * p.ff +
            expert_row_bytes(p.down_type, p.ff) * p.embd);
        complete += quota;
    }
    stable_offsets.reserve((size_t)complete * 3u);
    fprintf(stderr, "ds4: Qwen stable placement %llu complete experts across %u layers; %.2f GiB quota, no GPU eviction\n",
        (unsigned long long)complete, count, reserved / 1073741824.0);
}
