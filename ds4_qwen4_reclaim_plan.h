#ifndef DS4_QWEN4_RECLAIM_PLAN_H
#define DS4_QWEN4_RECLAIM_PLAN_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4_reclaim {

struct candidate {
    size_t index = 0;
    uint64_t device_bytes = 0;
    uint64_t reload_bytes = 0;
    uint64_t latest_use = 0;
    bool permanent = false;
};

struct group {
    std::vector<size_t> indices;
    uint64_t device_bytes = 0;
    uint64_t reload_bytes = 0;
};

struct plan_result {
    std::vector<group> groups;
    uint64_t eligible_bytes = 0;
    uint64_t offered_bytes = 0;
    size_t eligible_arenas = 0;
};

/* Pure hardware-adaptive expert reclaim bucketing (independent of CUDA).
 * Reclaims up to 85% of non-permanent eligible expert arenas, ordered coldest
 * first. For bounded executor callers (max_groups <= 16), packs arenas into at
 * most 6 geometric buckets spanning the full reclaim budget so 2^N victim
 * search stays sub-millisecond across 12 GiB .. 80+ GiB GPUs. For direct
 * shortfall callers (max_groups > 16), preserves per-arena granularity so
 * vision/idle reclaim frees only the minimal prefix needed. */
static inline plan_result build_plan(const std::vector<candidate> &input,
                                     size_t max_groups) {
    plan_result out;
    if (!max_groups) return out;

    std::vector<candidate> eligible;
    eligible.reserve(input.size());
    for (const auto &c : input) {
        if (c.permanent || !c.device_bytes) continue;
        eligible.push_back(c);
        out.eligible_bytes += c.device_bytes;
    }
    out.eligible_arenas = eligible.size();
    if (eligible.empty()) return out;

    std::stable_sort(eligible.begin(), eligible.end(),
        [](const candidate &a, const candidate &b) {
            return a.latest_use < b.latest_use;
        });

    /* Keep at least ~15% of eligible capacity hot in VRAM, while allowing a
     * 2-arena cache to yield its colder arena on small GPUs. */
    uint64_t max_reclaim = (out.eligible_bytes * 17ull) / 20ull;
    if (eligible.size() >= 2 && max_reclaim < eligible[0].device_bytes)
        max_reclaim = eligible[0].device_bytes;
    if (!max_reclaim) return out;

    if (max_groups > 16u) {
        uint64_t remaining = max_reclaim;
        for (const auto &c : eligible) {
            if (out.groups.size() >= max_groups) break;
            if (c.device_bytes > remaining) continue;
            remaining -= c.device_bytes;
            group g;
            g.indices.push_back(c.index);
            g.device_bytes = c.device_bytes;
            g.reload_bytes = c.reload_bytes;
            out.offered_bytes += c.device_bytes;
            out.groups.push_back(std::move(g));
        }
        return out;
    }

    const size_t bucket_cap = std::min<size_t>(max_groups, 6u);
    const uint64_t denom = (UINT64_C(1) << bucket_cap) - 1ull;
    const uint64_t min_unit = UINT64_C(256) << 20;
    uint64_t target = std::max<uint64_t>(min_unit, (max_reclaim + denom - 1ull) / denom);

    uint64_t remaining = max_reclaim;
    size_t i = 0;
    while (i < eligible.size() && out.groups.size() < bucket_cap && remaining > 0) {
        const bool last_bucket = (out.groups.size() + 1u == bucket_cap);
        const uint64_t bucket_target = last_bucket ? remaining : std::min(target, remaining);
        group g;
        while (i < eligible.size() && g.device_bytes < bucket_target) {
            const auto &c = eligible[i++];
            if (c.device_bytes > remaining) continue;
            remaining -= c.device_bytes;
            g.indices.push_back(c.index);
            g.device_bytes += c.device_bytes;
            g.reload_bytes += c.reload_bytes;
        }
        if (!g.indices.empty()) {
            out.offered_bytes += g.device_bytes;
            out.groups.push_back(std::move(g));
        }
        if (target <= UINT64_MAX / 2u) target *= 2u;
    }
    return out;
}

} // namespace qwen4_reclaim

#endif
