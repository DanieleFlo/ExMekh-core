#ifndef DS4_QWEN4_RECLAIM_CUH
#define DS4_QWEN4_RECLAIM_CUH

#include <new>

namespace qwen4_cuda {

struct reclaim_candidate {
    cuda_model_arena arena;
    uint64_t latest_use = 0;
    uint64_t reload_bytes = 0;
    bool permanent = false;

    void observe(const ds4_qwen4_expert_slot &slot) {
        latest_use = std::max(latest_use, slot.last_used);
        reload_bytes += slot.capacity;
        permanent |= slot.permanent;
    }
};

static void forget_reclaimed_arenas(const std::vector<cuda_model_arena> &freed) {
    auto in_freed = [&freed](const void *ptr) {
        return std::any_of(freed.begin(), freed.end(),
                           [ptr](const cuda_model_arena &a) { return a.contains(ptr); });
    };
    for (const auto &slot : expert_slots) {
        if (!in_freed(slot.device_ptr)) continue;
        const auto range = g_model_range_by_offset.find(slot.offset);
        if (range != g_model_range_by_offset.end())
            expert_layers.record_evict(slot.offset, g_model_ranges[range->second].bytes, UINT_MAX, 0);
        expert_reserved -= slot.capacity;
    }
    expert_slots.erase(std::remove_if(expert_slots.begin(), expert_slots.end(),
        [&in_freed](const ds4_qwen4_expert_slot &slot) { return in_freed(slot.device_ptr); }),
        expert_slots.end());
    expert_slot_by_offset.clear();
    for (size_t i = 0; i < expert_slots.size(); i++)
        expert_slot_by_offset.emplace(expert_slots[i].offset, i);

    g_model_ranges.erase(std::remove_if(g_model_ranges.begin(), g_model_ranges.end(),
        [&in_freed](const cuda_model_range &range) {
            if (!in_freed(range.device_ptr)) return false;
            g_model_range_bytes -= range.bytes;
            return true;
        }), g_model_ranges.end());
    g_model_range_by_offset.clear();
    for (size_t i = 0; i < g_model_ranges.size(); i++)
        g_model_range_by_offset[g_model_ranges[i].offset] = i;

    gpu_victim_heaps.clear();
    ram_victim_heaps.clear();
    decode_rank_reset();
    g_model_cache_full = 0;
}

class reclaim_group {
    struct entry {
        cuda_model_arena arena;
        uint64_t reload_bytes;
    };
    std::vector<entry> entries;
    uint64_t total_device_bytes = 0;
    uint64_t total_reload_bytes = 0;

public:
    void add(const reclaim_candidate &c) {
        entries.push_back({c.arena, c.reload_bytes});
        total_device_bytes += c.arena.bytes;
        total_reload_bytes += c.reload_bytes;
    }

    bool empty() const { return entries.empty(); }
    uint64_t device_bytes() const { return total_device_bytes; }
    uint64_t reload_bytes() const { return total_reload_bytes; }

    ds4_status release(uint64_t *freed_bytes_out) {
        if (freed_bytes_out) *freed_bytes_out = 0;
        if (entries.empty()) return DS4_STATUS_OK;
        if (!ring_ahead_clear() || (expert_read_active && !expert_reads_finish()) ||
            !transfer_batch_end()) return DS4_STATUS_INFERENCE;
        ds4_status status = ds4_gpu_quiesce_status();
        if (status) return status;
        ds4_gpu_decode_graphs_invalidate();
        route_reset();
        decode_async.invalidate_route();

        std::vector<cuda_model_arena> freed;
        freed.reserve(entries.size());
        uint64_t freed_device = 0, freed_reload = 0;
        for (const auto &planned : entries) {
            auto arena = std::find_if(g_model_arenas.begin(), g_model_arenas.end(),
                [&planned](const cuda_model_arena &a) {
                    return a.device_ptr == planned.arena.device_ptr;
                });
            if (arena == g_model_arenas.end() || !arena->reclaimable_experts) {
                status = DS4_STATUS_NOT_RESIDENT;
                break;
            }
            const cudaError_t error = cudaFree(arena->device_ptr);
            if (!cuda_ok(error, "release Qwen routed expert arena")) {
                status = error == cudaErrorIllegalAddress || error == cudaErrorLaunchFailure ||
                         error == cudaErrorAssert ? DS4_STATUS_DEVICE_LOST : DS4_STATUS_INFERENCE;
                break;
            }
            freed.push_back(*arena);
            freed_device += planned.arena.bytes;
            freed_reload += planned.reload_bytes;
            g_model_arenas.erase(arena);
        }
        if (!freed.empty()) {
            forget_reclaimed_arenas(freed);
            entries.erase(entries.begin(), entries.begin() + freed.size());
            total_device_bytes = total_device_bytes > freed_device ? total_device_bytes - freed_device : 0;
            total_reload_bytes = total_reload_bytes > freed_reload ? total_reload_bytes - freed_reload : 0;
        }
        if (freed_bytes_out) *freed_bytes_out = freed_device;
        return status;
    }
};

} // namespace qwen4_cuda

struct ds4_gpu_qwen4_expert_reclaim {
private:
    std::vector<qwen4_cuda::reclaim_group> groups;

public:
    static ds4_status build(ds4_gpu_qwen4_expert_reclaim **out, size_t max_groups) {
        using namespace qwen4_cuda;
        *out = NULL;
        if (!max_groups || !g_qwen4_reclaimable_experts || stable_requested())
            return DS4_STATUS_OK;

        std::vector<reclaim_candidate> candidates;
        for (const auto &a : g_model_arenas)
            if (a.reclaimable_experts) candidates.push_back({a});
        for (const auto &slot : expert_slots) {
            auto it = std::find_if(candidates.begin(), candidates.end(),
                [&slot](const reclaim_candidate &c) { return c.arena.contains(slot.device_ptr); });
            if (it != candidates.end()) it->observe(slot);
        }
        candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
            [](const reclaim_candidate &c) { return c.permanent; }), candidates.end());

        uint64_t eligible_bytes = 0;
        for (const auto &c : candidates) eligible_bytes += c.arena.bytes;
        /* Keep at least half the eligible physical capacity. Near the CUDA
         * reserve, smaller tail arenas must be budgeted in bytes, not count. */
        uint64_t remaining = eligible_bytes / 2;
        if (!remaining) return DS4_STATUS_OK;
        std::stable_sort(candidates.begin(), candidates.end(),
            [](const reclaim_candidate &a, const reclaim_candidate &b) {
                return a.latest_use < b.latest_use;
            });

        auto *plan = new (std::nothrow) ds4_gpu_qwen4_expert_reclaim;
        if (!plan) return DS4_STATUS_NOMEM;
        static const uint64_t targets[] = {512ull << 20, 1ull << 30, 2ull << 30, 4ull << 30};
        size_t i = 0;
        for (uint64_t target : targets) {
            if (i == candidates.size() || plan->groups.size() == max_groups) break;
            reclaim_group group;
            while (i != candidates.size() && group.device_bytes() < target) {
                const auto &c = candidates[i++];
                if (c.arena.bytes > remaining) continue;
                remaining -= c.arena.bytes;
                group.add(c);
            }
            if (!group.empty()) plan->groups.push_back(std::move(group));
        }
        if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
            fprintf(stderr, "ds4: Qwen expert reclaim eligible_arenas=%zu eligible_bytes=%llu offered_bytes=%llu\n",
                    candidates.size(), (unsigned long long)eligible_bytes,
                    (unsigned long long)(eligible_bytes / 2 - remaining));
        *out = plan;
        return DS4_STATUS_OK;
    }

    bool query(size_t group, uint64_t *device_bytes, uint64_t *reload_bytes) const {
        if (group >= groups.size()) return false;
        if (device_bytes) *device_bytes = groups[group].device_bytes();
        if (reload_bytes) *reload_bytes = groups[group].reload_bytes();
        return true;
    }

    ds4_status release(size_t group, uint64_t *freed_bytes_out) {
        if (group >= groups.size()) return DS4_STATUS_INVALID;
        return groups[group].release(freed_bytes_out);
    }

    ds4_status release_for_shortfall(uint64_t shortfall, uint64_t *reclaimed_out) {
        if (reclaimed_out) *reclaimed_out = 0;
        size_t count = 0;
        uint64_t capacity = 0;
        for (const auto &group : groups) {
            capacity += group.device_bytes();
            count++;
            if (capacity >= shortfall) break;
        }
        /* Leave cache intact when the next operation will need parking anyway. */
        if (capacity < shortfall) return DS4_STATUS_OK;
        ds4_status status = DS4_STATUS_OK;
        for (size_t i = 0; i < count && !status; i++) {
            uint64_t freed = 0;
            status = groups[i].release(&freed);
            if (reclaimed_out) *reclaimed_out += freed;
        }
        return status;
    }
};

extern "C" ds4_status ds4_gpu_qwen4_expert_reclaim_plan(
        ds4_gpu_qwen4_expert_reclaim **out, size_t max_groups) {
    return ds4_gpu_qwen4_expert_reclaim::build(out, max_groups);
}

extern "C" bool ds4_gpu_qwen4_expert_reclaim_query(const ds4_gpu_qwen4_expert_reclaim *plan,
        size_t group, uint64_t *device_bytes, uint64_t *reload_bytes) {
    return plan && plan->query(group, device_bytes, reload_bytes);
}

extern "C" ds4_status ds4_gpu_qwen4_expert_reclaim_release(ds4_gpu_qwen4_expert_reclaim *plan,
        size_t group) {
    return plan ? plan->release(group, NULL) : DS4_STATUS_INVALID;
}

extern "C" void ds4_gpu_qwen4_expert_reclaim_close(ds4_gpu_qwen4_expert_reclaim *plan) {
    delete plan;
}

extern "C" ds4_status ds4_gpu_qwen4_expert_reclaim_idle(uint64_t shortfall,
                                                       uint64_t *reclaimed) {
    *reclaimed = 0;
    if (!shortfall) return DS4_STATUS_OK;
    ds4_gpu_qwen4_expert_reclaim *plan = NULL;
    ds4_status status = ds4_gpu_qwen4_expert_reclaim::build(&plan, SIZE_MAX);
    if (status || !plan) return status;
    status = plan->release_for_shortfall(shortfall, reclaimed);
    delete plan;
    return status;
}

#endif
