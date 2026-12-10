#ifndef DS4_QWEN4_RECLAIM_CUH
#define DS4_QWEN4_RECLAIM_CUH

#include "ds4_qwen4_reclaim_plan.h"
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

static ds4_status demote_reclaimed_arenas(const std::vector<cuda_model_arena> &arenas,
                                          uint64_t *demoted_bytes_out) {
    if (demoted_bytes_out) *demoted_bytes_out = 0;
    expert_ram_ensure_configured();
    if (!ram_budget || arenas.empty()) return DS4_STATUS_OK;

    auto in_arenas = [&arenas](const void *ptr) {
        return std::any_of(arenas.begin(), arenas.end(),
                           [ptr](const cuda_model_arena &a) { return a.contains(ptr); });
    };
    struct demote_item {
        size_t slot_idx;
        const void *host_base;
        uint64_t bytes;
        uint64_t frequency;
        uint64_t last_used;
    };
    std::vector<demote_item> items;
    for (size_t i = 0; i < expert_slots.size(); i++) {
        const auto &slot = expert_slots[i];
        if (slot.permanent || !in_arenas(slot.device_ptr)) continue;
        if (ram_slot_by_offset.find(slot.offset) != ram_slot_by_offset.end()) continue;
        const auto range = g_model_range_by_offset.find(slot.offset);
        if (range == g_model_range_by_offset.end()) continue;
        const auto &r = g_model_ranges[range->second];
        if (r.device_ptr != slot.device_ptr || !r.arena_allocated || !tiered_cache(r.host_base))
            continue;
        items.push_back({i, r.host_base, r.bytes, slot.frequency, slot.last_used});
    }
    if (items.empty()) return DS4_STATUS_OK;

    /* Demote hottest reclaimed experts first so bounded RAM keeps the highest
     * value working set for fast PCIe reload on chat return. */
    std::stable_sort(items.begin(), items.end(),
        [](const demote_item &a, const demote_item &b) {
            if (a.frequency != b.frequency) return a.frequency > b.frequency;
            return a.last_used > b.last_used;
        });

    if (++expert_epoch == 0) {
        expert_epoch = 1;
        for (auto &slot : expert_slots) slot.last_used = slot.pinned_epoch = 0;
        for (auto &slot : ram_slots) slot.last_used = slot.pinned_epoch = 0;
    }
    gpu_victim_heaps.clear();
    ram_victim_heaps.clear();
    decode_rank_reset();

    if (!expert_copy_stream &&
        !cuda_ok(cudaStreamCreateWithFlags(&expert_copy_stream, cudaStreamNonBlocking),
                 "Qwen reclaim demotion stream"))
        return DS4_STATUS_INFERENCE;

    uint64_t demoted = 0;
    for (const auto &item : items) {
        const auto &slot = expert_slots[item.slot_idx];
        bool did_demote = false;
        if (!expert_demote_if_valuable(item.host_base, slot, item.bytes,
                                       expert_copy_stream, &did_demote))
            return DS4_STATUS_INFERENCE;
        if (did_demote) demoted += item.bytes;
    }
    /* Complete all D2H copies before cudaFree releases the source arenas. */
    if (demoted && !cuda_ok(cudaStreamSynchronize(expert_copy_stream),
                            "sync Qwen reclaim RAM demotion"))
        return DS4_STATUS_INFERENCE;
    if (demoted_bytes_out) *demoted_bytes_out = demoted;
    return DS4_STATUS_OK;
}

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

        /* Verify every planned arena is still live before demoting or freeing
         * so an invalidated plan fails atomically without partial churn. */
        std::vector<cuda_model_arena> live;
        live.reserve(entries.size());
        for (const auto &planned : entries) {
            auto arena = std::find_if(g_model_arenas.begin(), g_model_arenas.end(),
                [&planned](const cuda_model_arena &a) {
                    return a.device_ptr == planned.arena.device_ptr;
                });
            if (arena == g_model_arenas.end() || !arena->reclaimable_experts)
                return DS4_STATUS_NOT_RESIDENT;
            live.push_back(*arena);
        }
        uint64_t demoted_bytes = 0;
        status = demote_reclaimed_arenas(live, &demoted_bytes);
        if (status) return status;

        std::vector<cuda_model_arena> freed;
        freed.reserve(entries.size());
        uint64_t freed_device = 0, freed_reload = 0;
        for (size_t idx = 0; idx < entries.size(); idx++) {
            const auto &planned = entries[idx];
            const cudaError_t error = cudaFree(live[idx].device_ptr);
            if (!cuda_ok(error, "release Qwen routed expert arena")) {
                status = error == cudaErrorIllegalAddress || error == cudaErrorLaunchFailure ||
                         error == cudaErrorAssert ? DS4_STATUS_DEVICE_LOST : DS4_STATUS_INFERENCE;
                break;
            }
            freed.push_back(live[idx]);
            freed_device += planned.arena.bytes;
            freed_reload += planned.reload_bytes;
            g_model_arenas.erase(std::remove_if(g_model_arenas.begin(), g_model_arenas.end(),
                [&](const cuda_model_arena &a) { return a.device_ptr == live[idx].device_ptr; }),
                g_model_arenas.end());
        }
        if (!freed.empty()) {
            forget_reclaimed_arenas(freed);
            entries.erase(entries.begin(), entries.begin() + freed.size());
            total_device_bytes = total_device_bytes > freed_device ? total_device_bytes - freed_device : 0;
            total_reload_bytes = total_reload_bytes > freed_reload ? total_reload_bytes - freed_reload : 0;
            if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
                fprintf(stderr, "ds4: Qwen expert reclaim freed_bytes=%llu demoted_to_ram_bytes=%llu\n",
                        (unsigned long long)freed_device, (unsigned long long)demoted_bytes);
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
        /* EXPERT_POLICY=stable keeps stable_offsets intact across reclaim so
         * chat return reloads the exact complete triplets (from RAM if demoted). */
        if (!max_groups || !g_qwen4_reclaimable_experts)
            return DS4_STATUS_OK;

        std::vector<reclaim_candidate> candidates;
        for (const auto &a : g_model_arenas)
            if (a.reclaimable_experts) candidates.push_back({a});
        for (const auto &slot : expert_slots) {
            auto it = std::find_if(candidates.begin(), candidates.end(),
                [&slot](const reclaim_candidate &c) { return c.arena.contains(slot.device_ptr); });
            if (it != candidates.end()) it->observe(slot);
        }

        std::vector<qwen4_reclaim::candidate> plan_input;
        plan_input.reserve(candidates.size());
        for (size_t i = 0; i < candidates.size(); i++) {
            plan_input.push_back({i, candidates[i].arena.bytes,
                                  candidates[i].reload_bytes,
                                  candidates[i].latest_use,
                                  candidates[i].permanent});
        }
        const qwen4_reclaim::plan_result built =
            qwen4_reclaim::build_plan(plan_input, max_groups);
        if (built.groups.empty()) return DS4_STATUS_OK;

        auto *plan = new (std::nothrow) ds4_gpu_qwen4_expert_reclaim;
        if (!plan) return DS4_STATUS_NOMEM;
        plan->groups.reserve(built.groups.size());
        for (const auto &bg : built.groups) {
            reclaim_group group;
            for (size_t idx : bg.indices) group.add(candidates[idx]);
            if (!group.empty()) plan->groups.push_back(std::move(group));
        }
        if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
            fprintf(stderr, "ds4: Qwen expert reclaim eligible_arenas=%zu eligible_bytes=%llu offered_bytes=%llu groups=%zu\n",
                    built.eligible_arenas, (unsigned long long)built.eligible_bytes,
                    (unsigned long long)built.offered_bytes, plan->groups.size());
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
