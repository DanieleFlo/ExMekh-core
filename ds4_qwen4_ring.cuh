/* Whole-expert prefill groups. The original GU/down kernels and final slot
 * reduction are unchanged; only their order and copy dependencies differ. */
namespace qwen4_cuda {
struct ring_ahead_state {
    const void *map = NULL;
    uint64_t size = 0, offsets[3] = {}, bytes[3] = {};
    unsigned NE = 0, T = 0, width = 0, groups = 0;
    bool active = false, ranked = false;
    uint32_t position = 0, layer = 0;
    unsigned reserved = 0;
    uint64_t file_advised = 0, ram_prefetched = 0;
    unsigned rank_count = 0;
    uint8_t ranks[DS4_QWEN4_REUSE_EXPERTS] = {};
    std::vector<const char *> pointers;
    std::vector<uint64_t> copied;
    std::vector<unsigned> staged_slot;
};
static ring_ahead_state ring_ahead;
static cudaEvent_t ring_ranked_ready;
static uint64_t ring_ahead_groups, ring_ahead_bytes, ring_ahead_unused;
/* Engine hints only: the real router always decides which slots compute.
 * A domain change merely defers an unpredicted transfer to its normal path. */
static std::unordered_map<uint64_t, std::vector<unsigned char>> ring_last_routes;

/* One Linux residency query per projection. The model mapping owns all
 * of these pages. Page-cache pointers remain valid only for this call. */
struct ring_model_pages {
    struct range {
        uint64_t base = 0;
        std::vector<unsigned char> resident;
    } ranges[3];
    uint64_t page = 0;

    ring_model_pages(const void *map, const uint64_t offsets[3],
                     const uint64_t bytes[3], unsigned experts) {
#if defined(__linux__)
        if (!experts || g_model_direct_fd >= 0 || g_model_fd_host_base != map) return;
        const long size = sysconf(_SC_PAGESIZE);
        if (size <= 0) return;
        page = (uint64_t)size;
        for (unsigned w = 0; w < 3; ++w) {
            auto &r = ranges[w];
            r.base = offsets[w] - offsets[w] % page;
            const size_t span = (size_t)(offsets[w] - r.base + bytes[w]*experts);
            r.resident.resize((span + page - 1u)/page);
            if (mincore((char *)map + r.base, span, r.resident.data()) != 0) r.resident.clear();
        }
#else
        (void)map; (void)offsets; (void)bytes; (void)experts;
#endif
    }

    bool contains(unsigned w, uint64_t offset, uint64_t bytes) const {
        const auto &r = ranges[w];
        if (!page || r.resident.empty()) return false;
        const uint64_t first = (offset-r.base)/page;
        const uint64_t last = (offset-r.base+bytes-1u)/page;
        return last < r.resident.size() && std::all_of(r.resident.begin()+first,
            r.resident.begin()+last+1u, [](unsigned char mask) { return mask & 1u; });
    }
};

static bool ring_enabled(const void *map) {
    return tiered_cache(map) && ds4_env_flag_enabled("DS4_CUDA_QWEN4_PREFILL_RING", 1);
}

static unsigned ring_width(unsigned NE, uint64_t gb, uint64_t db) {
    uint64_t budget = 128ull * 1048576ull;
    const char *env = getenv("DS4_CUDA_QWEN4_PREFILL_RING_MB");
    if (env && *env) {
        char *end = NULL; const uint64_t mb = strtoull(env, &end, 10);
        if (*env != '-' && end != env && !*end && mb >= 1u && mb <= 1024u)
            budget = mb * 1048576ull;
    }
    const uint64_t blob = 2u*gb + db;
    return blob && blob <= budget/2u ? (unsigned)std::min<uint64_t>(NE, budget/(2u*blob)) : 0;
}

static int ring_ahead_clear(void) {
    if (ring_ahead.active && !cuda_ok(cudaStreamSynchronize(expert_copy_stream),
                                     "Qwen abandoned ahead uploads drained")) return 0;
    ring_ahead.active = false;
    return 1;
}
static void ring_ahead_reset(void) {
    (void)ring_ahead_clear();
    if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
        fprintf(stderr, "ds4: Qwen prefill ahead_groups=%llu ahead_bytes=%llu unrouted_bytes=%llu\n",
            (unsigned long long)ring_ahead_groups, (unsigned long long)ring_ahead_bytes,
            (unsigned long long)ring_ahead_unused);
    ring_ahead = ring_ahead_state{};
    if (ring_ranked_ready) (void)cudaEventDestroy(ring_ranked_ready);
    ring_ranked_ready = NULL;
    ring_last_routes.clear();
    ring_ahead_groups = ring_ahead_bytes = ring_ahead_unused = 0;
}
} // namespace qwen4_cuda

namespace qwen4_cuda {
static int tuning_config(unsigned T, float *fraction, unsigned *workers);
/* IQ2_XXS + Q2_K experts at any batch, Q8_0 experts for decode rows only. */
static bool hybrid_supports(unsigned gu_type, unsigned down_type, unsigned T) {
    return (gu_type == 16u && down_type == 10u && T <= 8192u) ||
           (gu_type == 8u && down_type == 8u && T <= 8u);
}
/* The CPU/GPU scheduler places this batch, so the ring must not load it too. */
static bool hybrid_serves(unsigned gu_type, unsigned down_type, unsigned T) {
    float fraction; unsigned workers;
    return ds4_env_flag_enabled("DS4_CUDA_QWEN4_HYBRID_MOE", 0) &&
           hybrid_supports(gu_type, down_type, T) && tuning_config(T, &fraction, &workers) > 0;
}
}

extern "C" int ds4_gpu_qwen4_moe_prefill_ahead(const void *map, uint64_t size,
        uint64_t go, uint64_t uo, uint64_t doff, uint32_t gu_type, uint32_t down_type,
        uint32_t NE, uint32_t T, uint32_t E, uint32_t F) {
    using namespace qwen4_cuda;
    if (!ring_ahead_clear()) return 0;
    if (!ds4_env_flag_enabled("DS4_CUDA_QWEN4_PREFILL_AHEAD", 0) ||
        !ring_enabled(map) ||
        hybrid_serves(gu_type, down_type, T)) return 1;
    unsigned minimum = 1024u;
    const char *env = getenv("DS4_CUDA_QWEN4_PREFILL_AHEAD_MIN");
    if (env && *env) {
        char *end = NULL; const unsigned long value = strtoul(env, &end, 10);
        if (*env != '-' && end != env && !*end && value >= 9u && value <= 8192u) minimum = (unsigned)value;
    }
    if (T < minimum || E > 65536u || F > 65536u) return 1;
    const uint64_t gb = expert_row_bytes(gu_type, E)*F, db = expert_row_bytes(down_type, F)*E;
    if (!NE || NE > 512u || !E || !F || !gb || !db ||
        go > size || gb*NE > size-go || uo > size || gb*NE > size-uo ||
        doff > size || db*NE > size-doff) return 0;
    const bool all = ds4_env_flag_enabled("DS4_CUDA_QWEN4_PREFILL_AHEAD_ALL", 0);
    const auto history = ring_last_routes.find(go);
    /* Unlike Strata's pack, the local router leaves many experts unused even
     * at 4K. Avoid a speculative upload on the first cold chunk; subsequent
     * chunks reuse its observed working set, with ordinary misses as fallback. */
    if (!all && (history == ring_last_routes.end() || history->second.size() != NE)) return 1;
    const unsigned width = ring_width(NE, gb, db);
    if (!width) return 1;
    const unsigned groups = (NE+width-1u)/width;
    if (!expert_group_ensure(NE, groups, 3) || !expert_reads_finish()) return 0;
    auto &cache = g_stream_selected_cache;
    cache.logical_tier = 0;
    const uint64_t group_bytes = width*(2u*gb+db), table = (2u*group_bytes+255u)&~255ull;
    if (!cuda_stream_selected_ensure_bytes(&cache.prefill_ptr, &cache.prefill_capacity,
            table+(uint64_t)NE*3u*sizeof(char *), "Qwen bounded ahead ring")) return 0;
    ring_ahead.ranked = false;
    ring_ahead.map = map; ring_ahead.size = size; ring_ahead.NE = NE; ring_ahead.T = T;
    ring_ahead.width = width; ring_ahead.groups = std::min(groups, 2u);
    ring_ahead.pointers.resize((uint64_t)NE*3u);
    std::fill(ring_ahead.pointers.begin(), ring_ahead.pointers.end(), nullptr);
    ring_ahead.copied.assign(NE, 0);
    const uint64_t offsets[] = {go, uo, doff}, bytes[] = {gb, gb, db};
    std::copy(offsets, offsets+3, ring_ahead.offsets); std::copy(bytes, bytes+3, ring_ahead.bytes);
    transfer_workload_rows = T;
    ring_ahead.active = true;
    const cudaStream_t copy = expert_copy_stream;
    /* Leave the previous consumer's epoch pinned. The copy stream waits on
     * each physical buffer; only routing later advances the cache epoch. */
    const bool pageable_batch = expert_ram_is_pageable();
    for (unsigned group = 0; group < ring_ahead.groups; ++group) {
        if (!cuda_ok(cudaStreamWaitEvent(copy, expert_group_consumed[group], 0), "Qwen ahead buffer lifetime") ||
            (pageable_batch && !transfer_batch_begin(copy))) goto failed;
        char *base = cache.prefill_ptr+group*group_bytes;
        const unsigned first = group*width, last = std::min(first+width, NE);
        for (unsigned w = 0; w < 3; ++w) for (unsigned e = first; e < last; ++e) {
            if (!all && !history->second[e]) continue;
            const uint64_t off = offsets[w]+e*bytes[w];
            const auto hit = expert_slot_by_offset.find(off);
            const char *ptr = NULL;
            if (hit != expert_slot_by_offset.end()) {
                ptr = expert_cache_touch(off);
            } else {
                char *dst = base+w*width*gb+(e-first)*bytes[w];
                if (!expert_transfer(map, off, bytes[w], dst, copy)) goto failed;
                ptr = dst; ring_ahead_bytes += bytes[w]; ring_ahead.copied[e] += bytes[w];
            }
            ring_ahead.pointers[(uint64_t)w*NE+e] = ptr;
        }
        if (pageable_batch && !transfer_batch_end()) goto failed;
        ring_ahead_groups++;
    }
    return 1;
failed:
    (void)transfer_batch_end(); (void)ring_ahead_clear();
    return 0;
}

/* Extra slots start in the suffix of buffer zero. The actual route
 * keeps used candidates live and makes unrouted slots available again. */
extern "C" int ds4_gpu_qwen4_moe_prefill_ranked(const void *map, uint64_t size,
        uint64_t go, uint64_t uo, uint64_t down, uint32_t gu_type, uint32_t down_type,
        uint32_t NE, uint32_t T, uint32_t E, uint32_t F,
        const uint8_t *ranks, uint32_t rank_count, uint32_t position, uint32_t layer) {
    using namespace qwen4_cuda;
    if (!ring_ahead_clear()) return 0;
    if (!ring_enabled(map) || NE != DS4_QWEN4_REUSE_EXPERTS || T <= 8u || !ranks ||
        rank_count < DS4_QWEN4_MAMBA_TOP || rank_count > NE ||
        hybrid_serves(gu_type, down_type, T)) return 1;
    const uint64_t gb = expert_row_bytes(gu_type, E)*F, db = expert_row_bytes(down_type, F)*E;
    const uint64_t offsets[] = {go, uo, down}, bytes[] = {gb, gb, db};
    for (unsigned w = 0; w < 3; ++w)
        if (!bytes[w] || offsets[w] > size || bytes[w] > (size-offsets[w])/NE) return 0;
    const unsigned width = ring_width(NE, gb, db);
    if (!width || !expert_reads_finish()) return 1;
    transfer_workload_rows = T;
    ring_ahead.map = map; ring_ahead.size = size; ring_ahead.NE = NE; ring_ahead.T = T;
    ring_ahead.width = width; ring_ahead.groups = 0;
    ring_ahead.position = position; ring_ahead.layer = layer;
    ring_ahead.reserved = 0; ring_ahead.file_advised = 0; ring_ahead.ram_prefetched = 0;
    ring_ahead.ranked = true;
    std::copy(offsets, offsets+3, ring_ahead.offsets);
    std::copy(bytes, bytes+3, ring_ahead.bytes);
    ring_ahead.rank_count = rank_count;
    std::copy(ranks, ranks+rank_count, ring_ahead.ranks);
    ring_ahead.pointers.assign((uint64_t)NE*3u, nullptr);
    ring_ahead.copied.assign(NE, 0);
    ring_ahead.staged_slot.assign(NE, width);
    ring_ahead.active = true;
    unsigned staging = 0;
    /* The default reserves a fraction of the existing runtime staging pool.
     * A value of zero records the same rankings and tiers in shadow mode. */
    unsigned slots = width/4u;
    const char *limit = getenv("DS4_QWEN4_MAMBA_STAGE_SLOTS");
    if (limit && *limit) {
        char *end = NULL; const unsigned long n = strtoul(limit, &end, 10);
        if (*limit != '-' && end != limit && !*end) slots = std::min<unsigned long>(n, width/2u);
    }
    unsigned transfer_top = rank_count;
    const char *top = getenv("DS4_QWEN4_MAMBA_TRANSFER_TOP");
    if (top && *top) {
        char *end = NULL; const unsigned long k = strtoul(top, &end, 10);
        if (*top != '-' && end != top && !*end && k && k <= rank_count)
            transfer_top = (unsigned)k;
    }
    const bool advise = slots && g_model_direct_fd < 0 && g_model_fd >= 0 &&
                        ds4_env_flag_enabled("DS4_QWEN4_MAMBA_READAHEAD", 0);
    const uint64_t blob = 2u*gb + db;
    uint64_t host_available = 0;
    uint64_t file_budget = advise && ds4_linux_nonmovable_memory(&host_available)
        ? std::min((uint64_t)slots*blob, host_available/256u) : 0;
    const ring_model_pages pages(map, offsets, bytes, slots ? NE : 0u);
    const unsigned ram_limit = slots && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_RAM_PREFETCH", 1) &&
        expert_reads_start() ? std::min(slots*3u, expert_read_workers) : 0u;
    cudaStream_t copy = expert_copy_stream;
    const bool pageable = expert_ram_is_pageable() || pages.page;
    for (unsigned i = 0; i < transfer_top; ++i) {
        if (staging >= slots && file_budget < std::min(gb, db) &&
            expert_read_offsets.size() >= ram_limit) break;
        const unsigned e = ranks[i];
        unsigned vram = 0, ram = 0;
        for (unsigned w = 0; w < 3; ++w) {
            const uint64_t off = offsets[w] + e*bytes[w];
            if (expert_slot_by_offset.count(off)) ++vram;
            else if (ram_slot_by_offset.count(off) || pages.contains(w, off, bytes[w])) ++ram;
        }
        if (vram == 3) continue;
        if (vram + ram < 3) {
            for (unsigned w = 0; w < 3; ++w) {
                const uint64_t off = offsets[w] + e*bytes[w];
                if (expert_slot_by_offset.count(off) || ram_slot_by_offset.count(off) ||
                    pages.contains(w, off, bytes[w])) continue;
                if (expert_read_offsets.size() < ram_limit) {
                    expert_read_offsets.push_back(off);
                    expert_read_sizes.push_back(bytes[w]);
                    continue;
                }
#if defined(__linux__)
                if (bytes[w] <= file_budget &&
                    !posix_fadvise(g_model_fd, (off_t)off, (off_t)bytes[w], POSIX_FADV_WILLNEED)) {
                    file_budget -= bytes[w]; ring_ahead.file_advised += bytes[w];
                }
#endif
            }
            continue;
        }
        if (staging >= slots) continue;
        if (!staging) {
            if (!expert_group_ensure(NE, 2u, 3) ||
                (!ring_ranked_ready && !cuda_ok(cudaEventCreateWithFlags(&ring_ranked_ready,
                    cudaEventDisableTiming), "Qwen ranked ready event"))) goto failed;
            copy = expert_copy_stream;
            auto &cache = g_stream_selected_cache;
            const uint64_t table = (2u*width*blob + 255u) & ~255ull;
            if (!cuda_stream_selected_ensure_bytes(&cache.prefill_ptr, &cache.prefill_capacity,
                    table + (uint64_t)NE*3u*sizeof(char *), "Qwen ranked prefill ring") ||
                !cuda_ok(cudaStreamWaitEvent(copy, expert_group_consumed[0], 0), "Qwen ranked prior consumer") ||
                !cuda_ok(cudaStreamWaitEvent(copy, expert_group_consumed[1], 0), "Qwen ranked prior consumer") ||
                (pageable && !transfer_batch_begin(copy))) goto failed;
        }
        for (unsigned w = 0; w < 3; ++w) {
            const uint64_t off = offsets[w] + e*bytes[w];
            if (expert_slot_by_offset.count(off)) continue;
            char *dst = g_stream_selected_cache.prefill_ptr + w*width*gb + (width-1u-staging)*bytes[w];
            if (ram_slot_by_offset.count(off)) {
                if (!expert_transfer(map, off, bytes[w], dst, copy, false)) goto failed;
            } else {
                if (!transfer_upload(dst, (const char *)map + off, bytes[w], copy)) goto failed;
                expert_account_h2d(off, bytes[w], false);
            }
            ring_ahead.pointers[(uint64_t)w*NE+e] = dst;
            ring_ahead.copied[e] += bytes[w];
        }
        ring_ahead.staged_slot[e] = width-1u-staging;
        ++staging;
    }
    if (staging && ((pageable && !transfer_batch_end()) ||
        !cuda_ok(cudaEventRecord(ring_ranked_ready, copy), "Qwen ranked ready"))) goto failed;
    ring_ahead.reserved = staging;
    if (!expert_read_offsets.empty()) {
        expert_reads_pump(true);
        for (const auto &read : expert_read_requests)
            if (read.active && read.speculative) ring_ahead.ram_prefetched += read.bytes;
        expert_read_offsets.clear(); expert_read_sizes.clear(); expert_read_cursor = 0;
    }
    return 1;
failed:
    (void)transfer_batch_end();
    (void)expert_reads_finish();
    return ring_ahead_clear();
}

static void ring_tier_report(const qwen4_cuda::ring_ahead_state &plan, bool ready,
                             const int *ids, const int *uses, unsigned ns) {
    using namespace qwen4_cuda;
    const unsigned ne = plan.NE, rows = plan.T;
    const ring_model_pages pages(plan.map, plan.offsets, plan.bytes, ne);
    unsigned rank[256], residency[256], catalogue[4] = {};
    std::fill(rank, rank+256, DS4_QWEN4_REUSE_EXPERTS);
    for (unsigned i = 0; i < plan.rank_count; ++i) rank[plan.ranks[i]] = i;
    uint64_t h2d = 0, used = 0;
    for (unsigned e = 0; e < ne; ++e) {
        unsigned vram = 0, ram = 0, page_cache = 0;
        for (unsigned w = 0; w < 3; ++w) {
            const uint64_t off = plan.offsets[w] + e*plan.bytes[w];
            if ((ready && plan.pointers[(uint64_t)w*ne+e]) || expert_slot_by_offset.count(off)) ++vram;
            else if (ram_slot_by_offset.count(off) &&
                     std::none_of(expert_read_requests, expert_read_requests+DS4_READ_QUEUE_DEPTH,
                         [off](const expert_read_request &r) { return r.active && r.offset == off; })) ++ram;
            else if (pages.contains(w, off, plan.bytes[w])) ++page_cache;
        }
        residency[e] = vram == 3 ? 0u : (vram + ram == 3 ? 1u : (vram + ram + page_cache == 3 ? 2u : 3u));
        catalogue[residency[e]]++;
        if (!plan.copied.empty()) {
            h2d += plan.copied[e];
            if (uses[e]) used += plan.copied[e];
        }
    }
    const unsigned prefix = std::min(rows, 120u);
    unsigned first[3] = {}, all[3] = {}, tiers[3][4] = {};
    const unsigned k[] = {32, 64, DS4_QWEN4_MAMBA_TOP};
    for (unsigned t = 0; t < rows*ns; ++t) {
        const unsigned e = ids[t];
        if (e >= ne) continue;
        for (unsigned j = 0; j < 3; ++j) if (rank[e] < k[j]) {
            ++all[j]; if (t < prefix*ns) ++first[j];
        }
    }
    for (unsigned j = 0; j < 3; ++j)
        for (unsigned i = 0; i < k[j]; ++i) ++tiers[j][residency[plan.ranks[i]]];
    fprintf(stderr, "ds4: Mamba tiers pos=%u layer=%u rows=%u events=%u/%u recall=%u/%u/%u all=%u/%u/%u catalog=%u/%u/%u/%u top32=%u/%u/%u/%u top64=%u/%u/%u/%u top90=%u/%u/%u/%u stage=%u ready=%u H2D=%llu used=%llu advice=%llu ram_read=%llu\n",
            plan.position, plan.layer, rows, prefix*ns, rows*ns,
            first[0], first[1], first[2], all[0], all[1], all[2],
            catalogue[0], catalogue[1], catalogue[2], catalogue[3],
            tiers[0][0], tiers[0][1], tiers[0][2], tiers[0][3],
            tiers[1][0], tiers[1][1], tiers[1][2], tiers[1][3],
            tiers[2][0], tiers[2][1], tiers[2][2], tiers[2][3],
            plan.reserved, ready, (unsigned long long)h2d, (unsigned long long)used,
            (unsigned long long)plan.file_advised, (unsigned long long)plan.ram_prefetched);
}

static void ring_ranked_report(const int *ids, const int *uses, unsigned ns) {
    using namespace qwen4_cuda;
    if (!ds4_env_flag_enabled("DS4_QWEN4_MAMBA_TIER_STATS", 0)) return;
    const bool ready = ring_ahead.reserved && cudaEventQuery(ring_ranked_ready) == cudaSuccess;
    ring_tier_report(ring_ahead, ready, ids, uses, ns);
}

static void ring_reuse_report(const void *map, uint64_t gate, uint64_t up, uint64_t down,
                             uint64_t gu_bytes, uint64_t down_bytes, unsigned experts,
                             unsigned rows, unsigned kept, const int *ids, const int *uses) {
    using namespace qwen4_cuda;
    const char *interval = getenv("DS4_QWEN4_MAMBA_REUSE_TIER_INTERVAL");
    if (!interval || experts != DS4_QWEN4_REUSE_EXPERTS) return;
    char *end = NULL;
    const unsigned long every = strtoul(interval, &end, 10);
    if (*interval == '-' || *end || !every || (uint64_t(reuse_position) + rows) % every) return;
    const auto found = stable_layer_by_gate.find(gate);
    if (found == stable_layer_by_gate.end() || found->second >= DS4_QWEN4_REUSE_LAYERS) return;
    const float *score = reuse_scores + found->second * experts;
    unsigned order[DS4_QWEN4_REUSE_EXPERTS];
    for (unsigned e = 0; e < experts; ++e) order[e] = e;
    std::partial_sort(order, order + DS4_QWEN4_MAMBA_TOP, order + experts,
                      [score](unsigned a, unsigned b) {
                          return score[a] != score[b] ? score[a] > score[b] : a < b;
                      });

    ring_ahead_state sample;
    sample.map = map;
    sample.offsets[0] = gate; sample.offsets[1] = up; sample.offsets[2] = down;
    sample.bytes[0] = sample.bytes[1] = gu_bytes; sample.bytes[2] = down_bytes;
    sample.NE = experts; sample.T = rows;
    sample.position = reuse_position; sample.layer = found->second;
    sample.rank_count = DS4_QWEN4_MAMBA_TOP;
    for (unsigned k = 0; k < DS4_QWEN4_MAMBA_TOP; ++k) sample.ranks[k] = (uint8_t)order[k];
    ring_tier_report(sample, false, ids, uses, kept);
}


extern "C" int ds4_gpu_qwen4_moe_prefill_ring_tensor(ds4_gpu_tensor *mid,
        ds4_gpu_tensor *part, const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists,
        const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t go, uint64_t uo, uint64_t doff, uint32_t gu_type, uint32_t down_type,
        uint32_t NE, uint32_t T, uint32_t NS, uint32_t E, uint32_t F, uint32_t cap) {
    using namespace qwen4_cuda;
    if (!ring_enabled(map) || T <= 8u) return -1;
    if (E > 65536u || F > 65536u) return -1;
    transfer_workload_rows = T;
    const uint64_t gb = expert_row_bytes(gu_type, E) * F;
    const uint64_t db = expert_row_bytes(down_type, F) * E;
    if (!NE || NE > 512u || !NS || NS > NE || !E || !F || !gb || !db || cap < T ||
        !tensor(mid, (uint64_t)T*NS*F*4) || !tensor(part, (uint64_t)T*NS*E*4) ||
        !tensor(x, (uint64_t)T*E*4) || !tensor(lists, (uint64_t)NE*cap*4) ||
        !tensor(counts, (uint64_t)NE*4) ||
        go > size || gb*NE > size-go || uo > size || gb*NE > size-uo ||
        doff > size || db*NE > size-doff) return 0;
    const unsigned width = ring_width(NE, gb, db);
    if (!width) return -1;
    const cudaStream_t stream = cuda_decode_stream();
    /* Also drains consumers of the previous layer before any cache pin is
     * relaxed. An external, prebuilt list still uses the legacy API. */
    if (route_lists != lists->ptr || route_counts != counts->ptr || !route_selected ||
        route_T != T || route_NS != NS || route_NE != NE || route_cap != cap) return -1;
    if (route_ready) {
        if (!cuda_ok(cudaStreamSynchronize(stream), "Qwen prior ring consumers")) return 0;
    } else if (!route_read(route_selected, T, NS, NE, stream)) {
        return 0;
    }
    route_ready = true;
    const int *ids = route_host;
    expert_routes_capture(route_selected, T, NS, ids);
    const int *uses = ids + (uint64_t)T * NS;
    expert_cache_next_epoch();
    expert_cache_observe(go, gb, NE, T, NS, ids);
    profile_observe(go, T, NS, ids);
    expert_cache_observe(uo, gb, NE, T, NS, ids);
    expert_cache_observe(doff, db, NE, T, NS, ids);
    for (unsigned e = 0; e < NE; ++e) if (uses[e] > 0) {
        expert_cache_touch(go + e*gb);
        expert_cache_touch(uo + e*gb);
        expert_cache_touch(doff + e*db);
    }

    /* Prior consumers have drained at the route read. Give a confirmed
     * reuse promotion the same stream and pinned-source lifetime as demand. */
    const bool ranked_plan = ring_ahead.active && ring_ahead.ranked;
    if (reuse_scores && !ranked_plan)
        ring_reuse_report(map, go, uo, doff, gb, db, NE, T, NS, ids, uses);
    const bool ranked_staged = ranked_plan && ring_ahead.reserved;
    if (reuse_scores && (!ranked_staged || reuse_retain_ranked)) {
        if (!expert_group_ensure(NE, 1, 3)) return 0;
        const cudaStream_t stream = expert_copy_stream;
        const bool batch = expert_ram_is_pageable();
        if (batch && !transfer_batch_begin(stream)) return 0;
        const uint64_t *staged_bytes = ranked_staged ? ring_ahead.copied.data() : NULL;
        const bool admitted = expert_reuse_apply(map, go, ids, T * NS, NE, stream, NULL, staged_bytes);
        const bool flushed = !batch || transfer_batch_end();
        if (!admitted || !flushed) return 0;
    }

    /* Two whole-expert buffers share a byte budget, independent of GGUF
     * projection sizes. Pointer tables and counts are charged separately. */
    const uint64_t blob = 2u*gb + db;
    const uint64_t offsets[] = {go, uo, doff}, bytes[] = {gb, gb, db};
    const bool ahead = ring_ahead.active && ring_ahead.map == map && ring_ahead.size == size &&
        ring_ahead.NE == NE && ring_ahead.T == T && ring_ahead.width == width &&
        std::equal(offsets, offsets+3, ring_ahead.offsets) && std::equal(bytes, bytes+3, ring_ahead.bytes);
    if (ring_ahead.active && !ahead && !ring_ahead_clear()) return 0;
    const bool ranked = ahead && ring_ahead.ranked;
    std::vector<unsigned> ranked_buffer0_slots;
    if (ranked) {
        std::vector<unsigned char> live(width, 0);
        for (unsigned e = 0; e < NE; ++e) {
            const unsigned slot = ring_ahead.staged_slot[e];
            if (uses[e] > 0 && slot < width) live[slot] = 1;
        }
        for (unsigned slot = 0; slot < width; ++slot)
            if (!live[slot]) ranked_buffer0_slots.push_back(slot);
        for (auto &read : expert_read_requests)
            if (read.active && read.speculative && ds4_read_queue_done(&expert_reads, &read.task))
                (void)expert_read_publish(&read);
        ring_ranked_report(ids, uses, NS);
    }
    if (ahead && !ranked) for (unsigned e = 0; e < std::min(NE, ring_ahead.groups*width); ++e)
        for (unsigned w = 0; w < 3; ++w) expert_cache_touch(offsets[w]+e*bytes[w]);

    /* Pack resident VRAM hits into the same dispatch group without consuming
     * staging slots. When all misses fit within one staging buffer (including
     * warm layers with 0 misses), the entire layer runs in a single mid+down
     * wave instead of splitting across NE/width tiny kernel launches. */
    struct ring_range { unsigned first, last; bool stages_weights; };
    std::vector<ring_range> ranges;
    if (ahead && !ranked) {
        for (unsigned first = 0; first < NE; first += width)
            ranges.push_back({first, std::min(first + width, NE), false});
    } else {
        unsigned start = 0, misses = 0;
        for (unsigned e = 0; e < NE; ++e) {
            bool need_stage = false;
            if (uses[e] > 0) {
                for (unsigned w = 0; w < 3; ++w) {
                    if (!expert_slot_by_offset.count(offsets[w] + (uint64_t)e * bytes[w]) &&
                        !(ranked && ring_ahead.pointers[(uint64_t)w*NE+e])) {
                        need_stage = true;
                        break;
                    }
                }
            }
            const unsigned demand_width = ranked && ranges.size()%2u == 0
                ? (unsigned)ranked_buffer0_slots.size() : width;
            if (need_stage && misses >= demand_width) {
                ranges.push_back({start, e, misses != 0});
                start = e;
                misses = 0;
            }
            if (need_stage) misses++;
        }
        if (start < NE) ranges.push_back({start, NE, misses != 0});
    }
    const unsigned groups = (unsigned)ranges.size();
    if (!expert_group_ensure(NE, groups, 3)) return 0;
    auto &cache = g_stream_selected_cache;
    cache.logical_tier = 0;
    const uint64_t group_bytes = width*blob;
    const uint64_t table_offset = (2u*group_bytes+255u)&~255ull;
    if (!cuda_stream_selected_ensure_bytes(&cache.prefill_ptr, &cache.prefill_capacity,
        table_offset + (uint64_t)NE*3u*sizeof(char *), "Qwen whole-expert prefill ring")) return 0;
    const auto metadata = expert_group_clear_metadata(NE, groups, 3);
    int *host_counts = metadata.counts;
    const char **ptrs = metadata.pointers;
    char *table = cache.prefill_ptr+table_offset;
    const cudaStream_t copy = expert_copy_stream;
    if (expert_reads_start()) {
        expert_read_cursor = 0;
        expert_read_offsets.clear(); expert_read_sizes.clear();
        for (const auto &rg : ranges)
            for (unsigned w = 0; w < 3; ++w)
                for (unsigned e = rg.first; e < rg.last; ++e) if (uses[e] > 0 &&
                    !(ranked && ring_ahead.pointers[(uint64_t)w*NE+e])) {
                    expert_read_offsets.push_back(offsets[w]+e*bytes[w]);
                    expert_read_sizes.push_back(bytes[w]);
                }
        expert_reads_pump();
    }
    const bool pageable_batch = expert_ram_is_pageable();
    const bool split_copy_enabled = !ahead && gu_type == 8 && down_type == 8 &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_PREFILL_SPLIT_COPY", 0);
    int ok = 0;
    for (unsigned group = 0; group < groups; ++group) {
        const unsigned first = ranges[group].first, last = ranges[group].last;
        const bool split_copy = split_copy_enabled && ranges[group].stages_weights;
        unsigned pairs = 0, active = 0;
        for (unsigned e = first; e < last; ++e) if (uses[e] > 0) {
            host_counts[(uint64_t)group*NE+e] = std::min(uses[e], (int)cap);
            pairs += host_counts[(uint64_t)group*NE+e]; ++active;
        }
        if (!pairs) continue;
        const unsigned buffer = group%2u;
        if (group >= 2u && !cuda_ok(cudaStreamWaitEvent(copy, expert_group_consumed[buffer], 0),
            "Qwen whole expert reuse")) goto ring_done;
        if (pageable_batch && !transfer_batch_begin(copy)) goto ring_done;
        char *base = cache.prefill_ptr+buffer*group_bytes;
        int *group_counts = expert_group_counts+(uint64_t)group*NE;
        const auto publish_copies = [&](unsigned begin, unsigned end) {
            if (pageable_batch && !transfer_batch_end()) return false;
            if (begin == 0 && !cuda_ok(cudaMemcpyAsync(group_counts, host_counts+(uint64_t)group*NE,
                NE*sizeof(int), cudaMemcpyHostToDevice, copy), "Qwen whole expert counts")) return false;
            for (unsigned w = begin; w < end; ++w)
                if (!cuda_ok(cudaMemcpyAsync(table+((uint64_t)w*NE+first)*sizeof(char *),
                    ptrs+(uint64_t)w*NE+first, (last-first)*sizeof(char *),
                    cudaMemcpyHostToDevice, copy), "Qwen whole expert pointers")) return false;
            return cuda_ok(cudaEventRecord(expert_copy_ready, copy), "Qwen whole expert ready") &&
                   cuda_ok(cudaStreamWaitEvent(stream, expert_copy_ready, 0), "Qwen whole expert dependency");
        };
        const auto launch_gate_up = [&]() {
            return matrix_dispatch((float *)mid->ptr, (const float *)x->ptr, base, base+width*gb,
                (const int *)lists->ptr, group_counts, gu_type, NE, T, NS, NS, E, F, cap, false,
                (const char *const *)table, (const char *const *)table+NE, pairs, active);
        };
        for (unsigned w = 0; w < 3; ++w) {
            if (split_copy && w == 2) {
                /* Gate/up can run while down weights are queued. The
                 * consumer releases the whole buffer after down completes. */
                if (!publish_copies(0, 2) || !launch_gate_up() ||
                    (pageable_batch && !transfer_batch_begin(copy))) goto ring_done;
            }
            const uint64_t projection_offset = w*width*gb;
            unsigned stage_slot = 0;
            for (unsigned e = first; e < last; ++e) if (uses[e] > 0) {
                const uint64_t off = offsets[w]+e*bytes[w];
                const char *cached = NULL;
                const char *staged = ranked || (ahead && group < ring_ahead.groups)
                    ? ring_ahead.pointers[(uint64_t)w*NE+e] : NULL;
                if (!(ranked && staged) && !expert_cache_get(map, off, bytes[w], copy, &cached)) goto ring_done;
                char *dst = NULL;
                if (!cached && !staged) {
                    unsigned slot_idx = ahead && !ranked ? (e - first) : stage_slot++;
                    if (ranked && buffer == 0u) slot_idx = ranked_buffer0_slots[slot_idx];
                    dst = base + projection_offset + (uint64_t)slot_idx * bytes[w];
                    if (!expert_transfer(map, off, bytes[w], dst, copy)) goto ring_done;
                }
                ptrs[(uint64_t)w*NE+e] = cached ? cached : staged ? staged : dst;
            }
        }
        if (!publish_copies(split_copy ? 2 : 0, 3)) goto ring_done;
        ++expert_copy_groups;
        ++expert_ring_groups;
        if ((!split_copy && !launch_gate_up()) ||
            !matrix_dispatch((float *)part->ptr, (const float *)mid->ptr, base+2u*width*gb, NULL,
            (const int *)lists->ptr, group_counts, down_type, NE, T, NS, NS, F, E, cap, true,
            (const char *const *)table+2u*NE, NULL, pairs, active) ||
            !cuda_ok(cudaEventRecord(expert_group_consumed[buffer], stream),
                "Qwen whole expert consumed")) goto ring_done;
    }
    ok = 1;
    {
        auto &history = ring_last_routes[go]; history.resize(NE);
        for (unsigned e = 0; e < NE; ++e) history[e] = uses[e] > 0;
    }
ring_done:
    if (ahead) {
        for (unsigned e = 0; e < std::min(NE, ring_ahead.groups*width); ++e)
            if (!uses[e]) ring_ahead_unused += ring_ahead.copied[e];
        ring_ahead.active = false;
    }
    const int transfer_ok = transfer_batch_end();
    const int reads_ok = expert_reads_finish();
    route_reset();
    if (!ok || !transfer_ok || !reads_ok) {
        (void)cudaStreamSynchronize(copy);
        (void)cudaStreamSynchronize(stream);
        return 0;
    }
    return 1;
}
