/* Host-only unit test for hardware-adaptive Qwen4 expert reclaim planning. */
#include "ds4_qwen4_reclaim_plan.h"
#include <cassert>
#include <cstdio>

static const uint64_t MIB = UINT64_C(1024) * 1024;
static const uint64_t GIB = UINT64_C(1024) * 1024 * 1024;

static std::vector<qwen4_reclaim::candidate> make_arenas(size_t count, uint64_t arena_bytes) {
    std::vector<qwen4_reclaim::candidate> out;
    out.reserve(count);
    for (size_t i = 0; i < count; i++) {
        /* Vary latest_use in reverse so sorting must pick coldest first. */
        out.push_back({i, arena_bytes, arena_bytes * 9 / 10, (count - i) * 10, false});
    }
    return out;
}

static void check_gpu_scale(const char *label, size_t arena_count, uint64_t arena_bytes,
                            uint64_t min_expected_offered) {
    auto arenas = make_arenas(arena_count, arena_bytes);
    auto plan = qwen4_reclaim::build_plan(arenas, 11);
    assert(plan.eligible_arenas == arena_count);
    assert(plan.eligible_bytes == arena_count * arena_bytes);
    assert(!plan.groups.empty() && plan.groups.size() <= 6);
    assert(plan.offered_bytes >= min_expected_offered);
    assert(plan.offered_bytes <= (plan.eligible_bytes * 17) / 20 || arena_count == 2);
    /* Verify coldest-first ordering across groups. */
    uint64_t prev_max_use = 0;
    for (const auto &g : plan.groups) {
        assert(!g.indices.empty() && g.device_bytes > 0);
        uint64_t group_min_use = UINT64_MAX, group_max_use = 0;
        for (size_t idx : g.indices) {
            uint64_t u = arenas[idx].latest_use;
            if (u < group_min_use) group_min_use = u;
            if (u > group_max_use) group_max_use = u;
        }
        assert(group_min_use >= prev_max_use);
        prev_max_use = group_max_use;
    }
    printf("reclaim-plan %s: eligible=%.2fGiB offered=%.2fGiB groups=%zu\n",
           label, (double)plan.eligible_bytes / GIB, (double)plan.offered_bytes / GIB,
           plan.groups.size());
}

int main() {
    /* 12 GiB GPU: ~2 GiB eligible experts -> offers >= 1.5 GiB. */
    check_gpu_scale("12GiB", 4, 512 * MIB, 1536 * MIB);
    /* 24 GiB GPU (RTX 3090 Qwen4-35B): ~7.5 GiB eligible -> offers >= 6.0 GiB (old cap: 3.75 GiB). */
    check_gpu_scale("24GiB", 15, 512 * MIB, 6 * GIB);
    /* 48 GiB GPU: ~24 GiB eligible -> offers >= 20 GiB (old cap: 7.5 GiB). */
    check_gpu_scale("48GiB", 48, 512 * MIB, 20 * GIB);
    /* 80 GiB GPU: ~50 GiB eligible -> offers >= 42 GiB (old cap: 7.5 GiB). */
    check_gpu_scale("80GiB", 100, 512 * MIB, 42 * GIB);
    /* 2-arena small cache still yields its colder arena. */
    check_gpu_scale("2-arena", 2, 512 * MIB, 512 * MIB);

    /* Permanent arenas are never offered. */
    auto mixed = make_arenas(4, 512 * MIB);
    mixed[3].permanent = true; /* coldest arena marked permanent */
    auto p_mixed = qwen4_reclaim::build_plan(mixed, 11);
    assert(p_mixed.eligible_arenas == 3);
    for (const auto &g : p_mixed.groups)
        for (size_t idx : g.indices)
            assert(idx != 3);

    /* Direct shortfall path (max_groups == SIZE_MAX) uses per-arena granularity. */
    auto arenas24 = make_arenas(15, 512 * MIB);
    auto fine = qwen4_reclaim::build_plan(arenas24, SIZE_MAX);
    assert(fine.groups.size() == 12); /* floor(15 * 0.85) = 12 single-arena groups */
    for (const auto &g : fine.groups)
        assert(g.indices.size() == 1 && g.device_bytes == 512 * MIB);

    puts("Qwen4 reclaim plan: PASS adaptive geometric buckets, permanent exclusion, and fine shortfall");
    return 0;
}
