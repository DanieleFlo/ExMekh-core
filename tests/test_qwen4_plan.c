#define _POSIX_C_SOURCE 200809L
#include "ds4_qwen4_plan.h"
#include "ds4_linux_memory.h"
#include "ds4_ssd.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static ds4_qwen4_model_footprint qwen4_35b_ud_q6_k_xl_footprint(void) {
    /* Exact Qwen4-35B-A3B UD-Q6_K_XL inventory from RTX 3090 baseline. */
    const uint64_t MiB = 1048576ull;
    ds4_qwen4_model_footprint fp;
    memset(&fp, 0, sizeof(fp));
    fp.n_trunk_layers = 40;
    fp.n_linear_layers = 30;
    fp.n_full_attn_layers = 10;
    fp.n_mtp_layers = 1;
    fp.n_embd = 2048;
    fp.n_hc = 4;
    fp.n_hc_lowrank = 256;
    fp.n_head = 16;
    fp.n_head_kv = 2;
    fp.head_dim = 256;
    fp.idx_head = 4;
    fp.idx_head_dim = 128;
    fp.idx_top_k = 128;
    fp.lin_v_head = 48;
    fp.lin_head_dim = 128;
    fp.lin_conv_dim = 12288;
    fp.lin_conv_kernel = 4;
    fp.ple_conv_kernel = 4;
    fp.ple_ngram = 3;
    fp.n_experts = 256;
    fp.n_experts_used = 8;
    fp.ff_exp = 768;
    fp.vocab_size = 248320;
    fp.dense_fixed_bytes = 3457448960ull;  /* ~3.22 GiB */
    fp.routed_total_bytes = 27713273856ull; /* ~25.81 GiB (40 layers * 256 experts) */
    fp.expert_min_bytes = 2640000ull;       /* ~2.52 MiB */
    fp.expert_max_bytes = 2770000ull;       /* ~2.64 MiB */
    fp.mtp_routed_bytes = 692831846ull;     /* ~0.65 GiB */
    fp.engram_bytes = 22698901504ull;       /* ~21.14 GiB Q8_0 sidecar */
    (void)MiB;
    return fp;
}

static void test_rtx3090_profiles(void) {
    const uint64_t GiB = 1073741824ull;
    const ds4_qwen4_model_footprint fp = qwen4_35b_ud_q6_k_xl_footprint();
    ds4_qwen4_placement_plan plan;

    /* 1. RTX 3090 (22.4 GiB free VRAM, 36 GiB non-movable RAM, 8 GiB OS page cache):
     * auto must pick hybrid with bounded VRAM experts and non-zero RAM middle tier. */
    ds4_qwen4_plan_request req;
    memset(&req, 0, sizeof(req));
    req.requested_mode = DS4_QWEN4_MEM_AUTO;
    req.ctx_cap = 4096;
    req.prefill_cap = 2048;
    req.sessions = 1;
    req.vram_free_bytes = (uint64_t)(22.4 * (double)GiB);
    req.ram_available_bytes = 36ull * GiB;
    req.ram_page_cache_bytes = 8ull * GiB;
    req.ram_budget_bytes = UINT64_MAX;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.admitted);
    assert(plan.effective_mode == DS4_QWEN4_MEM_HYBRID);
    assert(plan.vram_expert_budget > 12ull * GiB && plan.vram_expert_budget < 18ull * GiB);
    assert(plan.vram_resident_experts > 4000u && plan.vram_resident_experts < 10240u);
    assert(plan.ram_budget > 0 && plan.ram_resident_experts > 0);
    assert(plan.host_pinned_bytes >= plan.ram_budget);
    assert(plan.host_page_cache_bytes == 8ull * GiB);
    assert(plan.ssd_engram_bytes == fp.engram_bytes);

    /* 2. Full-resident on 24 GiB RTX 3090 must be refused upfront without OOM. */
    req.requested_mode = DS4_QWEN4_MEM_FULL_RESIDENT;
    assert(!ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(!plan.admitted);
    assert(strstr(plan.reason, "full-resident") != NULL);

    /* 3. SSD-streamed mode forces RAM expert cache = 0 and keeps only bounded DMA staging. */
    req.requested_mode = DS4_QWEN4_MEM_SSD_STREAMED;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.admitted);
    assert(plan.effective_mode == DS4_QWEN4_MEM_SSD_STREAMED);
    assert(plan.ram_budget == 0);
    assert(plan.ram_resident_experts == 0);
    assert(plan.host_pinned_bytes < 64ull * 1048576ull);
    assert(plan.ssd_cold_expert_bytes > 0);

    /* 4. Explicit --vram-budget 10GB --ram-budget 8GB in hybrid mode. */
    req.requested_mode = DS4_QWEN4_MEM_HYBRID;
    req.vram_budget_bytes = 10ull * GiB;
    req.ram_budget_bytes = 8ull * GiB;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.admitted);
    assert(plan.vram_budget == 10ull * GiB);
    assert(plan.vram_expert_budget < 4ull * GiB);
    assert(plan.ram_budget == 8ull * GiB);

    /* 5. Explicit --vram-budget 24GB on 22.4 GiB free clamps cleanly to measured free VRAM. */
    req.vram_budget_bytes = 24ull * GiB;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.vram_budget == req.vram_free_bytes);

    /* 6. Tight --vram-budget 3GB (below dense + KV + GDN + workspace + margin) refused upfront. */
    req.vram_budget_bytes = 3ull * GiB;
    assert(!ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(!plan.admitted);
    assert(strstr(plan.reason, "non-evictable") != NULL);

    /* 7. Pageable RAM mode keeps pinned DMA tiny and charges expert cache to pageable host RAM. */
    req.requested_mode = DS4_QWEN4_MEM_HYBRID;
    req.vram_budget_bytes = 10ull * GiB;
    req.ram_budget_bytes = 8ull * GiB;
    req.ram_pageable = true;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.host_pinned_bytes < 256ull * 1048576ull);
    assert(plan.host_pageable_bytes >= 8ull * GiB);

    /* 8. Hybrid requested with 0 RAM budget must refuse cleanly and suggest ssd-streamed. */
    req.ram_budget_bytes = 0;
    assert(!ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(!plan.admitted);
    assert(strstr(plan.reason, "ssd-streamed") != NULL);
}

static void test_paged_trunk_and_resident_nextn(void) {
    const ds4_qwen4_model_footprint fp = qwen4_35b_ud_q6_k_xl_footprint();
    const uint32_t ctx = 1048576u;
    const uint32_t resident = 32768u;
    const uint64_t kv_row = 2048u;
    const uint64_t indexer = (uint64_t)ctx * 512u + (uint64_t)(ctx / 4u + 1u) * 256u;
    uint64_t host = 0;
    const uint64_t target = ds4_qwen4_plan_kv_bytes(&fp, ctx, false, true, resident, &host);
    assert(target == 10u * (resident * kv_row + indexer) + 16ull * ctx);
    assert(host == 10u * ctx * kv_row);
    const uint64_t with_mtp = ds4_qwen4_plan_kv_bytes(&fp, ctx, true, true, resident, &host);
    assert(with_mtp - target == ctx * kv_row + indexer);
    assert(host == 10u * ctx * kv_row);

    const uint32_t odd = 4097u;
    const uint64_t resident_odd = ds4_qwen4_plan_kv_bytes(&fp, odd, false, false, resident, &host);
    assert(host == 0);
    const uint64_t paged_odd = ds4_qwen4_plan_kv_bytes(&fp, odd, false, true, resident, &host);
    assert(host == 10u * 4100u * kv_row);
    assert(paged_odd - resident_odd == 10u * 3u * kv_row);
}

static void test_48gib_full_resident_and_sessions(void) {
    const uint64_t GiB = 1073741824ull;
    const ds4_qwen4_model_footprint fp = qwen4_35b_ud_q6_k_xl_footprint();
    ds4_qwen4_plan_request req;
    ds4_qwen4_placement_plan plan;
    memset(&req, 0, sizeof(req));
    req.requested_mode = DS4_QWEN4_MEM_AUTO;
    req.ctx_cap = 8192;
    req.prefill_cap = 2048;
    req.sessions = 1;
    req.vram_free_bytes = 46ull * GiB;
    req.ram_available_bytes = 64ull * GiB;
    req.ram_budget_bytes = UINT64_MAX;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.admitted);
    assert(plan.effective_mode == DS4_QWEN4_MEM_FULL_RESIDENT);
    assert(plan.vram_resident_experts == 10240u);
    assert(fabs(plan.vram_expert_coverage_pct - 100.0) < 1e-6);
    assert(plan.ram_budget == 0);
    assert(plan.ssd_cold_expert_bytes == 0);
    assert(plan.ssd_engram_bytes == fp.engram_bytes);

    /* Multi-session admission: private scratch charges per session and refuses oversubscription. */
    req.requested_mode = DS4_QWEN4_MEM_AUTO;
    req.ctx_cap = 4096;
    req.prefill_cap = 4096;
    req.vram_free_bytes = 22ull * GiB;
    req.share_workspace = false;
    req.sessions = 1;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    req.sessions = 10;
    assert(!ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(!plan.admitted);

    const uint64_t d_priv = ds4_qwen4_plan_session_delta_vram(&fp, 4096, 4096, false, false, 0, false);
    const uint64_t d_shared = ds4_qwen4_plan_session_delta_vram(&fp, 4096, 4096, false, false, 0, true);
    assert(d_priv > d_shared + GiB);
}

static void test_host_memory_and_parsers(void) {
    const char *sample =
        "MemTotal:       49335600 kB\n"
        "MemFree:        10000000 kB\n"
        "MemAvailable:   40000000 kB\n"
        "Buffers:          500000 kB\n"
        "Cached:         25000000 kB\n"
        "SReclaimable:    2000000 kB\n"
        "CmaFree:         1000000 kB\n";
    FILE *fp = tmpfile();
    assert(fp != NULL);
    fputs(sample, fp);
    rewind(fp);
    ds4_linux_host_memory hm;
    assert(ds4_linux_host_memory_parse(fp, &hm));
    fclose(fp);
    assert(hm.mem_total == 49335600ull * 1024ull);
    assert(hm.mem_free == 10000000ull * 1024ull);
    assert(hm.mem_available == 40000000ull * 1024ull);
    assert(hm.page_cache == 27500000ull * 1024ull);
    assert(hm.cma_free == 1000000ull * 1024ull);
    assert(hm.nonmovable_avail == 39000000ull * 1024ull);

    /* Mode parser */
    ds4_qwen4_memory_mode mode = DS4_QWEN4_MEM_AUTO;
    assert(ds4_qwen4_memory_mode_parse("auto", &mode) && mode == DS4_QWEN4_MEM_AUTO);
    assert(ds4_qwen4_memory_mode_parse("full-resident", &mode) && mode == DS4_QWEN4_MEM_FULL_RESIDENT);
    assert(ds4_qwen4_memory_mode_parse("hybrid", &mode) && mode == DS4_QWEN4_MEM_HYBRID);
    assert(ds4_qwen4_memory_mode_parse("ssd-streamed", &mode) && mode == DS4_QWEN4_MEM_SSD_STREAMED);
    assert(!ds4_qwen4_memory_mode_parse("unknown", &mode));

    /* Size parser */
    uint64_t b = 1;
    assert(ds4_parse_memory_budget_arg("0", &b) && b == 0);
    assert(ds4_parse_memory_budget_arg("8GB", &b) && b == 8ull * 1073741824ull);
    assert(ds4_parse_memory_budget_arg("8GiB", &b) && b == 8ull * 1073741824ull);
    assert(ds4_parse_memory_budget_arg("8g", &b) && b == 8ull * 1073741824ull);
    assert(ds4_parse_memory_budget_arg("4096MB", &b) && b == 4096ull * 1048576ull);
    assert(ds4_parse_memory_budget_arg("4096MiB", &b) && b == 4096ull * 1048576ull);
    assert(ds4_parse_memory_budget_arg("512m", &b) && b == 512ull * 1048576ull);
    assert(ds4_parse_memory_budget_arg("16", &b) && b == 16ull * 1073741824ull);
    assert(!ds4_parse_memory_budget_arg("", &b));
    assert(!ds4_parse_memory_budget_arg("-4GB", &b));
    assert(!ds4_parse_memory_budget_arg("abc", &b));
    assert(!ds4_parse_memory_budget_arg("12KB", &b));
}

static void test_cli_and_env_resolution(void) {
    const uint64_t GiB = 1073741824ull;
    const uint64_t MiB = 1048576ull;
    const ds4_qwen4_model_footprint fp = qwen4_35b_ud_q6_k_xl_footprint();

    /* Shared CLI parser: matches valid flags, ignores unknown flags, rejects invalid values. */
    char *argv_ok[] = {
        (char *)"ds4", (char *)"--memory-mode", (char *)"hybrid",
        (char *)"--vram-budget", (char *)"12GB", (char *)"--ram-budget", (char *)"8192MB",
        (char *)"--other"
    };
    ds4_qwen4_memory_options opt;
    memset(&opt, 0, sizeof(opt));
    char err[256] = {0};
    int unmatched = 0;
    for (int i = 1; i < 8; i++) {
        ds4_qwen4_plan_cli_result r =
            ds4_qwen4_plan_parse_cli_arg(argv_ok[i], &i, 8, argv_ok, &opt, err, sizeof(err));
        if (r == DS4_QWEN4_PLAN_CLI_NOT_MATCHED) unmatched++;
        else assert(r == DS4_QWEN4_PLAN_CLI_MATCHED);
    }
    assert(unmatched == 1);
    assert(opt.mode == DS4_QWEN4_MEM_HYBRID);
    assert(opt.vram_budget_bytes == 12ull * GiB);
    assert(opt.ram_budget_set && opt.ram_budget_bytes == 8192ull * MiB);
    assert(ds4_qwen4_plan_options_explicit(&opt));

    /* Missing/invalid CLI arguments return DS4_QWEN4_PLAN_CLI_ERROR with diagnostic text. */
    char *argv_bad_vram[] = {(char *)"ds4", (char *)"--vram-budget", (char *)"0"};
    int idx = 1;
    err[0] = '\0';
    assert(ds4_qwen4_plan_parse_cli_arg(argv_bad_vram[1], &idx, 3, argv_bad_vram, &opt, err, sizeof(err))
           == DS4_QWEN4_PLAN_CLI_ERROR);
    assert(err[0] != '\0');

    char *argv_missing[] = {(char *)"ds4", (char *)"--ram-budget"};
    idx = 1;
    err[0] = '\0';
    assert(ds4_qwen4_plan_parse_cli_arg(argv_missing[1], &idx, 2, argv_missing, &opt, err, sizeof(err))
           == DS4_QWEN4_PLAN_CLI_ERROR);
    assert(err[0] != '\0');

    /* --ram-budget 0 is valid and marks ram_budget_set = true. */
    char *argv_ram0[] = {(char *)"ds4", (char *)"--ram-budget", (char *)"0"};
    memset(&opt, 0, sizeof(opt));
    idx = 1;
    assert(ds4_qwen4_plan_parse_cli_arg(argv_ram0[1], &idx, 3, argv_ram0, &opt, err, sizeof(err))
           == DS4_QWEN4_PLAN_CLI_MATCHED);
    assert(opt.ram_budget_set && opt.ram_budget_bytes == 0);

    /* Env + option resolution reflects DS4_CUDA_QWEN4_EXPERT_CACHE_MB consistently in planner output. */
    unsetenv("DS4_QWEN4_MEMORY_MODE");
    unsetenv("DS4_QWEN4_VRAM_BUDGET");
    unsetenv("DS4_QWEN4_RAM_BUDGET");
    unsetenv("DS4_CUDA_QWEN4_RAM_CACHE_MB");
    setenv("DS4_CUDA_QWEN4_EXPERT_CACHE_MB", "4096", 1);

    memset(&opt, 0, sizeof(opt));
    opt.mode = DS4_QWEN4_MEM_HYBRID;
    opt.ram_budget_set = true;
    opt.ram_budget_bytes = 8ull * GiB;
    ds4_qwen4_plan_request req;
    memset(&req, 0, sizeof(req));
    req.ctx_cap = 4096;
    req.prefill_cap = 2048;
    req.sessions = 1;
    req.vram_free_bytes = (uint64_t)(22.4 * (double)GiB);
    req.ram_available_bytes = 36ull * GiB;
    assert(ds4_qwen4_plan_apply_options_and_env(&opt, &req, err, sizeof(err)));
    assert(req.expert_vram_cap_set && req.expert_vram_cap_bytes == 4096ull * MiB);

    ds4_qwen4_placement_plan plan;
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.admitted);
    assert(plan.vram_expert_budget == 4096ull * MiB);
    assert(ds4_qwen4_plan_weight_limit_bytes(&plan) == plan.vram_dense_fixed + 4096ull * MiB);

    /* Explicit 0 MB expert cache cap sets vram_expert_budget to 0 consistently. */
    setenv("DS4_CUDA_QWEN4_EXPERT_CACHE_MB", "0", 1);
    memset(&req, 0, sizeof(req));
    req.ctx_cap = 4096;
    req.prefill_cap = 2048;
    req.sessions = 1;
    req.vram_free_bytes = (uint64_t)(22.4 * (double)GiB);
    req.ram_available_bytes = 36ull * GiB;
    assert(ds4_qwen4_plan_apply_options_and_env(&opt, &req, err, sizeof(err)));
    assert(req.expert_vram_cap_set && req.expert_vram_cap_bytes == 0);
    assert(ds4_qwen4_plan_build(&fp, &req, &plan));
    assert(plan.vram_expert_budget == 0);
    assert(ds4_qwen4_plan_weight_limit_bytes(&plan) == plan.vram_dense_fixed);

    unsetenv("DS4_CUDA_QWEN4_EXPERT_CACHE_MB");
}

int main(void) {
    test_rtx3090_profiles();
    test_paged_trunk_and_resident_nextn();
    test_48gib_full_resident_and_sessions();
    test_host_memory_and_parsers();
    test_cli_and_env_resolution();
    puts("Qwen4 placement planner: 24GiB hybrid, 48GiB full-resident, SSD-streamed, multi-session, CLI/env & host memory PASS");
    return 0;
}
