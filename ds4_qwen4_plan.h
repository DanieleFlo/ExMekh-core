#ifndef DS4_QWEN4_PLAN_H
#define DS4_QWEN4_PLAN_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_env.h"
#include "ds4_ssd.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DS4_QWEN4_MEM_AUTO = 0,
    DS4_QWEN4_MEM_FULL_RESIDENT = 1,
    DS4_QWEN4_MEM_HYBRID = 2,
    DS4_QWEN4_MEM_SSD_STREAMED = 3
} ds4_qwen4_memory_mode;

typedef struct {
    ds4_qwen4_memory_mode mode;
    uint64_t vram_budget_bytes;
    uint64_t ram_budget_bytes;
    bool ram_budget_set;
} ds4_qwen4_memory_options;

typedef enum {
    DS4_QWEN4_PLAN_CLI_NOT_MATCHED = 0,
    DS4_QWEN4_PLAN_CLI_MATCHED = 1,
    DS4_QWEN4_PLAN_CLI_ERROR = -1
} ds4_qwen4_plan_cli_result;

typedef struct {
    uint32_t n_trunk_layers;
    uint32_t n_linear_layers;
    uint32_t n_full_attn_layers;
    uint32_t n_mtp_layers;
    uint32_t n_embd;
    uint32_t n_hc;
    uint32_t n_hc_lowrank;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t idx_head;
    uint32_t idx_head_dim;
    uint32_t idx_top_k;
    uint32_t lin_v_head;
    uint32_t lin_head_dim;
    uint32_t lin_conv_dim;
    uint32_t lin_conv_kernel;
    uint32_t ple_conv_kernel;
    uint32_t ple_ngram;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t ff_exp;
    uint32_t vocab_size;
    /* Exact GGUF tensor inventory bytes */
    uint64_t dense_fixed_bytes;
    uint64_t routed_total_bytes;
    uint64_t expert_min_bytes;
    uint64_t expert_max_bytes;
    uint64_t mtp_routed_bytes;
    uint64_t engram_bytes;
} ds4_qwen4_model_footprint;

typedef struct {
    ds4_qwen4_memory_mode requested_mode;
    uint32_t ctx_cap;
    uint32_t prefill_cap;
    uint32_t sessions;
    bool mtp_enabled;
    bool kv_streaming;
    uint32_t kv_resident_rows;
    bool ram_pageable;
    bool share_workspace;
    uint64_t vram_free_bytes;       /* Measured free VRAM on GPU */
    uint64_t vram_budget_bytes;     /* 0 = auto from vram_free_bytes */
    uint64_t vram_context_margin;   /* 0 = default 2 GiB reserve for CUDA/cuBLAS/driver */
    uint64_t expert_vram_cap_bytes; /* Effective when expert_vram_cap_set is true */
    bool expert_vram_cap_set;       /* e.g. DS4_CUDA_QWEN4_EXPERT_CACHE_MB */
    uint64_t ram_available_bytes;   /* Non-movable available host RAM */
    uint64_t ram_page_cache_bytes;  /* Observed OS page cache (reported separately) */
    uint64_t ram_budget_bytes;      /* UINT64_MAX = auto; 0 = zero RAM expert cache */
} ds4_qwen4_plan_request;

typedef struct {
    bool admitted;
    ds4_qwen4_memory_mode effective_mode;
    char reason[256];
    /* VRAM breakdown */
    uint64_t vram_budget;
    uint64_t vram_dense_fixed;
    uint64_t vram_kv_cache;
    uint64_t vram_gdn_state;
    uint64_t vram_workspace;
    uint64_t vram_mtp_extra;
    uint64_t vram_non_evictable;
    uint64_t vram_expert_budget;
    uint32_t vram_resident_experts;
    uint32_t total_trunk_experts;
    double vram_expert_coverage_pct;
    /* Host RAM breakdown (pinned vs pageable vs OS page cache separated) */
    uint64_t ram_budget;
    uint64_t host_pinned_bytes;
    uint64_t host_pageable_bytes;
    uint64_t host_page_cache_bytes;
    uint64_t host_os_headroom;
    uint32_t ram_resident_experts;
    /* SSD cold tier */
    uint64_t ssd_cold_expert_bytes;
    uint64_t ssd_engram_bytes;
} ds4_qwen4_placement_plan;

static inline uint64_t ds4_qwen4_plan_add_sat(uint64_t a, uint64_t b) {
    return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

static inline uint64_t ds4_qwen4_plan_mul_sat(uint64_t a, uint64_t b) {
    if (!a || !b) return 0;
    return a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

static inline const char *ds4_qwen4_memory_mode_name(ds4_qwen4_memory_mode mode) {
    switch (mode) {
    case DS4_QWEN4_MEM_FULL_RESIDENT: return "full-resident";
    case DS4_QWEN4_MEM_HYBRID:        return "hybrid";
    case DS4_QWEN4_MEM_SSD_STREAMED:  return "ssd-streamed";
    case DS4_QWEN4_MEM_AUTO:
    default:                          return "auto";
    }
}

static inline bool ds4_qwen4_memory_mode_parse(const char *s, ds4_qwen4_memory_mode *out) {
    if (!s || !*s || !out) return false;
    if (!strcmp(s, "auto"))          { *out = DS4_QWEN4_MEM_AUTO; return true; }
    if (!strcmp(s, "full-resident")) { *out = DS4_QWEN4_MEM_FULL_RESIDENT; return true; }
    if (!strcmp(s, "full"))          { *out = DS4_QWEN4_MEM_FULL_RESIDENT; return true; }
    if (!strcmp(s, "hybrid"))        { *out = DS4_QWEN4_MEM_HYBRID; return true; }
    if (!strcmp(s, "ssd-streamed"))  { *out = DS4_QWEN4_MEM_SSD_STREAMED; return true; }
    if (!strcmp(s, "ssd"))           { *out = DS4_QWEN4_MEM_SSD_STREAMED; return true; }
    return false;
}

static inline ds4_qwen4_plan_cli_result ds4_qwen4_plan_parse_cli_arg(
        const char *arg, int *idx, int argc, char **argv,
        ds4_qwen4_memory_options *opt, char *err, size_t errlen) {
    if (!arg || !idx || !argv || !opt) return DS4_QWEN4_PLAN_CLI_NOT_MATCHED;
    const bool is_mode = !strcmp(arg, "--memory-mode");
    const bool is_vram = !strcmp(arg, "--vram-budget");
    const bool is_ram  = !strcmp(arg, "--ram-budget");
    if (!is_mode && !is_vram && !is_ram) return DS4_QWEN4_PLAN_CLI_NOT_MATCHED;
    if (*idx + 1 >= argc) {
        if (err && errlen) snprintf(err, errlen, "%s requires an argument", arg);
        return DS4_QWEN4_PLAN_CLI_ERROR;
    }
    const char *val = argv[++(*idx)];
    if (is_mode) {
        ds4_qwen4_memory_mode mode = DS4_QWEN4_MEM_AUTO;
        if (!ds4_qwen4_memory_mode_parse(val, &mode)) {
            if (err && errlen)
                snprintf(err, errlen, "--memory-mode must be auto, full-resident, hybrid, or ssd-streamed");
            return DS4_QWEN4_PLAN_CLI_ERROR;
        }
        opt->mode = mode;
        return DS4_QWEN4_PLAN_CLI_MATCHED;
    }
    if (is_vram) {
        uint64_t bytes = 0;
        if (!ds4_parse_memory_budget_arg(val, &bytes) || bytes == 0) {
            if (err && errlen)
                snprintf(err, errlen, "--vram-budget must be a positive size, e.g. 20GB or 8192MB");
            return DS4_QWEN4_PLAN_CLI_ERROR;
        }
        opt->vram_budget_bytes = bytes;
        return DS4_QWEN4_PLAN_CLI_MATCHED;
    }
    uint64_t bytes = 0;
    if (!ds4_parse_memory_budget_arg(val, &bytes)) {
        if (err && errlen)
            snprintf(err, errlen, "--ram-budget must be 0 or a size, e.g. 16GB or 8192MB");
        return DS4_QWEN4_PLAN_CLI_ERROR;
    }
    opt->ram_budget_bytes = bytes;
    opt->ram_budget_set = true;
    return DS4_QWEN4_PLAN_CLI_MATCHED;
}

static inline bool ds4_qwen4_plan_options_explicit(const ds4_qwen4_memory_options *opt) {
    if (opt && (opt->mode != DS4_QWEN4_MEM_AUTO || opt->vram_budget_bytes != 0 || opt->ram_budget_set))
        return true;
    return getenv("DS4_QWEN4_MEMORY_MODE") != NULL ||
           getenv("DS4_QWEN4_VRAM_BUDGET") != NULL ||
           getenv("DS4_QWEN4_RAM_BUDGET") != NULL;
}

static inline bool ds4_qwen4_plan_parse_u64_mb_env(const char *name, uint64_t *out_bytes, bool *out_set) {
    if (out_set) *out_set = false;
    const char *env = getenv(name);
    if (!env || !env[0] || !strcmp(env, "auto")) return true;
    if (env[0] == '-') return false;
    char *end = NULL;
    const unsigned long long mb = strtoull(env, &end, 10);
    if (end == env || *end != '\0' || mb > UINT64_MAX / 1048576ull) return false;
    *out_bytes = (uint64_t)mb * 1048576ull;
    if (out_set) *out_set = true;
    return true;
}

/* Resolve CLI options + environment variables into a normalized placement request. */
static inline bool ds4_qwen4_plan_apply_options_and_env(
        const ds4_qwen4_memory_options *opt, ds4_qwen4_plan_request *req,
        char *err, size_t errlen) {
    if (!req) return false;
    req->requested_mode = opt ? opt->mode : DS4_QWEN4_MEM_AUTO;
    if (req->requested_mode == DS4_QWEN4_MEM_AUTO) {
        const char *env = getenv("DS4_QWEN4_MEMORY_MODE");
        if (env && env[0] && !ds4_qwen4_memory_mode_parse(env, &req->requested_mode)) {
            if (err && errlen)
                snprintf(err, errlen, "invalid DS4_QWEN4_MEMORY_MODE=%s (want auto|full-resident|hybrid|ssd-streamed)", env);
            return false;
        }
    }

    req->vram_budget_bytes = opt ? opt->vram_budget_bytes : 0;
    if (!req->vram_budget_bytes) {
        const char *env = getenv("DS4_QWEN4_VRAM_BUDGET");
        if (env && env[0] && (!ds4_parse_memory_budget_arg(env, &req->vram_budget_bytes) || !req->vram_budget_bytes)) {
            if (err && errlen) snprintf(err, errlen, "invalid DS4_QWEN4_VRAM_BUDGET=%s", env);
            return false;
        }
    }

    bool exp_cap_set = false;
    uint64_t exp_cap = 0;
    if (ds4_qwen4_plan_parse_u64_mb_env("DS4_CUDA_QWEN4_EXPERT_CACHE_MB", &exp_cap, &exp_cap_set) && exp_cap_set) {
        req->expert_vram_cap_bytes = exp_cap;
        req->expert_vram_cap_set = true;
    }

    req->ram_budget_bytes = UINT64_MAX;
    if (opt && opt->ram_budget_set) {
        req->ram_budget_bytes = opt->ram_budget_bytes;
    } else {
        const char *env = getenv("DS4_QWEN4_RAM_BUDGET");
        if (env && env[0]) {
            if (!ds4_parse_memory_budget_arg(env, &req->ram_budget_bytes)) {
                if (err && errlen) snprintf(err, errlen, "invalid DS4_QWEN4_RAM_BUDGET=%s", env);
                return false;
            }
        } else {
            bool mb_set = false;
            uint64_t mb_bytes = 0;
            if (ds4_qwen4_plan_parse_u64_mb_env("DS4_CUDA_QWEN4_RAM_CACHE_MB", &mb_bytes, &mb_set) && mb_set)
                req->ram_budget_bytes = mb_bytes;
        }
    }

    req->kv_streaming = ds4_env_flag_enabled("DS4_CUDA_QWEN4_KV_STREAMING", 0);
    if (!req->kv_resident_rows) req->kv_resident_rows = 32768u;
    const bool default_pageable =
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_HYBRID_MOE", 0) || req->kv_streaming;
    req->ram_pageable = ds4_env_flag_enabled("DS4_CUDA_QWEN4_RAM_PAGEABLE", default_pageable);
    return true;
}

static inline uint64_t ds4_qwen4_plan_weight_limit_bytes(const ds4_qwen4_placement_plan *p) {
    if (!p || !p->admitted) return 0;
    return ds4_qwen4_plan_add_sat(p->vram_dense_fixed, p->vram_expert_budget);
}

/* Per-session non-evictable QSA KV planes, indexer and pos3 bytes in VRAM. */
static inline uint64_t ds4_qwen4_plan_kv_bytes(const ds4_qwen4_model_footprint *fp,
        uint32_t ctx_cap, bool mtp_enabled, bool kv_streaming, uint32_t kv_resident_rows,
        uint64_t *out_host_kv_bytes) {
    if (out_host_kv_bytes) *out_host_kv_bytes = 0;
    if (!fp || !ctx_cap) return 0;
    const uint32_t n_mtp = mtp_enabled ? fp->n_mtp_layers : 0u;
    const uint64_t kv_row_bytes = (uint64_t)fp->n_head_kv * fp->head_dim * 4u; /* K and V in FP16 */
    const uint64_t block_cap = (uint64_t)ctx_cap / 4u + 1u;
    const uint64_t ik_bytes = ds4_qwen4_plan_mul_sat(ctx_cap, (uint64_t)fp->idx_head_dim * 4u);
    const uint64_t bk_bytes = ds4_qwen4_plan_mul_sat(block_cap, (uint64_t)fp->idx_head_dim * 2u);
    const uint64_t indexer_bytes = ds4_qwen4_plan_add_sat(ik_bytes, bk_bytes);
    const uint64_t paged_rows = ((uint64_t)ctx_cap + 3u) & ~UINT64_C(3);
    const uint64_t trunk_rows = !kv_streaming ? ctx_cap :
        (kv_resident_rows && kv_resident_rows < paged_rows ? kv_resident_rows : paged_rows);
    const uint64_t trunk_layer = ds4_qwen4_plan_add_sat(
        ds4_qwen4_plan_mul_sat(trunk_rows, kv_row_bytes), indexer_bytes);
    /* NextN starts at the prompt frontier and uses a separate resident cache. */
    const uint64_t mtp_layer = ds4_qwen4_plan_add_sat(
        ds4_qwen4_plan_mul_sat(ctx_cap, kv_row_bytes), indexer_bytes);
    uint64_t vram = ds4_qwen4_plan_add_sat(
        ds4_qwen4_plan_mul_sat(fp->n_full_attn_layers, trunk_layer),
        ds4_qwen4_plan_mul_sat(n_mtp, mtp_layer));
    vram = ds4_qwen4_plan_add_sat(vram, (uint64_t)ctx_cap * 16u); /* pos3 */
    if (kv_streaming && out_host_kv_bytes)
        *out_host_kv_bytes = ds4_qwen4_plan_mul_sat(fp->n_full_attn_layers,
            ds4_qwen4_plan_mul_sat(paged_rows, kv_row_bytes));
    return vram;
}

/* Exact per-session non-evictable GDN recurrent state + conv history + PLE conv history. */
static inline uint64_t ds4_qwen4_plan_gdn_state_bytes(const ds4_qwen4_model_footprint *fp,
        bool mtp_enabled) {
    if (!fp) return 0;
    const uint64_t v_dim = (uint64_t)fp->lin_v_head * fp->lin_head_dim;
    const uint64_t state_per_layer = ds4_qwen4_plan_mul_sat(v_dim, (uint64_t)fp->lin_head_dim * 4u);
    const uint64_t hist_per_layer = fp->lin_conv_kernel > 1u
        ? ds4_qwen4_plan_mul_sat((uint64_t)(fp->lin_conv_kernel - 1u), (uint64_t)fp->lin_conv_dim * 4u)
        : 0u;
    const uint64_t per_lin = ds4_qwen4_plan_add_sat(state_per_layer, hist_per_layer);
    /* MTP keeps two speculative rollback snapshots of GDN state & conv history. */
    const uint64_t mult = mtp_enabled ? 3u : 1u;
    uint64_t total = ds4_qwen4_plan_mul_sat((uint64_t)fp->n_linear_layers,
                                            ds4_qwen4_plan_mul_sat(per_lin, mult));
    const uint64_t ple_hist = fp->ple_conv_kernel > 1u
        ? ds4_qwen4_plan_mul_sat((uint64_t)(fp->ple_conv_kernel - 1u) * fp->ple_ngram,
                                 (uint64_t)fp->n_embd * fp->n_hc * 4u)
        : 0u;
    total = ds4_qwen4_plan_add_sat(total, ds4_qwen4_plan_mul_sat(ple_hist, mtp_enabled ? 2u : 1u));
    return total;
}

/* Per-session FP32 graph transient scratch in VRAM (matches qwen4_graph_alloc). */
static inline uint64_t ds4_qwen4_plan_graph_scratch_bytes(const ds4_qwen4_model_footprint *fp,
        uint32_t ctx_cap, uint32_t prefill_cap, bool mtp_enabled) {
    if (!fp || !prefill_cap) return 0;
    const uint64_t T = prefill_cap;
    const uint64_t E = fp->n_embd, hc = fp->n_hc, hc_dim = E * hc;
    const uint64_t v_dim = (uint64_t)fp->lin_v_head * fp->lin_head_dim;
    const uint64_t q_dim = (uint64_t)fp->n_head * fp->head_dim;
    const uint64_t kv_dim = (uint64_t)fp->n_head_kv * fp->head_dim;
    const uint64_t iq_dim = (uint64_t)fp->idx_head * fp->idx_head_dim;
    const uint64_t block_cap = ctx_cap / 4u + 1u;
    const uint64_t k_blocks = fp->idx_top_k / 4u;
    const uint64_t sel_stride = k_blocks * 4u + 4u;

    /* Sum of qwen4_graph_alloc FP32 scratch tensors (matches ds4.c qwen4_graph_alloc). */
    uint64_t floats = 0;
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, hc_dim * 6u));      /* R, xn, ple_key, ple_gated, ple_normed, hc_u */
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, (uint64_t)fp->n_hc_lowrank * 2u));
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, hc * 8u * hc * 2u)); /* inj, inj_alt */
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, E * 5u));           /* mixed, blk, ple_emb, ple_val, sh_out */
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, fp->lin_conv_dim));
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, v_dim * 2u));       /* z, lin_o */
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, (uint64_t)fp->lin_v_head * 2u));
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, q_dim * 5u));       /* qg(2), q, gate, attn_o */
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, kv_dim * 2u));      /* kp, vp */
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, iq_dim * 2u + fp->idx_head_dim));
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, block_cap + block_cap / 8u + 1u + k_blocks + sel_stride + 1u));
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, (uint64_t)fp->n_experts + (uint64_t)fp->n_experts_used * 2u + 1u));
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, (uint64_t)(fp->n_experts_used + 1u) * (fp->ff_exp + E)));
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, (uint64_t)fp->n_experts)); /* moe_lists */
    floats = ds4_qwen4_plan_add_sat(floats, ds4_qwen4_plan_mul_sat(T, (uint64_t)fp->ff_exp * 3u)); /* sh_gate, sh_up, sh_mid */
    floats = ds4_qwen4_plan_add_sat(floats, (uint64_t)fp->n_experts); /* moe_counts */
    floats = ds4_qwen4_plan_add_sat(floats, 3ull * fp->n_head * 64u * (fp->head_dim + 2u)); /* attn_part */
    floats = ds4_qwen4_plan_add_sat(floats, (uint64_t)(mtp_enabled ? 3u : 1u) * fp->vocab_size); /* logits */
    return ds4_qwen4_plan_mul_sat(floats, 4u);
}

/* Engine-shared double-buffered decode/prefill expert staging buffers in VRAM. */
static inline uint64_t ds4_qwen4_plan_staging_bytes(const ds4_qwen4_model_footprint *fp) {
    if (!fp) return 0;
    const uint64_t proj_max = (fp->expert_max_bytes + 2u) / 3u;
    const uint64_t decode_stage = ds4_qwen4_plan_mul_sat(2u, ds4_qwen4_plan_mul_sat((uint64_t)fp->n_experts_used * 2u, proj_max));
    const uint64_t prefill_stage = ds4_qwen4_plan_mul_sat(2u, ds4_qwen4_plan_mul_sat(128u, proj_max));
    return ds4_qwen4_plan_add_sat(decode_stage, prefill_stage);
}

/* Total workspace bytes for a single session (graph scratch + shared staging). */
static inline uint64_t ds4_qwen4_plan_workspace_bytes(const ds4_qwen4_model_footprint *fp,
        uint32_t ctx_cap, uint32_t prefill_cap, bool mtp_enabled) {
    return ds4_qwen4_plan_add_sat(
        ds4_qwen4_plan_graph_scratch_bytes(fp, ctx_cap, prefill_cap, mtp_enabled),
        ds4_qwen4_plan_staging_bytes(fp));
}

static inline uint64_t ds4_qwen4_plan_mtp_scratch_bytes(const ds4_qwen4_model_footprint *fp,
        bool mtp_enabled) {
    if (!fp || !mtp_enabled) return 0;
    const uint64_t E = fp->n_embd, hc = fp->n_hc;
    const uint64_t floats = 3ull * E + 3ull * (hc + 1u) * 2u * E +
        3ull * (hc + 1u) * E + 3ull * hc * E + ((fp->vocab_size + 4095u) / 4096u) * 2u + 1u;
    return ds4_qwen4_plan_mul_sat(floats, 4u);
}

/* Incremental VRAM required to accept one additional concurrent session. */
static inline uint64_t ds4_qwen4_plan_session_delta_vram(const ds4_qwen4_model_footprint *fp,
        uint32_t ctx_cap, uint32_t prefill_cap, bool mtp_enabled,
        bool kv_streaming, uint32_t kv_resident_rows, bool share_workspace) {
    uint64_t host_kv = 0;
    const uint64_t kv = ds4_qwen4_plan_kv_bytes(fp, ctx_cap, mtp_enabled, kv_streaming, kv_resident_rows, &host_kv);
    const uint64_t gdn = ds4_qwen4_plan_gdn_state_bytes(fp, mtp_enabled);
    const uint64_t scratch = share_workspace
        ? (uint64_t)(mtp_enabled ? 3u : 1u) * fp->vocab_size * 4u
        : ds4_qwen4_plan_graph_scratch_bytes(fp, ctx_cap, prefill_cap, mtp_enabled);
    const uint64_t mtp_extra = ds4_qwen4_plan_mtp_scratch_bytes(fp, mtp_enabled);
    return ds4_qwen4_plan_add_sat(
        ds4_qwen4_plan_add_sat(kv, gdn),
        ds4_qwen4_plan_add_sat(scratch, mtp_extra));
}

static inline bool ds4_qwen4_plan_build(const ds4_qwen4_model_footprint *fp,
        const ds4_qwen4_plan_request *req, ds4_qwen4_placement_plan *plan) {
    if (!fp || !req || !plan) return false;
    memset(plan, 0, sizeof(*plan));
    plan->effective_mode = req->requested_mode;
    plan->total_trunk_experts = fp->n_trunk_layers * fp->n_experts;
    plan->ssd_engram_bytes = fp->engram_bytes;
    plan->host_page_cache_bytes = req->ram_page_cache_bytes;

    if (!req->ctx_cap || !req->prefill_cap || !fp->n_trunk_layers || !fp->n_experts || !fp->expert_max_bytes) {
        snprintf(plan->reason, sizeof(plan->reason), "invalid Qwen4 placement geometry or zero context");
        return false;
    }
    const uint32_t sessions = req->sessions ? req->sessions : 1u;
    const uint64_t margin = req->vram_context_margin ? req->vram_context_margin : (2ull * 1073741824ull);
    uint64_t vram_budget = req->vram_budget_bytes ? req->vram_budget_bytes : req->vram_free_bytes;
    if (req->vram_free_bytes && vram_budget > req->vram_free_bytes) vram_budget = req->vram_free_bytes;
    plan->vram_budget = vram_budget;
    plan->vram_dense_fixed = fp->dense_fixed_bytes;

    uint64_t host_kv_per_session = 0;
    const uint64_t kv_one = ds4_qwen4_plan_kv_bytes(fp, req->ctx_cap, req->mtp_enabled,
        req->kv_streaming, req->kv_resident_rows, &host_kv_per_session);
    const uint64_t gdn_one = ds4_qwen4_plan_gdn_state_bytes(fp, req->mtp_enabled);
    const uint64_t scratch_one = ds4_qwen4_plan_graph_scratch_bytes(fp, req->ctx_cap, req->prefill_cap, req->mtp_enabled);
    const uint64_t staging = ds4_qwen4_plan_staging_bytes(fp);
    const uint64_t extra_logits = (sessions > 1u && req->share_workspace)
        ? ds4_qwen4_plan_mul_sat((uint64_t)(sessions - 1u), (uint64_t)(req->mtp_enabled ? 3u : 1u) * fp->vocab_size * 4u)
        : 0u;
    const uint64_t work_scratch = req->share_workspace
        ? ds4_qwen4_plan_add_sat(scratch_one, extra_logits)
        : ds4_qwen4_plan_mul_sat(scratch_one, sessions);
    const uint64_t work_base = ds4_qwen4_plan_add_sat(work_scratch, staging);
    const uint64_t mtp_extra = ds4_qwen4_plan_mtp_scratch_bytes(fp, req->mtp_enabled);

    plan->vram_kv_cache = ds4_qwen4_plan_mul_sat(kv_one, sessions);
    plan->vram_gdn_state = ds4_qwen4_plan_mul_sat(gdn_one, sessions);
    plan->vram_mtp_extra = ds4_qwen4_plan_mul_sat(mtp_extra, sessions);
    plan->vram_workspace = ds4_qwen4_plan_add_sat(work_base, margin);
    plan->vram_non_evictable = ds4_qwen4_plan_add_sat(
        ds4_qwen4_plan_add_sat(plan->vram_dense_fixed, plan->vram_kv_cache),
        ds4_qwen4_plan_add_sat(plan->vram_gdn_state,
                               ds4_qwen4_plan_add_sat(plan->vram_workspace, plan->vram_mtp_extra)));

    /* Minimum VRAM needed beyond non-evictable costs: one layer's active experts. */
    const uint64_t min_active_experts = ds4_qwen4_plan_mul_sat((uint64_t)fp->n_experts_used, fp->expert_max_bytes);
    if (vram_budget < ds4_qwen4_plan_add_sat(plan->vram_non_evictable, min_active_experts)) {
        snprintf(plan->reason, sizeof(plan->reason),
            "VRAM budget %.2f GiB < required non-evictable %.2f GiB (dense %.2f + KV %.2f + GDN %.2f + workspace/margin %.2f) for ctx=%u sessions=%u",
            (double)vram_budget / 1073741824.0,
            (double)ds4_qwen4_plan_add_sat(plan->vram_non_evictable, min_active_experts) / 1073741824.0,
            (double)plan->vram_dense_fixed / 1073741824.0,
            (double)plan->vram_kv_cache / 1073741824.0,
            (double)plan->vram_gdn_state / 1073741824.0,
            (double)plan->vram_workspace / 1073741824.0,
            req->ctx_cap, sessions);
        return false;
    }

    plan->vram_expert_budget = vram_budget - plan->vram_non_evictable;
    if (req->expert_vram_cap_set && req->expert_vram_cap_bytes < plan->vram_expert_budget)
        plan->vram_expert_budget = req->expert_vram_cap_bytes;
    const uint64_t routed_needed = ds4_qwen4_plan_add_sat(fp->routed_total_bytes,
        req->mtp_enabled ? fp->mtp_routed_bytes : 0u);
    const uint64_t cap_experts = fp->expert_min_bytes ? plan->vram_expert_budget / fp->expert_min_bytes : 0u;
    plan->vram_resident_experts = cap_experts >= plan->total_trunk_experts
        ? plan->total_trunk_experts : (uint32_t)cap_experts;
    plan->vram_expert_coverage_pct = plan->total_trunk_experts
        ? 100.0 * (double)plan->vram_resident_experts / (double)plan->total_trunk_experts : 0.0;

    /* Host memory budget calculation: separate pinned DMA, pageable/pinned RAM
     * expert cache, host KV mirror, and OS headroom (distinct from page cache).
     * Mirrors ds4_qwen4_ram_auto_budget(available - host_kv, UINT64_MAX). */
    const uint64_t host_kv_total = ds4_qwen4_plan_mul_sat(host_kv_per_session, sessions);
    const uint64_t dma_pinned_base = (req->ram_pageable ? 128ull * 1048576ull : 0ull) +
        16ull * ((fp->expert_max_bytes + 2u) / 3u + 16384u); /* bounded 16-slot async SSD staging */
    const uint64_t avail_after_kv = req->ram_available_bytes > host_kv_total
        ? req->ram_available_bytes - host_kv_total : 0u;
    uint64_t os_reserve = 6ull * 1073741824ull;
    if (avail_after_kv / 4u > os_reserve) os_reserve = avail_after_kv / 4u;
    plan->host_os_headroom = os_reserve;
    const uint64_t auto_ram_usable = avail_after_kv > os_reserve ? avail_after_kv - os_reserve : 0u;
    uint64_t effective_ram = req->ram_budget_bytes == UINT64_MAX ? auto_ram_usable : req->ram_budget_bytes;

    /* Resolve placement mode and enforce mode-specific admission control. */
    if (req->requested_mode == DS4_QWEN4_MEM_FULL_RESIDENT) {
        if (plan->vram_expert_budget < routed_needed) {
            snprintf(plan->reason, sizeof(plan->reason),
                "full-resident requires %.2f GiB VRAM for routed experts, only %.2f GiB available after fixed/KV/GDN/workspace; use hybrid or ssd-streamed",
                (double)routed_needed / 1073741824.0, (double)plan->vram_expert_budget / 1073741824.0);
            return false;
        }
        plan->effective_mode = DS4_QWEN4_MEM_FULL_RESIDENT;
        effective_ram = 0;
    } else if (req->requested_mode == DS4_QWEN4_MEM_SSD_STREAMED) {
        plan->effective_mode = DS4_QWEN4_MEM_SSD_STREAMED;
        effective_ram = 0;
    } else if (req->requested_mode == DS4_QWEN4_MEM_HYBRID) {
        if (effective_ram < min_active_experts) {
            snprintf(plan->reason, sizeof(plan->reason),
                "hybrid mode requires at least %.2f GiB RAM expert cache budget, only %.2f GiB available; use ssd-streamed",
                (double)min_active_experts / 1073741824.0, (double)effective_ram / 1073741824.0);
            return false;
        }
        plan->effective_mode = DS4_QWEN4_MEM_HYBRID;
    } else {
        /* AUTO: pick the highest-residency mode that closes cleanly. */
        if (plan->vram_expert_budget >= routed_needed) {
            plan->effective_mode = DS4_QWEN4_MEM_FULL_RESIDENT;
            effective_ram = 0;
        } else if (effective_ram >= min_active_experts) {
            plan->effective_mode = DS4_QWEN4_MEM_HYBRID;
        } else {
            plan->effective_mode = DS4_QWEN4_MEM_SSD_STREAMED;
            effective_ram = 0;
        }
    }

    /* Cap RAM middle tier to remaining non-VRAM routed bytes + slab alignment overhead when auto. */
    const uint64_t non_vram_routed = routed_needed > plan->vram_expert_budget
        ? routed_needed - plan->vram_expert_budget : 0u;
    if (req->ram_budget_bytes == UINT64_MAX && effective_ram > 0 && non_vram_routed > 0) {
        /* Leave headroom for overlap copies in RAM cache (full routed size cap). */
        if (effective_ram > routed_needed + 256ull * 1048576ull)
            effective_ram = routed_needed + 256ull * 1048576ull;
    }
    plan->ram_budget = effective_ram;
    const uint64_t ram_expert_cap = fp->expert_min_bytes ? effective_ram / (fp->expert_min_bytes + 36864u) : 0u;
    const uint32_t remaining_experts = plan->total_trunk_experts > plan->vram_resident_experts
        ? plan->total_trunk_experts - plan->vram_resident_experts : 0u;
    plan->ram_resident_experts = ram_expert_cap >= remaining_experts
        ? remaining_experts : (uint32_t)ram_expert_cap;

    if (req->ram_pageable) {
        plan->host_pinned_bytes = dma_pinned_base;
        plan->host_pageable_bytes = ds4_qwen4_plan_add_sat(effective_ram, host_kv_total);
    } else {
        plan->host_pinned_bytes = ds4_qwen4_plan_add_sat(dma_pinned_base, effective_ram);
        plan->host_pageable_bytes = host_kv_total;
    }
    const uint64_t ram_covered_bytes = ds4_qwen4_plan_mul_sat((uint64_t)plan->ram_resident_experts, fp->expert_min_bytes);
    plan->ssd_cold_expert_bytes = non_vram_routed > ram_covered_bytes ? non_vram_routed - ram_covered_bytes : 0u;
    plan->admitted = true;
    snprintf(plan->reason, sizeof(plan->reason), "ok");
    return true;
}

static inline void ds4_qwen4_plan_log(const ds4_qwen4_placement_plan *p, FILE *out) {
    if (!p || !out) return;
    const double GiB = 1073741824.0;
    fprintf(out,
        "ds4: Qwen4 placement mode=%s admitted=%d | VRAM budget=%.2f GiB (fixed=%.2f KV=%.2f GDN=%.2f workspace+margin=%.2f experts=%.2f -> %u/%u = %.1f%%) | "
        "Host RAM budget=%.2f GiB (pinned=%.2f pageable=%.2f OS_page_cache=%.2f headroom=%.2f -> +%u experts) | "
        "SSD cold_experts=%.2f GiB Engram=%.2f GiB\n",
        ds4_qwen4_memory_mode_name(p->effective_mode), p->admitted ? 1 : 0,
        (double)p->vram_budget / GiB, (double)p->vram_dense_fixed / GiB,
        (double)p->vram_kv_cache / GiB, (double)p->vram_gdn_state / GiB,
        (double)p->vram_workspace / GiB, (double)p->vram_expert_budget / GiB,
        p->vram_resident_experts, p->total_trunk_experts, p->vram_expert_coverage_pct,
        (double)p->ram_budget / GiB, (double)p->host_pinned_bytes / GiB,
        (double)p->host_pageable_bytes / GiB, (double)p->host_page_cache_bytes / GiB,
        (double)p->host_os_headroom / GiB, p->ram_resident_experts,
        (double)p->ssd_cold_expert_bytes / GiB, (double)p->ssd_engram_bytes / GiB);
}

#ifdef __cplusplus
}
#endif

#endif
