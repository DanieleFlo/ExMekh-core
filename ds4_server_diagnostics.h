#ifndef DS4_SERVER_DIAGNOSTICS_H
#define DS4_SERVER_DIAGNOSTICS_H

/* Structured server diagnostics: bounded in-memory ring buffers for request
 * state transitions and server log records, exposed via GET /v1/diagnostics
 * and optional --diagnostics-jsonl. Keeps zero prompt/response user text. */

#define DS4_DIAG_REQ_CAP 256
#define DS4_DIAG_LOG_CAP 1024
#define DS4_DIAG_LOG_MSG_MAX 384

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define DS4_DIAG_TLS _Thread_local
#else
#define DS4_DIAG_TLS __thread
#endif

typedef struct {
    uint64_t seq;
    double started_at;
    double finished_at;
    int slot_id;
    char api[24];
    char endpoint[32];
    char agent_context_id[128];
    char agentic_operation[24];
    char agentic_skill_call_id[96];
    bool agentic_present;
    bool has_tools;
    bool stream;
    bool multimodal;
    bool structured_output;
    bool thinking_enabled;
    bool interactive_resumed;
    uint64_t system_prefix_hash;
    int system_prefix_tokens;

    /* Cache resolution & prefix reuse */
    char cache_source[32];
    char cache_miss_reason[64];
    int live_pos_before;
    int live_common_prefix;
    bool live_vision_match;
    bool live_kv_miss_logged;
    int prompt_tokens;
    int cached_tokens;
    int prefill_tokens;
    int disk_cached_tokens;
    double disk_load_ms;
    bool resident_system_restored;
    double resident_system_restore_ms;
    bool resident_system_captured;
    double resident_system_capture_ms;
    int resident_system_capture_tokens;

    /* Disk KV saves during request */
    int kv_store_count;
    double kv_store_total_ms;
    int kv_store_last_tokens;
    char kv_store_last_reason[32];

    /* Vision embedding cache */
    int image_count;
    uint64_t images_hash;
    int vision_cache_hits;
    int vision_cache_misses;
    double vision_encode_ms;

    /* Prefill & decode */
    double prefill_ms;
    double prefill_tps;
    bool frontier_captured;
    double frontier_capture_ms;
    int frontier_capture_tokens;
    char frontier_capture_location[16];
    int completion_tokens;
    double decode_ms;
    double decode_tps;
    double total_ms;
    char finish_reason[32];
    char error[160];
    bool cancelled;
    bool dsml_recovery_attempted;
    int tool_calls_count;
    int skill_calls_count;

    /* Skill & agent-context checkpoints */
    int skill_checkpoints_saved;
    char skill_checkpoint_call_id[96];
    int skill_checkpoint_tokens;
    uint64_t skill_checkpoint_bytes;
    double skill_checkpoint_stage_ms;
    double skill_checkpoint_write_ms;
    bool skill_return_performed;
    int skill_return_restored_tokens;
    int skill_return_discarded_tokens;
    double skill_return_read_ms;
    double skill_return_restore_ms;
    bool skill_return_deleted;
    bool agent_context_saved;
    int agent_context_saved_tokens;
    double agent_context_save_ms;
    bool agent_context_restored;
    int agent_context_restored_tokens;
    double agent_context_restore_ms;
    bool agent_context_deleted;

    /* Post-response checkpoint canonicalization */
    bool post_canonicalize_attempted;
    bool post_canonicalize_succeeded;
    char post_canonicalize_source[32];
    int post_canonicalize_cached_tokens;
    int post_canonicalize_replay_tokens;
    int post_canonicalize_target_tokens;
    double post_canonicalize_ms;

    /* End-of-request server snapshot */
    int live_pos_after;
    uint64_t skill_checkpoint_live_bytes;
    uint64_t skill_checkpoint_peak_bytes;
    int active_skill_frames;
    int active_agent_contexts;
    int warnings_count;
    int errors_count;

    /* Ordered comma-separated state transitions for this request */
    char states[256];
} server_diag_request;

typedef struct {
    uint64_t seq;
    uint64_t req_seq;
    ds4_log_type type;
    char ts[16];
    char msg[DS4_DIAG_LOG_MSG_MAX];
} server_diag_log_entry;

typedef struct {
    server_diag_log_entry entries[DS4_DIAG_LOG_CAP];
    size_t count;
    size_t head;
    uint64_t next_seq;
    uint64_t dropped;
} server_diag_log_ring;

typedef struct {
    pthread_mutex_t mu;
    bool initialized;
    bool disabled;
    uint64_t next_req_seq;
    uint64_t req_dropped;
    int in_flight;
    server_diag_request reqs[DS4_DIAG_REQ_CAP];
    size_t req_count;
    size_t req_head;
    FILE *jsonl_fp;
} server_diag_store;

typedef struct {
    const char *model_id;
    const char *backend;
    int ctx_size;
    int slot_count;
    bool kv_disk_enabled;
    bool qwen_session_cache;
    uint64_t skill_checkpoint_count;
    uint64_t skill_return_count;
    uint64_t skill_checkpoint_live_bytes;
    uint64_t skill_checkpoint_peak_bytes;
    uint64_t agent_context_checkpoint_count;
    uint64_t agent_context_restore_count;
    int active_skill_frames;
    int active_agent_contexts;
} server_diag_snapshot;

static server_diag_log_ring g_diag_logs = {0};
static DS4_DIAG_TLS server_diag_request *tl_diag_active = NULL;

static const char *server_diag_log_type_name(ds4_log_type type) {
    switch (type) {
    case DS4_LOG_PREFILL: return "prefill";
    case DS4_LOG_GENERATION: return "generation";
    case DS4_LOG_KVCACHE: return "kvcache";
    case DS4_LOG_TOOL: return "tool";
    case DS4_LOG_WARNING: return "warning";
    case DS4_LOG_TIMING: return "timing";
    case DS4_LOG_OK: return "ok";
    case DS4_LOG_ERROR: return "error";
    case DS4_LOG_DEFAULT:
    default: return "default";
    }
}

static uint64_t server_diag_hash_tokens(const ds4_tokens *toks) {
    if (!toks || toks->len <= 0 || !toks->v) return 0;
    uint64_t h = UINT64_C(14695981039346656037);
    for (int i = 0; i < toks->len; i++) {
        uint32_t v = (uint32_t)toks->v[i];
        h = server_fnv1a_update(h, &v, sizeof(v));
    }
    return h;
}

static void server_diag_state_add(server_diag_request *d, const char *phase) {
    if (!d || !phase || !phase[0]) return;
    size_t cur = strlen(d->states);
    size_t add = strlen(phase);
    size_t need = (cur ? 1 : 0) + add;
    if (cur + need + 1 > sizeof(d->states)) return;
    if (cur) d->states[cur++] = ',';
    memcpy(d->states + cur, phase, add + 1);
}

static void server_diag_state_add_kv(server_diag_request *d, const char *prefix,
                                     const char *value) {
    if (!d || !prefix) return;
    char tmp[64];
    if (value && value[0]) snprintf(tmp, sizeof(tmp), "%s:%s", prefix, value);
    else snprintf(tmp, sizeof(tmp), "%s", prefix);
    server_diag_state_add(d, tmp);
}

/* ---------- Cohesive recorder methods for request telemetry ---------- */

static void server_diag_record_request_meta(server_diag_request *d,
                                            int slot_id,
                                            const char *api,
                                            const char *endpoint,
                                            const char *agent_context_id,
                                            bool agentic_return,
                                            const char *agentic_skill_call_id,
                                            bool agentic_present,
                                            bool has_tools,
                                            bool stream,
                                            bool multimodal,
                                            bool structured_output,
                                            bool thinking_enabled) {
    if (!d) return;
    d->slot_id = slot_id;
    snprintf(d->api, sizeof(d->api), "%s", api ? api : "");
    snprintf(d->endpoint, sizeof(d->endpoint), "%s", endpoint ? endpoint : "");
    if (agent_context_id) {
        snprintf(d->agent_context_id, sizeof(d->agent_context_id), "%s",
                 agent_context_id);
    }
    if (agentic_return) {
        snprintf(d->agentic_operation, sizeof(d->agentic_operation), "return");
    }
    if (agentic_skill_call_id) {
        snprintf(d->agentic_skill_call_id, sizeof(d->agentic_skill_call_id),
                 "%s", agentic_skill_call_id);
    }
    d->agentic_present = agentic_present;
    d->has_tools = has_tools;
    d->stream = stream;
    d->multimodal = multimodal;
    d->structured_output = structured_output;
    d->thinking_enabled = thinking_enabled;
}

static void server_diag_record_interactive_resumed(server_diag_request *d,
                                                   bool resumed) {
    if (!d) return;
    d->interactive_resumed = resumed;
    if (resumed) server_diag_state_add(d, "interactive_resume");
}

static void server_diag_record_vision(server_diag_request *d, int image_count,
                                      uint64_t images_hash, int cache_hits,
                                      int cache_misses, double encode_ms) {
    if (!d) return;
    d->image_count = image_count;
    d->images_hash = images_hash;
    d->vision_cache_hits = cache_hits;
    d->vision_cache_misses = cache_misses;
    d->vision_encode_ms = encode_ms;
}

static void server_diag_record_system_prefix(server_diag_request *d,
                                             const ds4_tokens *system_prefix) {
    if (!d || !system_prefix) return;
    d->system_prefix_tokens = system_prefix->len;
    d->system_prefix_hash = server_diag_hash_tokens(system_prefix);
}

static void server_diag_record_resident_system_restore(server_diag_request *d,
                                                       double restore_ms) {
    if (!d) return;
    d->resident_system_restored = true;
    d->resident_system_restore_ms = restore_ms;
    server_diag_state_add(d, "resident_system_restore");
}

static void server_diag_record_resident_system_capture_active(int tokens,
                                                              double capture_ms) {
    if (!tl_diag_active) return;
    tl_diag_active->resident_system_captured = true;
    tl_diag_active->resident_system_capture_ms = capture_ms;
    tl_diag_active->resident_system_capture_tokens = tokens;
    server_diag_state_add(tl_diag_active, "resident_system_capture");
}

static void server_diag_record_kv_store_active(int store_len,
                                               const char *reason,
                                               double store_ms) {
    if (!tl_diag_active) return;
    tl_diag_active->kv_store_count++;
    tl_diag_active->kv_store_total_ms += store_ms;
    tl_diag_active->kv_store_last_tokens = store_len;
    snprintf(tl_diag_active->kv_store_last_reason,
             sizeof(tl_diag_active->kv_store_last_reason), "%s",
             reason ? reason : "");
    server_diag_state_add_kv(tl_diag_active, "kv_store", reason);
}

static void server_diag_record_cache_resolution(server_diag_request *d,
                                                const char *cache_source,
                                                const char *miss_reason,
                                                bool miss_logged,
                                                int old_pos,
                                                int common,
                                                bool live_vision_match,
                                                int prompt_tokens,
                                                int cached_tokens,
                                                int disk_cached_tokens,
                                                double disk_load_ms) {
    if (!d) return;
    snprintf(d->cache_source, sizeof(d->cache_source), "%s",
             cache_source ? cache_source : "none");
    if (miss_logged && miss_reason && miss_reason[0]) {
        snprintf(d->cache_miss_reason, sizeof(d->cache_miss_reason), "%s",
                 miss_reason);
    }
    d->live_kv_miss_logged = miss_logged;
    d->live_pos_before = old_pos;
    d->live_common_prefix = common;
    d->live_vision_match = live_vision_match;
    d->prompt_tokens = prompt_tokens;
    d->cached_tokens = cached_tokens;
    d->prefill_tokens = prompt_tokens > cached_tokens ? prompt_tokens - cached_tokens : 0;
    d->disk_cached_tokens = disk_cached_tokens;
    d->disk_load_ms = disk_load_ms;
    server_diag_state_add_kv(d, "cache", cache_source);
    server_diag_state_add(d, "prefill");
}

static void server_diag_record_skill_checkpoint_active(const char *call_id,
                                                       int tokens,
                                                       uint64_t bytes,
                                                       double stage_ms,
                                                       double write_ms) {
    if (!tl_diag_active) return;
    tl_diag_active->skill_checkpoints_saved++;
    if (call_id && call_id[0]) {
        snprintf(tl_diag_active->skill_checkpoint_call_id,
                 sizeof(tl_diag_active->skill_checkpoint_call_id), "%s",
                 call_id);
    }
    tl_diag_active->skill_checkpoint_tokens = tokens;
    tl_diag_active->skill_checkpoint_bytes += bytes;
    tl_diag_active->skill_checkpoint_stage_ms += stage_ms;
    tl_diag_active->skill_checkpoint_write_ms += write_ms;
    server_diag_state_add(tl_diag_active, "skill_checkpoint");
}

static void server_diag_reset_skill_checkpoints(server_diag_request *d) {
    if (!d) return;
    d->skill_checkpoints_saved = 0;
    d->skill_checkpoint_call_id[0] = '\0';
    d->skill_checkpoint_tokens = 0;
    d->skill_checkpoint_bytes = 0;
    d->skill_checkpoint_stage_ms = 0.0;
    d->skill_checkpoint_write_ms = 0.0;
}

static void server_diag_record_skill_return(server_diag_request *d,
                                            int restored_tokens,
                                            int discarded_tokens,
                                            double read_ms,
                                            double restore_ms,
                                            bool deleted) {
    if (!d) return;
    d->skill_return_performed = true;
    d->skill_return_restored_tokens = restored_tokens;
    d->skill_return_discarded_tokens = discarded_tokens;
    d->skill_return_read_ms = read_ms;
    d->skill_return_restore_ms = restore_ms;
    d->skill_return_deleted = deleted;
    server_diag_state_add(d, "skill_return");
}

static void server_diag_record_agent_context_save_active(int tokens,
                                                         double write_ms) {
    if (!tl_diag_active) return;
    tl_diag_active->agent_context_saved = true;
    tl_diag_active->agent_context_saved_tokens = tokens;
    tl_diag_active->agent_context_save_ms = write_ms;
    server_diag_state_add(tl_diag_active, "agent_context_save");
}

static void server_diag_record_agent_context_restore(server_diag_request *d,
                                                     int restored_tokens,
                                                     double read_ms,
                                                     bool deleted) {
    if (!d) return;
    d->agent_context_restored = true;
    d->agent_context_restored_tokens = restored_tokens;
    d->agent_context_restore_ms = read_ms;
    d->agent_context_deleted = deleted;
    server_diag_state_add(d, "agent_context_restore");
}

static void server_diag_record_prefill_done(server_diag_request *d,
                                            double prefill_sec) {
    if (!d) return;
    d->prefill_ms = prefill_sec > 0.0 ? prefill_sec * 1000.0 : 0.0;
    d->prefill_tps = (prefill_sec > 0.0 && d->prefill_tokens > 0)
                         ? ((double)d->prefill_tokens / prefill_sec)
                         : 0.0;
}

static void server_diag_record_frontier_capture(server_diag_request *d,
                                                int tokens,
                                                const char *location,
                                                double capture_ms) {
    if (!d) return;
    d->frontier_captured = true;
    d->frontier_capture_ms = capture_ms;
    d->frontier_capture_tokens = tokens;
    snprintf(d->frontier_capture_location, sizeof(d->frontier_capture_location),
             "%s", location ? location : "");
    server_diag_state_add_kv(d, "frontier", location);
}

static void server_diag_record_decode_start(server_diag_request *d,
                                            int recovery_completion) {
    if (!d || recovery_completion != 0) return;
    server_diag_state_add(d, "decode");
}

static void server_diag_record_skill_call(server_diag_request *d) {
    if (!d) return;
    d->skill_calls_count++;
}

static void server_diag_record_decode_done(server_diag_request *d,
                                           int completion,
                                           double decode_sec,
                                           bool dsml_recovery_attempted,
                                           int tool_calls_count) {
    if (!d) return;
    d->completion_tokens = completion;
    d->decode_ms = decode_sec > 0.0 ? decode_sec * 1000.0 : 0.0;
    d->decode_tps = (decode_sec > 0.0 && completion > 0)
                        ? ((double)completion / decode_sec)
                        : 0.0;
    d->dsml_recovery_attempted = dsml_recovery_attempted;
    d->tool_calls_count = tool_calls_count;
}

static void server_diag_record_published(server_diag_request *d) {
    if (!d) return;
    server_diag_state_add(d, "response_published");
}

static void server_diag_record_finish(server_diag_request *d,
                                      const char *finish_reason,
                                      const char *err,
                                      bool cancelled) {
    if (!d) return;
    snprintf(d->finish_reason, sizeof(d->finish_reason), "%s",
             finish_reason ? finish_reason : "");
    if (err && err[0]) {
        snprintf(d->error, sizeof(d->error), "%s", err);
    }
    d->cancelled = cancelled;
}

static void server_diag_record_post_canonicalize_active(bool succeeded,
                                                        const char *source,
                                                        int cached_tokens,
                                                        int replay_tokens,
                                                        int target_tokens,
                                                        double elapsed_ms) {
    if (!tl_diag_active) return;
    tl_diag_active->post_canonicalize_attempted = true;
    tl_diag_active->post_canonicalize_succeeded = succeeded;
    snprintf(tl_diag_active->post_canonicalize_source,
             sizeof(tl_diag_active->post_canonicalize_source), "%s",
             source ? source : "failed");
    tl_diag_active->post_canonicalize_cached_tokens = cached_tokens;
    tl_diag_active->post_canonicalize_replay_tokens = replay_tokens;
    tl_diag_active->post_canonicalize_target_tokens = target_tokens;
    tl_diag_active->post_canonicalize_ms = elapsed_ms;
    server_diag_state_add_kv(tl_diag_active, "post_canonicalize", source);
}

static void server_diag_record_end_snapshot(server_diag_request *d,
                                            int live_pos_after,
                                            uint64_t live_bytes,
                                            uint64_t peak_bytes,
                                            int active_skill_frames,
                                            int active_agent_contexts,
                                            bool cancelled) {
    if (!d) return;
    if (d->finish_reason[0] == '\0') {
        if (cancelled) {
            d->cancelled = true;
            snprintf(d->finish_reason, sizeof(d->finish_reason), "cancelled");
        } else {
            snprintf(d->finish_reason, sizeof(d->finish_reason), "error");
        }
    }
    d->live_pos_after = live_pos_after;
    d->skill_checkpoint_live_bytes = live_bytes;
    d->skill_checkpoint_peak_bytes = peak_bytes;
    d->active_skill_frames = active_skill_frames;
    d->active_agent_contexts = active_agent_contexts;
}

/* ---------- Ring buffers, lifecycle & JSON serialization ---------- */

/* Caller holds server_log_mu. */
static void server_diag_log_record_locked(ds4_log_type type, const char *ts,
                                          const char *msg) {
    uint64_t seq = ++g_diag_logs.next_seq;
    size_t idx = 0;
    if (g_diag_logs.count < DS4_DIAG_LOG_CAP) {
        idx = (g_diag_logs.head + g_diag_logs.count) % DS4_DIAG_LOG_CAP;
        g_diag_logs.count++;
    } else {
        idx = g_diag_logs.head;
        g_diag_logs.head = (g_diag_logs.head + 1) % DS4_DIAG_LOG_CAP;
        g_diag_logs.dropped++;
    }
    server_diag_log_entry *e = &g_diag_logs.entries[idx];
    e->seq = seq;
    e->req_seq = tl_diag_active ? tl_diag_active->seq : 0;
    e->type = type;
    snprintf(e->ts, sizeof(e->ts), "%s", ts ? ts : "");
    snprintf(e->msg, sizeof(e->msg), "%s", msg ? msg : "");
    if (tl_diag_active) {
        if (type == DS4_LOG_WARNING) tl_diag_active->warnings_count++;
        else if (type == DS4_LOG_ERROR) tl_diag_active->errors_count++;
    }
}

static void server_diag_store_init(server_diag_store *ds, bool disabled) {
    if (!ds) return;
    memset(ds, 0, sizeof(*ds));
    pthread_mutex_init(&ds->mu, NULL);
    ds->initialized = true;
    ds->disabled = disabled;
}

static bool server_diag_store_open_jsonl(server_diag_store *ds,
                                         const char *path,
                                         char *err, size_t errlen) {
    if (!ds || !path || !path[0]) return true;
    ds->jsonl_fp = fopen(path, "a");
    if (!ds->jsonl_fp) {
        if (err && errlen) snprintf(err, errlen, "%s", strerror(errno));
        return false;
    }
    setvbuf(ds->jsonl_fp, NULL, _IOLBF, 0);
    return true;
}

static void server_diag_store_close(server_diag_store *ds) {
    if (!ds) return;
    if (ds->jsonl_fp) {
        fclose(ds->jsonl_fp);
        ds->jsonl_fp = NULL;
    }
    if (ds->initialized) {
        pthread_mutex_destroy(&ds->mu);
        ds->initialized = false;
    }
}

static uint64_t server_diag_begin_job(server_diag_store *ds,
                                      server_diag_request *d) {
    memset(d, 0, sizeof(*d));
    d->started_at = now_sec();
    snprintf(d->cache_source, sizeof(d->cache_source), "none");
    if (!ds || !ds->initialized) {
        d->seq = 1;
        tl_diag_active = d;
        return d->seq;
    }
    pthread_mutex_lock(&ds->mu);
    d->seq = ++ds->next_req_seq;
    ds->in_flight++;
    pthread_mutex_unlock(&ds->mu);
    tl_diag_active = d;
    return d->seq;
}

static void server_diag_append_request_json(buf *b,
                                            const server_diag_request *r) {
    buf_printf(b, "{\"seq\":%llu,\"slot_id\":%d,\"started_at\":%.6f,\"finished_at\":%.6f,",
               (unsigned long long)r->seq, r->slot_id,
               r->started_at, r->finished_at);
    buf_puts(b, "\"api\":"); json_escape(b, r->api);
    buf_puts(b, ",\"endpoint\":"); json_escape(b, r->endpoint);
    buf_puts(b, ",\"agent_context_id\":"); json_escape(b, r->agent_context_id);
    buf_puts(b, ",\"agentic_operation\":"); json_escape(b, r->agentic_operation);
    buf_puts(b, ",\"agentic_skill_call_id\":"); json_escape(b, r->agentic_skill_call_id);
    buf_printf(b, ",\"agentic_present\":%s,\"has_tools\":%s,\"stream\":%s,"
                  "\"multimodal\":%s,\"structured_output\":%s,\"thinking_enabled\":%s,"
                  "\"interactive_resumed\":%s,",
               r->agentic_present ? "true" : "false",
               r->has_tools ? "true" : "false",
               r->stream ? "true" : "false",
               r->multimodal ? "true" : "false",
               r->structured_output ? "true" : "false",
               r->thinking_enabled ? "true" : "false",
               r->interactive_resumed ? "true" : "false");
    buf_printf(b, "\"system_prefix_hash\":\"%016llx\",\"system_prefix_tokens\":%d,",
               (unsigned long long)r->system_prefix_hash,
               r->system_prefix_tokens);
    buf_puts(b, "\"cache_source\":"); json_escape(b, r->cache_source);
    buf_puts(b, ",\"cache_miss_reason\":"); json_escape(b, r->cache_miss_reason);
    buf_printf(b, ",\"live_pos_before\":%d,\"live_common_prefix\":%d,"
                  "\"live_vision_match\":%s,\"live_kv_miss_logged\":%s,"
                  "\"prompt_tokens\":%d,\"cached_tokens\":%d,\"prefill_tokens\":%d,"
                  "\"disk_cached_tokens\":%d,\"disk_load_ms\":%.3f,"
                  "\"resident_system_restored\":%s,\"resident_system_restore_ms\":%.3f,"
                  "\"resident_system_captured\":%s,\"resident_system_capture_ms\":%.3f,"
                  "\"resident_system_capture_tokens\":%d,",
               r->live_pos_before, r->live_common_prefix,
               r->live_vision_match ? "true" : "false",
               r->live_kv_miss_logged ? "true" : "false",
               r->prompt_tokens, r->cached_tokens, r->prefill_tokens,
               r->disk_cached_tokens, r->disk_load_ms,
               r->resident_system_restored ? "true" : "false",
               r->resident_system_restore_ms,
               r->resident_system_captured ? "true" : "false",
               r->resident_system_capture_ms,
               r->resident_system_capture_tokens);
    buf_printf(b, "\"kv_store_count\":%d,\"kv_store_total_ms\":%.3f,"
                  "\"kv_store_last_tokens\":%d,\"kv_store_last_reason\":",
               r->kv_store_count, r->kv_store_total_ms, r->kv_store_last_tokens);
    json_escape(b, r->kv_store_last_reason);
    buf_printf(b, ",\"image_count\":%d,\"images_hash\":\"%016llx\","
                  "\"vision_cache_hits\":%d,\"vision_cache_misses\":%d,"
                  "\"vision_encode_ms\":%.3f,",
               r->image_count, (unsigned long long)r->images_hash,
               r->vision_cache_hits, r->vision_cache_misses,
               r->vision_encode_ms);
    buf_printf(b, "\"prefill_ms\":%.3f,\"prefill_tps\":%.2f,"
                  "\"frontier_captured\":%s,\"frontier_capture_ms\":%.3f,"
                  "\"frontier_capture_tokens\":%d,\"frontier_capture_location\":",
               r->prefill_ms, r->prefill_tps,
               r->frontier_captured ? "true" : "false",
               r->frontier_capture_ms, r->frontier_capture_tokens);
    json_escape(b, r->frontier_capture_location);
    buf_printf(b, ",\"completion_tokens\":%d,\"decode_ms\":%.3f,\"decode_tps\":%.2f,"
                  "\"total_ms\":%.3f,\"finish_reason\":",
               r->completion_tokens, r->decode_ms, r->decode_tps, r->total_ms);
    json_escape(b, r->finish_reason);
    buf_puts(b, ",\"error\":"); json_escape(b, r->error);
    buf_printf(b, ",\"cancelled\":%s,\"dsml_recovery_attempted\":%s,"
                  "\"tool_calls_count\":%d,\"skill_calls_count\":%d,",
               r->cancelled ? "true" : "false",
               r->dsml_recovery_attempted ? "true" : "false",
               r->tool_calls_count, r->skill_calls_count);
    buf_printf(b, "\"skill_checkpoints_saved\":%d,\"skill_checkpoint_call_id\":",
               r->skill_checkpoints_saved);
    json_escape(b, r->skill_checkpoint_call_id);
    buf_printf(b, ",\"skill_checkpoint_tokens\":%d,"
                  "\"skill_checkpoint_bytes\":%llu,\"skill_checkpoint_stage_ms\":%.3f,"
                  "\"skill_checkpoint_write_ms\":%.3f,"
                  "\"skill_return_performed\":%s,\"skill_return_restored_tokens\":%d,"
                  "\"skill_return_discarded_tokens\":%d,\"skill_return_read_ms\":%.3f,"
                  "\"skill_return_restore_ms\":%.3f,\"skill_return_deleted\":%s,"
                  "\"agent_context_saved\":%s,\"agent_context_saved_tokens\":%d,"
                  "\"agent_context_save_ms\":%.3f,\"agent_context_restored\":%s,"
                  "\"agent_context_restored_tokens\":%d,\"agent_context_restore_ms\":%.3f,"
                  "\"agent_context_deleted\":%s,",
               r->skill_checkpoint_tokens,
               (unsigned long long)r->skill_checkpoint_bytes,
               r->skill_checkpoint_stage_ms, r->skill_checkpoint_write_ms,
               r->skill_return_performed ? "true" : "false",
               r->skill_return_restored_tokens, r->skill_return_discarded_tokens,
               r->skill_return_read_ms, r->skill_return_restore_ms,
               r->skill_return_deleted ? "true" : "false",
               r->agent_context_saved ? "true" : "false",
               r->agent_context_saved_tokens, r->agent_context_save_ms,
               r->agent_context_restored ? "true" : "false",
               r->agent_context_restored_tokens, r->agent_context_restore_ms,
               r->agent_context_deleted ? "true" : "false");
    buf_printf(b, "\"post_canonicalize_attempted\":%s,"
                  "\"post_canonicalize_succeeded\":%s,\"post_canonicalize_source\":",
               r->post_canonicalize_attempted ? "true" : "false",
               r->post_canonicalize_succeeded ? "true" : "false");
    json_escape(b, r->post_canonicalize_source);
    buf_printf(b, ",\"post_canonicalize_cached_tokens\":%d,"
                  "\"post_canonicalize_replay_tokens\":%d,"
                  "\"post_canonicalize_target_tokens\":%d,"
                  "\"post_canonicalize_ms\":%.3f,",
               r->post_canonicalize_cached_tokens,
               r->post_canonicalize_replay_tokens,
               r->post_canonicalize_target_tokens,
               r->post_canonicalize_ms);
    buf_printf(b, "\"live_pos_after\":%d,\"skill_checkpoint_live_bytes\":%llu,"
                  "\"skill_checkpoint_peak_bytes\":%llu,"
                  "\"active_skill_frames\":%d,\"active_agent_contexts\":%d,"
                  "\"warnings_count\":%d,\"errors_count\":%d,\"states\":[",
               r->live_pos_after,
               (unsigned long long)r->skill_checkpoint_live_bytes,
               (unsigned long long)r->skill_checkpoint_peak_bytes,
               r->active_skill_frames, r->active_agent_contexts,
               r->warnings_count, r->errors_count);
    const char *p = r->states;
    bool first = true;
    while (p && *p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len > 0) {
            if (!first) buf_putc(b, ',');
            json_escape_n(b, p, len);
            first = false;
        }
        if (!comma) break;
        p = comma + 1;
    }
    buf_puts(b, "]}");
}

static void server_diag_commit_job(server_diag_store *ds,
                                   server_diag_request *d) {
    d->finished_at = now_sec();
    if (d->total_ms <= 0.0 && d->finished_at >= d->started_at) {
        d->total_ms = (d->finished_at - d->started_at) * 1000.0;
    }
    tl_diag_active = NULL;
    if (!ds || !ds->initialized) return;

    pthread_mutex_lock(&ds->mu);
    if (!ds->disabled) {
        size_t idx = 0;
        if (ds->req_count < DS4_DIAG_REQ_CAP) {
            idx = (ds->req_head + ds->req_count) % DS4_DIAG_REQ_CAP;
            ds->req_count++;
        } else {
            idx = ds->req_head;
            ds->req_head = (ds->req_head + 1) % DS4_DIAG_REQ_CAP;
            ds->req_dropped++;
        }
        ds->reqs[idx] = *d;
        if (ds->jsonl_fp) {
            buf line = {0};
            server_diag_append_request_json(&line, d);
            if (line.ptr) {
                fprintf(ds->jsonl_fp, "%s\n", line.ptr);
                fflush(ds->jsonl_fp);
            }
            buf_free(&line);
        }
    }
    if (ds->in_flight > 0) ds->in_flight--;
    pthread_mutex_unlock(&ds->mu);
}

typedef struct {
    uint64_t since_req;
    uint64_t since_log;
    bool include_logs;
    bool snapshot_only;
} server_diag_query;

static void server_diag_parse_query(const char *query, server_diag_query *out) {
    if (!out) return;
    out->since_req = 0;
    out->since_log = 0;
    out->include_logs = true;
    out->snapshot_only = false;
    if (!query || !query[0]) return;
    const char *p = query;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t len = amp ? (size_t)(amp - p) : strlen(p);
        const char *eq = memchr(p, '=', len);
        if (eq) {
            size_t klen = (size_t)(eq - p);
            const char *val = eq + 1;
            size_t vlen = len - klen - 1;
            char vbuf[64];
            if (vlen >= sizeof(vbuf)) vlen = sizeof(vbuf) - 1;
            memcpy(vbuf, val, vlen);
            vbuf[vlen] = '\0';
            if (klen == 9 && !strncmp(p, "since_req", 9)) {
                out->since_req = strtoull(vbuf, NULL, 10);
            } else if (klen == 9 && !strncmp(p, "since_log", 9)) {
                out->since_log = strtoull(vbuf, NULL, 10);
            } else if (klen == 12 && !strncmp(p, "include_logs", 12)) {
                out->include_logs = strcmp(vbuf, "0") != 0 &&
                                    strcmp(vbuf, "false") != 0;
            } else if (klen == 13 && !strncmp(p, "snapshot_only", 13)) {
                out->snapshot_only = strcmp(vbuf, "1") == 0 ||
                                     strcmp(vbuf, "true") == 0;
            }
        }
        if (!amp) break;
        p = amp + 1;
    }
}

static char *server_diag_build_json(server_diag_store *ds,
                                    pthread_mutex_t *log_mu,
                                    const server_diag_snapshot *snap,
                                    const server_diag_query *q) {
    buf b = {0};
    const uint64_t since_req = q ? q->since_req : 0;
    const uint64_t since_log = q ? q->since_log : 0;
    const bool snapshot_only = q && q->snapshot_only;
    const bool include_logs = !snapshot_only && (!q || q->include_logs);

    uint64_t latest_req_seq = 0;
    uint64_t req_dropped = 0;
    int in_flight = 0;
    server_diag_request *req_copy = NULL;
    size_t req_copy_len = 0;

    if (ds && ds->initialized) {
        pthread_mutex_lock(&ds->mu);
        latest_req_seq = ds->next_req_seq;
        req_dropped = ds->req_dropped;
        in_flight = ds->in_flight;
        if (!snapshot_only && ds->req_count > 0) {
            req_copy = (server_diag_request *)xmalloc(
                ds->req_count * sizeof(req_copy[0]));
            for (size_t i = 0; i < ds->req_count; i++) {
                size_t idx = (ds->req_head + i) % DS4_DIAG_REQ_CAP;
                if (ds->reqs[idx].seq > since_req) {
                    req_copy[req_copy_len++] = ds->reqs[idx];
                }
            }
        }
        pthread_mutex_unlock(&ds->mu);
    }

    uint64_t latest_log_seq = 0;
    uint64_t log_dropped = 0;
    server_diag_log_entry *log_copy = NULL;
    size_t log_copy_len = 0;

    if (log_mu) pthread_mutex_lock(log_mu);
    latest_log_seq = g_diag_logs.next_seq;
    log_dropped = g_diag_logs.dropped;
    if (include_logs && g_diag_logs.count > 0) {
        log_copy = (server_diag_log_entry *)xmalloc(
            g_diag_logs.count * sizeof(log_copy[0]));
        for (size_t i = 0; i < g_diag_logs.count; i++) {
            size_t idx = (g_diag_logs.head + i) % DS4_DIAG_LOG_CAP;
            if (g_diag_logs.entries[idx].seq > since_log) {
                log_copy[log_copy_len++] = g_diag_logs.entries[idx];
            }
        }
    }
    if (log_mu) pthread_mutex_unlock(log_mu);

    buf_puts(&b, "{\"server\":{\"model\":");
    json_escape(&b, snap && snap->model_id ? snap->model_id : "");
    buf_puts(&b, ",\"backend\":");
    json_escape(&b, snap && snap->backend ? snap->backend : "");
    buf_printf(&b, ",\"ctx_size\":%d,\"slot_count\":%d,"
                   "\"kv_disk_enabled\":%s,\"qwen_session_cache\":%s,"
                   "\"in_flight_jobs\":%d,\"latest_req_seq\":%llu,"
                   "\"latest_log_seq\":%llu,\"req_ring_dropped\":%llu,"
                   "\"log_ring_dropped\":%llu,"
                   "\"skill_checkpoint_count\":%llu,\"skill_return_count\":%llu,"
                   "\"skill_checkpoint_live_bytes\":%llu,"
                   "\"skill_checkpoint_peak_bytes\":%llu,"
                   "\"agent_context_checkpoint_count\":%llu,"
                   "\"agent_context_restore_count\":%llu,"
                   "\"active_skill_frames\":%d,\"active_agent_contexts\":%d},\"requests\":[",
               snap ? snap->ctx_size : 0,
               snap ? snap->slot_count : 0,
               snap && snap->kv_disk_enabled ? "true" : "false",
               snap && snap->qwen_session_cache ? "true" : "false",
               in_flight,
               (unsigned long long)latest_req_seq,
               (unsigned long long)latest_log_seq,
               (unsigned long long)req_dropped,
               (unsigned long long)log_dropped,
               (unsigned long long)(snap ? snap->skill_checkpoint_count : 0),
               (unsigned long long)(snap ? snap->skill_return_count : 0),
               (unsigned long long)(snap ? snap->skill_checkpoint_live_bytes : 0),
               (unsigned long long)(snap ? snap->skill_checkpoint_peak_bytes : 0),
               (unsigned long long)(snap ? snap->agent_context_checkpoint_count : 0),
               (unsigned long long)(snap ? snap->agent_context_restore_count : 0),
               snap ? snap->active_skill_frames : 0,
               snap ? snap->active_agent_contexts : 0);
    for (size_t i = 0; i < req_copy_len; i++) {
        if (i) buf_putc(&b, ',');
        server_diag_append_request_json(&b, &req_copy[i]);
    }
    buf_puts(&b, "],\"logs\":[");
    for (size_t i = 0; i < log_copy_len; i++) {
        if (i) buf_putc(&b, ',');
        buf_printf(&b, "{\"seq\":%llu,\"req_seq\":%llu,\"level\":",
                   (unsigned long long)log_copy[i].seq,
                   (unsigned long long)log_copy[i].req_seq);
        json_escape(&b, server_diag_log_type_name(log_copy[i].type));
        buf_puts(&b, ",\"ts\":");
        json_escape(&b, log_copy[i].ts);
        buf_puts(&b, ",\"msg\":");
        json_escape(&b, log_copy[i].msg);
        buf_putc(&b, '}');
    }
    buf_puts(&b, "]}");

    free(req_copy);
    free(log_copy);
    return buf_take(&b);
}

#endif /* DS4_SERVER_DIAGNOSTICS_H */
