/* Experimental Qwen4 forecaster observation and bounded buffered read-ahead.
 * Included only by the Linux CUDA graph. The native router owns demand. */
#include "ds4_qwen4_reuse_cost.h"

enum { Q4_HINT_HISTORY = 201, Q4_HINT_CYCLES = 51, Q4_HINT_ROUTES = 40 * 8,
       Q4_HINT_EMBED = 2048, Q4_HINT_LOGITS = 40 * 256, Q4_HINT_MAX_QUERIES = 15,
       Q4_PREFILL_TOKENS = 1024, Q4_PREFILL_FLOATS = 2 * Q4_HINT_LOGITS };

typedef enum {
    Q4_PREFILL_RETAIN_AUTO,
    Q4_PREFILL_RETAIN_OFF,
    Q4_PREFILL_RETAIN_COMBINED,
} qwen4_prefill_retention;

typedef struct {
    uint32_t position;
    int parent;
    float hidden[Q4_HINT_EMBED];
} qwen4_mamba_feature;

#include "ds4_qwen4_mtp_prefix.h"
enum { Q4_REUSE_FLOATS = DS4_QWEN4_REUSE_BLOCKS * Q4_HINT_LOGITS,
       Q4_PREFIX_ROWS = 35, Q4_PREFIX_BYTES = Q4_PREFIX_ROWS * Q4_HINT_LOGITS * sizeof(float) };

typedef struct {
    ds4_read_task task;
    const float *weights;
    uint8_t routes[Q4_HINT_HISTORY][Q4_HINT_ROUTES];
    uint8_t visible[Q4_HINT_HISTORY], depth[Q4_HINT_CYCLES];
    float features[Q4_HINT_CYCLES * 4 * Q4_HINT_EMBED];
    uint8_t ranks[40][DS4_QWEN4_MAMBA_TOP];
    int picks[40];
    unsigned start, chunk, window, route_rows, mtp_rows;
    uint32_t prefill_count;
    uint32_t prefill_tokens[Q4_PREFILL_TOKENS];
    uint64_t hint_budget;
    double submitted, elapsed_ms;
    float reuse[Q4_REUSE_FLOATS];
    float *cpu_scratch;
    ds4_qwen4_mamba_history *cpu_history;
    unsigned reuse_blocks;
    bool consensus, cost, hmm;
    float *prefix;
    char gpu_socket[sizeof(((struct sockaddr_un *)0)->sun_path)];
    bool ranked, classic, buffered_advice, valid, reuse_policy;
} qwen4_mamba_work;

typedef struct {
    float *weights;
    FILE *prefill_trace;
    ds4_gpu_tensor *routes;
    ds4_gpu_tensor *hidden;
    uint32_t route_position[Q4_HINT_HISTORY];
    int route_token[Q4_HINT_HISTORY];
    uint8_t history[Q4_HINT_HISTORY][Q4_HINT_ROUTES];
    qwen4_mamba_feature features[Q4_HINT_CYCLES];
    uint32_t capture_rows;
    bool capture_failed, route_tap, route_audit;
    bool routes_captured[40];
    int32_t *host_routes;
    uint64_t route_tap_layers, route_fallback_layers, route_audit_mismatches;
    int picks[40];
    bool ranked;
    uint8_t ranks[40][DS4_QWEN4_MAMBA_TOP];
    uint64_t remaining_hint_bytes;
    uint64_t advised_bytes;
    ds4_read_queue prediction_queue;
    qwen4_mamba_work *work;
    bool pending, current, classic;
    bool classic_prefill, submitted_prefill, use_mtp_features;
    bool reuse_enabled, reuse_valid, reuse_after_embedding;
    bool reuse_after_batch, reuse_tail;
    unsigned submitted_position, reuse_origin, decode_stride;
    unsigned route_overlap_samples, rapid_refresh_until;
    float route_overlap;
    bool adaptive_stride;
    uint64_t history_epoch;
    float *reuse;
    float *cpu_scratch;
    ds4_qwen4_mamba_history *cpu_history;
    unsigned reuse_blocks;
    bool consensus, cost, hmm;
    float *prefill_scores;
    float *prefix, *prefix_work;
    unsigned prefix_origin;
    q4_prefix_mode prefix_mode;
    q4_prefix_state prefix_state[2];
    q4_prefix_fit fit;
    q4_prefix_feedback fit_feedback[2][3];
    float draft_prob, draft_gap;
    bool target_tail, first_feature;
    bool prefix_chain_ready, prefix_trace;
    double prefix_margin;
    unsigned prefill_horizon, prefill_origin;
    qwen4_prefill_retention prefill_retention;
    const ds4_tokens *deferred_prompt;
    char gpu_socket[sizeof(((struct sockaddr_un *)0)->sun_path)];
} qwen4_mamba_observer;

static uint64_t qwen4_mamba_history_epoch;

static void qwen4_mamba_reset(qwen4_mamba_observer *mamba) {
    if (!mamba) return;
    /* A restored prefix can publish at the same origin as the discarded history. */
    mamba->prefix_origin = UINT32_MAX;
    mamba->prefix_chain_ready = false;
    mamba->target_tail = mamba->first_feature = false;
    mamba->draft_prob = mamba->draft_gap = 0;
    memset(mamba->prefix_state, 0, sizeof(mamba->prefix_state));
    mamba->history_epoch = __atomic_add_fetch(&qwen4_mamba_history_epoch, 1, __ATOMIC_RELAXED);
    memset(mamba->route_position, 0xff, sizeof(mamba->route_position));
    for (size_t i = 0; i < Q4_HINT_CYCLES; ++i) mamba->features[i].position = UINT32_MAX;
    mamba->capture_rows = 0;
    mamba->ranked = mamba->current = mamba->reuse_valid = false;
    mamba->submitted_position = UINT32_MAX;
    mamba->route_overlap_samples = mamba->rapid_refresh_until = 0;
    mamba->submitted_prefill = false;
    mamba->prefill_origin = UINT32_MAX;
    mamba->deferred_prompt = NULL;
    mamba->remaining_hint_bytes = mamba->advised_bytes = 0;
}

static void qwen4_mamba_free(qwen4_mamba_observer *mamba) {
    if (!mamba) return;
    ds4_read_queue_stop(&mamba->prediction_queue);
    if (mamba->prefill_trace) fclose(mamba->prefill_trace);
    free(mamba->work);
    free(mamba->prefix);
    free(mamba->prefix_work);
    free(mamba->reuse);
    free(mamba->cpu_scratch);
    free(mamba->cpu_history);
    free(mamba->prefill_scores);
    if (mamba->route_tap_layers || mamba->route_fallback_layers)
        fprintf(stderr, "ds4: Mamba routes reused=%" PRIu64 " fallback=%" PRIu64 " mismatches=%" PRIu64 "\n",
            mamba->route_tap_layers, mamba->route_fallback_layers, mamba->route_audit_mismatches);
    free(mamba->host_routes);
    ds4_gpu_tensor_free(mamba->routes);
    ds4_gpu_tensor_free(mamba->hidden);
    free(mamba->weights);
    free(mamba);
}

static qwen4_mamba_observer *qwen4_mamba_open(const char *path, bool route_only) {
    const uint64_t route_bytes = (uint64_t)Q4_HINT_HISTORY * Q4_HINT_ROUTES * sizeof(int32_t);
    const uint64_t hidden_bytes = (uint64_t)Q4_HINT_EMBED * sizeof(float);
    const uint64_t weights_bytes = (uint64_t)MAMBA_FLOATS * sizeof(float);
    const bool cpu_reuse = route_only && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_CPU_REUSE", 0);
    const bool reuse = cpu_reuse || ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE", 0);
    const bool tap = reuse && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_ROUTE_TAP", 1);
    const char *head = getenv("DS4_QWEN4_MAMBA_PREFILL_HORIZON");
    const unsigned horizon = !head ? 0u : !strcmp(head, "512") ? 512u :
        !strcmp(head, "1024") ? 1024u : 0u;
    if (cpu_reuse && (horizon || ds4_env_flag_enabled("DS4_QWEN4_MAMBA_CLASSIC", 0))) {
        fprintf(stderr, "ds4: Mamba CPU reuse requires route history without prefill heads or classic mode\n");
        return NULL;
    }
    const char *fixed = getenv("DS4_QWEN4_MTP_DEPTH");
    const int depth = fixed ? atoi(fixed) : 0;
    const q4_prefix_mode mode = depth == 2 || depth == 3 ? Q4_PREFIX_OFF :
        q4_prefix_parse(getenv("DS4_QWEN4_MTP_PREFIX"));
    unsigned blocks = DS4_QWEN4_REUSE_BLOCKS;
    const bool classic = reuse && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_CLASSIC", 0);
    const bool hmm = cpu_reuse && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_HMM", 0);
    const bool cost = hmm || (cpu_reuse && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_COST", 0));
    const bool consensus = cost || (cpu_reuse && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_CONSENSUS", 0));
    const char *limit = (cpu_reuse || classic) ? getenv("DS4_QWEN4_MAMBA_DECODE_BLOCKS") : NULL;
    if (limit) {
        char *end = NULL;
        const unsigned long n = strtoul(limit, &end, 10);
        if (!n || n > blocks || *end) {
            fprintf(stderr, "ds4: Mamba decode blocks must be in [1,%u]\n", blocks);
            return NULL;
        }
        blocks = (unsigned)n;
    }
    if (consensus) {
        const unsigned required = cost ? Q4_COST_BLOCKS : 2u;
        if ((limit && blocks != required) || ds4_env_flag_enabled("DS4_QWEN4_MAMBA_DIRECT", 0) ||
            ds4_env_flag_enabled("DS4_QWEN4_MAMBA_AHEAD", 0)) {
            fprintf(stderr, "ds4: consensus requires %u blocks and filtered demand-only admission\n", required);
            return NULL;
        }
        blocks = required;
    }
    const size_t cpu_bytes = cpu_reuse ? sizeof(float) * blocks * 8u * Q4_HINT_LOGITS : 0;
    /* Use the savings from shorter forecasts to cache normalized route rows. */
    const bool cache_rows = cpu_reuse && cpu_bytes + sizeof(ds4_qwen4_mamba_history)
                            <= sizeof(float) * DS4_QWEN4_MAMBA_REUSE_SCRATCH;
    const uint64_t host_scratch = sizeof(qwen4_mamba_work) + cpu_bytes +
        (cache_rows ? sizeof(ds4_qwen4_mamba_history) : 0) +
        Q4_HINT_MAX_QUERIES * (uint64_t)Q4_HINT_LOGITS * sizeof(float) + route_bytes +
        (reuse ? sizeof(float) * Q4_REUSE_FLOATS : 0) + (tap ? route_bytes : 0) +
        (reuse && horizon ? sizeof(float) * Q4_PREFILL_FLOATS : 0);
    uint64_t host_available = 0, device_available = 0;
    if (!ds4_linux_nonmovable_memory(&host_available) ||
        host_available < weights_bytes + host_scratch + sizeof(qwen4_mamba_observer) ||
        !ds4_gpu_device_memory_info(&device_available, NULL) ||
        device_available < route_bytes + hidden_bytes) return NULL;
    /* Validate framing and weights before running the predictor. */
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[8];
    float *weights = NULL;
    if (fread(magic, 1, sizeof(magic), f) == sizeof(magic) &&
        !memcmp(magic, "DS4MAM1\n", sizeof(magic))) {
        weights = malloc((size_t)MAMBA_FLOATS * sizeof(float));
        if (weights && (fread(weights, sizeof(float), MAMBA_FLOATS, f) != MAMBA_FLOATS ||
                        fgetc(f) != EOF || ferror(f))) {
            free(weights);
            weights = NULL;
        }
    }
    fclose(f);
    if (!weights) return NULL;
    static const uint8_t expected[32] = {0x76, 0x77, 0x92, 0xdc, 0xcc, 0x21, 0x8b, 0xed, 0xe9, 0x03, 0x2f, 0x2c, 0xea, 0x40, 0x65, 0x64, 0xb5, 0xdc, 0x91, 0x82, 0xc3, 0x71, 0x91, 0x4c, 0x87, 0xf3, 0x7c, 0xdc, 0xde, 0x63, 0xb5, 0x54};
    uint8_t digest[32];
    ds4_sha256 sha;
    ds4_sha256_init(&sha);
    ds4_sha256_update(&sha, weights, (size_t)MAMBA_FLOATS * sizeof(float));
    ds4_sha256_final(&sha, digest);
    if (memcmp(expected, digest, sizeof(digest))) {
        free(weights);
        return NULL;
    }
    for (size_t i = 0; i < MAMBA_FLOATS; ++i) if (!isfinite(weights[i])) {
        free(weights);
        return NULL;
    }
    qwen4_mamba_observer *mamba = calloc(1, sizeof(*mamba));
    if (!mamba) {
        free(weights);
        return NULL;
    }
    mamba->weights = weights;
    mamba->reuse_blocks = blocks;
    mamba->consensus = consensus;
    mamba->cost = cost;
    mamba->hmm = hmm;
    mamba->reuse_enabled = reuse;
    mamba->route_tap = tap;
    mamba->route_audit = tap && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_ROUTE_AUDIT", 0);
    if (tap) {
        mamba->host_routes = malloc(route_bytes);
        if (!mamba->host_routes) {
            qwen4_mamba_free(mamba);
            return NULL;
        }
    }
    mamba->classic = (mamba->reuse_enabled || ds4_env_flag_enabled("DS4_QWEN4_MAMBA_TIERED", 0)) &&
        ds4_env_flag_enabled("DS4_QWEN4_MAMBA_CLASSIC", 0);
    mamba->use_mtp_features = !route_only && !mamba->classic &&
        (!mamba->reuse_enabled || ds4_env_flag_enabled("DS4_QWEN4_MAMBA_MTP_FEATURES", 1));
    if (mamba->reuse_enabled) {
        const char *path = getenv("DS4_QWEN4_MAMBA_GPU_SOCKET");
        if (path && path[0] == '/' && strlen(path) < sizeof(mamba->gpu_socket))
            memcpy(mamba->gpu_socket, path, strlen(path) + 1);
        mamba->reuse = malloc(sizeof(float) * Q4_REUSE_FLOATS);
        if (cpu_reuse) mamba->cpu_scratch = malloc(cpu_bytes);
        if (cache_rows) mamba->cpu_history = calloc(1, sizeof(*mamba->cpu_history));
        mamba->classic_prefill = !mamba->classic &&
            ds4_env_flag_enabled("DS4_QWEN4_MAMBA_CLASSIC_PREFILL", 0);
        mamba->prefill_horizon = (mamba->classic || mamba->classic_prefill) ? 0 : horizon;
        if (mamba->prefill_horizon) {
            mamba->prefill_scores = malloc(sizeof(float) * Q4_PREFILL_FLOATS);
            const char *retention = getenv("DS4_QWEN4_MAMBA_PREFILL_RETENTION");
            if (retention && !strcmp(retention, "off"))
                mamba->prefill_retention = Q4_PREFILL_RETAIN_OFF;
            else if (retention && !strcmp(retention, "combined"))
                mamba->prefill_retention = Q4_PREFILL_RETAIN_COMBINED;
        }
        if (!mamba->reuse || (mamba->prefill_horizon && !mamba->prefill_scores) ||
            (cpu_reuse ? !mamba->cpu_scratch : (!mamba->classic && !mamba->gpu_socket[0]))) {
            qwen4_mamba_free(mamba);
            return NULL;
        }
        mamba->decode_stride = consensus ? 8 : 16;
        const char *stride = getenv("DS4_QWEN4_MAMBA_DECODE_STRIDE");
        if (stride && !strcmp(stride, "auto")) {
            mamba->adaptive_stride = true;
            mamba->decode_stride = 8;
        } else if (stride && *stride) {
            char *end = NULL;
            const unsigned long value = strtoul(stride, &end, 10);
            if (*stride != '-' && end != stride && !*end && value <= 120)
                mamba->decode_stride = (unsigned)value;
        }
        if (mode && mamba->use_mtp_features && mamba->decode_stride &&
            ds4_env_flag_enabled("DS4_QWEN4_STAGE_DEDUP", 0) &&
            host_available >= weights_bytes + host_scratch + sizeof(*mamba) + 2u * Q4_PREFIX_BYTES) {
            mamba->prefix = malloc(Q4_PREFIX_BYTES);
            mamba->prefix_work = malloc(Q4_PREFIX_BYTES);
            if (mamba->prefix && mamba->prefix_work) {
                if (mode >= Q4_PREFIX_FIT &&
                    !q4_prefix_read(getenv("DS4_QWEN4_MTP_FIT_PATH"), &mamba->fit)) {
                    fprintf(stderr, "ds4: invalid Q4FIT profile, prefix controller disabled\n");
                } else {
                    mamba->prefix_mode = mode;
                }
                mamba->prefix_trace = ds4_env_flag_enabled("DS4_QWEN4_MTP_PREFIX_TRACE", 0);
                const char *margin = getenv("DS4_QWEN4_MTP_PREFIX_MARGIN");
                char *end = NULL;
                const double value = margin ? strtod(margin, &end) : 0;
                if (end && !*end && value >= 0 && value <= 1) mamba->prefix_margin = value;
            }
        }
        mamba->reuse_after_embedding = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_AFTER_EMBEDDING", 0);
        mamba->reuse_after_batch = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_AFTER_BATCH", 0);
        mamba->reuse_tail = mamba->reuse_after_batch &&
            ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE_TAIL", 0);
    }
    mamba->routes = ds4_gpu_tensor_alloc((size_t)Q4_HINT_HISTORY * Q4_HINT_ROUTES * sizeof(int32_t));
    mamba->hidden = ds4_gpu_tensor_alloc(Q4_HINT_EMBED * sizeof(float));
    if (!mamba->routes || !mamba->hidden) {
        qwen4_mamba_free(mamba);
        return NULL;
    }
    const char *trace = getenv("DS4_QWEN4_MAMBA_PREFILL_TRACE");
    if (trace && trace[0]) {
        const int fd = open(trace, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0) {
            mamba->prefill_trace = fdopen(fd, "wb");
            if (!mamba->prefill_trace) close(fd);
            else if (fwrite("DS4PF01\n", 1, 8, mamba->prefill_trace) != 8) {
                fclose(mamba->prefill_trace);
                mamba->prefill_trace = NULL;
            }
        }
        if (!mamba->prefill_trace)
            fprintf(stderr, "ds4: cannot create new Mamba prefill route trace\n");
    }
    qwen4_mamba_reset(mamba);
    return mamba;
}

static void qwen4_mamba_tap(qwen4_mamba_observer *mamba, const ds4_gpu_tensor *selected,
                            unsigned layer, unsigned rows) {
    if (!mamba || !mamba->route_tap || layer >= 40 || !mamba->capture_rows) return;
    mamba->routes_captured[layer] = false;
    ds4_gpu_qwen4_routes_tap(selected, rows, mamba->capture_rows,
        mamba->host_routes + (size_t)layer * mamba->capture_rows * 8u,
        &mamba->routes_captured[layer]);
}

static void qwen4_mamba_layer(qwen4_mamba_observer *mamba, const ds4_gpu_tensor *selected,
        uint32_t layer, uint32_t rows) {
    if (!mamba || !mamba->capture_rows || mamba->capture_failed || layer >= 40) return;
    if (mamba->route_tap) {
        if (mamba->routes_captured[layer]) {
            ++mamba->route_tap_layers;
            if (!mamba->route_audit) return;
        } else {
            ++mamba->route_fallback_layers;
        }
    }
    const uint64_t row_bytes = 8 * sizeof(int32_t);
    const uint64_t step = mamba->capture_rows * row_bytes;
    mamba->capture_failed = !ds4_gpu_tensor_copy(mamba->routes, layer * step, selected,
                                                 (rows - mamba->capture_rows) * row_bytes, step);
}

/* Observe only committed routes. A short cadence after a change is bounded
 * and leaves the normal no-wait submission rules in charge. */
static void qwen4_mamba_observe_overlap(qwen4_mamba_observer *mamba, uint32_t pos) {
    if (!pos || mamba->route_position[(pos-1) % Q4_HINT_HISTORY] != pos-1) return;
    const uint8_t *current = mamba->history[pos % Q4_HINT_HISTORY];
    const uint8_t *previous = mamba->history[(pos-1) % Q4_HINT_HISTORY];
    unsigned common = 0;
    for (unsigned l = 0; l < 40; ++l) {
        uint64_t active[4] = {0};
        for (unsigned k = 0; k < 8; ++k) {
            unsigned id = previous[l*8 + k];
            active[id/64] |= UINT64_C(1) << (id % 64);
        }
        for (unsigned k = 0; k < 8; ++k) {
            unsigned id = current[l*8 + k];
            common += (unsigned)((active[id/64] >> (id % 64)) & 1);
        }
    }
    const float overlap = (float)common / Q4_HINT_ROUTES;
    if (mamba->route_overlap_samples >= 4 && overlap + 0.08f < mamba->route_overlap)
        mamba->rapid_refresh_until = pos + 4u;
    if (!mamba->route_overlap_samples) mamba->route_overlap = overlap;
    else mamba->route_overlap += 0.125f * (overlap - mamba->route_overlap);
    if (mamba->route_overlap_samples < 4) mamba->route_overlap_samples++;
}

static void qwen4_mamba_commit(qwen4_mamba_observer *mamba, uint32_t start,
        const int *tokens, unsigned total_rows, unsigned accepted_rows, bool prefill) {
    if (!mamba) return;
    const uint32_t rows = mamba->capture_rows;
    mamba->capture_rows = 0;
    if (!rows || mamba->capture_failed) return;
    const size_t count = (size_t)rows * Q4_HINT_ROUTES;
    bool legacy = !mamba->route_tap || mamba->route_audit;
    if (mamba->route_tap)
        for (unsigned l = 0; l < 40; ++l) legacy |= !mamba->routes_captured[l];
    int32_t *fallback = legacy ? malloc(count * sizeof(*fallback)) : NULL;
    if (legacy && (!fallback || !ds4_gpu_tensor_read(mamba->routes, 0, fallback,
                                                     count * sizeof(*fallback)))) {
        free(fallback);
        return;
    }
    if (mamba->route_audit) {
        for (unsigned l = 0; l < 40; ++l) {
            const size_t off = (size_t)l * rows * 8u;
            if (mamba->routes_captured[l] &&
                memcmp(fallback + off, mamba->host_routes + off, (size_t)rows * 8u * sizeof(int32_t))) {
                fprintf(stderr, "ds4: Mamba route audit mismatch pos=%u layer=%u\n", start, l);
                ++mamba->route_audit_mismatches;
                free(fallback);
                return;
            }
        }
    }
    for (uint32_t t = 0; t < rows && total_rows-rows+t < accepted_rows; ++t) {
        const uint32_t index = total_rows - rows + t;
        const uint32_t pos = start + index;
        const size_t slot = pos % Q4_HINT_HISTORY;
        bool valid = true;
        for (unsigned l = 0; l < 40; ++l) {
            const int32_t *ids = mamba->route_tap && mamba->routes_captured[l] ?
                mamba->host_routes : fallback;
            for (unsigned k = 0; k < 8; ++k) {
                const int32_t id = ids[(l * rows + t) * 8 + k];
                if (id < 0 || id >= 256) valid = false;
                mamba->history[slot][l * 8 + k] = (uint8_t)id;
            }
        }
        mamba->route_position[slot] = valid ? pos : UINT32_MAX;
        mamba->route_token[slot] = tokens[index];
        if (!prefill && valid && mamba->adaptive_stride)
            qwen4_mamba_observe_overlap(mamba, pos);
        if (prefill && valid && mamba->prefill_trace) {
            const uint32_t header[] = {pos, (uint32_t)tokens[index]};
            FILE *trace = mamba->prefill_trace;
            if (fwrite(header, sizeof(header), 1, trace) != 1 ||
                fwrite(mamba->history[slot], Q4_HINT_ROUTES, 1, trace) != 1) {
                fclose(trace);
                mamba->prefill_trace = NULL;
                fprintf(stderr, "ds4: Mamba prefill route trace write failed\n");
            }
        }
    }
    free(fallback);
}

static void qwen4_mamba_commit_feature(qwen4_mamba_observer *mamba, uint32_t pos, int parent) {
    if (!mamba) return;
    qwen4_mamba_feature *dest = &mamba->features[pos % Q4_HINT_CYCLES];
    dest->position = UINT32_MAX;
    if (!ds4_gpu_tensor_read(mamba->hidden, 0, dest->hidden, sizeof(dest->hidden))) return;
    for (unsigned i = 0; i < Q4_HINT_EMBED; ++i)
        dest->hidden[i] = f16_to_f32(f32_to_f16(dest->hidden[i]));
    dest->position = pos;
    dest->parent = parent;
}

static bool qwen4_mamba_file_range_resident(const ds4_model *model, uint64_t offset,
        uint64_t bytes, unsigned long page) {
    if (!page || !model->map || offset >= model->size || bytes > model->size - offset) return false;
    const uint64_t first = offset - offset % page;
    const uint64_t end = offset + bytes;
    for (uint64_t cursor = first; cursor < end;) {
        unsigned char resident[256];
        const uint64_t max_span = sizeof(resident) * (uint64_t)page;
        const size_t span = (size_t)(end - cursor < max_span ? end - cursor : max_span);
        const size_t count = (span + page - 1u) / page;
        if (mincore((char *)model->map + cursor, span, resident) != 0) return false;
        for (size_t i = 0; i < count; ++i) if (!(resident[i] & 1u)) return false;
        cursor += span;
    }
    return true;
}

/* Probe one distinct gate page per layer. A fully resident sample is a
 * signal to skip optional work. Ordinary reads handle any unseen misses. */
static bool qwen4_mamba_page_sample_warm(const ds4_model *model, const ds4_weights *weights,
        uint32_t start, unsigned long page) {
    for (unsigned layer = 0; layer < 40; ++layer) {
        const ds4_tensor *gate = weights->layer[layer].ffn_gate_exps;
        if (!gate || gate->bytes % 256u) return false;
        const unsigned expert = ((start / 32u) + layer * 31u) % 256u;
        const uint64_t offset = gate->abs_offset + expert * (gate->bytes / 256u);
        if (!qwen4_mamba_file_range_resident(model, offset, 1, page)) return false;
    }
    return true;
}

typedef struct { float score; unsigned id; } qwen4_mamba_rank;

static int qwen4_mamba_rank_cmp(const void *left, const void *right) {
    const qwen4_mamba_rank *a = left, *b = right;
    if (a->score != b->score) return (a->score > b->score) ? -1 : 1;
    return (int)a->id - (int)b->id;
}

static void qwen4_mamba_rank_experts(const float scores[256], uint8_t *ranks, unsigned count) {
    qwen4_mamba_rank ordered[256];
    for (unsigned e = 0; e < 256; ++e) ordered[e] = (qwen4_mamba_rank){scores[e], e};
    qsort(ordered, 256, sizeof(ordered[0]), qwen4_mamba_rank_cmp);
    for (unsigned e = 0; e < count; ++e) ranks[e] = ordered[e].id;
}

static void qwen4_mamba_order(qwen4_mamba_work *work, unsigned layer, const float scores[256]) {
    work->picks[layer] = sample_argmax(scores, 256);
    if (work->ranked) qwen4_mamba_rank_experts(scores, work->ranks[layer], DS4_QWEN4_MAMBA_TOP);
}

static void qwen4_mamba_score_classic(qwen4_mamba_work *work) {
    float scores[40][256];
    for (unsigned l = 0; l < 40; ++l)
        for (unsigned e = 0; e < 256; ++e)
            scores[l][e] = 16.0f * work->weights[MAMBA_PRIOR + l*256u + e];
    for (unsigned j = 0; j < Q4_HINT_HISTORY; ++j) {
        if (!work->visible[j]) continue;
        const float age = (float)(Q4_HINT_HISTORY - 1u - j);
        const float weight = exp2f(-age / 64.0f) + 2.0f * exp2f(-age / 4.0f);
        for (unsigned l = 0; l < 40; ++l)
            for (unsigned k = 0; k < 8; ++k)
                scores[l][work->routes[j][l*8u+k]] += weight;
    }
    for (unsigned l = 0; l < 40; ++l) {
        if (!work->consensus) qwen4_mamba_order(work, l, scores[l]);
        if (!work->reuse_policy) continue;
        float sum = 0;
        for (unsigned e = 0; e < 256; ++e) sum += scores[l][e];
        for (unsigned e = 0; e < 256; ++e) {
            const float p = fminf(0.999f, scores[l][e] / sum);
            if (work->cost) {
                work->reuse[l*256 + e] = Q4_COST_ROWS * fminf(1, 8*p);
                continue;
            }
            const float survive = expf(64.0f * log1pf(-p));
            float value = 0;
            if (work->consensus) {
                /* SSD-L already wrote P(use in +9..16) into plane 1. Replace
                 * its discounted plane 0 with classic P(use) for those same
                 * eight positions. Both predictors see only committed rows. */
                work->reuse[l*256 + e] = 1 - survive;
                continue;
            }
            for (unsigned block = work->reuse_blocks; block-- > 0;) {
                value = (1 - survive) + 0.875f * survive * value;
                work->reuse[(block*40 + l)*256 + e] = value;
            }
        }
    }
}

static bool qwen4_mamba_score_network(qwen4_mamba_work *work) {
    const unsigned far = work->window > 120 ? 120 : work->window;
    unsigned horizons[Q4_HINT_MAX_QUERIES] = {far / 4u, far / 2u, far * 3u / 4u, far};
    unsigned queries = 4;
    if (work->ranked) {
        queries = (far + 7u) / 8u;
        for (unsigned q = 0; q < queries; ++q) {
            const unsigned end = (q + 1u) * 8u;
            horizons[q] = end < far ? end : far;
        }
    } else if (work->window > 120) {
        horizons[0] = 81;
        horizons[1] = 96;
        horizons[2] = 112;
    }
    float *logits = malloc((size_t)queries * Q4_HINT_LOGITS * sizeof(float));
    if (!logits) return false;
    bool ok = ds4_qwen4_mamba_score(work->weights, MAMBA_FLOATS, &work->routes[0][0],
        work->visible, work->features, work->depth, horizons, queries, logits);
    for (unsigned layer = 0; layer < 40 && ok; ++layer) {
        float scores[256] = {0};
        for (unsigned query = 0; query < queries; ++query) {
            float weight = 1.0f;
            if (work->ranked) {
                unsigned length = horizons[query] - (query ? horizons[query - 1] : 0u);
                /* Reuse late buckets without querying an untrained horizon. */
                if (work->window > far && query + 4 >= queries)
                    length += (work->window - far + 3u) / 4u;
                weight = length / (1.0f + horizons[query] / 32.0f);
            }
            const float *row = logits + (query * 40 + layer) * 256;
            float max = -INFINITY, norm = 0.0f, probability[256];
            for (unsigned e = 0; e < 256; ++e) if (row[e] > max) max = row[e];
            for (unsigned e = 0; e < 256; ++e) {
                probability[e] = expf(row[e] - max);
                norm += probability[e];
            }
            if (!(norm > 0) || !isfinite(norm)) {
                ok = false;
                break;
            }
            for (unsigned e = 0; e < 256; ++e) scores[e] += weight * probability[e] / norm;
        }
        if (ok) qwen4_mamba_order(work, layer, scores);
    }
    free(logits);
    return ok;
}

static bool qwen4_mamba_socket_io(int fd, void *data, size_t bytes, bool send_data) {
    char *p = data;
    while (bytes) {
        const ssize_t count = send_data ? send(fd, p, bytes, MSG_NOSIGNAL) : recv(fd, p, bytes, 0);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        p += count;
        bytes -= (size_t)count;
    }
    return true;
}

static bool qwen4_mamba_score_gpu(qwen4_mamba_work *work) {
    struct stat status;
    if (stat(work->gpu_socket, &status) != 0 || !S_ISSOCK(status.st_mode) ||
        status.st_uid != geteuid() || (status.st_mode & 077)) return false;
    const int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;
    struct sockaddr_un address = {.sun_family = AF_UNIX};
    memcpy(address.sun_path, work->gpu_socket, sizeof(address.sun_path));
    const struct timeval timeout = {.tv_sec = 0, .tv_usec = 250000};
    const char *tag = work->prefill_count ? "DS4GPU2\n" : work->prefix ? "DS4GPU3\n" : "DS4GPU1\n";
    char reply[8];
    const uint32_t prefill_header[2] = {work->prefill_count, work->chunk};
    const size_t result_count = work->prefill_count ? Q4_PREFILL_FLOATS : Q4_REUSE_FLOATS;
    bool ok = setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0 &&
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0 &&
        connect(fd, (const struct sockaddr *)&address, sizeof(address)) == 0 &&
        qwen4_mamba_socket_io(fd, (void *)tag, sizeof(reply), true) &&
        qwen4_mamba_socket_io(fd, work->routes, sizeof(work->routes), true) &&
        qwen4_mamba_socket_io(fd, work->visible, sizeof(work->visible), true);
    if (ok && work->prefill_count) {
        ok = qwen4_mamba_socket_io(fd, (void *)prefill_header, sizeof(prefill_header), true) &&
             qwen4_mamba_socket_io(fd, work->prefill_tokens,
                                  work->prefill_count * sizeof(work->prefill_tokens[0]), true);
    } else if (ok) {
        float hidden[Q4_HINT_CYCLES][Q4_HINT_EMBED] = {{0}};
        for (unsigned i = 0; i < Q4_HINT_CYCLES; ++i)
            if (work->depth[i]) memcpy(hidden[i], work->features + i * 4 * Q4_HINT_EMBED, sizeof(hidden[i]));
        ok = qwen4_mamba_socket_io(fd, work->depth, sizeof(work->depth), true) &&
             qwen4_mamba_socket_io(fd, hidden, sizeof(hidden), true);
    }
    ok = ok && qwen4_mamba_socket_io(fd, reply, sizeof(reply), false) &&
        !memcmp(tag, reply, sizeof(reply)) &&
        qwen4_mamba_socket_io(fd, work->reuse, result_count * sizeof(float), false);
    if (ok && work->prefix) {
        ok = qwen4_mamba_socket_io(fd, work->prefix, Q4_PREFIX_BYTES, false);
        if (ok) for (unsigned i = 0; i < Q4_PREFIX_ROWS * Q4_HINT_LOGITS; ++i)
            if (!isfinite(work->prefix[i]) || work->prefix[i] < 0 || work->prefix[i] > 1) {
                ok = false;
                break;
            }
    }
    close(fd);
    if (ok) for (unsigned i = 0; i < result_count; ++i)
        if (!isfinite(work->reuse[i]) || work->reuse[i] < 0 || work->reuse[i] > 1.00001f)
            return false;
    return ok;
}

/* reuse_window leaves normalized per-choice probabilities in cpu_scratch.
 * Sum capped expected counts, not the probability of at least one use. */
static void qwen4_mamba_score_cost(qwen4_mamba_work *work) {
    float *expected = work->reuse + Q4_HINT_LOGITS;
    memset(expected, 0, Q4_HINT_LOGITS * sizeof(float));
    for (unsigned t = Q4_COST_SKIP; t < Q4_COST_SKIP + Q4_COST_ROWS; ++t) {
        const float *row = work->cpu_scratch + t * Q4_HINT_LOGITS;
        for (unsigned i = 0; i < Q4_HINT_LOGITS; ++i)
            expected[i] += fminf(1, 8 * row[i]);
    }
    if (!work->hmm) {
        qwen4_mamba_score_classic(work);
        return;
    }
    for (unsigned l = 0; l < 40; ++l) {
        float hot[256];
        for (unsigned e = 0; e < 256; ++e) hot[e] = 0.2f;
        for (unsigned j = 0; j < Q4_HINT_HISTORY; ++j) {
            if (!work->visible[j]) continue;
            uint8_t hit[256] = {0};
            for (unsigned k = 0; k < 8; ++k) hit[work->routes[j][8*l+k]] = 1;
            for (unsigned e = 0; e < 256; ++e) hot[e] = q4_hot_update(hot[e], hit[e]);
        }
        for (unsigned e = 0; e < 256; ++e) work->reuse[l*256 + e] = q4_hot_count(hot[e]);
    }
}

static void qwen4_mamba_predict(void *unused, unsigned worker, void *payload) {
    (void)unused;
    (void)worker;
    qwen4_mamba_work *work = payload;
    const double started = now_sec();
    if (work->classic) {
        qwen4_mamba_score_classic(work);
        work->valid = true;
    } else if (work->cpu_scratch) {
        work->valid = ds4_qwen4_mamba_reuse_window(work->weights, MAMBA_FLOATS,
                &work->routes[0][0], work->visible, work->cpu_scratch, work->reuse,
                work->reuse_blocks, work->cpu_history, work->start);
        if (work->valid && work->cost) qwen4_mamba_score_cost(work);
        else if (work->valid && work->consensus) qwen4_mamba_score_classic(work);
    } else {
        work->valid = work->reuse_policy ? qwen4_mamba_score_gpu(work) : qwen4_mamba_score_network(work);
    }
    work->elapsed_ms = (now_sec() - started) * 1000.0;
}

static const char *qwen4_mamba_policy(const qwen4_mamba_work *work) {
    if (work->classic) return "classic";
    if (work->cost) return work->hmm ? "hmm" : "cost";
    if (work->consensus) return "consensus";
    if (work->cpu_scratch) return "mamba-cpu";
    return work->reuse_policy ? "mamba-gpu" : "mamba";
}

static void qwen4_mamba_use(qwen4_mamba_observer *mamba, unsigned layer, bool asynchronous) {
    const qwen4_mamba_work *work = mamba->work;
    if (!work->valid) {
        if (work->cpu_scratch) fprintf(stderr, "ds4: Mamba CPU skipped=invalid-forecast pos=%u\n", work->start);
        else if (work->reuse_policy) fprintf(stderr, "ds4: Mamba GPU skipped=worker-unavailable pos=%u\n", work->start);
        return;
    }
    if (work->prefill_count) {
        memcpy(mamba->prefill_scores, work->reuse, sizeof(float) * Q4_PREFILL_FLOATS);
        mamba->prefill_origin = work->start;
        fprintf(stderr, "ds4: Mamba heads pos=%u rows=%u horizon=%u layer=%u worker_ms=%.3f elapsed_ms=%.3f\n",
                work->start, work->chunk, work->prefill_count, layer, work->elapsed_ms,
                (now_sec() - work->submitted) * 1000.0);
    } else if (work->reuse_policy) {
        memcpy(mamba->reuse, work->reuse, sizeof(float) * work->reuse_blocks * Q4_HINT_LOGITS);
        mamba->reuse_valid = true;
        mamba->reuse_origin = work->start;
        if (work->prefix) {
            mamba->prefix_work = mamba->prefix;
            mamba->prefix = work->prefix;
            mamba->prefix_origin = work->start;
        }
    }
    mamba->ranked = work->ranked;
    mamba->remaining_hint_bytes = work->buffered_advice ? work->hint_budget : 0;
    if (!work->reuse_policy) memcpy(mamba->picks, work->picks, sizeof(mamba->picks));
    if (work->ranked) memcpy(mamba->ranks, work->ranks, sizeof(mamba->ranks));
    fprintf(stderr, "ds4: Mamba %s start=%u rows=%u window=%u route_history=%u mtp_cycles=%u predict_ms=%.3f hint_bytes_cap=%" PRIu64 " policy=%s async=%u ready_layer=%u elapsed_ms=%.3f\n",
            mamba->submitted_prefill ? "prefill" : "decode", work->start, work->chunk,
            work->window, work->route_rows, work->mtp_rows,
            work->elapsed_ms, work->hint_budget, qwen4_mamba_policy(work), asynchronous,
            layer, (now_sec()-work->submitted)*1000.0);
}

static void qwen4_mamba_poll(qwen4_mamba_observer *mamba, unsigned layer) {
    if (!mamba || !mamba->capture_rows || !mamba->pending || !mamba->current) return;
    if (!ds4_read_queue_done(&mamba->prediction_queue, &mamba->work->task)) return;
    mamba->pending = mamba->current = false;
    qwen4_mamba_use(mamba, layer, true);
}

static void qwen4_mamba_select(qwen4_mamba_observer *mamba, const ds4_model *model,
        const ds4_weights *weights, const ds4_tokens *prompt, uint32_t start,
        uint32_t chunk, bool buffered_advice, int first_token) {
    mamba->remaining_hint_bytes = mamba->advised_bytes = 0;
    mamba->ranked = mamba->current = false;
    /* A prompt may span multiple chunks or resume after decode. Collect routes
     * for the next forecast, but never submit or consume a CPU forecast here. */
    if (prompt && (mamba->cpu_scratch || (mamba->classic && mamba->reuse_enabled))) {
        mamba->reuse_valid = false;
        mamba->submitted_position = UINT32_MAX;
        return;
    }
    if (mamba->pending) {
        if (!ds4_read_queue_done(&mamba->prediction_queue, &mamba->work->task)) {
            fprintf(stderr, "ds4: Mamba %s start=%u rows=%u skipped=busy-worker\n",
                    prompt ? "prefill" : "decode", start, chunk);
            return;
        }
        mamba->pending = false;
    }
    const unsigned horizon = mamba->prefill_horizon;
    const bool prefill = prompt && horizon && chunk > 8u &&
        start <= (unsigned)prompt->len && (unsigned)prompt->len - start >= horizon;
    if ((!start && !prefill) || (chunk < 9 && !mamba->reuse_enabled)) return;
    if (prefill) {
        mamba->prefill_origin = UINT32_MAX;
        if (chunk >= horizon &&
            !ds4_env_flag_enabled("DS4_QWEN4_MAMBA_GPU_PREFILL", 0)) {
            /* The current chunk consumes the whole horizon. With staging
             * disabled neither score is used. Keep the decode cadence. */
            mamba->submitted_position = start;
            mamba->submitted_prefill = true;
            return;
        }
    }
    const bool ranked = !mamba->reuse_enabled && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_TIERED", 0);
    if (!mamba->reuse_enabled && !ranked && buffered_advice &&
        ds4_env_flag_enabled("DS4_QWEN4_MAMBA_COLD_ONLY", 0)) {
        const long page = sysconf(_SC_PAGESIZE);
        if (page > 0 && qwen4_mamba_page_sample_warm(model, weights, start, (unsigned long)page)) {
            fprintf(stderr, "ds4: Mamba prefill start=%u rows=%u skipped=warm-page-sample\n", start, chunk);
            return;
        }
    }
    uint64_t host_available = 0;
    if (!ds4_linux_nonmovable_memory(&host_available)) return;
    if (!mamba->work) mamba->work = malloc(sizeof(*mamba->work));
    qwen4_mamba_work *work = mamba->work;
    if (!work) return;
    work->weights = mamba->weights;
    work->cpu_scratch = mamba->cpu_scratch;
    work->cpu_history = mamba->cpu_history;
    work->reuse_blocks = mamba->reuse_blocks;
    work->consensus = mamba->consensus;
    work->cost = mamba->cost;
    work->hmm = mamba->hmm;
    work->reuse_policy = mamba->reuse_enabled;
    memcpy(work->gpu_socket, mamba->gpu_socket, sizeof(work->gpu_socket));
    work->start = start;
    work->chunk = work->window = chunk;
    work->prefill_count = prefill ? horizon : 0u;
    work->prefix = !prompt && mamba->prefix_mode ? mamba->prefix_work : NULL;
    if (prefill) for (unsigned i = 0; i < horizon; ++i)
        work->prefill_tokens[i] = (uint32_t)prompt->v[start + i];
    work->ranked = ranked;
    work->classic = mamba->classic || (prompt != NULL && mamba->classic_prefill);
    work->buffered_advice = buffered_advice && !mamba->reuse_enabled;
    work->hint_budget = host_available / 256u;
    work->route_rows = work->mtp_rows = 0;
    work->submitted = now_sec();
    memset(work->routes, 0, sizeof(work->routes));
    memset(work->visible, 0, sizeof(work->visible));
    memset(work->depth, 0, sizeof(work->depth));
    for (unsigned j = 0; j < Q4_HINT_HISTORY; ++j) {
        const unsigned lag = Q4_HINT_HISTORY - j;
        if (start < lag) continue;
        const uint32_t pos = start - lag;
        const unsigned slot = pos % Q4_HINT_HISTORY;
        if (mamba->route_position[slot] == pos) {
            memcpy(work->routes[j], mamba->history[slot], Q4_HINT_ROUTES);
            work->visible[j] = 1;
            ++work->route_rows;
        }
        if (work->prefill_count || work->classic || !mamba->use_mtp_features || lag > Q4_HINT_CYCLES) continue;
        const qwen4_mamba_feature *entry = &mamba->features[pos % Q4_HINT_CYCLES];
        if (entry->position != pos) continue;
        const uint32_t parent_pos = pos + 1u;
        const unsigned parent_slot = parent_pos % Q4_HINT_HISTORY;
        const int parent = prompt ? prompt->v[parent_pos] : (parent_pos == start ? first_token :
            mamba->route_position[parent_slot] == parent_pos ? mamba->route_token[parent_slot] : -1);
        if (entry->parent != parent) continue;
        const unsigned index = Q4_HINT_CYCLES - lag;
        memcpy(work->features + index * 4 * Q4_HINT_EMBED, entry->hidden, sizeof(entry->hidden));
        work->depth[index] = 1;
        ++work->mtp_rows;
    }
    if (!work->route_rows && !work->mtp_rows && !work->prefill_count) return;
    const char *lookahead = getenv("DS4_QWEN4_MAMBA_LOOKAHEAD");
    if (lookahead && *lookahead) {
        char *end = NULL;
        const unsigned long cap = strtoul(lookahead, &end, 10);
        if (!*end && cap >= 8 && cap < work->window) work->window = (unsigned)cap;
    }
    mamba->submitted_position = start;
    mamba->submitted_prefill = prompt != NULL;
    if (work->reuse_policy || (ranked && !work->classic && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_ASYNC", 0))) {
        if ((ds4_read_queue_workers(&mamba->prediction_queue) ||
             ds4_read_queue_start(&mamba->prediction_queue, 1, qwen4_mamba_predict, NULL)) &&
             ds4_read_queue_submit(&mamba->prediction_queue, &work->task, work)) {
            mamba->pending = mamba->current = true;
        }
        return;
    }
    qwen4_mamba_predict(NULL, 0, work);
    qwen4_mamba_use(mamba, 0, false);
}

static void qwen4_mamba_decode_begin(qwen4_mamba_observer *mamba, const ds4_model *model,
        const ds4_weights *weights, uint32_t pos, const int *tokens, unsigned rows) {
    if (!mamba || !mamba->reuse_enabled) return;
    mamba->capture_rows = rows;
    mamba->capture_failed = false;
    qwen4_mamba_poll(mamba, 0);
    const unsigned stride = pos <= mamba->rapid_refresh_until && mamba->adaptive_stride ?
                            4u : mamba->decode_stride;
    if (stride &&
        (mamba->submitted_position == UINT32_MAX ||
         (mamba->prefix_mode && mamba->submitted_prefill) ||
         (mamba->classic_prefill && mamba->submitted_prefill) ||
         pos >= mamba->submitted_position + stride))
        qwen4_mamba_select(mamba, model, weights, NULL, pos, rows, false, tokens[0]);
}

static void qwen4_mamba_reuse_scope(qwen4_mamba_observer *mamba, uint32_t pos,
                                   uint32_t rows) {
    const float *scores = NULL;
    uint32_t origin = 0;
    bool retain_ranked = false;
    if (mamba && rows > 8u && mamba->prefill_scores &&
        mamba->prefill_origin == pos && mamba->prefill_horizon > rows) {
        if (mamba->prefill_retention != Q4_PREFILL_RETAIN_OFF) {
            scores = mamba->prefill_scores + Q4_HINT_LOGITS;
            origin = pos;
            retain_ranked = mamba->prefill_retention == Q4_PREFILL_RETAIN_COMBINED;
        }
    } else if (mamba && mamba->reuse_valid && pos >= mamba->reuse_origin) {
        origin = mamba->reuse_origin;
        const uint64_t age = pos - mamba->reuse_origin;
        const uint64_t end = age + rows;
        if (mamba->consensus) {
            /* Only future positions contribute to both score planes. */
            if (rows && end <= 8u) {
                ds4_gpu_qwen4_reuse_consensus_set(mamba->reuse, mamba->reuse + Q4_HINT_LOGITS,
                                                  mamba->cost, mamba->history_epoch, origin, pos);
            } else {
                ds4_gpu_qwen4_reuse_set(NULL, 0, 0, 0, false);
            }
            return;
        }
        const uint64_t block = mamba->reuse_after_batch ? (end + 7u) / 8u : age / 8u;
        if (block < mamba->reuse_blocks) {
            scores = mamba->reuse + block * Q4_HINT_LOGITS;
        } else if (mamba->reuse_blocks == DS4_QWEN4_REUSE_BLOCKS && mamba->reuse_tail && end <= 512u) {
            /* The +81…120 value is a persistence estimate for a later batch.
             * The frozen network has no learned query beyond +120. */
            scores = mamba->reuse + (DS4_QWEN4_REUSE_BLOCKS - 5u) * Q4_HINT_LOGITS;
        }
    }
    ds4_gpu_qwen4_reuse_set(scores, scores ? mamba->history_epoch : 0, origin, pos, retain_ranked);
}

static void qwen4_mamba_advise(qwen4_mamba_observer *mamba, const ds4_model *model,
        const ds4_layer_weights *weights, uint32_t layer) {
    if (!mamba || mamba->ranked || layer >= 40 || !mamba->remaining_hint_bytes) return;
    const ds4_tensor *parts[] = {weights->ffn_gate_exps, weights->ffn_up_exps, weights->ffn_down_exps};
    uint64_t total = 0;
    for (unsigned i = 0; i < 3; ++i) {
        if (!parts[i] || parts[i]->bytes % 256u) return;
        total += parts[i]->bytes / 256u;
    }
    if (total > mamba->remaining_hint_bytes) return;
    const bool skip_resident = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_COLD_ONLY", 0);
    const long page = skip_resident ? sysconf(_SC_PAGESIZE) : -1;
    for (unsigned i = 0; i < 3; ++i) {
        const uint64_t bytes = parts[i]->bytes / 256u;
        const uint64_t offset = parts[i]->abs_offset + (uint64_t)mamba->picks[layer] * bytes;
        if (offset > model->size || bytes > model->size - offset) return;
        if (page > 0 && qwen4_mamba_file_range_resident(model, offset, bytes, (unsigned long)page)) continue;
        const int rc = posix_fadvise(model->fd, (off_t)offset, (off_t)bytes, POSIX_FADV_WILLNEED);
        if (!rc) {
            mamba->remaining_hint_bytes -= bytes;
            mamba->advised_bytes += bytes;
        }
    }
}
