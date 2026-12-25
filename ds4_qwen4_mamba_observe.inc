/* Experimental Qwen4 forecaster observation and bounded buffered read-ahead.
 * Included only by the Linux CUDA graph. The native router owns demand. */
enum { Q4_HINT_HISTORY = 201, Q4_HINT_CYCLES = 51, Q4_HINT_ROUTES = 40 * 8,
       Q4_HINT_EMBED = 2048, Q4_HINT_LOGITS = 40 * 256, Q4_HINT_MAX_QUERIES = 15 };

typedef struct {
    uint32_t position;
    int parent;
    float hidden[Q4_HINT_EMBED];
} qwen4_mamba_feature;

typedef struct {
    ds4_read_task task;
    const float *weights;
    uint8_t routes[Q4_HINT_HISTORY][Q4_HINT_ROUTES];
    uint8_t visible[Q4_HINT_HISTORY], depth[Q4_HINT_CYCLES];
    float features[Q4_HINT_CYCLES * 4 * Q4_HINT_EMBED];
    uint8_t ranks[40][DS4_QWEN4_MAMBA_TOP];
    int picks[40];
    unsigned start, chunk, window, route_rows, mtp_rows;
    uint64_t hint_budget;
    double submitted, elapsed_ms;
    bool ranked, classic, buffered_advice, valid;
} qwen4_mamba_work;

typedef struct {
    float *weights;
    ds4_gpu_tensor *routes;
    ds4_gpu_tensor *hidden;
    uint32_t route_position[Q4_HINT_HISTORY];
    uint8_t history[Q4_HINT_HISTORY][Q4_HINT_ROUTES];
    qwen4_mamba_feature features[Q4_HINT_CYCLES];
    uint32_t capture_rows;
    bool capture_failed;
    int picks[40];
    bool ranked;
    uint8_t ranks[40][DS4_QWEN4_MAMBA_TOP];
    uint64_t remaining_hint_bytes;
    uint64_t advised_bytes;
    ds4_read_queue prediction_queue;
    qwen4_mamba_work *work;
    bool pending, current, classic;
} qwen4_mamba_observer;

static void qwen4_mamba_reset(qwen4_mamba_observer *mamba) {
    if (!mamba) return;
    memset(mamba->route_position, 0xff, sizeof(mamba->route_position));
    for (size_t i = 0; i < Q4_HINT_CYCLES; ++i) mamba->features[i].position = UINT32_MAX;
    mamba->capture_rows = 0;
    mamba->ranked = mamba->current = false;
    mamba->remaining_hint_bytes = mamba->advised_bytes = 0;
}

static void qwen4_mamba_free(qwen4_mamba_observer *mamba) {
    if (!mamba) return;
    ds4_read_queue_stop(&mamba->prediction_queue);
    free(mamba->work);
    ds4_gpu_tensor_free(mamba->routes);
    ds4_gpu_tensor_free(mamba->hidden);
    free(mamba->weights);
    free(mamba);
}

static qwen4_mamba_observer *qwen4_mamba_open(const char *path) {
    const uint64_t route_bytes = (uint64_t)Q4_HINT_HISTORY * Q4_HINT_ROUTES * sizeof(int32_t);
    const uint64_t hidden_bytes = (uint64_t)Q4_HINT_EMBED * sizeof(float);
    const uint64_t weights_bytes = (uint64_t)MAMBA_FLOATS * sizeof(float);
    const uint64_t host_scratch = sizeof(qwen4_mamba_work) +
        Q4_HINT_MAX_QUERIES * (uint64_t)Q4_HINT_LOGITS * sizeof(float) + route_bytes;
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
    mamba->classic = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_TIERED", 0) &&
        ds4_env_flag_enabled("DS4_QWEN4_MAMBA_CLASSIC", 0);
    mamba->routes = ds4_gpu_tensor_alloc((size_t)Q4_HINT_HISTORY * Q4_HINT_ROUTES * sizeof(int32_t));
    mamba->hidden = ds4_gpu_tensor_alloc(Q4_HINT_EMBED * sizeof(float));
    if (!mamba->routes || !mamba->hidden) {
        qwen4_mamba_free(mamba);
        return NULL;
    }
    qwen4_mamba_reset(mamba);
    return mamba;
}

static void qwen4_mamba_layer(qwen4_mamba_observer *mamba, const ds4_gpu_tensor *selected,
        uint32_t layer, uint32_t rows) {
    if (!mamba || !mamba->capture_rows || mamba->capture_failed || layer >= 40) return;
    const uint64_t row_bytes = 8 * sizeof(int32_t);
    const uint64_t step = mamba->capture_rows * row_bytes;
    mamba->capture_failed = !ds4_gpu_tensor_copy(mamba->routes, layer * step, selected,
                                                 (rows - mamba->capture_rows) * row_bytes, step);
}

static void qwen4_mamba_commit(qwen4_mamba_observer *mamba, uint32_t end) {
    if (!mamba) return;
    const uint32_t rows = mamba->capture_rows;
    mamba->capture_rows = 0;
    if (!rows || mamba->capture_failed) return;
    const size_t count = (size_t)rows * Q4_HINT_ROUTES;
    int32_t *ids = malloc(count * sizeof(*ids));
    if (!ids) return;
    if (ds4_gpu_tensor_read(mamba->routes, 0, ids, count * sizeof(*ids))) {
        for (uint32_t t = 0; t < rows; ++t) {
            const uint32_t pos = end - rows + t;
            const size_t slot = pos % Q4_HINT_HISTORY;
            bool valid = true;
            for (unsigned l = 0; l < 40; ++l) {
                for (unsigned k = 0; k < 8; ++k) {
                    const int32_t id = ids[(l * rows + t) * 8 + k];
                    if (id < 0 || id >= 256) valid = false;
                    mamba->history[slot][l * 8 + k] = (uint8_t)id;
                }
            }
            mamba->route_position[slot] = valid ? pos : UINT32_MAX;
        }
    }
    free(ids);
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

static void qwen4_mamba_order(qwen4_mamba_work *work, unsigned layer, const float scores[256]) {
    work->picks[layer] = sample_argmax(scores, 256);
    if (!work->ranked) return;
    qwen4_mamba_rank ordered[256];
    for (unsigned e = 0; e < 256; ++e) ordered[e] = (qwen4_mamba_rank){scores[e], e};
    qsort(ordered, 256, sizeof(ordered[0]), qwen4_mamba_rank_cmp);
    for (unsigned e = 0; e < DS4_QWEN4_MAMBA_TOP; ++e) work->ranks[layer][e] = ordered[e].id;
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
    for (unsigned l = 0; l < 40; ++l) qwen4_mamba_order(work, l, scores[l]);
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

static void qwen4_mamba_predict(void *unused, unsigned worker, void *payload) {
    (void)unused;
    (void)worker;
    qwen4_mamba_work *work = payload;
    const double started = now_sec();
    if (work->classic) {
        qwen4_mamba_score_classic(work);
        work->valid = true;
    } else {
        work->valid = qwen4_mamba_score_network(work);
    }
    work->elapsed_ms = (now_sec() - started) * 1000.0;
}

static void qwen4_mamba_use(qwen4_mamba_observer *mamba, unsigned layer, bool asynchronous) {
    const qwen4_mamba_work *work = mamba->work;
    if (!work->valid) return;
    mamba->ranked = work->ranked;
    mamba->remaining_hint_bytes = work->buffered_advice ? work->hint_budget : 0;
    memcpy(mamba->picks, work->picks, sizeof(mamba->picks));
    if (work->ranked) memcpy(mamba->ranks, work->ranks, sizeof(mamba->ranks));
    fprintf(stderr, "ds4: Mamba prefill start=%u rows=%u window=%u route_history=%u mtp_cycles=%u predict_ms=%.3f hint_bytes_cap=%" PRIu64 " policy=%s async=%u ready_layer=%u elapsed_ms=%.3f\n",
            work->start, work->chunk, work->window, work->route_rows, work->mtp_rows,
            work->elapsed_ms, work->hint_budget, work->classic ? "classic" : "mamba", asynchronous,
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
        uint32_t chunk, bool buffered_advice) {
    mamba->remaining_hint_bytes = mamba->advised_bytes = 0;
    mamba->ranked = mamba->current = false;
    if (mamba->pending) {
        if (!ds4_read_queue_done(&mamba->prediction_queue, &mamba->work->task)) {
            fprintf(stderr, "ds4: Mamba prefill start=%u rows=%u skipped=busy-worker\n", start, chunk);
            return;
        }
        mamba->pending = false;
    }
    if (!start || chunk < 9) return;
    const bool ranked = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_TIERED", 0);
    if (!ranked && buffered_advice && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_COLD_ONLY", 0)) {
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
    work->start = start;
    work->chunk = work->window = chunk;
    work->ranked = ranked;
    work->classic = mamba->classic;
    work->buffered_advice = buffered_advice;
    work->hint_budget = host_available / 256u;
    work->route_rows = work->mtp_rows = 0;
    work->submitted = now_sec();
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
        if (work->classic || lag > Q4_HINT_CYCLES) continue;
        const qwen4_mamba_feature *entry = &mamba->features[pos % Q4_HINT_CYCLES];
        if (entry->position != pos || entry->parent != prompt->v[pos + 1]) continue;
        const unsigned index = Q4_HINT_CYCLES - lag;
        memcpy(work->features + index * 4 * Q4_HINT_EMBED, entry->hidden, sizeof(entry->hidden));
        work->depth[index] = 1;
        ++work->mtp_rows;
    }
    if (!work->route_rows && !work->mtp_rows) return;
    const char *lookahead = getenv("DS4_QWEN4_MAMBA_LOOKAHEAD");
    if (lookahead && *lookahead) {
        char *end = NULL;
        const unsigned long cap = strtoul(lookahead, &end, 10);
        if (!*end && cap >= 8 && cap < work->window) work->window = (unsigned)cap;
    }
    if (ranked && !work->classic && ds4_env_flag_enabled("DS4_QWEN4_MAMBA_ASYNC", 0)) {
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
