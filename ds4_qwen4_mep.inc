/* Offline Qwen4 MTP training capture, included by ds4.c.
 * The file format is little-endian. Each prompt starts with a u32 byte count.
 * Each result starts with a u32 row count, then packed arrays for those rows.
 * Row i holds the committed token, its routed IDs and the representation
 * using the committed token at i+1. Its proposal concerns i+2.
 */

enum {
    QWEN4_MEP4_STEPS = 4,
    QWEN4_MEP4_FUTURE = 40,
    QWEN4_MEP4_DIM = 2048,
    QWEN4_MEP4_LAYERS = 40,
    QWEN4_MEP4_TOP_K = 8,
    QWEN4_MEP4_ROUTE = QWEN4_MEP4_LAYERS * QWEN4_MEP4_TOP_K,
};

typedef struct {
    uint32_t anchor, parent, steps, accepted;
    int32_t draft[QWEN4_MEP4_STEPS], greedy[QWEN4_MEP4_STEPS];
    uint16_t hidden[QWEN4_MEP4_STEPS][QWEN4_MEP4_DIM];
    uint8_t routes[QWEN4_MEP4_STEPS][QWEN4_MEP4_ROUTE];
    uint16_t weights[QWEN4_MEP4_STEPS][QWEN4_MEP4_ROUTE];
} qwen4_mep4_cycle;

typedef char qwen4_mep4_layout_check[sizeof(qwen4_mep4_cycle) == 20272 ? 1 : -1];

static bool qwen4_mep_pack_half(uint16_t *out, const float *values, size_t count,
                                double *max_error) {
    for (size_t j = 0; j < count; j++) {
        const float value = values[j];
        const uint16_t half = f32_to_f16(value);
        if (!isfinite(value) || !isfinite(f16_to_f32(half))) return false;
        out[j] = half;
        if (max_error) {
            const double error = fabsf(value - f16_to_f32(half));
            if (error > *max_error) *max_error = error;
        }
    }
    return true;
}

/* Capture the recursive candidates first, then evaluate their prefix in a
 * temporary target state. Never feed their logits into committed decode. */
static bool qwen4_mep4_collect_cycle(ds4_qwen4_gpu_graph *g, const ds4_engine *e,
                                    ds4_gpu_tensor *routes, ds4_gpu_tensor *weights,
                                    ds4_gpu_tensor *feature, qwen4_mep4_cycle *cycle,
                                    uint32_t anchor, int parent, int first,
                                    const uint16_t *base_hidden) {
    const ds4_model *model = &e->model;
    const ds4_weights *w = &e->weights;
    const uint32_t mtp_pos = g->mtp_pos;
    const uint32_t last_rows = g->mtp_last_rows;
    memset(cycle, 0, sizeof(*cycle));
    cycle->anchor = anchor;
    cycle->parent = (uint32_t)parent;
    cycle->steps = 1;
    cycle->draft[0] = first;
    memcpy(cycle->hidden[0], base_hidden, sizeof(cycle->hidden[0]));

    float vector[QWEN4_MEP4_DIM];
    bool ok = true;
    for (uint32_t k = 1; ok && k < QWEN4_MEP4_STEPS; k++) {
        if (cycle->draft[k - 1] == e->vocab.eos_id) break;
        int proposal = -1;
        g->mep_feature = feature;
        ok = qwen4_graph_mtp_chain_step(g, model, w, cycle->draft[k - 1],
                                        mtp_pos + k - 1u, &proposal);
        g->mep_feature = NULL;
        ok = ok && ds4_gpu_tensor_read(feature, 0, vector, sizeof(vector)) &&
             qwen4_mep_pack_half(cycle->hidden[k], vector, QWEN4_MEP4_DIM, NULL);
        if (ok) {
            cycle->draft[k] = proposal;
            cycle->steps++;
        }
    }
    g->mtp_pos = mtp_pos;
    g->mtp_last_rows = last_rows;
    if (!ok || !qwen4_graph_state_copy0(g, true)) return false;

    float *shadow_logits = g->host_logits;
    ok = qwen4_graph_forward_token(g, model, w, parent, shadow_logits);
    for (uint32_t k = 0; ok && k < cycle->steps; k++) {
        cycle->greedy[k] = sample_argmax(shadow_logits, DS4_N_VOCAB);
        if (cycle->accepted == k && cycle->greedy[k] == cycle->draft[k])
            cycle->accepted++;
        int32_t ids[QWEN4_MEP4_ROUTE];
        float values[QWEN4_MEP4_ROUTE];
        g->mep_routes = routes;
        g->mep_route_weights = weights;
        ok = qwen4_graph_forward_token(g, model, w, cycle->draft[k], shadow_logits);
        g->mep_routes = NULL;
        g->mep_route_weights = NULL;
        ok = ok && ds4_gpu_tensor_read(routes, 0, ids, sizeof(ids)) &&
             ds4_gpu_tensor_read(weights, 0, values, sizeof(values)) &&
             qwen4_mep_pack_half(cycle->weights[k], values, QWEN4_MEP4_ROUTE, NULL);
        for (size_t j = 0; ok && j < QWEN4_MEP4_ROUTE; j++) {
            if (ids[j] < 0 || ids[j] >= (int32_t)DS4_N_EXPERT) ok = false;
            else cycle->routes[k][j] = (uint8_t)ids[j];
        }
    }
    const bool restored = qwen4_graph_state_copy0(g, false);
    return ok && restored;
}

static int qwen4_collect_mep(ds4_engine *e, const char *input_path) {
    const char *output_path = getenv("DS4_QWEN4_MEP_OUT");
    const char *limit_env = getenv("DS4_QWEN4_MEP_TOKENS");
    const char *mep4_path = getenv("DS4_QWEN4_MEP4_OUT");
    const bool mep4 = mep4_path && *mep4_path;
    char *end = NULL;
    const unsigned long limit = limit_env ? strtoul(limit_env, &end, 10) : 256;
    const bool reference = ds4_env_flag_enabled("DS4_QWEN4_MEP_REFERENCE", 0);
    const bool thinking = ds4_env_flag_enabled("DS4_QWEN4_MEP_THINK", 0);
    if (!output_path || !*output_path || (end && (end == limit_env || *end)) ||
        limit < 1 || limit > 1024 || (mep4 && (reference || limit > 1024 - QWEN4_MEP4_FUTURE)) ||
        e->backend != DS4_BACKEND_CUDA ||
        !ds4_model_is_qwen4_35b() || DS4_N_EMBD != 2048 || DS4_N_EXPERT != 256 ||
        DS4_N_EXPERT_USED != 8 || DS4_N_LAYER != 41 || DS4_N_NEXTN_PREDICT != 1) {
        fprintf(stderr, "ds4: MEP collection requires CUDA Qwen4-35B NextN, an output path and 1–1024 tokens\n");
        return 1;
    }

    const uint32_t layers = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    const uint32_t rows_limit = (uint32_t)limit + (mep4 ? QWEN4_MEP4_FUTURE : 0u);
    const size_t route_count = (size_t)layers * DS4_N_EXPERT_USED;
    const uint32_t context = 4096;
    const uint32_t chunk = 128;
    const ds4_model *model = &e->model;
    const ds4_weights *weights = &e->weights;
    FILE *input = fopen(input_path, "rb");
    FILE *output = input ? fopen(output_path, "wb") : NULL;
    FILE *side = mep4 && output ? fopen(mep4_path, "wb") : NULL;
    if (!output || (mep4 && !side)) {
        if (input) fclose(input);
        if (output) fclose(output);
        fprintf(stderr, "ds4: cannot open MEP input/output\n");
        return 1;
    }

    ds4_qwen4_gpu_graph *g = xcalloc(1, sizeof(*g));
    ds4_gpu_tensor *routes = NULL;
    ds4_gpu_tensor *feature = NULL;
    ds4_gpu_tensor *route_weights = NULL;
    bool ok = qwen4_graph_alloc(g, model, weights, context, chunk,
                                false, !reference, NULL, NULL, NULL, 0, true);
    if (ok) {
        routes = ds4_gpu_tensor_alloc(route_count * sizeof(int32_t));
        if (!reference) feature = ds4_gpu_tensor_alloc(DS4_N_EMBD * sizeof(float));
        if (mep4) route_weights = ds4_gpu_tensor_alloc(route_count * sizeof(float));
        ok = routes && (reference || feature) &&
             (!mep4 || (route_weights && qwen4_graph_ensure_snap0(g)));
    }
    const uint32_t header[] = {1, DS4_N_EMBD, layers, DS4_N_EXPERT, DS4_N_EXPERT_USED, !reference};
    ok = ok && fwrite("DS4MEP1\0", 1, 8, output) == 8 &&
         fwrite(header, sizeof(header[0]), 6, output) == 6;
    const uint32_t side_header[] = {1, DS4_N_EMBD, layers, DS4_N_EXPERT, DS4_N_EXPERT_USED,
                                    QWEN4_MEP4_STEPS, QWEN4_MEP4_FUTURE};
    if (mep4) ok = ok && fwrite("DS4M4V1", 1, 8, side) == 8 &&
                   fwrite(side_header, sizeof(side_header[0]), 7, side) == 7;
    int32_t *ids = xmalloc(route_count * sizeof(*ids));
    uint8_t *selected = xmalloc(rows_limit * route_count);
    int32_t *tokens = xmalloc(rows_limit * sizeof(*tokens));
    int32_t *drafts = xmalloc(rows_limit * sizeof(*drafts));
    uint16_t *hidden = xmalloc(rows_limit * DS4_N_EMBD * sizeof(*hidden));
    float *router_host = mep4 ? xmalloc(route_count * sizeof(*router_host)) : NULL;
    uint16_t *committed_weights = mep4 ?
        xmalloc(rows_limit * route_count * sizeof(*committed_weights)) : NULL;
    qwen4_mep4_cycle *cycles = mep4 ? xmalloc(limit * sizeof(*cycles)) : NULL;
    float *feature_host = xmalloc(DS4_N_EMBD * sizeof(*feature_host));
    float *logits = xmalloc(DS4_N_VOCAB * sizeof(*logits));
    uint32_t size = 0;
    uint64_t rows = 0, sequences = 0, origins = 0;
    double max_fp16_error = 0.0;
    const double start = now_sec();
    while (ok) {
        const size_t got = fread(&size, 1, sizeof(size), input);
        if (got == 0 && feof(input)) break;
        if (got != sizeof(size) || size == 0 || size > 65536) {
            ok = false;
            break;
        }
        char *text = xmalloc((size_t)size + 1);
        ok = fread(text, 1, size, input) == size;
        text[size] = '\0';
        ds4_tokens prompt = {0};
        if (ok) {
            ds4_chat_begin(e, &prompt);
            ds4_chat_append_message(e, &prompt, "user", text);
            ds4_chat_append_assistant_prefix(e, &prompt, thinking ? DS4_THINK_HIGH : DS4_THINK_NONE);
        }
        free(text);
        if (!ok) {
            ds4_tokens_free(&prompt);
            break;
        }

        uint32_t count = 0;
        if (prompt.len > 0 && (uint32_t)prompt.len + rows_limit <= context) {
            qwen4_graph_reset(g);
            for (uint32_t p = 0, n; ok && p < (uint32_t)prompt.len; p += n) {
                n = (uint32_t)prompt.len - p;
                if (n > chunk) n = chunk;
                const bool last = p + n == (uint32_t)prompt.len;
                ok = qwen4_graph_forward_prefill_tokens(g, model, weights, prompt.v + p, n,
                                                       last ? logits : NULL, false);
                if (ok && !reference) {
                    const int next = last ? sample_argmax(logits, DS4_N_VOCAB) : prompt.v[p + n];
                    /* Warm the causal NextN history with the known parent tokens.
                     * Up to three rows can share each warm-up call. */
                    for (uint32_t j = 0, t; ok && j < n; j += t) {
                        t = n - j;
                        if (t > 3) t = 3;
                        int parents[3];
                        for (uint32_t k = 0; k < t; k++)
                            parents[k] = j + k + 1 == n ? next : prompt.v[p + j + k + 1];
                        ok = qwen4_graph_mtp_steps(g, model, weights, j, parents, t,
                                                   p + j, false, NULL, NULL);
                    }
                    if (!ds4_gpu_end_commands()) ok = false;
                }
            }

            int token = ok ? sample_argmax(logits, DS4_N_VOCAB) : -1;
            for (; ok && count < rows_limit && token != e->vocab.eos_id; count++) {
                const uint32_t pos = g->pos;
                tokens[count] = token;
                g->mep_routes = routes;
                g->mep_route_weights = route_weights;
                ok = qwen4_graph_forward_token(g, model, weights, token, logits);
                g->mep_routes = NULL;
                g->mep_route_weights = NULL;
                if (ok) ok = ds4_gpu_tensor_read(routes, 0, ids, route_count * sizeof(*ids)) != 0;
                if (ok && mep4) {
                    ok = ds4_gpu_tensor_read(route_weights, 0, router_host, route_count * sizeof(*router_host)) &&
                         qwen4_mep_pack_half(committed_weights + count * route_count,
                                             router_host, route_count, NULL);
                }
                for (size_t j = 0; ok && j < route_count; j++) {
                    if (ids[j] < 0 || ids[j] >= (int32_t)DS4_N_EXPERT) ok = false;
                    else selected[count * route_count + j] = (uint8_t)ids[j];
                }
                if (!ok) break;
                token = sample_argmax(logits, DS4_N_VOCAB);
                drafts[count] = -1;
                if (!reference && token != e->vocab.eos_id) {
                    int draft = -1;
                    g->mep_feature = feature;
                    ok = qwen4_graph_mtp_step(g, model, weights, 0, token, pos, true, NULL, &draft);
                    g->mep_feature = NULL;
                    if (ok) ok = ds4_gpu_tensor_read(feature, 0, feature_host,
                                                     DS4_N_EMBD * sizeof(*feature_host)) != 0;
                    uint16_t *base_hidden = hidden + count * DS4_N_EMBD;
                    if (ok) ok = qwen4_mep_pack_half(base_hidden, feature_host, DS4_N_EMBD, &max_fp16_error);
                    drafts[count] = draft;
                    if (ok && mep4 && count < limit) {
                        ok = qwen4_mep4_collect_cycle(g, e, routes, route_weights, feature,
                                                      &cycles[count], count, token, draft, base_hidden);
                    }
                } else if (!reference) {
                    memset(hidden + count * DS4_N_EMBD, 0, DS4_N_EMBD * sizeof(*hidden));
                }
            }
        }
        ds4_tokens_free(&prompt);

        ok = ok && fwrite(&count, sizeof(count), 1, output) == 1 &&
             fwrite(tokens, sizeof(*tokens), count, output) == count &&
             fwrite(selected, route_count, count, output) == count;
        if (ok && !reference) {
            ok = fwrite(drafts, sizeof(*drafts), count, output) == count &&
                 fwrite(hidden, DS4_N_EMBD * sizeof(*hidden), count, output) == count;
        }
        if (ok && mep4) {
            const uint32_t full = count > QWEN4_MEP4_FUTURE ? count - QWEN4_MEP4_FUTURE : 0u;
            const size_t weight_bytes = route_count * sizeof(*committed_weights);
            ok = fwrite(&count, sizeof(count), 1, side) == 1 &&
                 fwrite(&full, sizeof(full), 1, side) == 1 &&
                 fwrite(committed_weights, weight_bytes, count, side) == count &&
                 fwrite(cycles, sizeof(*cycles), full, side) == full &&
                 fflush(side) == 0;
            if (ok) origins += full;
        }
        if (ok) ok = fflush(output) == 0;
        rows += count;
        sequences++;
        if (sequences % 16 == 0) {
            fprintf(stderr, "ds4: MEP sequences=%llu rows=%llu future40=%llu elapsed=%.1fs\n",
                    (unsigned long long)sequences, (unsigned long long)rows,
                    (unsigned long long)origins, now_sec() - start);
        }
    }

    if (fclose(output) != 0) ok = false;
    if (side && fclose(side) != 0) ok = false;
    fclose(input);
    fprintf(stderr, "ds4: MEP rows=%llu sequences=%llu future40=%llu max_fp16_abs_error=%.6g elapsed=%.1fs status=%s\n",
            (unsigned long long)rows, (unsigned long long)sequences, (unsigned long long)origins, max_fp16_error,
            now_sec() - start, ok ? "ok" : "failed");
    free(ids);
    free(selected);
    free(tokens);
    free(drafts);
    free(hidden);
    free(feature_host);
    free(logits);
    free(router_host);
    free(committed_weights);
    free(cycles);
    ds4_gpu_tensor_free(route_weights);
    ds4_gpu_tensor_free(routes);
    ds4_gpu_tensor_free(feature);
    qwen4_graph_free(g);
    free(g);
    return ok ? 0 : 1;
}
