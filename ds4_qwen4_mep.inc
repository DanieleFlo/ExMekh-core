/* Offline Qwen4 MTP training capture, included by ds4.c.
 * The file format is little-endian. Each prompt starts with a u32 byte count.
 * Each result starts with a u32 row count, then packed arrays for those rows.
 * Row i holds the committed token, its routed IDs and the representation
 * using the committed token at i+1. Its proposal concerns i+2.
 */
static int qwen4_collect_mep(ds4_engine *e, const char *input_path) {
    const char *output_path = getenv("DS4_QWEN4_MEP_OUT");
    const char *limit_env = getenv("DS4_QWEN4_MEP_TOKENS");
    char *end = NULL;
    const unsigned long limit = limit_env ? strtoul(limit_env, &end, 10) : 256;
    const bool reference = ds4_env_flag_enabled("DS4_QWEN4_MEP_REFERENCE", 0);
    const bool thinking = ds4_env_flag_enabled("DS4_QWEN4_MEP_THINK", 0);
    if (!output_path || !*output_path || (end && (end == limit_env || *end)) ||
        limit < 1 || limit > 1024 || e->backend != DS4_BACKEND_CUDA ||
        !ds4_model_is_qwen4_35b() || DS4_N_EMBD != 2048 || DS4_N_EXPERT != 256 ||
        DS4_N_EXPERT_USED != 8 || DS4_N_LAYER != 41 || DS4_N_NEXTN_PREDICT != 1) {
        fprintf(stderr, "ds4: MEP collection requires CUDA Qwen4-35B NextN, an output path and 1–1024 tokens\n");
        return 1;
    }

    const uint32_t layers = DS4_N_LAYER - DS4_N_NEXTN_PREDICT;
    const size_t route_count = (size_t)layers * DS4_N_EXPERT_USED;
    const uint32_t context = 4096;
    const uint32_t chunk = 128;
    const ds4_model *model = &e->model;
    const ds4_weights *weights = &e->weights;
    FILE *input = fopen(input_path, "rb");
    FILE *output = input ? fopen(output_path, "wb") : NULL;
    if (!output) {
        if (input) fclose(input);
        fprintf(stderr, "ds4: cannot open MEP input/output\n");
        return 1;
    }

    ds4_qwen4_gpu_graph *g = xcalloc(1, sizeof(*g));
    ds4_gpu_tensor *routes = NULL;
    ds4_gpu_tensor *feature = NULL;
    bool ok = qwen4_graph_alloc(g, model, weights, context, chunk,
                                !reference, NULL, NULL, NULL, 0);
    if (ok) {
        routes = ds4_gpu_tensor_alloc(route_count * sizeof(int32_t));
        if (!reference) feature = ds4_gpu_tensor_alloc(DS4_N_EMBD * sizeof(float));
        ok = routes && (reference || feature);
    }
    const uint32_t header[] = {1, DS4_N_EMBD, layers, DS4_N_EXPERT, DS4_N_EXPERT_USED, !reference};
    ok = ok && fwrite("DS4MEP1\0", 1, 8, output) == 8 &&
         fwrite(header, sizeof(header[0]), 6, output) == 6;
    int32_t *ids = xmalloc(route_count * sizeof(*ids));
    uint8_t *selected = xmalloc(limit * route_count);
    int32_t *tokens = xmalloc(limit * sizeof(*tokens));
    int32_t *drafts = xmalloc(limit * sizeof(*drafts));
    uint16_t *hidden = xmalloc(limit * DS4_N_EMBD * sizeof(*hidden));
    float *feature_host = xmalloc(DS4_N_EMBD * sizeof(*feature_host));
    float *logits = xmalloc(DS4_N_VOCAB * sizeof(*logits));
    uint32_t size = 0;
    uint64_t rows = 0, sequences = 0;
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
        if (prompt.len > 0 && (uint32_t)prompt.len + limit <= context) {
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
            for (; ok && count < limit && token != e->vocab.eos_id; count++) {
                const uint32_t pos = g->pos;
                tokens[count] = token;
                g->mep_routes = routes;
                ok = qwen4_graph_forward_token(g, model, weights, token, logits);
                g->mep_routes = NULL;
                if (ok) ok = ds4_gpu_tensor_read(routes, 0, ids, route_count * sizeof(*ids)) != 0;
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
                    for (uint32_t j = 0; ok && j < DS4_N_EMBD; j++) {
                        const float value = feature_host[j];
                        const uint16_t half = f32_to_f16(value);
                        if (!isfinite(value) || !isfinite(f16_to_f32(half))) ok = false;
                        else {
                            hidden[count * DS4_N_EMBD + j] = half;
                            const double error = fabsf(value - f16_to_f32(half));
                            if (error > max_fp16_error) max_fp16_error = error;
                        }
                    }
                    drafts[count] = draft;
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
        if (ok) ok = fflush(output) == 0;
        rows += count;
        sequences++;
        if (sequences % 16 == 0) {
            fprintf(stderr, "ds4: MEP sequences=%llu rows=%llu elapsed=%.1fs\n",
                    (unsigned long long)sequences, (unsigned long long)rows, now_sec() - start);
        }
    }

    if (fclose(output) != 0) ok = false;
    fclose(input);
    fprintf(stderr, "ds4: MEP rows=%llu sequences=%llu max_fp16_abs_error=%.6g elapsed=%.1fs status=%s\n",
            (unsigned long long)rows, (unsigned long long)sequences, max_fp16_error,
            now_sec() - start, ok ? "ok" : "failed");
    free(ids);
    free(selected);
    free(tokens);
    free(drafts);
    free(hidden);
    free(feature_host);
    free(logits);
    ds4_gpu_tensor_free(routes);
    ds4_gpu_tensor_free(feature);
    qwen4_graph_free(g);
    free(g);
    return ok ? 0 : 1;
}
