/* Inline draft suggestions (POST /v1/suggestions). Included after the server's
 * queue primitives. A private session keeps the instruction prefix in KV, so a
 * keystroke evaluates only the changed tail and never moves the conversation
 * frontier held by the request slots. Only worker_main touches this state. */

enum {
    SUGGESTION_CTX = 1024,
    SUGGESTION_MAX_TOKENS = 32,
    /* Typing usually changes the last BPE pieces of the draft. Keep the
     * reusable frontier behind them. */
    SUGGESTION_UNSTABLE_TOKENS = 2,
};

typedef struct {
    ds4_tokens tokens;
    ds4_session_device_frontier *state;
} suggestion_frontier;

struct suggestion_state {
    ds4_session *session;
    suggestion_frontier prefix; /* Instructions: survives every draft. */
    suggestion_frontier draft;  /* Prefix plus the stable part of the draft. */
};

struct suggestion_request {
    schema_json_value *body; /* Owns the three strings. */
    const char *instructions, *input, *text;
    ds4_tokens prompt; /* Tokenized by the worker. */
    int prefix_len;
    int max_tokens;
    double min_probability;
    bool withdrawn; /* Superseded in the queue: no worker answered it. */
};

static void suggestion_frontier_clear(suggestion_frontier *frontier) {
    ds4_session_device_frontier_free(frontier->state);
    ds4_tokens_free(&frontier->tokens);
    memset(frontier, 0, sizeof(*frontier));
}

/* Releases the KV and the recurrent snapshots. The next request rebuilds them. */
static void suggestion_close(server *s) {
    suggestion_state *st = s->suggestion;
    if (!st) return;
    suggestion_frontier_clear(&st->prefix);
    suggestion_frontier_clear(&st->draft);
    if (st->session) ds4_session_free(st->session);
    free(st);
    s->suggestion = NULL;
}

static bool suggestion_open(server *s) {
    if (s->suggestion) return true;
    const int ctx = s->ctx_size < SUGGESTION_CTX ? s->ctx_size : SUGGESTION_CTX;
    suggestion_state *st = xmalloc(sizeof(*st));
    memset(st, 0, sizeof(*st));
    s->suggestion = st;
    if (ds4_session_create_auxiliary(&st->session, s->engine, ctx) == 0) return true;
    suggestion_close(s);
    return false;
}

/* A failed capture only disables reuse: ds4_session_sync() rebuilds the prefix. */
static void suggestion_capture(suggestion_state *st, suggestion_frontier *frontier) {
    char err[160];
    if (ds4_session_capture_device_frontier(st->session, &frontier->state,
                                            err, sizeof(err)) != 0) {
        suggestion_frontier_clear(frontier);
        return;
    }
    ds4_tokens_copy(&frontier->tokens, ds4_session_tokens(st->session));
}

static bool suggestion_restore(suggestion_state *st, const suggestion_frontier *frontier,
                               const ds4_tokens *prompt) {
    char err[160];
    return frontier->state && tokens_start_with(prompt, &frontier->tokens) &&
        ds4_session_restore_device_frontier(st->session, frontier->state,
                                            &frontier->tokens, err, sizeof(err)) == 0;
}

static int suggestion_sync_to(suggestion_state *st, const ds4_tokens *prompt, int len,
                              char *err, size_t errlen) {
    ds4_tokens part = *prompt;
    part.len = len;
    return ds4_session_sync(st->session, &part, err, errlen);
}

/* Evaluate the prompt from the closest retained frontier. */
static int suggestion_sync(suggestion_state *st, const suggestion_request *r,
                           char *err, size_t errlen) {
    const ds4_tokens *prompt = &r->prompt;
    if (!suggestion_restore(st, &st->draft, prompt) &&
        !suggestion_restore(st, &st->prefix, prompt)) {
        const int rc = suggestion_sync_to(st, prompt, r->prefix_len, err, errlen);
        if (rc != 0) return rc;
        suggestion_frontier_clear(&st->draft);
        suggestion_capture(st, &st->prefix);
    }
    const int stable = prompt->len - SUGGESTION_UNSTABLE_TOKENS;
    if (stable > ds4_session_pos(st->session)) {
        const int rc = suggestion_sync_to(st, prompt, stable, err, errlen);
        if (rc != 0) return rc;
        suggestion_capture(st, &st->draft);
    }
    return suggestion_sync_to(st, prompt, prompt->len, err, errlen);
}

static void suggestion_append_piece(buf *body, bool *first, const buf *piece,
                                    double probability) {
    buf_puts(body, *first ? "{\"text\":" : ",{\"text\":");
    json_escape_n(body, piece->ptr, piece->len);
    buf_printf(body, ",\"probability\":%.6f}", probability);
    *first = false;
}

/* Greedy continuation. The first token below the threshold is still reported:
 * it tells the client whether the previous word was complete. Pieces that split
 * a UTF-8 character are joined, multiplying their probabilities. */
static int suggestion_generate(server *s, job *j, buf *body, char *err, size_t errlen) {
    const suggestion_request *r = j->suggestion;
    ds4_session *session = s->suggestion->session;
    const char *finish = "length";
    buf piece = {0};
    double probability = 1.0;
    bool first = true;
    int rc = 0;
    for (int i = 0; i < r->max_tokens; i++) {
        ds4_token_score top;
        if (job_cancelled(j)) { rc = DS4_SESSION_SYNC_INTERRUPTED; break; }
        if (ds4_session_top_logprobs(session, &top, 1) != 1) { rc = 1; break; }
        if (ds4_token_is_stop(s->engine, top.id) ||
            ds4_token_is_thinking_control(s->engine, top.id)) {
            finish = "stop";
            break;
        }
        size_t len = 0;
        char *text = ds4_token_text(s->engine, top.id, &len);
        buf_append(&piece, text, len);
        free(text);
        probability *= exp((double)top.logprob);
        if (utf8_stream_safe_len(piece.ptr, 0, piece.len, false) == piece.len) {
            suggestion_append_piece(body, &first, &piece, probability);
            const bool below = probability < r->min_probability;
            piece.len = 0;
            probability = 1.0;
            if (below) { finish = "threshold"; break; }
        }
        if (i + 1 < r->max_tokens &&
            (rc = ds4_session_eval(session, top.id, err, errlen)) != 0) break;
    }
    buf_free(&piece);
    buf_printf(body, "],\"finish_reason\":\"%s\"", finish);
    return rc;
}

/* The draft continues the assistant turn, so the chat template stays closed
 * around the instructions and the prediction starts right after the draft. */
static bool suggestion_tokenize(server *s, suggestion_request *r) {
    ds4_chat_begin(s->engine, &r->prompt);
    ds4_chat_append_message(s->engine, &r->prompt, "system", r->instructions);
    ds4_chat_append_message(s->engine, &r->prompt, "user", r->input);
    ds4_chat_append_assistant_prefix(s->engine, &r->prompt, DS4_THINK_NONE);
    r->prefix_len = r->prompt.len;
    ds4_tokenize_text(s->engine, r->text, &r->prompt);
    const int needed = r->prompt.len + r->max_tokens;
    return needed < SUGGESTION_CTX && needed < s->ctx_size;
}

static void suggestion_worker(server *s, job *j) {
    char err[160] = {0};
    buf body = {0};
    const double started = now_sec();
    if (job_cancelled(j)) {
        http_error(j->fd, s->enable_cors, 409, DS4_SERVER_TEXT_SUGGESTION_SUPERSEDED);
        return;
    }
    if (!suggestion_tokenize(s, j->suggestion)) {
        http_error(j->fd, s->enable_cors, 400, DS4_SERVER_TEXT_SUGGESTION_TOO_LONG);
        return;
    }
    server_inference_lock(s);
    int rc = 1;
    if (suggestion_open(s)) {
        ds4_session_set_cancel(s->suggestion->session, job_cancelled, j);
        buf_puts(&body, "{\"object\":\"suggestion\",\"tokens\":[");
        rc = suggestion_sync(s->suggestion, j->suggestion, err, sizeof(err));
        if (rc == 0) rc = suggestion_generate(s, j, &body, err, sizeof(err));
        ds4_session_set_cancel(s->suggestion->session, NULL, NULL);
        /* An interrupted sync leaves a valid shorter prefix. Any other failure
         * leaves an unknown graph state, so rebuild it on the next request. */
        if (rc != 0 && !job_cancelled(j)) suggestion_close(s);
    }
    server_inference_unlock(s);
    if (rc == 0) {
        buf_printf(&body, ",\"prompt_tokens\":%d,\"elapsed_ms\":%.3f}\n",
                   j->suggestion->prompt.len, (now_sec() - started) * 1000.0);
        http_response(j->fd, s->enable_cors, 200, "application/json", body.ptr);
    } else if (job_cancelled(j)) {
        http_error(j->fd, s->enable_cors, 409, DS4_SERVER_TEXT_SUGGESTION_SUPERSEDED);
    } else {
        http_error(j->fd, s->enable_cors, 503,
                   err[0] ? err : DS4_SERVER_TEXT_SUGGESTION_UNAVAILABLE);
    }
    buf_free(&body);
}

static const char *suggestion_string(const schema_json_value *root, const char *key) {
    const schema_json_value *v = schema_json_object_get(root, key);
    return v && v->kind == SCHEMA_JSON_STRING ? v->string : NULL;
}

static bool suggestion_number(const schema_json_value *root, const char *key,
                              double min, double max, double *out) {
    const schema_json_value *v = schema_json_object_get(root, key);
    if (!v) return true;
    if (v->kind != SCHEMA_JSON_NUMBER || !(v->number >= min && v->number <= max)) return false;
    *out = v->number;
    return true;
}

/* Tokenizing needs the engine, which a running evaluation holds. Leave it to the
 * worker, so that a new draft can replace a queued one immediately. */
static bool suggestion_parse(const char *body, suggestion_request *r) {
    memset(r, 0, sizeof(*r));
    const schema_json_value *root = r->body = schema_json_parse(body);
    r->instructions = suggestion_string(root, "instructions");
    r->input = suggestion_string(root, "input");
    r->text = suggestion_string(root, "text");
    double max_tokens = 8, min_probability = 0;
    if (!r->instructions || !r->input || !r->text || !r->text[0] ||
        !suggestion_number(root, "max_tokens", 1, SUGGESTION_MAX_TOKENS, &max_tokens) ||
        max_tokens != (int)max_tokens ||
        !suggestion_number(root, "min_probability", 0, 1, &min_probability)) return false;
    r->max_tokens = (int)max_tokens;
    r->min_probability = min_probability;
    return true;
}

static void suggestion_request_free(suggestion_request *r) {
    ds4_tokens_free(&r->prompt);
    schema_json_free(r->body);
}

/* Queued drafts leave at once when newer input arrives, so fast typing cannot
 * fill the connection limit. The running one gives way only to other work:
 * cancelling it at every keystroke would never let an answer through. */
static void suggestions_supersede_locked(server *s, bool yield) {
    if (yield && s->active && s->active->suggestion) job_mark_cancelled(s->active);
    for (job *queued = s->head, *next; queued; queued = next) {
        next = queued->next;
        if (!queued->suggestion) continue;
        server_queue_remove_locked(s, queued);
        queued->suggestion->withdrawn = true;
        job_mark_cancelled(queued);
        job_complete(queued);
    }
}

static void suggestions_yield(server *s) {
    pthread_mutex_lock(&s->mu);
    suggestions_supersede_locked(s, true);
    pthread_mutex_unlock(&s->mu);
}

static void suggestion_route(server *s, int fd, const char *body) {
    suggestion_request r;
    if (s->batched_mode) {
        http_error(fd, s->enable_cors, 400, DS4_SERVER_TEXT_SUGGESTION_BATCHED);
        return;
    }
    if (!suggestion_parse(body, &r)) {
        http_error(fd, s->enable_cors, 400, DS4_SERVER_TEXT_SUGGESTION_INVALID);
        suggestion_request_free(&r);
        return;
    }
    set_client_socket_nonblocking(fd);
    job j = {.fd = fd, .suggestion = &r};
    pthread_mutex_init(&j.mu, NULL);
    pthread_cond_init(&j.cv, NULL);
    if (!enqueue(s, &j)) {
        http_error(fd, s->enable_cors, 409, DS4_SERVER_TEXT_SUGGESTION_BUSY);
    } else {
        wait_for_job_or_disconnect(s, &j);
        if (r.withdrawn)
            http_error(fd, s->enable_cors, 409, DS4_SERVER_TEXT_SUGGESTION_SUPERSEDED);
    }
    pthread_cond_destroy(&j.cv);
    pthread_mutex_destroy(&j.mu);
    suggestion_request_free(&r);
}
