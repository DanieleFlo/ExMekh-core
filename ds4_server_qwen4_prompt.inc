/* The 35B reference encodes each segment separately. Keeping boundaries in
 * the prompt layout gives diagnostics the rendered text and cache/continuation
 * code the same data-versus-control decisions as cold prefill. */
static void qwen4_segment_append(buf *out, qwen4_prompt_layout *layout,
                                 const char *text, size_t len, bool control) {
    if (!len) return;
    buf_append(out, text, len);
    if (!layout) return;
    if (layout->len == layout->cap) {
        layout->cap = layout->cap ? layout->cap * 2 : 32;
        layout->v = xrealloc(layout->v, layout->cap * sizeof(layout->v[0]));
    }
    layout->v[layout->len++] = (qwen4_prompt_segment){out->len, control};
}

static void qwen4_scaffold(buf *out, qwen4_prompt_layout *layout, const char *s) {
    qwen4_segment_append(out, layout, s, strlen(s), true);
}

static void qwen4_data(buf *out, qwen4_prompt_layout *layout, const char *s) {
    if (s) qwen4_segment_append(out, layout, s, strlen(s), false);
}

static void qwen4_tokenize_range(ds4_engine *e, const char *text,
                                 const qwen4_prompt_layout *layout,
                                 size_t begin, size_t end, ds4_tokens *out) {
    for (size_t i = 0, pos = 0; i < layout->len && pos < end; i++) {
        const qwen4_prompt_segment seg = layout->v[i];
        const size_t first = pos > begin ? pos : begin;
        const size_t last = seg.end < end ? seg.end : end;
        if (first < last) {
            char *part = xstrndup(text + first, last - first);
            if (seg.control) ds4_tokenize_rendered_chat(e, part, out);
            else ds4_tokenize_text(e, part, out);
            free(part);
        }
        pos = seg.end;
    }
}

static bool qwen4_layout_has_control_boundary(const qwen4_prompt_layout *layout,
                                              size_t offset) {
    if (!layout) return false;
    for (size_t i = 0, pos = 0; i < layout->len; i++) {
        if (pos == offset) return layout->v[i].control;
        if (pos > offset) break;
        pos = layout->v[i].end;
    }
    return false;
}

static bool qwen4_layout_has_turn_end_boundary(const qwen4_prompt_layout *layout,
                                               const char *text, size_t len,
                                               size_t offset) {
    static const char turn_end[] = "<|im_end|>\n";
    const size_t turn_end_len = sizeof(turn_end) - 1;
    return text && offset + turn_end_len <= len &&
           qwen4_layout_has_control_boundary(layout, offset) &&
           memcmp(text + offset, turn_end, turn_end_len) == 0;
}

/* Match the reference JSON separators while keeping the parser's number
 * lexemes and object member order, including nested argument values. */
static void qwen4_append_json(buf *out, const char *json) {
    bool string = false;
    for (const char *p = json; p && *p; p++) {
        const char c = *p;
        if (string) {
            buf_putc(out, c);
            if (c == '\\' && p[1]) buf_putc(out, *++p);
            else if (c == '"') string = false;
        } else if (c == '"') {
            string = true;
            buf_putc(out, c);
        } else if (!isspace((unsigned char)c)) {
            buf_putc(out, c);
            if (c == ':' || c == ',') buf_putc(out, ' ');
        }
    }
}

static void qwen4_35b_tools(buf *out, qwen4_prompt_layout *layout,
                            const char *schemas) {
    qwen4_scaffold(out, layout,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    const char *p = schemas;
    char *raw = NULL;
    while (json_raw_value(&p, &raw)) {
        buf schema = {0};
        buf_puts(&schema, "{\"type\": \"function\", \"function\": ");
        qwen4_append_json(&schema, raw);
        buf_putc(&schema, '}');
        qwen4_data(out, layout, schema.ptr);
        qwen4_scaffold(out, layout, "\n");
        buf_free(&schema);
        free(raw);
        raw = NULL;
        json_ws(&p);
        if (!*p) break;
    }
    qwen4_scaffold(out, layout, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    qwen4_scaffold(out, layout, "<tool_call>\n");
    qwen4_data(out, layout,
        "<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n");
    qwen4_scaffold(out, layout, "</tool_call>");
}

static void qwen4_35b_call(buf *out, qwen4_prompt_layout *layout,
                           const tool_call *call) {
    buf body = {0};
    buf_puts(&body, "<function=");
    buf_puts(&body, call->name ? call->name : "");
    buf_puts(&body, ">\n");
    json_args args = {0};
    if (json_args_parse(call->arguments, &args)) {
        for (int i = 0; i < args.len; i++) {
            const json_arg *arg = &args.v[i];
            buf_puts(&body, "<parameter=");
            buf_puts(&body, arg->key);
            buf_puts(&body, ">\n");
            if (arg->is_string) buf_puts(&body, arg->value);
            else qwen4_append_json(&body, arg->value);
            buf_puts(&body, "\n</parameter>\n");
        }
        json_args_free(&args);
    } else if (call->arguments && call->arguments[0]) {
        buf_puts(&body, "<parameter=>\n");
        buf_puts(&body, call->arguments);
        buf_puts(&body, "\n</parameter>\n");
    }
    buf_puts(&body, "</function>\n");
    qwen4_scaffold(out, layout, "<tool_call>\n");
    qwen4_data(out, layout, body.ptr);
    qwen4_scaffold(out, layout, "</tool_call>");
    buf_free(&body);
}

static const char *qwen4_find_raw_call_close(const char *body) {
    static const char close_tag[] = "</tool_call>";
    static const char fn_end[] = "</function>";
    static const char param_start[] = "<parameter=";
    static const char param_end[] = "</parameter>";
    const char *scan = body;
    while (*scan) {
        const char *ps = strstr(scan, param_start);
        const char *fe = strstr(scan, fn_end);
        if (fe && (!ps || fe < ps))
            return strstr(fe + sizeof(fn_end) - 1, close_tag);
        if (!ps)
            return strstr(scan, close_tag);
        const char *pe = strstr(ps + sizeof(param_start) - 1, param_end);
        if (!pe)
            return strstr(ps, close_tag);
        scan = pe + sizeof(param_end) - 1;
    }
    return NULL;
}

/* Replay a server-generated Qwen4 tool block from tool_memory verbatim while
 * keeping only outer <tool_call> and </tool_call> tags as control segments. */
static void qwen4_35b_raw_calls(buf *out, qwen4_prompt_layout *layout,
                                const char *raw) {
    static const char open_tag[] = "<tool_call>";
    static const char close_tag[] = "</tool_call>";
    const char *p = raw;
    while (p && *p) {
        const char *open = strstr(p, open_tag);
        if (!open) {
            qwen4_data(out, layout, p);
            break;
        }
        if (open > p) qwen4_segment_append(out, layout, p, (size_t)(open - p), false);
        qwen4_scaffold(out, layout, open_tag);
        const char *body = open + sizeof(open_tag) - 1;
        const char *close = qwen4_find_raw_call_close(body);
        if (!close) {
            qwen4_data(out, layout, body);
            break;
        }
        if (close > body) qwen4_segment_append(out, layout, body, (size_t)(close - body), false);
        qwen4_scaffold(out, layout, close_tag);
        p = close + sizeof(close_tag) - 1;
    }
}

static void qwen4_35b_append_calls(buf *out, qwen4_prompt_layout *layout,
                                   const tool_calls *calls) {
    if (!calls || calls->len <= 0) return;
    if (calls->raw_tool_text && calls->raw_tool_text[0]) {
        qwen4_35b_raw_calls(out, layout, calls->raw_tool_text);
        return;
    }
    for (int i = 0; i < calls->len; i++) qwen4_35b_call(out, layout, &calls->v[i]);
}

/* Qwen4-35B stops before evaluating <|im_end|>, so the visible assistant suffix
 * ends right before <|im_end|>\n on the next request's control boundary. */
static char *qwen4_35b_visible_assistant_suffix(ds4_think_mode think_mode,
                                                const char *content,
                                                const tool_calls *calls) {
    buf suffix = {0};
    if (ds4_think_mode_enabled(think_mode)) buf_puts(&suffix, "</think>");
    append_trimmed_text(&suffix, content);
    qwen4_35b_append_calls(&suffix, NULL, calls);
    return buf_take(&suffix);
}

static void qwen4_35b_system(buf *out, qwen4_prompt_layout *layout,
                             const char *content, const char *schemas) {
    qwen4_scaffold(out, layout, "<|im_start|>system\n");
    qwen4_data(out, layout, content);
    if (schemas && schemas[0]) {
        if (content && content[0]) qwen4_scaffold(out, layout, "\n\n");
        qwen4_35b_tools(out, layout, schemas);
    }
    qwen4_scaffold(out, layout, "<|im_end|>\n");
}

static void qwen4_35b_tool(buf *out, qwen4_prompt_layout *layout,
                           const char *content, size_t len) {
    qwen4_scaffold(out, layout, "<|im_start|>tool\n");
    qwen4_segment_append(out, layout, content, len, false);
    qwen4_scaffold(out, layout, "\n<|im_end|>\n");
}

static void qwen4_35b_content(buf *out, qwen4_prompt_layout *layout,
                              const chat_msg *m, bool trim) {
    const char *content = m->content ? m->content : "";
    size_t begin = 0, end = strlen(content);
    if (trim) {
        while (begin < end && isspace((unsigned char)content[begin])) begin++;
        while (end > begin && isspace((unsigned char)content[end - 1])) end--;
    }
    for (size_t i = 0; i < m->parts.len && begin < end; i++) {
        size_t part_end = m->parts.ends[i] < end ? m->parts.ends[i] : end;
        if (part_end <= begin) continue;
        qwen4_segment_append(out, layout, content + begin, part_end - begin, false);
        begin = part_end;
    }
    qwen4_segment_append(out, layout, content + begin, end - begin, false);
}

static void qwen4_35b_message(buf *out, qwen4_prompt_layout *layout,
                              const chat_msg *m, bool preserve_thinking) {
    const char *content = m->content ? m->content : "";
    if (role_is_system(m->role)) {
        qwen4_scaffold(out, layout, "<|im_start|>system\n");
        qwen4_35b_content(out, layout, m, false);
        qwen4_scaffold(out, layout, "<|im_end|>\n");
    } else if (!strcmp(m->role, "assistant")) {
        qwen4_scaffold(out, layout, "<|im_start|>assistant\n");
        qwen4_scaffold(out, layout, "<think>");
        buf value = {0};
        if (preserve_thinking) append_trimmed_text(&value, m->reasoning);
        qwen4_data(out, layout, value.ptr);
        buf_free(&value);
        qwen4_scaffold(out, layout, "</think>");
        qwen4_35b_content(out, layout, m, true);
        qwen4_35b_append_calls(out, layout, &m->calls);
        qwen4_scaffold(out, layout, "<|im_end|>");
        qwen4_scaffold(out, layout, "\n");
    } else if (strcmp(m->role, "user")) {
        qwen4_scaffold(out, layout, "<|im_start|>tool\n");
        qwen4_35b_content(out, layout, m, false);
        qwen4_scaffold(out, layout, "\n<|im_end|>\n");
    } else {
        /* Anthropic can mix user text and tool results in the same item. The
         * parser owns the offsets, so literal wrappers in text stay data. */
        size_t pos = 0;
        for (int i = 0; i <= m->tool_results_len; i++) {
            const tool_result_span *result = i < m->tool_results_len ? &m->tool_results[i] : NULL;
            const size_t end = result ? result->begin : strlen(content);
            if (end > pos || !m->tool_results_len) {
                qwen4_scaffold(out, layout, "<|im_start|>user\n");
                if (m->tool_results_len)
                    qwen4_segment_append(out, layout, content + pos, end - pos, false);
                else
                    qwen4_35b_content(out, layout, m, false);
                qwen4_scaffold(out, layout, "<|im_end|>\n");
            }
            if (result) {
                qwen4_35b_tool(out, layout, result->content, strlen(result->content));
                pos = result->end;
            }
        }
    }
}

static const char *qwen4_tool_result_id(const chat_msg *m) {
    return m->tool_call_id ? m->tool_call_id :
           m->tool_call_ids_len ? m->tool_call_ids[0] : NULL;
}

static int qwen4_tool_result_rank(const chat_msg *m, const stop_list *order) {
    const char *id = qwen4_tool_result_id(m);
    for (int i = 0; id && i < order->len; i++) {
        if (!strcmp(id, order->v[i])) return i;
    }
    return -1;
}

static void qwen4_35b_conversation(buf *out, qwen4_prompt_layout *layout,
                                   const chat_msgs *msgs, int start,
                                   const stop_list *live_order, bool preserve,
                                   ds4_think_mode generation_mode) {
    int last_user = -1;
    stop_list order = {0};
    for (int i = 0; i < msgs->len; i++) {
        if (!strcmp(msgs->v[i].role, "user")) last_user = i;
    }
    for (int i = 0; live_order && i < live_order->len; i++)
        id_list_push_unique(&order, live_order->v[i]);
    for (int i = start; i < msgs->len;) {
        const chat_msg *m = &msgs->v[i];
        if (!strcmp(m->role, "assistant")) {
            stop_list_clear(&order);
            for (int k = 0; k < m->calls.len; k++)
                id_list_push_unique(&order, m->calls.v[k].id);
        }
        if (role_is_system(m->role) && layout->system_prefix == out->len) {
            qwen4_35b_message(out, layout, m, true);
            layout->system_prefix = out->len;
            i++;
            continue;
        }
        if (strcmp(m->role, "tool")) {
            qwen4_35b_message(out, layout, m, preserve || i >= last_user);
            i++;
            continue;
        }
        int end = i;
        bool sortable = true;
        while (end < msgs->len && !strcmp(msgs->v[end].role, "tool")) {
            if (qwen4_tool_result_rank(&msgs->v[end], &order) < 0)
                sortable = false;
            end++;
        }
        if (sortable) {
            for (int rank = 0; rank < order.len; rank++)
                for (int j = i; j < end; j++)
                    if (qwen4_tool_result_rank(&msgs->v[j], &order) == rank)
                        qwen4_35b_message(out, layout, &msgs->v[j], true);
        } else {
            for (int j = i; j < end; j++) qwen4_35b_message(out, layout, &msgs->v[j], true);
        }
        i = end;
    }
    id_list_free(&order);
    qwen4_scaffold(out, layout, "<|im_start|>assistant\n");
    qwen4_scaffold(out, layout, "<think>");
    if (!ds4_think_mode_enabled(generation_mode)) qwen4_scaffold(out, layout, "</think>");
}

static char *render_qwen4_35b_chat(const chat_msgs *msgs, const char *schemas,
                                   request *r) {
    qwen4_prompt_layout *layout = &r->qwen4_prompt;
    buf out = {0};
    const char *instruction;
    switch (r->think_mode) {
        case DS4_THINK_NONE: instruction = "Reasoning effort is set to off."; break;
        case DS4_THINK_LOW: instruction = "Reasoning effort is set to low."; break;
        case DS4_THINK_MAX: instruction = "Reasoning effort is set to xhigh."; break;
        default: instruction = "Reasoning effort is set to high."; break;
    }
    qwen4_35b_system(&out, layout, instruction, schemas);
    layout->system_prefix = out.len;
    qwen4_35b_conversation(&out, layout, msgs, 0, NULL,
                           r->qwen4_preserve_thinking, r->think_mode);
    return buf_take(&out);
}
