/* Native service boundary. Included after the server's queue primitives so all
 * operations, including file expiry and receipts, have one serialized owner. */
#include "ds4_lifecycle_caps.h"
#include "ds4_metal_memory.h"
#include "ds4_qwen_image_reference.h"
/* Catalog readers copy serialized data while holding this owner's lock; they
 * never borrow adapter state or keep the lock while sending HTTP responses. */
static bool suite_catalog_init(suite_catalog *catalog) {
    memset(catalog, 0, sizeof(*catalog));
    return pthread_mutex_init(&catalog->mutex, NULL) == 0;
}
static void suite_catalog_models_free(suite_catalog_model models[SUITE_MODELS]) {
    for (unsigned i = 0; i < SUITE_MODELS; i++) {
        free(models[i].id);
        free(models[i].json);
    }
}
static void suite_catalog_close(suite_catalog *catalog) {
    suite_catalog_models_free(catalog->models);
    pthread_mutex_destroy(&catalog->mutex);
}
/* Transfer a complete snapshot. Old entries are no longer visible once the
 * mutex is released, so their destruction need not block readers. */
static void suite_catalog_replace(suite_catalog *catalog,
                                   suite_catalog_model models[SUITE_MODELS]) {
    suite_catalog_model previous[SUITE_MODELS];
    pthread_mutex_lock(&catalog->mutex);
    memcpy(previous, catalog->models, sizeof(previous));
    memcpy(catalog->models, models, sizeof(previous));
    memset(models, 0, sizeof(previous));
    pthread_mutex_unlock(&catalog->mutex);
    suite_catalog_models_free(previous);
}
static void suite_catalog_append_models(suite_catalog *catalog, buf *body) {
    pthread_mutex_lock(&catalog->mutex);
    for (unsigned i = 0; i < SUITE_MODELS; i++) {
        if (!catalog->models[i].json) continue;
        buf_putc(body, ',');
        buf_puts(body, catalog->models[i].json);
    }
    pthread_mutex_unlock(&catalog->mutex);
}
static bool suite_catalog_append_model(suite_catalog *catalog, const char *id, buf *body) {
    bool found = false;
    pthread_mutex_lock(&catalog->mutex);
    for (unsigned i = 0; i < SUITE_MODELS; i++) {
        if (!catalog->models[i].id || strcmp(catalog->models[i].id, id)) continue;
        buf_puts(body, catalog->models[i].json);
        found = true;
        break;
    }
    pthread_mutex_unlock(&catalog->mutex);
    return found;
}
typedef const schema_json_value sj;
static sj *suite_get(sj *v, const char *k) { return schema_json_object_get(v, k); }
static const char *suite_string(sj *v) {
    return v && v->kind == SCHEMA_JSON_STRING ? v->string : NULL;
}
static const char *suite_str(sj *v, const char *k) { return suite_string(suite_get(v, k)); }
static bool suite_fields(sj *v, const char *const *keys, size_t n) {
    if (!v || v->kind != SCHEMA_JSON_OBJECT) return false;
    for (size_t i = 0; i < v->len; i++) {
        bool found = false;
        for (size_t j = 0; j < n; j++) found |= !strcmp(v->member[i].key, keys[j]);
        for (size_t j = 0; j < i; j++)
            if (!strcmp(v->member[j].key, v->member[i].key)) return false;
        if (!found) return false;
    }
    return true;
}
#define SUITE_FIELDS(v, ...) suite_fields(v, (const char *const[]){__VA_ARGS__}, \
    sizeof((const char *const[]){__VA_ARGS__}) / sizeof(char *))
static bool suite_uint(sj *v, uint64_t *out) {
    if (!v || v->kind != SCHEMA_JSON_NUMBER || !v->string || !*v->string)
        return false;
    for (const char *p = v->string; *p; p++) if (!isdigit((unsigned char)*p)) return false;
    errno = 0;
    char *end;
    unsigned long long n = strtoull(v->string, &end, 10);
    if (errno || *end) return false;
    *out = n;
    return true;
}
static bool suite_option_uint(sj *v, const char *key, uint64_t *out) {
    sj *a = suite_get(v, key);
    return !a || suite_uint(a, out);
}
/* Managed Core supplies receipts from its private PinnedStore. Compare the
 * index digest and the identity of the worker's open descriptor. */
static bool suite_verified_file(const void *context, const ds4_bundle_file *file,
                                const ds4_bundle_file_identity *identity) {
    sj *receipt = suite_get(context, file->path);
    if (!receipt || receipt->kind != SCHEMA_JSON_ARRAY || receipt->len != 2) return false;
    const char *digest = suite_string(receipt->item[0]);
    sj *fingerprint = receipt->item[1];
    if (!digest || strlen(digest) != 64 || fingerprint->kind != SCHEMA_JSON_ARRAY ||
        fingerprint->len != 5) return false;
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(file->sha256); i++)
        if (digest[2*i] != hex[file->sha256[i] >> 4] ||
            digest[2*i+1] != hex[file->sha256[i] & 15]) return false;
    const uint64_t expected[] = {identity->device, identity->inode, identity->size,
        identity->modified_ns, identity->changed_ns};
    for (size_t i = 0; i < 5; i++) {
        uint64_t value;
        if (!suite_uint(fingerprint->item[i], &value) || value != expected[i]) return false;
    }
    return true;
}
static void suite_id(char out[38], const char *prefix) {
    uint8_t raw[16];
    if (!random_bytes(raw, sizeof(raw))) die(DS4_SUITE_FAILED);
    size_t at = strlen(prefix);
    memcpy(out, prefix, at);
    for (size_t i = 0; i < sizeof(raw); i++) snprintf(out + at + i * 2, 3, "%02x", raw[i]);
}
static bool suite_headers(int fd, bool cors, int code, const char *type,
                          uint64_t bytes, const char *id) {
    buf b = {0};
    buf_printf(&b, "HTTP/1.1 %d %s\r\nContent-Length: %llu\r\nContent-Type: %s\r\n"
                   "x-request-id: %s\r\nConnection: close\r\n", code,
                   code == 200 ? "OK" : "Error", (unsigned long long)bytes, type, id);
    if (cors) append_cors_headers(&b);
    buf_puts(&b, "\r\n");
    bool ok = send_all(fd, b.ptr, b.len);
    buf_free(&b);
    return ok;
}
static void suite_publish_terminal(job *j, suite_event event, int code, const char *body) {
    char *owned_body = xstrdup(body);
    pthread_mutex_lock(&j->mu);
    suite_terminal *terminal = &j->suite_request->terminal;
    if (!terminal->body) {
        *terminal = (suite_terminal){.body = owned_body, .code = code, .event = event};
        owned_body = NULL;
    }
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&j->mu);
    free(owned_body);
}
static bool suite_respond(server *s, job *j, suite_event event, int code, const char *body) {
    if (j->suite_request->stream) {
        suite_publish_terminal(j, event, code, body);
        return true;
    }
    const char *id = j->suite_request->request_id;
    size_t n = strlen(body);
    return suite_headers(j->fd, s->enable_cors, code, "application/json", n, id) &&
           send_all(j->fd, body, n);
}
static bool suite_send(server *s, job *j, int code, const char *body) {
    return suite_respond(s, j, SUITE_EVENT_COMPLETED, code, body);
}
static void suite_error_with_admission(server *s, job *j, int code, const char *error,
                                       const char *message, const char *param,
                                       ds4_qwen_image_admission admission) {
    buf b = {0};
    buf_puts(&b, "{\"error\":{\"message\":"); json_escape(&b, message);
    buf_puts(&b, ",\"type\":\"invalid_request_error\",\"code\":"); json_escape(&b, error);
    buf_puts(&b, ",\"param\":"); if (param) json_escape(&b, param); else buf_puts(&b, "null");
    buf_puts(&b, "},\"ds4\":{\"version\":1,\"request_id\":");
    json_escape(&b, j->suite_request->request_id);
    buf_printf(&b, ",\"recovery_required\":%s", s->suite && s->suite->recovery ? "true" : "false");
    if (admission.estimated_max_pixels)
        buf_printf(&b, ",\"image_admission\":{\"estimated_max_pixels_per_image\":%u,"
            "\"suggested_width\":%u,\"suggested_height\":%u}",
            admission.estimated_max_pixels, admission.suggested_width, admission.suggested_height);
    buf_puts(&b, "}}");
    suite_event event = !strcmp(error, "request_cancelled") ? SUITE_EVENT_CANCELLED : SUITE_EVENT_FAILED;
    suite_respond(s, j, event, code, b.ptr);
    buf_free(&b);
}
static void suite_error(server *s, job *j, int code, const char *error,
                         const char *message, const char *param) {
    suite_error_with_admission(s, j, code, error, message, param, (ds4_qwen_image_admission){0});
}
static void suite_status_error_with_admission(server *s, job *j, ds4_status status,
                                              ds4_qwen_image_admission admission) {
    server_log(DS4_LOG_DEFAULT, DS4_SUITE_STATUS, (unsigned)status, j->suite_request->path);
    if (status == DS4_STATUS_RESTORE || status == DS4_STATUS_DEVICE_LOST)
        suite_error(s, j, 503, "restore_failed", DS4_SUITE_RESTORE, NULL);
    else if (status == DS4_STATUS_NOMEM) {
        char message[384];
        const char *param = NULL;
        const char *description = DS4_SUITE_RESOURCES;
        if (admission.estimated_max_pixels) {
            snprintf(message, sizeof(message), DS4_SUITE_IMAGE_RETRY_SIZE,
                     admission.suggested_width, admission.suggested_height,
                     admission.estimated_max_pixels);
            description = message;
            param = "size";
        }
        suite_error_with_admission(s, j, 503, "insufficient_resources",
                                   description, param, admission);
    } else if (status == DS4_STATUS_CANCELLED)
        suite_error(s, j, 409, "request_cancelled", DS4_SUITE_CANCELLED, NULL);
    else if (status == DS4_STATUS_INVALID)
        suite_error(s, j, 400, "invalid_request", DS4_SUITE_INVALID, NULL);
    else if (status == DS4_STATUS_UNSUPPORTED)
        suite_error(s, j, 400, "unsupported_parameter", DS4_SUITE_PARAMETER, NULL);
    else if (status == DS4_STATUS_CONTEXT_LENGTH)
        suite_error(s, j, 400, "context_length_exceeded", DS4_SUITE_INVALID, "input");
    else if (status == DS4_STATUS_NOT_READY || status == DS4_STATUS_BUSY)
        suite_error(s, j, 503, "model_not_ready", DS4_SUITE_MODEL, "model");
    else suite_error(s, j, 500, "inference_failed", DS4_SUITE_FAILED, NULL);
}
static void suite_status_error(server *s, job *j, ds4_status status) {
    suite_status_error_with_admission(s, j, status, (ds4_qwen_image_admission){0});
}
static bool suite_cancel(void *p) {
    job *j = p;
    return job_cancelled(j) || g_stop_requested || now_sec() >= j->suite_request->deadline;
}
static bool suite_read_headers(const char *data, size_t size, char *type,
                                size_t type_size, char *key, size_t key_size,
                                bool *stream) {
    const char *p = data, *end = data + size;
    bool length_seen = false;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t n = p - line;
        if (n && line[n - 1] == '\r') n--;
        char *dest = NULL; size_t capacity = 0, prefix = 0;
        if (n >= 7 && !strncasecmp(line, "Accept:", 7)) {
            const char *a = line + 7, *b = line + n;
            while (a < b && *a == ' ') a++;
            while (b > a && b[-1] == ' ') b--;
            if (b - a == 17 && !strncasecmp(a, "text/event-stream", 17)) *stream = true;
        }
        if (n >= 15 && !strncasecmp(line, "Content-Length:", 15)) {
            if (length_seen) return false;
            length_seen = true;
            const char *a = line + 15, *b = line + n;
            while (a < b && *a == ' ') a++;
            if (a == b) return false;
            for (; a < b; a++) if (!isdigit((unsigned char)*a)) return false;
        }
        if (n >= 18 && !strncasecmp(line, "Transfer-Encoding:", 18)) return false;
        if (n >= 13 && !strncasecmp(line, "Content-Type:", 13))
            dest = type, capacity = type_size, prefix = 13;
        if (n >= 16 && !strncasecmp(line, "Idempotency-Key:", 16))
            dest = key, capacity = key_size, prefix = 16;
        if (dest) {
            if (*dest) return false;
            while (prefix < n && isspace((unsigned char)line[prefix])) prefix++;
            if (n - prefix >= capacity) return false;
            memcpy(dest, line + prefix, n - prefix); dest[n - prefix] = 0;
        }
        if (p < end) p++;
    }
    return true;
}
static bool suite_write(const char *path, const void *p, size_t n) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    const uint8_t *bytes = p; size_t at = 0;
    while (at < n) {
        ssize_t wrote = write(fd, bytes + at, n - at);
        if (wrote < 0 && errno == EINTR) continue;
        if (wrote <= 0) break;
        at += wrote;
    }
    bool ok = at == n && !fsync(fd);
    if (close(fd)) ok = false;
    if (!ok) unlink(path);
    return ok;
}
static char *suite_read(const char *path, size_t limit, size_t *length) {
    FILE *f = fopen(path, "rb"); struct stat st;
    if (!f) return NULL;
    char *data = NULL;
    if (!fstat(fileno(f), &st) && st.st_size >= 0 && (uint64_t)st.st_size <= limit) {
        size_t n = st.st_size;
        data = malloc(n + 1);
        if (data && fread(data, 1, n, f) == n) {
            data[n] = 0; if (length) *length = n;
        } else { free(data); data = NULL; }
    }
    fclose(f); return data;
}
static void suite_remove_file(suite_state *q, suite_file *f) {
    if (!f || !*f->id || (unlink(f->path) && errno != ENOENT)) return;
    q->stored -= f->bytes;
    memset(f, 0, sizeof(*f));
}
static void suite_expire(suite_state *q) {
    time_t now = time(NULL);
    for (size_t i = 0; i < SUITE_FILES; i++) {
        suite_file *f = q->files + i;
        if (f->expires <= now) suite_remove_file(q, f);
    }
    for (size_t i = 0; i < SUITE_RECEIPTS; i++) {
        suite_receipt *r = q->receipts + i;
        if (*r->key && r->expires <= now) {
            unlink(r->path); q->stored -= r->bytes; memset(r, 0, sizeof(*r));
        }
    }
}
static suite_file *suite_find_file(suite_state *q, const char *id) {
    if (id) for (size_t i = 0; i < SUITE_FILES; i++)
        if (*q->files[i].id && !strcmp(q->files[i].id, id)) return q->files + i;
    return NULL;
}
static suite_file *suite_new_file(suite_state *q, const char *name,
                                  const char *mime, const void *data, size_t bytes) {
    if (!bytes || bytes > SUITE_UPLOAD_MAX || bytes > q->quota - q->stored) return NULL;
    for (size_t i = 0; i < SUITE_FILES; i++) if (!*q->files[i].id) {
        suite_file *f = q->files + i;
        suite_id(f->id, "file-");
        snprintf(f->path, sizeof(f->path), "%s/%s", q->directory, f->id);
        if (!suite_write(f->path, data, bytes)) { memset(f, 0, sizeof(*f)); return NULL; }
        snprintf(f->name, sizeof(f->name), "%s", name);
        snprintf(f->mime, sizeof(f->mime), "%s", mime);
        f->bytes = bytes; f->created = time(NULL); f->expires = f->created + 3600;
        q->stored += bytes;
        return f;
    }
    return NULL;
}
static ds4_status suite_decode(suite_state *q, suite_model *m, const char *id,
                                ds4_media_type type, bool audio, ds4_media **out) {
    *out = NULL;
    suite_file *f = suite_find_file(q, id);
    if (!f) return DS4_STATUS_NOT_READY;
    int fd = open(f->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return DS4_STATUS_NOT_READY;
    void *p = mmap(NULL, f->bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return DS4_STATUS_NOMEM;
    ds4_media_decode_options options = {.limits = ds4_media_default_limits(),
        .video_audio = audio ? DS4_MEDIA_AUDIO_FIRST : DS4_MEDIA_AUDIO_EXCLUDE};
    if (type == DS4_MEDIA_VIDEO && m->processor)
        options.video = ds4_gemma_processor_video_recipe(m->processor);
    ds4_status status = ds4_media_decode(out, q->resources, 510, type, p, f->bytes, &options);
    munmap(p, f->bytes);
    if (!status && audio && !ds4_media_data(*out).has_audio_track) {
        ds4_media_free(*out); *out = NULL; return DS4_STATUS_INVALID;
    }
    f->expires = time(NULL) + 3600;
    return status;
}
static void suite_base64(buf *b, const void *bytes, size_t count) {
    const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const uint8_t *p = bytes;
    for (size_t i = 0; i < count; i += 3) {
        uint32_t v = (uint32_t)p[i] << 16;
        if (i + 1 < count) v |= (uint32_t)p[i + 1] << 8;
        if (i + 2 < count) v |= p[i + 2];
        char out[4] = {alphabet[v >> 18], alphabet[v >> 12 & 63],
            i + 1 < count ? alphabet[v >> 6 & 63] : '=',
            i + 2 < count ? alphabet[v & 63] : '='};
        buf_append(b, out, 4);
    }
}
/* Object ordering is immaterial to a receipt; array and multipart file order
 * remain material. Exact integer lexemes avoid rounding uint64 image seeds. */
static void suite_canonical(buf *b, sj *v) {
    if (v->kind == SCHEMA_JSON_OBJECT) {
        buf_putc(b, '{'); const char *previous = NULL;
        for (size_t n = 0; n < v->len; n++) {
            size_t best = SIZE_MAX;
            for (size_t i = 0; i < v->len; i++) {
                const char *key = v->member[i].key;
                if ((!previous || strcmp(key, previous) > 0) &&
                    (best == SIZE_MAX || strcmp(key, v->member[best].key) < 0)) best = i;
            }
            if (best == SIZE_MAX) break;
            if (n) buf_putc(b, ',');
            previous = v->member[best].key;
            json_escape(b, previous); buf_putc(b, ':');
            suite_canonical(b, v->member[best].value);
        }
        buf_putc(b, '}');
    } else if (v->kind == SCHEMA_JSON_ARRAY) {
        buf_putc(b, '[');
        for (size_t i = 0; i < v->len; i++) {
            if (i) buf_putc(b, ',');
            suite_canonical(b, v->item[i]);
        }
        buf_putc(b, ']');
    } else if (v->kind == SCHEMA_JSON_NUMBER && v->string) buf_puts(b, v->string);
    else schema_json_serialize_value(b, v);
}
static ds4_status suite_model_resident_bytes(const suite_model *m, uint64_t *bytes_out) {
    *bytes_out = 0;
    if (!m) return DS4_STATUS_OK;
    if (m->embed) {
        ds4_gemma_residency r;
        ds4_status status = ds4_gemma_multimodal_resident_weights(m->embed, &r);
        if (status) return status;
        *bytes_out = r.text_bytes + r.vision_bytes + r.audio_bytes;
    } else if (m->image) {
        uint64_t resident[3], total[3];
        ds4_status status = ds4_qwen_image_pipeline_residency(m->image, resident, total);
        if (status) return status;
        *bytes_out = resident[0] + resident[1] + resident[2];
    }
    return DS4_STATUS_OK;
}
static ds4_status suite_release_model_weights(suite_model *m) {
    if (!m) return DS4_STATUS_OK;
    if (m->embed) return ds4_gemma_multimodal_release_weights(m->embed);
    if (m->image) return ds4_qwen_image_pipeline_release_weights(m->image);
    return DS4_STATUS_OK;
}
static ds4_status suite_drop_model_weights(void *p) {
    return suite_release_model_weights((suite_model *)p);
}
struct suite_operation {
    server *server;
    suite_state *state;
    suite_model *model;
    suite_model_slot model_slot;
    job *client; /* cleared when recovery outlives the HTTP request */
    ds4_engine_reclaim *reclaim;
    ds4_execution_victim victims[DS4_EXECUTOR_MAX_VICTIMS];
    size_t victim_count;
    uint32_t expert_victim_mask;
    ds4_qwen_image_job *image;
    ds4_qwen_image_admission image_admission;
    ds4_gemma_multimodal_input *input;
    ds4_gemma_result *result;
    ds4_execution *execution;
    ds4_execution_group group;
    ds4_execution_step step;
    ds4_execution_variant variant;
    ds4_execution_request request;
    ds4_bundle_hint *hint;
    bool weights_mapped;
    uint32_t dimensions;
    bool media_decode_error;
    double load_seconds[3], phase_seconds[4];
    ds4_gemma_usage usage;
    uint64_t reclaimed_device_bytes, reclaimed_expert_bytes;
};
/* Publish a coherent snapshot when a batch item or its work changes. */
static void suite_progress_publish(job *j, const ds4_operation_progress *update,
                                   uint32_t item_index, uint32_t item_count,
                                   uint32_t active_items) {
    if (!j || !j->suite_request->stream) return;
    pthread_mutex_lock(&j->mu);
    suite_progress *p = &j->suite_request->progress;
    if (item_count) {
        p->item_index = item_index;
        p->item_count = item_count;
        p->active_items = active_items;
    }
    snprintf(p->phase, sizeof(p->phase), "%s", update->phase ? update->phase : "running");
    snprintf(p->unit, sizeof(p->unit), "%s", update->unit ? update->unit : "");
    p->completed_units = update->completed_units;
    p->total_units = update->total_units;
    if (update->overall_fraction >= 0 && isfinite(update->overall_fraction)) {
        double active = p->active_items ? p->active_items : 1;
        double fraction = fmin(.99, (p->item_index + active * fmin(1, update->overall_fraction)) /
                              p->item_count);
        if (fraction >= p->overall_fraction) {
            p->overall_fraction = fraction;
            p->estimated = update->estimated;
        }
    }
    p->revision++;
    pthread_cond_signal(&j->cv);
    pthread_mutex_unlock(&j->mu);
}
static void suite_progress_update(job *j, const ds4_operation_progress *update) {
    suite_progress_publish(j, update, 0, 0, 0);
}
static void suite_progress_begin_items(job *j, uint32_t index, uint32_t count,
                                       uint32_t active) {
    suite_progress_publish(j, &(ds4_operation_progress){
        .phase = "preparing", .overall_fraction = -1}, index, count, active);
}
static void suite_model_progress(void *opaque, const ds4_operation_progress *update) {
    suite_operation *o = opaque;
    suite_progress_update(o->client, update);
}
static void suite_phase(job *j, const char *phase) {
    suite_progress_update(j, &(ds4_operation_progress){
        .phase = phase, .overall_fraction = -1, .estimated = true});
}
static ds4_status suite_close_image_job(suite_operation *o) {
    ds4_status status = ds4_qwen_image_job_close(o->image);
    if (!status) o->image = NULL;
    return status;
}
static ds4_status suite_operation_close(suite_operation *o) {
    ds4_status s = ds4_bundle_hint_close(o->hint);
    if (s) return s;
    o->hint = NULL;
    s = suite_close_image_job(o);
    if (s) return s;
    s = ds4_execution_close(o->execution);
    if (s) return s;
    o->execution = NULL;
    s = ds4_engine_reclaim_close(o->reclaim);
    if (s) return s;
    s = ds4_gemma_multimodal_input_free(o->input);
    if (s) return s;
    ds4_gemma_result_free(o->result);
    if (o->weights_mapped) ds4_bundle_unmap_weights(o->model->bundle);
    free(o);
    return DS4_STATUS_OK;
}
/* The inference worker owns recovery once the request releases its operation. */
static ds4_status suite_operation_finish(suite_operation **operation) {
    suite_operation *o = *operation;
    if (!o) return DS4_STATUS_OK;
    suite_state *state = o->state;
    ds4_status status = suite_operation_close(o);
    if (status) {
        o->client = NULL;
        state->recovery = o;
    }
    *operation = NULL;
    return status ? DS4_STATUS_RESTORE : DS4_STATUS_OK;
}
static void suite_catalog_refresh(suite_state *q);
static ds4_status suite_recover_locked(server *s) {
    if (!s->suite || !s->suite->recovery) return DS4_STATUS_OK;
    suite_operation *o = s->suite->recovery;
    if (o->image) (void)ds4_qwen_image_job_recover(o->image);
    else if (o->execution) (void)ds4_execution_recover(o->execution);
    /* Recover returns the original operation failure even after restoration
     * succeeded. Close is the authoritative lifetime/readiness check. */
    ds4_status status = suite_operation_close(o);
    if (!status) s->suite->recovery = NULL;
    return status;
}
static ds4_status suite_recover(server *s) {
    if (!s->suite || !s->suite->recovery) return DS4_STATUS_OK;
    pthread_mutex_lock(&s->inference_mu);
    ds4_status status = suite_recover_locked(s);
    pthread_mutex_unlock(&s->inference_mu);
    return status;
}
static ds4_status suite_prepare_chat_locked(server *s) {
    ds4_status status = suite_recover_locked(s);
    if (status || !s->suite) return status;
    const bool llm_elastic = s->engine && ds4_engine_uses_elastic_cache(s->engine);
    bool budget_known = false;
    uint64_t free_device = 0;
    if (s->suite->numeric && s->suite->resources) {
        const ds4_status refresh = ds4_numeric_refresh_memory(s->suite->numeric);
        if (refresh == DS4_STATUS_OK &&
            ds4_resources_available(s->suite->resources, DS4_MEMORY_DEVICE, &free_device) ==
                DS4_STATUS_OK) {
            budget_known = true;
        }
    }
    /* Symmetric headroom-aware handoff across all SUITE_MODELS (embedding,
     * image, and future adapters). Preserves metadata/tokenizers and drops
     * only device weights when chat or vision needs the headroom. */
    bool released_any = false;
    for (unsigned i = 0; i < SUITE_MODELS && !status; i++) {
        suite_model *m = &s->suite->models[i];
        uint64_t resident = 0;
        status = suite_model_resident_bytes(m, &resident);
        if (status || !resident) continue;
        if (ds4_suite_chat_should_release_adapter(llm_elastic, budget_known, free_device, resident)) {
            status = suite_release_model_weights(m);
            if (!status) {
                released_any = true;
                if (budget_known) free_device += resident;
            }
        }
    }
    if (released_any) suite_catalog_refresh(s->suite);
    return status;
}
static ds4_status suite_prepare_chat(server *s) {
    if (!s->suite) return DS4_STATUS_OK;
    pthread_mutex_lock(&s->inference_mu);
    ds4_status status = suite_prepare_chat_locked(s);
    pthread_mutex_unlock(&s->inference_mu);
    return status;
}
static void suite_unavailable(server *s, job *j) {
    http_error(j->fd, s->enable_cors, 503, DS4_SUITE_RESTORE);
}
static bool suite_operation_cancel(void *p) {
    suite_operation *o = p;
    return o->client && suite_cancel(o->client);
}
static ds4_status suite_operation_map_weights(suite_operation *o) {
    ds4_status status = o->model_slot == SUITE_MODEL_EMBEDDING
        ? ds4_gemma_multimodal_map_weights(o->input, suite_operation_cancel, o)
        : ds4_bundle_map_weights(o->model->bundle, NULL, 0, suite_operation_cancel, o);
    if (!status) o->weights_mapped = true;
    return status;
}
static ds4_status suite_drain(void *p) {
    return ds4_numeric_fence(((suite_operation *)p)->state->numeric);
}
static ds4_status suite_noop(void *p) { (void)p; return DS4_STATUS_OK; }
static void suite_abort(void *p) {
    suite_operation *o = p;
    ds4_gemma_result_free(o->result); o->result = NULL;
}
static ds4_status suite_embed_step(void *p, uint32_t step) {
    (void)step; suite_operation *o = p;
    ds4_gemma_observer observer = {o, suite_operation_cancel, NULL};
    return ds4_gemma_multimodal_embed(o->model->embed, o->input,
                                      o->dimensions, &observer, &o->result);
}
static ds4_status suite_collect_victims(suite_operation *o) {
    server *s = o->server;
    bool embedding = o->model_slot == SUITE_MODEL_EMBEDDING;
    /* Reconstructible LLM cache yields to the active adapter before planning;
     * its size is not a mandatory checkpoint restore requirement. */
    ds4_status status = ds4_engine_trim_cache(s->engine);
    if (status != DS4_STATUS_OK && status != DS4_STATUS_UNSUPPORTED) return status;
    bool handoff = status == DS4_STATUS_OK;
    if (handoff) {
        /* Inactive adapters yield weights symmetrically while preserving metadata. */
        for (unsigned i = 0; i < SUITE_MODELS && !status; i++) {
            if (i == (unsigned)o->model_slot) continue;
            status = suite_release_model_weights(&o->state->models[i]);
        }
        if (status) return status;
    }
    status = ds4_engine_reclaim_create(&o->reclaim, s->engine,
                                                  o->state->directory);
    /* Unqualified legacy adapters still admit eviction-free requests. */
    if (status == DS4_STATUS_UNSUPPORTED) status = DS4_STATUS_OK;
    if (status) return status;
    size_t count = 0;
    const ds4_execution_victim *v = ds4_engine_reclaim_victims(o->reclaim, &count);
    for (size_t i = 0; i < count; i++) {
        const bool expert_cache = v[i].kind == DS4_RECLAIM_CACHE && v[i].cost_reclaim;
        if (embedding && v[i].kind != DS4_RECLAIM_SESSION && !expert_cache) continue;
        if (o->victim_count == DS4_EXECUTOR_MAX_VICTIMS) return DS4_STATUS_UNSUPPORTED;
        const size_t slot = o->victim_count++;
        o->victims[slot] = v[i];
        if (expert_cache) {
            o->expert_victim_mask |= UINT32_C(1) << slot;
            if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
                server_log(DS4_LOG_DEFAULT, "ds4-server: suite expert cache candidate=%zu bytes=%llu cost=%llu\n",
                           i, (unsigned long long)v[i].reclaimed.bytes[DS4_MEMORY_DEVICE],
                           (unsigned long long)v[i].cost);
        }
    }
    if (handoff) return DS4_STATUS_OK;
    for (unsigned i = 0; i < SUITE_MODELS; i++) {
        if (i == (unsigned)o->model_slot) continue;
        suite_model *other = &o->state->models[i];
        uint64_t bytes = 0;
        status = suite_model_resident_bytes(other, &bytes);
        if (status) return status;
        if (bytes) {
            if (o->victim_count == DS4_EXECUTOR_MAX_VICTIMS) return DS4_STATUS_UNSUPPORTED;
            ds4_execution_victim *cache = o->victims + o->victim_count++;
            *cache = (ds4_execution_victim){.kind = DS4_RECLAIM_CACHE, .context = other,
                .release = suite_drop_model_weights,
                .cost = bytes};
            cache->reclaimed.bytes[DS4_MEMORY_DEVICE] = bytes;
        }
    }
    return DS4_STATUS_OK;
}
static ds4_status suite_model_close(suite_model *m) {
    /* A later close may fail. Clear each released owner so retry is safe. */
    ds4_status status = ds4_qwen_image_pipeline_close(m->image);
    if (status) return status;
    m->image = NULL;
    status = ds4_gemma_multimodal_close(m->embed);
    if (status) return status;
    m->embed = NULL;
    ds4_gemma_processor_close(m->processor);
    m->processor = NULL;
    status = ds4_bundle_close(m->bundle);
    if (status) return status;
    m->bundle = NULL;
    return DS4_STATUS_OK;
}
static bool suite_close(server *s) {
    suite_state *q = s->suite;
    if (!q) return true;
    if (suite_recover(s)) return false;
    for (unsigned i = 0; i < SUITE_MODELS; i++) {
        if (suite_model_close(q->models + i)) return false;
    }
    if (ds4_numeric_close(q->numeric)) return false;
    for (size_t i = 0; i < SUITE_FILES; i++) if (*q->files[i].id) unlink(q->files[i].path);
    for (size_t i = 0; i < SUITE_RECEIPTS; i++) if (*q->receipts[i].key) unlink(q->receipts[i].path);
    suite_catalog_close(&q->catalog);
    rmdir(q->directory); free(q); s->suite = NULL;
    return true;
}
static ds4_status suite_model_open(suite_state *q, sj *entry, int managed_control) {
    if (!SUITE_FIELDS(entry, "model", "index", "root", "text_asset", "media_asset", "verified_artifacts"))
        return DS4_STATUS_INVALID;
    const char *id = suite_str(entry, "model");
    suite_model_slot slot;
    if (id && !strcmp(id, "Qwen/Qwen-Image-2.1-Turbo")) slot = SUITE_MODEL_IMAGE;
    else if (id && !strcmp(id, "google/embeddinggemma-2")) slot = SUITE_MODEL_EMBEDDING;
    else return DS4_STATUS_UNSUPPORTED;

    suite_model *m = q->models + slot;
    const bool embedding = slot == SUITE_MODEL_EMBEDDING;
    const char *index = suite_str(entry, "index"), *root = suite_str(entry, "root"),
        *asset = suite_str(entry, "text_asset"), *media = suite_str(entry, "media_asset");
    sj *receipts = suite_get(entry, "verified_artifacts");
    if (!index || !root || !asset || m->bundle || embedding != (media != NULL) ||
        (receipts && (managed_control < 0 || receipts->kind != SCHEMA_JSON_OBJECT)))
        return DS4_STATUS_INVALID;
    if (!managed_phase(managed_control, embedding ? "registering_embeddings\n" : "registering_image\n"))
        return DS4_STATUS_CANCELLED;

    ds4_status status = ds4_bundle_open_deferred(&m->bundle, index, root, q->resources,
        501 + slot, receipts ? suite_verified_file : NULL, receipts);
    if (status) return status;
    if (strcmp(ds4_bundle_model(m->bundle), id)) return DS4_STATUS_INVALID;
    if (!embedding)
        return ds4_qwen_image_pipeline_open(&m->image, m->bundle, q->numeric, q->runtime, asset);
    status = ds4_gemma_processor_open(&m->processor, m->bundle, q->resources, 503, media, 64ull << 20);
    if (status) return status;
    return ds4_gemma_multimodal_open(&m->embed, m->bundle, q->numeric, q->runtime, asset, m->processor);
}
static ds4_status suite_open(server *s, const char *path, int managed_control) {
    if (!path) return DS4_STATUS_OK;
    char *data = suite_read(path, 65536, NULL);
    schema_json_value *config = data ? schema_json_parse(data) : NULL;
    free(data);
    ds4_status status = DS4_STATUS_INVALID;
    if (!SUITE_FIELDS(config, "version", "media_directory", "storage_bytes", "timeout_seconds", "image_timeout_seconds", "models", "device_working_set_bytes")) goto done;
    uint64_t version = 0, quota = 4ull << 30, timeout = 600, device_working_set = 0;
    if (!suite_uint(suite_get(config, "version"), &version) || version != 1 ||
        !suite_option_uint(config, "storage_bytes", &quota) || quota < SUITE_RECEIPT_MAX ||
        !suite_option_uint(config, "timeout_seconds", &timeout) || !timeout || timeout > 86400 ||
        !suite_option_uint(config, "device_working_set_bytes", &device_working_set) ||
        (suite_get(config, "device_working_set_bytes") && !device_working_set)) goto done;
    sj *models = suite_get(config, "models");
    const char *directory = suite_str(config, "media_directory");
    if (!directory || strlen(directory) > PATH_MAX - 64 || !models ||
        models->kind != SCHEMA_JSON_ARRAY || !models->len || models->len > SUITE_MODELS) goto done;
    uint64_t image_timeout = timeout;
    if (!suite_option_uint(config, "image_timeout_seconds", &image_timeout) ||
        !image_timeout || image_timeout > 86400) goto done;
    suite_state *q = calloc(1, sizeof(*q));
    if (!q) { status = DS4_STATUS_NOMEM; goto done; }
    if (!suite_catalog_init(&q->catalog)) {
        free(q); status = DS4_STATUS_NOMEM; goto done;
    }
    s->suite = q;
    q->runtime = ds4_engine_runtime(s->engine);
    q->resources = ds4_engine_resources(s->engine);
    q->quota = quota; q->timeout = timeout; q->image_timeout = image_timeout;
    snprintf(q->directory, sizeof(q->directory), "%s/ds4-suite-XXXXXX", directory);
    if (!q->runtime || !q->resources || !mkdtemp(q->directory)) goto done;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    status = ds4_numeric_metal(&q->numeric, q->resources, 500);
    if (!status)
        status = ds4_numeric_metal_budget(q->numeric, ds4_metal_host_reserve_bytes());
#else
    status = ds4_numeric_cuda(&q->numeric, q->resources, 500);
#endif
    if (!status && device_working_set) {
        ds4_resource_budget budget;
        ds4_resource_totals totals;
        status = ds4_resources_get_budget(q->resources, DS4_MEMORY_DEVICE, &budget);
        ds4_resources_totals(q->resources, 0, &totals);
        if (!status && (device_working_set > UINT64_MAX - budget.margin ||
                        device_working_set < totals.allocated[DS4_MEMORY_DEVICE]))
            status = DS4_STATUS_NOMEM;
        if (!status) {
            uint64_t limit = device_working_set + budget.margin;
            if (limit < budget.limit) budget.limit = limit;
            status = ds4_resources_set_budget(q->resources, DS4_MEMORY_DEVICE, &budget);
            q->device_working_set = budget.limit - budget.margin;
        }
    }
    for (size_t i = 0; i < models->len && !status; i++)
        status = suite_model_open(q, models->item[i], managed_control);
    if (!status) suite_catalog_refresh(q);
done:
    schema_json_free(config);
    return status;
}
static void suite_append_model(buf *b, suite_state *q, suite_model_slot slot) {
    suite_model *m = &q->models[slot];
    bool embed = slot == SUITE_MODEL_EMBEDDING;
    bool accepting_requests = !q->recovery;
    bool resident = false;
    uint64_t component_bytes[3] = {0}, totals[3] = {0};
    if (embed) {
        ds4_gemma_residency r;
        if (m->embed && !ds4_gemma_multimodal_resident_weights(m->embed, &r)) {
            component_bytes[0] = r.text_bytes; component_bytes[1] = r.vision_bytes; component_bytes[2] = r.audio_bytes;
            resident = r.text_bytes && r.vision_bytes && r.audio_bytes;
        }
    } else if (m->image && !ds4_qwen_image_pipeline_residency(m->image, component_bytes, totals)) {
        resident = component_bytes[0] == totals[0] && component_bytes[1] == totals[1] && component_bytes[2] == totals[2];
    }
    buf_puts(b, "{\"object\":\"model\",\"id\":"); json_escape(b, ds4_bundle_model(m->bundle));
    buf_puts(b, ",\"owned_by\":\"ds4.c\",\"created\":1792454400,\"ds4\":{\"version\":1,\"revision\":");
    json_escape(b, ds4_bundle_revision(m->bundle));
    buf_puts(b, ",\"profile\":"); json_escape(b, ds4_bundle_profile(m->bundle));
    if (!embed) buf_puts(b, ",\"image_progress_version\":1");
#ifdef __APPLE__
    buf_puts(b, ",\"qualification\":{\"status\":\"NOT_VERIFIED\",\"reason\":");
    json_escape(b, DS4_SUITE_METAL_QUALIFICATION);
    buf_puts(b, "}");
#endif
    buf_printf(b, ",\"configured\":true,\"resident\":%s,\"accepting_requests\":%s,"
        "\"ready\":%s,\"qualified_backends\":%s,"
        "\"operations\":%s,\"input_modalities\":%s,\"context_tokens\":%u,\"embedding_dimensions\":%s,"
        "\"limits\":{\"file_bytes\":536870912,\"storage_bytes\":%llu,\"files\":256,\"receipts\":64,\"max_inflight_requests\":8,"
        "\"receipt_bytes\":67108864,\"receipt_ttl_seconds\":600,\"media_ttl_seconds\":3600,"
        "\"timeout_seconds\":%.0f,\"batch_items\":32,\"image_total_pixels\":%u,\"reference_resolution\":0,\"output_formats\":[\"png\"]",
        resident ? "true" : "false", accepting_requests ? "true" : "false",
#ifdef __APPLE__
        "false", /* Full Metal quality qualification is still open. */
        "[]",
#else
        accepting_requests ? "true" : "false",
        "[\"cuda-sm86\"]",
#endif
        embed ? "[\"embed\"]" : "[\"image_generate\",\"image_edit\"]",
        embed ? "[\"text\",\"image\",\"video\",\"audio\"]" : "[\"text\",\"image\"]",
        embed ? 8192 : 262144, embed ? "[768,512,256,128]" : "[]", (unsigned long long)q->quota,
        embed || !q->image_timeout ? q->timeout : q->image_timeout, SUITE_IMAGE_TOTAL_PIXELS
    );
    if (!embed) {
        const unsigned multiple = DS4_QWEN_IMAGE_REFERENCE_MULTIPLE;
        buf_printf(b, ",\"image_reference\":{\"dimension_multiple\":%u,"
            "\"max_dimension\":%u,\"min_pixels\":%u,\"max_pixels\":%u}",
            multiple, DS4_QWEN_IMAGE_REFERENCE_MAX_EDGE,
            DS4_QWEN_IMAGE_REFERENCE_MIN_TOKENS * multiple * multiple,
            ds4_media_default_limits().pixels_per_frame);
    }
#ifdef __APPLE__
    buf_printf(b, ",\"admission_required\":true,\"memory_reserve_bytes\":%llu",
        (unsigned long long)ds4_metal_host_reserve_bytes());
#endif
    if (q->device_working_set)
        buf_printf(b, ",\"device_working_set_bytes\":%llu", (unsigned long long)q->device_working_set);
    buf_puts(b, "},\"components\":[");
    for (size_t i = 0; i < ds4_bundle_component_count(m->bundle); i++) {
        const ds4_bundle_component *c = ds4_bundle_component_at(m->bundle, i);
        if (i) buf_putc(b, ',');
        buf_puts(b, "{\"id\":"); json_escape(b, c->id);
        bool ready = false, optional = false;
        const char *modalities = "[\"text\"]";
        if (embed) {
            unsigned at = !strcmp(c->id, "text") ? 0 : !strcmp(c->id, "vision") ? 1 : 2;
            ready = component_bytes[at] != 0; optional = at != 0;
            modalities = at == 0 ? "[\"text\"]" : at == 1 ? "[\"image\",\"video\"]" : "[\"audio\"]";
        } else {
            unsigned at = !strcmp(c->id, "text_encoder") ? 0 : !strcmp(c->id, "transformer") ? 1 : 2;
            ready = component_bytes[at] && component_bytes[at] == totals[at];
            modalities = at == 1 ? "[\"text\",\"image\"]" : "[\"image\"]";
        }
        buf_printf(b, ",\"optional\":%s,\"input_modalities\":%s,\"storage_format\":\"safetensors\",\"compute_dtype\":\"bfloat16\","
                      "\"host_loaded\":%s,\"device_resident\":%s}", optional ? "true" : "false", modalities,
                   ds4_bundle_component_mapped(m->bundle, i) ? "true" : "false",
                   ready ? "true" : "false");
    }
    buf_puts(b, "]}}");
}
/* Call under inference_mu or before starting client threads. Residency queries
 * see a stable adapter state. Readers borrow only the serialized snapshot. */
static void suite_catalog_refresh(suite_state *q) {
    suite_catalog_model models[SUITE_MODELS] = {0};
    for (unsigned i = 0; i < SUITE_MODELS; i++) if (q->models[i].bundle) {
        buf body = {0};
        suite_append_model(&body, q, i);
        models[i].id = xstrdup(ds4_bundle_model(q->models[i].bundle));
        models[i].json = body.ptr;
    }
    suite_catalog_replace(&q->catalog, models);
}
static void suite_catalog_try_refresh(server *s) {
    if (!pthread_mutex_trylock(&s->inference_mu)) {
        suite_catalog_refresh(s->suite);
        pthread_mutex_unlock(&s->inference_mu);
    }
}
static void suite_append_models(server *s, buf *b) {
    if (!s->suite) return;
    suite_catalog_try_refresh(s);
    suite_catalog_append_models(&s->suite->catalog, b);
}
static void suite_worker(server *, job *);
