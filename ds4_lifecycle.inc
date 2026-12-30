/* Family internals stay inside ds4.c. The generic resource/checkpoint modules
 * have no knowledge of tensor layouts, sessions, model names or HTTP. */
#include "ds4_lifecycle_caps.h"
#include <sys/statvfs.h>

struct ds4_session_checkpoint {
    ds4_session_payload_file file;
    bool mtp;
    ds4_resource *account;
};

static ds4_lifecycle_caps engine_lifecycle_caps(const ds4_engine *e) {
    if (!e) return (ds4_lifecycle_caps){.lazy_vision = true};
    ds4_lifecycle_caps_input in = {
        .backend = e->backend,
        .family = e->shape.family,
#ifdef DS4_ROCM_BUILD
        .rocm_build = true,
#endif
#ifdef DS4_NO_GPU
        .no_gpu_build = true,
#endif
#if !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
        .qwen_q4_k_s = g_qwen_file_type == DS4_QWEN_FTYPE_Q4_K_S,
#endif
        .ssd_streaming = e->ssd_streaming,
#if !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD) && !defined(__APPLE__)
        .tiered_cuda = ds4_env_flag_enabled("DS4_CUDA_QWEN4_TIERED_CACHE",
                                            e->shape.variant == DS4_VARIANT_QWEN4_35B_A3B),
        .single_device_local = g_n_gpus == 1 && !e->multi_tier && !e->cuda_tensor_parallel &&
                               !e->tp.active && e->distributed.role == DS4_DISTRIBUTED_NONE,
#else
        .single_device_local = !e->multi_tier && !e->tp.active &&
                               e->distributed.role == DS4_DISTRIBUTED_NONE,
#endif
    };
    return ds4_lifecycle_caps_compute(&in);
}

static bool lifecycle_weight_reclaim_supported(const ds4_engine *e) {
    return engine_lifecycle_caps(e).can_release_weights;
}

static bool lifecycle_session_supported(const ds4_engine *e) {
    return engine_lifecycle_caps(e).can_park_session;
}

#if defined(__APPLE__) && !defined(DS4_NO_GPU)
static bool lifecycle_can_trim_cache(const ds4_engine *e) {
    return engine_lifecycle_caps(e).can_trim_cache;
}
#endif

bool ds4_engine_uses_elastic_cache(const ds4_engine *e) {
    return engine_lifecycle_caps(e).uses_elastic_cache;
}

ds4_resources *ds4_engine_resources(const ds4_engine *e) {
#if defined(DS4_NO_GPU) || defined(DS4_ROCM_BUILD)
    (void)e;
    return NULL;
#else
    return e && (e->backend == DS4_BACKEND_CUDA || e->backend == DS4_BACKEND_METAL) &&
                   g_suite_gpu_ready
               ? ds4_gpu_resources()
               : NULL;
#endif
}

static void lifecycle_stat_key(const struct stat *st, uint64_t key[7]) {
    key[0] = (uint64_t)st->st_dev;
    key[1] = (uint64_t)st->st_ino;
    key[2] = (uint64_t)st->st_size;
    key[3] = (uint64_t)st->st_mtime;
    key[4] = (uint64_t)st->st_ctime;
#ifdef __APPLE__
    key[5] = (uint64_t)st->st_mtimespec.tv_nsec;
    key[6] = (uint64_t)st->st_ctimespec.tv_nsec;
#else
    key[5] = (uint64_t)st->st_mtim.tv_nsec;
    key[6] = (uint64_t)st->st_ctim.tv_nsec;
#endif
}

static bool lifecycle_artifact_unchanged(int fd, const struct stat *original) {
    struct stat now;
    if (fstat(fd, &now)) return false;
    uint64_t before[7], after[7];
    lifecycle_stat_key(original, before);
    lifecycle_stat_key(&now, after);
    return memcmp(before, after, sizeof(before)) == 0;
}

static bool lifecycle_identity_locked(ds4_engine *e) {
    const ds4_model *models[] = {&e->model, &e->mtp_model, &e->vision_model};
    int fds[] = {e->model.map ? e->model.fd : -1,
                 e->mtp_model.map ? e->mtp_model.fd : -1,
                 e->vision_model.map ? e->vision_model.fd : -1,
                 e->model.ngram_sidecar ? e->model.ngram_fd : -1};
    if (e->lifecycle_identity_ready) {
        for (size_t i = 0; i < sizeof(fds) / sizeof(fds[0]); i++) {
            if (fds[i] >= 0 && !lifecycle_artifact_unchanged(fds[i], &e->lifecycle_files[i]))
                return false;
        }
        return true;
    }
    struct stat files[sizeof(fds) / sizeof(fds[0])] = {{0}};
    for (size_t i = 0; i < sizeof(fds) / sizeof(fds[0]); i++) {
        if (fds[i] >= 0 && fstat(fds[i], &files[i])) return false;
    }
    ds4_sha256 sha;
    ds4_sha256_init(&sha);
    for (size_t i = 0; i < sizeof(models) / sizeof(models[0]); i++) {
        const ds4_model *model = models[i];
        ds4_sha256_update(&sha, &model->size, sizeof(model->size));
        if (!model->map) continue;
        /* Hash the GGUF directory and file identity. Nanosecond ctime covers
         * in-place changes without streaming the entire weight file. */
        if (model->tensor_data_pos > model->size) return false;
        uint64_t key[7];
        lifecycle_stat_key(&files[i], key);
        ds4_sha256_update(&sha, key, sizeof(key));
        ds4_sha256_update(&sha, model->map, model->tensor_data_pos);
    }
    if (fds[3] >= 0) {
        uint64_t key[7];
        lifecycle_stat_key(&files[3], key);
        ds4_sha256_update(&sha, key, sizeof(key));
        const ds4_tensor *ple = e->model.ngram_tensor;
        ds4_sha256_update(&sha, &ple->type, sizeof(ple->type));
        ds4_sha256_update(&sha, &ple->abs_offset, sizeof(ple->abs_offset));
        ds4_sha256_update(&sha, &ple->bytes, sizeof(ple->bytes));
    }
    for (size_t i = 0; i < sizeof(fds) / sizeof(fds[0]); i++) {
        if (fds[i] >= 0 && !lifecycle_artifact_unchanged(fds[i], &files[i])) return false;
    }
    ds4_sha256_final(&sha, e->lifecycle_identity);
    memcpy(e->lifecycle_files, files, sizeof(files));
    e->lifecycle_identity_ready = true;
    return true;
}

static bool lifecycle_identity(ds4_engine *e) {
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    const bool ok = lifecycle_identity_locked(e);
    pthread_mutex_unlock(&lock);
    return ok;
}

static void lifecycle_config(ds4_session *s, bool mtp, uint8_t hash[32]) {
    const ds4_engine *e = s->engine;
    uint32_t values[] = {DS4_SUITE_ABI,
                         (uint32_t)s->ctx_size,
                         s->prefill_cap,
                         e->shape.family,
                         (uint32_t)e->backend,
                         e->quality,
                         (uint32_t)e->support_kind,
                         (uint32_t)e->mtp_draft_tokens,
                         mtp};
    ds4_sha256 sha;
    ds4_sha256_init(&sha);
    ds4_sha256_update(&sha, values, sizeof(values));
    ds4_sha256_update(&sha, &e->mtp_margin, sizeof(e->mtp_margin));
    ds4_sha256_final(&sha, hash);
}

const char *ds4_session_checkpoint_path(const ds4_session_checkpoint *p) {
    return p ? p->file.path : NULL;
}
void ds4_session_checkpoint_free(ds4_session_checkpoint *p) {
    if (!p)
        return;
    ds4_session_payload_file_free(&p->file);
    (void)ds4_resource_release(p->account);
    free(p);
}

static ds4_status lifecycle_checkpoint_capture(ds4_session *s, const char *directory,
                                               const void *metadata, size_t metadata_bytes,
                                               ds4_session_checkpoint **out) {
    if (!out)
        return DS4_STATUS_INVALID;
    *out = NULL;
    if (!s || !directory || !directory[0] || (metadata_bytes && !metadata))
        return DS4_STATUS_INVALID;
    if (!lifecycle_session_supported(s->engine))
        return DS4_STATUS_UNSUPPORTED;
    if (s->lifecycle_parked)
        return DS4_STATUS_NOT_RESIDENT;
    if (!s->checkpoint_valid)
        return DS4_STATUS_NOT_READY;
    if (ds4_session_cancelled(s))
        return DS4_STATUS_CANCELLED;
    if (!lifecycle_identity(s->engine))
        return DS4_STATUS_INVALID;
    uint64_t body = ds4_session_payload_bytes(s);
    if (!body || body > UINT64_MAX - DS4_CHECKPOINT_HEADER_BYTES ||
        metadata_bytes > UINT64_MAX - body - DS4_CHECKPOINT_HEADER_BYTES)
        return DS4_STATUS_INVALID;
    uint64_t total = body + DS4_CHECKPOINT_HEADER_BYTES + metadata_bytes;
    ds4_resources *registry = ds4_engine_resources(s->engine);
    struct statvfs disk;
    if (statvfs(directory, &disk) || (disk.f_frsize && disk.f_bavail > UINT64_MAX / disk.f_frsize))
        return DS4_STATUS_NOMEM;
    (void)ds4_resources_reconcile(registry, DS4_MEMORY_CHECKPOINT,
                                  (uint64_t)disk.f_bavail * disk.f_frsize, true);
    uint64_t reservation[DS4_MEMORY_COUNT] = {0};
    reservation[DS4_MEMORY_CHECKPOINT] = total;
    ds4_reservation *lease = NULL;
    ds4_status status =
        ds4_resources_reserve(registry, (uint64_t)(uintptr_t)s, reservation, &lease);
    if (status)
        return status;
    ds4_session_checkpoint *p = calloc(1, sizeof(*p));
    size_t length = strlen(directory);
    if (!p || length > SIZE_MAX - 32u) {
        free(p);
        ds4_reservation_cancel(lease);
        return DS4_STATUS_NOMEM;
    }
    p->file.path = malloc(length + 32u);
    if (!p->file.path) {
        free(p);
        ds4_reservation_cancel(lease);
        return DS4_STATUS_NOMEM;
    }
    snprintf(p->file.path, length + 32u, "%s/ds4-checkpoint.XXXXXX", directory);
    int fd = mkstemp(p->file.path);
    FILE *fp = fd >= 0 ? fdopen(fd, "w+b") : NULL;
    if (!fp && fd >= 0)
        close(fd);
    char error[256] = {0};
#ifndef DS4_NO_GPU
    p->mtp = ds4_session_is_qwen4(s) ? s->engine->glm_mtp : s->qwen_graph.mtp_ready;
#endif
    uint8_t config[32];
    lifecycle_config(s, p->mtp, config);
    status = DS4_STATUS_NOMEM;
    if (fp && !fseeko(fp, DS4_CHECKPOINT_HEADER_BYTES, SEEK_SET)) {
        const int rc = ds4_session_save_payload(s, fp, error, sizeof(error));
        if (rc == DS4_SESSION_SYNC_INTERRUPTED || ds4_session_cancelled(s)) {
            status = DS4_STATUS_CANCELLED;
        } else if (rc == 0) {
            off_t end = ftello(fp);
            if (end >= 0 && (uint64_t)end == body + DS4_CHECKPOINT_HEADER_BYTES)
                status = ds4_checkpoint_seal(fp, s->engine->lifecycle_identity, config, body, metadata,
                                             metadata_bytes);
        }
    }
    if (fp && fclose(fp) && !status)
        status = DS4_STATUS_NOMEM;
    if (!status && ds4_session_cancelled(s))
        status = DS4_STATUS_CANCELLED;
    if (!status) {
        int directory_fd = open(directory, O_RDONLY | O_DIRECTORY);
        if (directory_fd < 0 || fsync(directory_fd))
            status = DS4_STATUS_NOMEM;
        if (directory_fd >= 0 && close(directory_fd))
            status = DS4_STATUS_NOMEM;
    }
    if (!status) {
        ds4_resource_spec spec = {.owner = (uint64_t)(uintptr_t)s,
                                  .requested = total,
                                  .allocated = total,
                                  .live = total,
                                  .location = DS4_MEMORY_CHECKPOINT,
                                  .authoritative = true};
        status = ds4_reservation_commit(lease, &spec, &p->account);
    }
    (void)ds4_reservation_cancel(lease);
    if (status) {
        ds4_session_checkpoint_free(p);
        return status;
    }
    p->file.bytes = total;
    *out = p;
    return DS4_STATUS_OK;
}

static ds4_status lifecycle_restore_failed(const ds4_session *s, const char *phase,
                                           ds4_status status, const char *detail) {
    fprintf(stderr, DS4_LIFECYCLE_RESTORE_FAILED, phase, status, s->ctx_size,
            detail && *detail ? ": " : "", detail ? detail : "");
    return status;
}

static ds4_status lifecycle_checkpoint_restore(ds4_session *s, const ds4_session_checkpoint *p,
                                               void *metadata, size_t *metadata_bytes) {
    if (!s || !p || !metadata_bytes)
        return DS4_STATUS_INVALID;
    if (!lifecycle_session_supported(s->engine))
        return DS4_STATUS_UNSUPPORTED;
    if (ds4_session_cancelled(s))
        return DS4_STATUS_CANCELLED;
    if (s->engine->weights_evicted)
        return lifecycle_restore_failed(s, "weights", DS4_STATUS_NOT_RESIDENT, NULL);
    if (!lifecycle_identity(s->engine))
        return lifecycle_restore_failed(s, "identity", DS4_STATUS_INVALID, NULL);
    uint8_t config[32];
    lifecycle_config(s, p->mtp, config);
    FILE *fp = fopen(p->file.path, "rb");
    if (!fp)
        return lifecycle_restore_failed(s, "open", DS4_STATUS_RESTORE, strerror(errno));
    uint64_t body = 0;
    /* Validate auxiliary data into a private buffer too: a failed graph load
     * must not advance the caller's RNG or request state. */
    size_t capacity = *metadata_bytes;
    void *aux = capacity && metadata ? malloc(capacity) : NULL;
    if (capacity && metadata && !aux) {
        fclose(fp);
        return lifecycle_restore_failed(s, "metadata", DS4_STATUS_NOMEM, NULL);
    }
    ds4_status status =
        ds4_checkpoint_validate(fp, s->engine->lifecycle_identity, config, &body, aux, &capacity);
    if (status) {
        *metadata_bytes = capacity;
        free(aux);
        fclose(fp);
        return lifecycle_restore_failed(s, "validation", status, NULL);
    }
#ifndef DS4_NO_GPU
    ds4_session *candidate = NULL;
    if (session_create(&candidate, s->engine, s->ctx_size, s->auxiliary)) {
        status = lifecycle_restore_failed(s, "candidate", DS4_STATUS_NOMEM, NULL);
    }
    char error[256] = {0};
    if (!status) {
        if (!ds4_session_is_qwen4(s))
            candidate->qwen_graph.mtp_ready = p->mtp;
        ds4_session_set_cancel(candidate, s->cancel, s->cancel_ud);
        const int rc = ds4_session_load_payload(candidate, fp, body, error, sizeof(error));
        if (rc == DS4_SESSION_SYNC_INTERRUPTED || ds4_session_cancelled(s))
            status = DS4_STATUS_CANCELLED;
        else if (rc != 0)
            status = lifecycle_restore_failed(s, "payload", DS4_STATUS_RESTORE, error);
    }
    /* Report the primary failure even if file cleanup also fails. */
    if (fclose(fp) && !status)
        status = lifecycle_restore_failed(s, "close", DS4_STATUS_RESTORE, strerror(errno));
    if (!status) {
#ifdef DS4_HAS_QWEN4_GPU
        if (ds4_session_is_qwen4(s)) {
            /* Streamed Flash owns private state/scratch, so the validated candidate
             * can replace it atomically without rebinding shared pool views. */
            qwen4_graph_free(&s->qwen4_graph);
            s->qwen4_graph = candidate->qwen4_graph;
            memset(&candidate->qwen4_graph, 0, sizeof(candidate->qwen4_graph));
            s->qwen4_graph_ready = true;
            candidate->qwen4_graph_ready = false;
            s->qwen4_rewound = false;
            s->glm_mtp_have = 0;
            s->glm_mtp_have2 = false;
        } else
#endif
        {
            qwen_graph_free(&s->qwen_graph);
            s->qwen_graph = candidate->qwen_graph;
            memset(&candidate->qwen_graph, 0, sizeof(candidate->qwen_graph));
            s->qwen_graph_ready = true;
            candidate->qwen_graph_ready = false;
        }
        token_vec old = s->checkpoint;
        s->checkpoint = candidate->checkpoint;
        candidate->checkpoint = old;
        ds4_vision_identity *images = s->checkpoint_images;
        s->checkpoint_images = candidate->checkpoint_images;
        candidate->checkpoint_images = images;
        s->checkpoint_image_count = candidate->checkpoint_image_count;
        memcpy(s->logits, candidate->logits, (size_t)DS4_N_VOCAB * sizeof(float));
        if (p->mtp && !ds4_session_is_qwen4(s))
            memcpy(s->mtp_logits, candidate->mtp_logits, (size_t)DS4_N_VOCAB * sizeof(float));
        s->mtp_draft_token = candidate->mtp_draft_token;
        s->mtp_draft_valid = candidate->mtp_draft_valid;
        s->checkpoint_valid = true;
        s->lifecycle_parked = false;
        if (s->parked_checkpoint && s->parked_checkpoint != p) {
            ds4_session_checkpoint_free(s->parked_checkpoint);
            s->parked_checkpoint = NULL;
        }
        ds4_resources_transfer_owner(ds4_engine_resources(s->engine),
                                     (uint64_t)(uintptr_t)candidate, (uint64_t)(uintptr_t)s);
        if (capacity)
            memcpy(metadata, aux, capacity);
        *metadata_bytes = capacity;
    }
    ds4_session_free(candidate);
#else
    fclose(fp);
    status = DS4_STATUS_UNSUPPORTED;
#endif
    free(aux);
    return status;
}

/* Takes ownership only on success. Both public parking and the transactional
 * adapter use the same suspension, avoiding a second checkpoint copy. */
static ds4_status lifecycle_suspend(ds4_session *s, ds4_session_checkpoint *p) {
#ifndef DS4_NO_GPU
    if (!ds4_gpu_synchronize())
        return DS4_STATUS_INFERENCE;
    ds4_session_checkpoint_free(s->parked_checkpoint);
    s->parked_checkpoint = p;
#ifdef DS4_HAS_QWEN4_GPU
    if (ds4_session_is_qwen4(s)) {
        qwen4_graph_free(&s->qwen4_graph);
        s->qwen4_graph_ready = false;
    } else
#endif
    {
        qwen_graph_free(&s->qwen_graph);
        s->qwen_graph_ready = false;
    }
    s->lifecycle_parked = true;
#ifdef __APPLE__
    (void)ds4_gpu_metal_resources_reconcile();
#endif
    return DS4_STATUS_OK;
#else
    (void)s;
    (void)p;
    return DS4_STATUS_UNSUPPORTED;
#endif
}

static ds4_status lifecycle_park(ds4_session *s, const char *directory) {
    if (!s || !directory || !directory[0])
        return DS4_STATUS_INVALID;
    if (!lifecycle_session_supported(s->engine))
        return DS4_STATUS_UNSUPPORTED;
    if (s->lifecycle_parked)
        return DS4_STATUS_OK;
#ifndef DS4_NO_GPU
    ds4_session_checkpoint *p = NULL;
    if (s->checkpoint_valid) {
        ds4_status status = lifecycle_checkpoint_capture(s, directory, NULL, 0, &p);
        if (status)
            return status;
    }
    ds4_status status = lifecycle_suspend(s, p);
    if (status)
        ds4_session_checkpoint_free(p);
    return status;
#else
    (void)directory;
    return DS4_STATUS_UNSUPPORTED;
#endif
}
static ds4_status lifecycle_resume(ds4_session *s) {
    if (!s)
        return DS4_STATUS_INVALID;
    if (!lifecycle_session_supported(s->engine))
        return DS4_STATUS_UNSUPPORTED;
    if (!s->lifecycle_parked)
        return DS4_STATUS_OK;
    if (s->engine->weights_evicted)
        return DS4_STATUS_NOT_RESIDENT;
    if (s->parked_checkpoint) {
        size_t bytes = 0;
        ds4_status status = lifecycle_checkpoint_restore(s, s->parked_checkpoint, NULL, &bytes);
        if (status)
            return status;
        ds4_session_checkpoint_free(s->parked_checkpoint);
        s->parked_checkpoint = NULL;
        return DS4_STATUS_OK;
    }
#ifndef DS4_NO_GPU
    ds4_resource_owner_scope owner __attribute__((cleanup(ds4_resource_owner_leave))) =
        ds4_resource_owner_enter((uint64_t)(uintptr_t)s);
#ifdef DS4_HAS_QWEN4_GPU
    if (ds4_session_is_qwen4(s)) {
        const bool adaptive_scratch = qwen4_adaptive_prefill_workspace(s->engine);
        if (!qwen4_graph_alloc(&s->qwen4_graph, &s->engine->model, &s->engine->weights, s->ctx_size,
                               s->prefill_cap, adaptive_scratch, s->engine->glm_mtp, NULL, NULL, NULL, 0,
                               !s->auxiliary))
            return DS4_STATUS_NOMEM;
        qwen4_graph_reset(&s->qwen4_graph);
        if (!qwen4_graph_load_steering(&s->qwen4_graph, s->engine->directional_steering_file,
                                       s->engine->directional_steering_attn_scale,
                                       s->engine->directional_steering_ffn_scale)) {
            qwen4_graph_free(&s->qwen4_graph);
            return DS4_STATUS_INVALID;
        }
        s->qwen4_graph_ready = true;
        s->lifecycle_parked = false;
        return DS4_STATUS_OK;
    }
#endif
    if (!qwen_graph_alloc(&s->qwen_graph, s->ctx_size, s->prefill_cap) ||
        (s->engine->support_kind == DS4_SUPPORT_QWEN35_MTP &&
         !qwen_graph_enable_mtp(&s->qwen_graph, s->engine->mtp_draft_tokens))) {
        qwen_graph_free(&s->qwen_graph);
        return DS4_STATUS_NOMEM;
    }
    s->qwen_graph_ready = true;
    s->lifecycle_parked = false;
    return DS4_STATUS_OK;
#else
    return DS4_STATUS_UNSUPPORTED;
#endif
}

ds4_status ds4_session_trim(ds4_session *s) {
    DS4_ENGINE_MAINTENANCE_SCOPE(s ? s->engine : NULL, DS4_STATUS_BUSY);
    if (!s)
        return DS4_STATUS_INVALID;
    if (!lifecycle_weight_reclaim_supported(s->engine))
        return DS4_STATUS_UNSUPPORTED;
#ifndef DS4_NO_GPU
    if (!ds4_gpu_synchronize())
        return DS4_STATUS_INFERENCE;
    if (!ds4_session_is_qwen4(s))
        qwen_graph_free_draft_workspace(&s->qwen_graph);
#endif
    return DS4_STATUS_OK;
}
ds4_status ds4_engine_trim_cache(ds4_engine *e) {
    if (!e) return DS4_STATUS_INVALID;
    DS4_ENGINE_MAINTENANCE_SCOPE(e, DS4_STATUS_BUSY);
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (!lifecycle_can_trim_cache(e))
        return DS4_STATUS_UNSUPPORTED;
    if (e->weights_evicted) return DS4_STATUS_OK;
    if (!ds4_gpu_qwen4_stream_trim(e->model.map, e->model.size))
        return DS4_STATUS_INFERENCE;
    e->ssd_streaming_cache_bytes = 0;
    return DS4_STATUS_OK;
#else
    return DS4_STATUS_UNSUPPORTED;
#endif
}
ds4_status ds4_engine_weights_release(ds4_engine *e) {
    if (!e)
        return DS4_STATUS_INVALID;
    DS4_ENGINE_MAINTENANCE_SCOPE(e, DS4_STATUS_BUSY);
    if (!lifecycle_weight_reclaim_supported(e))
        return DS4_STATUS_UNSUPPORTED;
    if (e->weights_evicted)
        return DS4_STATUS_OK;
    if (!lifecycle_identity(e))
        return DS4_STATUS_INVALID;
#if !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
    if (!ds4_gpu_synchronize())
        return DS4_STATUS_INFERENCE;
    ds4_gpu_legacy_model_release(); /* Invalidates captured weight addresses. */
#ifdef __APPLE__
    ds4_model *maps[] = {&e->model, &e->mtp_model, &e->vision_model};
    for (unsigned i = 0; i < 3; i++) {
        if (ds4_resource_release(e->resident_accounts[i]))
            return DS4_STATUS_BUSY;
        e->resident_accounts[i] = NULL;
        if (maps[i]->map)
            (void)madvise((void *)maps[i]->map, maps[i]->size, MADV_DONTNEED);
    }
#endif
    e->vision_map_ready = false;
    e->weights_evicted = true;
    return DS4_STATUS_OK;
#else
    return DS4_STATUS_UNSUPPORTED;
#endif
}
ds4_status ds4_engine_weights_load(ds4_engine *e) {
    if (!e)
        return DS4_STATUS_INVALID;
    DS4_ENGINE_MAINTENANCE_SCOPE(e, DS4_STATUS_BUSY);
    if (!lifecycle_weight_reclaim_supported(e))
        return DS4_STATUS_UNSUPPORTED;
    if (!e->weights_evicted)
        return DS4_STATUS_OK;
    if (!lifecycle_identity(e))
        return DS4_STATUS_INVALID;
#if !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
#ifdef __APPLE__
    if (!ds4_gpu_metal_resources_reconcile())
        return DS4_STATUS_NOMEM;
    ds4_status account = ds4_engine_account_resident(e);
    bool ok = !account &&
              (e->ssd_streaming
                   ? qwen_metal_stream_open(e)
                   : ds4_gpu_set_model_map_range(
                         e->model.map, e->model.size, e->model.tensor_data_pos,
                         e->model.size - e->model.tensor_data_pos, e->model.max_tensor_bytes));
    /* The legacy release drains every model view, including a resident MTP
     * sidecar. Rebind that independent owner before resuming speculation. */
    if (ok && e->mtp_model.map)
        ok = ds4_gpu_set_model_map_range(e->mtp_model.map, e->mtp_model.size,
            e->mtp_model.tensor_data_pos, e->mtp_model.size - e->mtp_model.tensor_data_pos,
            e->mtp_model.max_tensor_bytes) != 0;
    if (!ok) {
        ds4_gpu_legacy_model_release();
        for (unsigned i = 0; i < 3; i++) {
            (void)ds4_resource_release(e->resident_accounts[i]);
            e->resident_accounts[i] = NULL;
        }
        return account ? account : DS4_STATUS_NOMEM;
    }
    e->weights_evicted = false;
    return DS4_STATUS_OK;
#else
    bool ok = ds4_gpu_set_model_map_range(e->model.map, e->model.size, e->model.tensor_data_pos,
                                          e->model.size - e->model.tensor_data_pos,
                                          e->model.max_tensor_bytes) != 0;
    if (ok)
        ok = ds4_gpu_set_model_fd_for_map(e->model.fd, e->model.map) != 0;
    if (ok)
        ok = accelerator_cache_model_tensors(e->backend, &e->model, NULL, NULL, 0);
    if (ok && e->mtp_ready) {
        ok = ds4_gpu_set_model_fd_for_map(e->mtp_model.fd, e->mtp_model.map) != 0 &&
             accelerator_cache_model_tensors(e->backend, &e->mtp_model, NULL, NULL, 0);
        (void)ds4_gpu_set_model_fd_for_map(e->model.fd, e->model.map);
    }
    if (!ok) {
        ds4_gpu_legacy_model_release();
        return DS4_STATUS_NOMEM;
    }
    ds4_gpu_enable_q8_dequant_gemm();
    e->weights_evicted = false;
    return DS4_STATUS_OK;
#endif
#else
    return DS4_STATUS_UNSUPPORTED;
#endif
}

/* Public mutation starts between execution scopes. Private vision orchestration
 * already owns the exclusive scope and calls the adapter helpers directly. */
ds4_status ds4_session_checkpoint_capture(ds4_session *s, const char *directory,
                                          const void *metadata, size_t bytes,
                                          ds4_session_checkpoint **out) {
    if (!out)
        return DS4_STATUS_INVALID;
    *out = NULL;
    DS4_ENGINE_MAINTENANCE_SCOPE(s ? s->engine : NULL, DS4_STATUS_BUSY);
    return lifecycle_checkpoint_capture(s, directory, metadata, bytes, out);
}
ds4_status ds4_session_checkpoint_restore(ds4_session *s, const ds4_session_checkpoint *p,
                                          void *metadata, size_t *bytes) {
    DS4_ENGINE_MAINTENANCE_SCOPE(s ? s->engine : NULL, DS4_STATUS_BUSY);
    return lifecycle_checkpoint_restore(s, p, metadata, bytes);
}
ds4_status ds4_session_park(ds4_session *s, const char *directory) {
    DS4_ENGINE_MAINTENANCE_SCOPE(s ? s->engine : NULL, DS4_STATUS_BUSY);
    return lifecycle_park(s, directory);
}
ds4_status ds4_session_resume(ds4_session *s) {
    DS4_ENGINE_MAINTENANCE_SCOPE(s ? s->engine : NULL, DS4_STATUS_BUSY);
    return lifecycle_resume(s);
}

ds4_status ds4_session_memory_query(ds4_session *s, ds4_session_memory *out) {
    DS4_ENGINE_SCOPE(s ? s->engine : NULL, DS4_STATUS_BUSY);
    if (!s || !out)
        return DS4_STATUS_INVALID;
    memset(out, 0, sizeof(*out));
    out->parked = s->lifecycle_parked;
    out->weights_resident = !s->engine->weights_evicted;
    if (!lifecycle_session_supported(s->engine))
        return DS4_STATUS_OK; /* Explicitly unknown. */
    out->capacity_known = true;
    out->payload = s->parked_checkpoint
                       ? s->parked_checkpoint->file.bytes - DS4_CHECKPOINT_HEADER_BYTES
                       : ds4_session_payload_bytes(s);
    out->payload_known = s->checkpoint_valid && out->payload != 0;
#ifndef DS4_NO_GPU
#ifdef DS4_HAS_QWEN4_GPU
    if (ds4_session_is_qwen4(s)) {
        const ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
        uint64_t persistent = ds4_gpu_tensor_bytes(g->ple_hist);
        for (unsigned i = 0; i < DS4_MAX_LAYER; i++) {
            out->recurrent += ds4_gpu_tensor_bytes(g->layer_lin_state[i]) +
                              ds4_gpu_tensor_bytes(g->layer_lin_hist[i]);
            persistent += ds4_gpu_tensor_bytes(g->layer_k_cache[i]) +
                          ds4_gpu_tensor_bytes(g->layer_v_cache[i]) +
                          ds4_gpu_tensor_bytes(g->layer_ik_cache[i]) +
                          ds4_gpu_tensor_bytes(g->layer_block_key[i]);
        }
        out->mtp = ds4_gpu_tensor_bytes(g->mtp_R) + ds4_gpu_tensor_bytes(g->mtp_e) +
                   ds4_gpu_tensor_bytes(g->mtp_cat) + ds4_gpu_tensor_bytes(g->mtp_proj);
        ds4_resource_totals totals;
        ds4_resources_totals(ds4_engine_resources(s->engine), (uint64_t)(uintptr_t)s, &totals);
        out->device_capacity = totals.allocated[DS4_MEMORY_DEVICE];
        uint64_t state = persistent + out->recurrent + out->mtp;
        out->scratch = out->device_capacity >= state ? out->device_capacity - state : 0;
        out->host_capacity = sizeof(*s) + (uint64_t)s->checkpoint.cap * 4 +
                             (uint64_t)s->checkpoint_image_count * sizeof(ds4_vision_identity) +
                             (uint64_t)DS4_N_VOCAB * 8 +
                             (uint64_t)g->cap_tokens * DS4_N_EMBD * DS4_N_HC * 4;
        return DS4_STATUS_OK;
    }
#endif
    ds4_qwen_gpu_graph *g = &s->qwen_graph;
    uint64_t persistent = 0;
    for (unsigned i = 0; i < DS4_MAX_LAYER; i++) {
        out->recurrent +=
            ds4_gpu_tensor_bytes(g->conv_state[i]) + ds4_gpu_tensor_bytes(g->recurrent_state[i]);
        persistent +=
            ds4_gpu_tensor_bytes(g->key_cache[i]) + ds4_gpu_tensor_bytes(g->value_cache[i]);
    }
    out->mtp = ds4_gpu_tensor_bytes(g->mtp_pending_h) + ds4_gpu_tensor_bytes(g->mtp_key_cache) +
               ds4_gpu_tensor_bytes(g->mtp_value_cache);
    ds4_resource_totals resources;
    ds4_resources_totals(ds4_engine_resources(s->engine), (uint64_t)(uintptr_t)s, &resources);
    out->device_capacity = resources.allocated[DS4_MEMORY_DEVICE];
    uint64_t state = persistent + out->recurrent + out->mtp;
    out->scratch = out->device_capacity >= state ? out->device_capacity - state : 0;
    out->host_capacity = sizeof(*s) + (uint64_t)s->checkpoint.cap * sizeof(int) +
                         (uint64_t)s->checkpoint_image_count * sizeof(ds4_vision_identity) +
                         (uint64_t)DS4_N_VOCAB * sizeof(float) * (2u + (s->mtp_logits != NULL)) +
                         (g->host_pos3 ? (uint64_t)g->ctx_cap * 12u : 0);
#endif
    return DS4_STATUS_OK;
}

typedef struct {
    ds4_engine *engine;
    ds4_session *session;
    const char *directory;
    ds4_session_checkpoint *checkpoint;
    bool released;
#if !defined(__APPLE__) && !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
    ds4_gpu_qwen4_expert_reclaim *experts;
    size_t expert_group;
#endif
} lifecycle_reclaim_context;
struct ds4_engine_reclaim {
    char *directory;
    size_t count;
    ds4_execution_victim victims[DS4_EXECUTOR_MAX_VICTIMS];
    lifecycle_reclaim_context contexts[DS4_EXECUTOR_MAX_VICTIMS];
#if !defined(__APPLE__) && !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
    ds4_gpu_qwen4_expert_reclaim *experts;
#endif
};
static ds4_status lifecycle_reclaim_quiesce(void *opaque) {
    lifecycle_reclaim_context *c = opaque;
    DS4_ENGINE_MAINTENANCE_SCOPE(c->engine, DS4_STATUS_BUSY);
#if !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
    return ds4_gpu_quiesce_status();
#else
    return DS4_STATUS_UNSUPPORTED;
#endif
}
static ds4_status lifecycle_reclaim_save(void *opaque) {
    lifecycle_reclaim_context *c = opaque;
    if (!c->session->checkpoint_valid)
        return DS4_STATUS_OK;
    return ds4_session_checkpoint_capture(c->session, c->directory, NULL, 0, &c->checkpoint);
}
static ds4_status lifecycle_reclaim_release(void *opaque) {
    lifecycle_reclaim_context *c = opaque;
    if (!c->session) {
        ds4_status status = ds4_engine_weights_release(c->engine);
        if (!status)
            c->released = true;
        return status;
    }
    DS4_ENGINE_MAINTENANCE_SCOPE(c->engine, DS4_STATUS_BUSY);
    ds4_status status = lifecycle_suspend(c->session, c->checkpoint);
    if (!status) {
        c->checkpoint = NULL;
        c->released = true;
    }
    return status;
}
static ds4_status lifecycle_reclaim_restore(void *opaque) {
    lifecycle_reclaim_context *c = opaque;
    if (!c->released)
        return DS4_STATUS_OK;
    ds4_status status =
        c->session ? ds4_session_resume(c->session) : ds4_engine_weights_load(c->engine);
    if (!status)
        c->released = false;
    return status;
}
static void lifecycle_reclaim_discard(void *opaque) {
    lifecycle_reclaim_context *c = opaque;
    ds4_session_checkpoint_free(c->checkpoint);
    c->checkpoint = NULL;
}
static uint64_t lifecycle_round_trip_cost(uint64_t bytes) {
    return bytes <= UINT64_MAX / 2 ? bytes * 2 : UINT64_MAX;
}
#if !defined(__APPLE__) && !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
/* Reserve slots for whole weights, the inactive adapter, and the three Image
 * component caches used by its admission fallback. */
enum { LIFECYCLE_EXPERT_VICTIM_RESERVE = 5 };

static ds4_status lifecycle_reclaim_experts(void *opaque) {
    lifecycle_reclaim_context *c = opaque;
    DS4_ENGINE_MAINTENANCE_SCOPE(c->engine, DS4_STATUS_BUSY);
    return ds4_gpu_qwen4_expert_reclaim_release(c->experts, c->expert_group);
}

static ds4_status lifecycle_add_expert_victims(ds4_engine_reclaim *a, ds4_engine *e) {
    if (e->backend != DS4_BACKEND_CUDA) return DS4_STATUS_OK;
    const size_t limit = DS4_EXECUTOR_MAX_VICTIMS - LIFECYCLE_EXPERT_VICTIM_RESERVE;
    if (a->count >= limit) return DS4_STATUS_OK;
    ds4_status status = ds4_gpu_qwen4_expert_reclaim_plan(&a->experts, limit - a->count);
    if (status) return status;
    uint64_t bytes, reload;
    for (size_t group = 0; ds4_gpu_qwen4_expert_reclaim_query(a->experts, group, &bytes, &reload); group++) {
        const size_t i = a->count++;
        a->contexts[i] = (lifecycle_reclaim_context){
            .engine = e, .experts = a->experts, .expert_group = group};
        a->victims[i] = (ds4_execution_victim){
            .kind = DS4_RECLAIM_CACHE,
            .cost_reclaim = true,
            .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = bytes},
            .cost = lifecycle_round_trip_cost(reload),
            .context = &a->contexts[i],
            .release = lifecycle_reclaim_experts};
    }
    return DS4_STATUS_OK;
}
#endif

ds4_status ds4_engine_reclaim_close(ds4_engine_reclaim *a) {
    if (!a)
        return DS4_STATUS_OK;
    for (size_t i = 0; i < a->count; i++)
        if (a->contexts[i].released || a->contexts[i].checkpoint)
            return DS4_STATUS_BUSY;
#if !defined(__APPLE__) && !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
    ds4_gpu_qwen4_expert_reclaim_close(a->experts);
#endif
    free(a->directory);
    free(a);
    return DS4_STATUS_OK;
}
const ds4_execution_victim *ds4_engine_reclaim_victims(const ds4_engine_reclaim *a, size_t *count) {
    if (count)
        *count = a ? a->count : 0;
    return a ? a->victims : NULL;
}
const char *ds4_engine_reclaim_checkpoint(const ds4_engine_reclaim *a, size_t index) {
    if (!a || index >= a->count)
        return NULL;
    const lifecycle_reclaim_context *c = &a->contexts[index];
    const ds4_session_checkpoint *p = c->checkpoint;
    if (!p && c->released && c->session)
        p = c->session->parked_checkpoint;
    return ds4_session_checkpoint_path(p);
}
ds4_status ds4_engine_reclaim_create(ds4_engine_reclaim **out, ds4_engine *e,
                                     const char *directory) {
    if (!out)
        return DS4_STATUS_INVALID;
    *out = NULL;
    if (!e || !directory || !directory[0])
        return DS4_STATUS_INVALID;
    DS4_ENGINE_MAINTENANCE_SCOPE(e, DS4_STATUS_BUSY);
    if (!lifecycle_session_supported(e))
        return DS4_STATUS_UNSUPPORTED;
    if (e->weights_evicted)
        return DS4_STATUS_NOT_RESIDENT;
    ds4_engine_reclaim *a = calloc(1, sizeof(*a));
    if (!a)
        return DS4_STATUS_NOMEM;
    a->directory = strdup(directory);
    if (!a->directory) {
        free(a);
        return DS4_STATUS_NOMEM;
    }
    for (ds4_session *s = e->sessions; s; s = s->engine_next) {
        if (s->lifecycle_parked)
            continue;
        if (a->count >= DS4_EXECUTOR_MAX_VICTIMS - 1) {
            ds4_engine_reclaim_close(a);
            return DS4_STATUS_UNSUPPORTED;
        }
        size_t i = a->count++;
        a->contexts[i] =
            (lifecycle_reclaim_context){.engine = e, .session = s, .directory = a->directory};
        ds4_session_memory memory;
        if (ds4_session_memory_query(s, &memory) || !memory.capacity_known ||
            (s->checkpoint_valid && !memory.payload_known)) {
            ds4_engine_reclaim_close(a);
            return DS4_STATUS_NOT_READY;
        }
        a->victims[i] = (ds4_execution_victim){
            .kind = DS4_RECLAIM_SESSION,
            .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = memory.device_capacity},
            .checkpoint.bytes = {[DS4_MEMORY_CHECKPOINT] =
                                     memory.payload_known
                                         ? memory.payload + DS4_CHECKPOINT_HEADER_BYTES
                                         : 0,
                                 [DS4_MEMORY_HOST] = DS4_SESSION_IO_CHUNK},
            .cost = lifecycle_round_trip_cost(memory.payload),
            .context = &a->contexts[i],
            .quiesce = lifecycle_reclaim_quiesce,
            .save = lifecycle_reclaim_save,
            .release = lifecycle_reclaim_release,
            .restore = lifecycle_reclaim_restore,
            .discard = lifecycle_reclaim_discard};
    }
#if !defined(__APPLE__) && !defined(DS4_NO_GPU) && !defined(DS4_ROCM_BUILD)
    ds4_status status = lifecycle_add_expert_victims(a, e);
    if (status) {
        ds4_engine_reclaim_close(a);
        return status;
    }
#endif
    if (!lifecycle_weight_reclaim_supported(e)) {
        *out = a;
        return DS4_STATUS_OK;
    }
    size_t i = a->count++;
    a->contexts[i] = (lifecycle_reclaim_context){.engine = e, .directory = a->directory};
    ds4_resource_totals weights;
    ds4_resources_totals(ds4_engine_resources(e), DS4_RESOURCE_OWNER_LEGACY_WEIGHTS, &weights);
    a->victims[i] = (ds4_execution_victim){
        .kind = DS4_RECLAIM_WEIGHTS,
        .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = weights.allocated[DS4_MEMORY_DEVICE],
                            [DS4_MEMORY_PINNED] = weights.allocated[DS4_MEMORY_PINNED],
                            [DS4_MEMORY_RESIDENT] = weights.allocated[DS4_MEMORY_RESIDENT]},
        .cost = weights.allocated[DS4_MEMORY_DEVICE] + weights.allocated[DS4_MEMORY_RESIDENT],
        .context = &a->contexts[i],
        .quiesce = lifecycle_reclaim_quiesce,
        .release = lifecycle_reclaim_release,
        .restore = lifecycle_reclaim_restore};
    uint64_t staging =
#ifdef __APPLE__
        0;
#else
        UINT64_C(256) * 1024u * 1024u;
#endif
    if (weights.allocated[DS4_MEMORY_PINNED] < staging)
        a->victims[i].restore_extra.bytes[DS4_MEMORY_PINNED] =
            staging - weights.allocated[DS4_MEMORY_PINNED];
    *out = a;
    return DS4_STATUS_OK;
}
