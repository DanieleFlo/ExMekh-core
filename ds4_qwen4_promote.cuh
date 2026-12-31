/* Background expert promotion behind the CPU miss path. Included inside
 * qwen4_cuda after the cache state and before the cache readers.
 *
 * A job exchanges one complete RAM triplet with one resident triplet:
 *   STAGING  worker copies the incoming RAM triplet to pinned memory
 *   COPYING  victim D2H, then incoming H2D, on the copy stream
 *   STORING  worker copies the victim into the RAM slots of the incoming one
 * The inference thread owns all metadata and never waits for a copy, unless
 * another reader needs RAM bytes which are still in flight. */
struct promotion_job {
    enum { FREE, STAGING, COPYING, STORING } state;
    unsigned layer, in, out;
    bool ahead;
    uint64_t in_off[3], out_off[3], bytes[3];
    size_t slots[3];
    char *pinned[2]; /* incoming, outgoing */
    const char *source[3];
    char *store[3]; /* NULL when the victim already had a RAM copy */
    cudaEvent_t copied;
    ds4_read_task task;

    /* Pinned buffers hold the three matrices back to back. */
    uint64_t pinned_offset(unsigned w) const {
        uint64_t at = 0;
        for (unsigned i = 0; i < w; ++i) at += bytes[i];
        return at;
    }
    bool has_store() const { return store[0] || store[1] || store[2]; }
    /* The forecast is stale if either side moved while the job was staging. */
    bool still_valid() const {
        for (unsigned w = 0; w < 3; ++w) {
            if (!ram_slot_by_offset.count(in_off[w]) || expert_slot_by_offset.count(in_off[w]) ||
                slots[w] >= expert_slots.size()) return false;
            const auto &victim = expert_slots[slots[w]];
            if (victim.offset != out_off[w] || victim.pinned_epoch == expert_epoch) return false;
        }
        return true;
    }
};
static const unsigned PROMOTION_JOBS = 16, PROMOTION_WORKERS = 2;
static const unsigned PROMOTION_ALL_LAYERS = UINT_MAX;
static promotion_job promotion_jobs[PROMOTION_JOBS];
static promotion_job *promotion_active; /* the job expert_cache_get is serving */
static ds4_read_queue promotion_queue;
static uint64_t promotion_job_bytes, promotion_cancelled, promotion_exchanged;
static unsigned promotion_busy;
/* At most one sample in flight. Query from the inference thread, never
 * synchronize to price a miss. Include demotions on the same stream. */
static struct {
    cudaEvent_t start, stop;
    uint64_t bytes;
    double seconds_per_byte, recent[3];
    unsigned samples;
} promotion_link;

static int promotion_measure(void) {
    auto &link = promotion_link;
    if (!link.bytes) return 1;
    const cudaError_t status = cudaEventQuery(link.stop);
    if (status == cudaErrorNotReady) return 1;
    float ms = 0;
    if (!cuda_ok(status, "Qwen promotion timer") ||
        !cuda_ok(cudaEventElapsedTime(&ms, link.start, link.stop), "Qwen promotion duration")) return 0;
    if (ms > 0) {
        const double value = ms * 0.001 / link.bytes;
        link.seconds_per_byte = q4_link_price(link.recent, link.samples, value);
        if (ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE_TRACE", 0))
            fprintf(stderr, "ds4: Qwen copy sample bytes=%llu ms=%.6f\n",
                    (unsigned long long)link.bytes, ms);
        ++link.samples;
    }
    link.bytes = 0;
    return 1;
}
static bool promotion_unread[DS4_QWEN4_REUSE_LAYERS][DS4_QWEN4_REUSE_EXPERTS];
static uint64_t promotion_used;
/* A promoted slot is published at once, so the first later reader on the
 * decode stream has to wait for the copies of that layer. */
static struct { cudaEvent_t ready; bool pending; } promotion_copies[DS4_QWEN4_REUSE_LAYERS];

static int expert_cache_get(const void *map, uint64_t off, uint64_t bytes,
                            cudaStream_t stream, const char **ptr, size_t reuse_victim);

static void promotion_run(void *, unsigned, void *payload) {
    promotion_job &job = *(promotion_job *)payload;
    for (unsigned w = 0; w < 3; ++w) {
        const uint64_t at = job.pinned_offset(w);
        if (job.state == promotion_job::STAGING) memcpy(job.pinned[0] + at, job.source[w], job.bytes[w]);
        else if (job.store[w]) memcpy(job.store[w], job.pinned[1] + at, job.bytes[w]);
    }
}

static void promotion_free(promotion_job &job) {
    job.state = promotion_job::FREE;
    promotion_busy--;
}

/* ---- ordering against other readers ---- */

static void promotion_wait(unsigned layer) {
    for (unsigned l = 0; l < DS4_QWEN4_REUSE_LAYERS; ++l) {
        auto &copy = promotion_copies[l];
        if (!copy.pending || (layer != PROMOTION_ALL_LAYERS && l != layer)) continue;
        if (!cuda_ok(cudaStreamWaitEvent(cuda_decode_stream(), copy.ready, 0), "Qwen promotion dependency"))
            (void)cudaEventSynchronize(copy.ready);
        copy.pending = false;
    }
}

static int promotion_record(unsigned layer, cudaStream_t copy) {
    auto &entry = promotion_copies[layer];
    if (!entry.ready && !cuda_ok(cudaEventCreateWithFlags(&entry.ready, cudaEventDisableTiming), "Qwen promotion event")) return 0;
    entry.pending = cuda_ok(cudaEventRecord(entry.ready, copy), "Qwen promotion queued");
    return entry.pending;
}

/* Finish the RAM side of a job. The staged incoming copy stays usable. */
static int promotion_settle(promotion_job &job) {
    if (job.state == promotion_job::STAGING) ds4_read_queue_wait(&promotion_queue, &job.task);
    if (job.state == promotion_job::COPYING) {
        if (!cuda_ok(cudaEventSynchronize(job.copied), "Qwen promotion settled")) return 0;
        job.state = promotion_job::STORING;
        promotion_run(NULL, 0, &job);
        promotion_free(job);
    } else if (job.state == promotion_job::STORING) {
        ds4_read_queue_wait(&promotion_queue, &job.task);
        promotion_free(job);
    }
    return 1;
}

/* RAM slots are about to change owner. */
static int promotion_settle_all(void) {
    if (!promotion_busy) return 1;
    int ok = 1;
    for (auto &job : promotion_jobs) ok = promotion_settle(job) && ok;
    return ok;
}

/* A RAM reader may ask for a victim before its bytes arrive. */
static int promotion_source_ready(uint64_t off) {
    if (!promotion_busy) return 1;
    for (auto &job : promotion_jobs)
        if (job.state == promotion_job::COPYING || job.state == promotion_job::STORING)
            for (unsigned w = 0; w < 3; w++)
                if (job.store[w] && job.out_off[w] == off) return promotion_settle(job);
    return 1;
}

static bool promotion_involves(unsigned layer, unsigned expert) {
    if (promotion_busy) for (const auto &job : promotion_jobs)
        if (job.state != promotion_job::FREE && job.layer == layer && (job.in == expert || job.out == expert)) return true;
    return false;
}

/* ---- transfers of the active job, called back by expert_cache_get ---- */

static int promotion_upload(uint64_t off, uint64_t bytes, char *dst, cudaStream_t stream) {
    const promotion_job &job = *promotion_active;
    for (unsigned w = 0; w < 3; ++w)
        if (job.in_off[w] == off) {
            transfer_h2d_bytes += bytes;
            return cuda_ok(cudaMemcpyAsync(dst, job.pinned[0] + job.pinned_offset(w), bytes,
                                           cudaMemcpyHostToDevice, stream), "Qwen background promotion");
        }
    return 0;
}

/* The incoming triplet no longer needs its RAM slots, so the victim takes
 * them over in place and the RAM cache never evicts anything else. */
static int promotion_demote(uint64_t off, uint64_t bytes, cudaStream_t stream) {
    promotion_job &job = *promotion_active;
    unsigned w = 0;
    while (w < 3 && job.out_off[w] != off) ++w;
    if (w == 3) return 0;
    const auto source = ram_slot_by_offset.find(job.in_off[w]);
    if (source == ram_slot_by_offset.end()) return 0;
    const size_t index = source->second;
    if (!cuda_ok(cudaMemcpyAsync(job.pinned[1] + job.pinned_offset(w), expert_slots[job.slots[w]].device_ptr, bytes,
                                 cudaMemcpyDeviceToHost, stream), "Qwen background demotion")) return 0;
    transfer_d2h_bytes += bytes;
    expert_demotions++;
    ram_slot_by_offset.erase(source);
    auto &slot = ram_slots[index];
    slot.offset = off; slot.frequency = expert_frequency[off];
    slot.last_used = slot.pinned_epoch = expert_epoch;
    slot.device_ptr = (char *)cuda_align_ptr(ram_raw[index], std::max<uint64_t>(g_model_direct_align, 1));
    ram_bytes[index] = bytes;
    ram_slot_by_offset[off] = index;
    decode_rank_changed(true, index, true);
    job.store[w] = slot.device_ptr;
    return 1;
}

/* ---- job lifecycle ---- */

static void promotion_stop(void) {
    (void)promotion_settle_all();
    ds4_read_queue_stop(&promotion_queue);
    if (promotion_exchanged && ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
        fprintf(stderr, "ds4: Qwen background promotions=%llu cancelled=%llu\n",
            (unsigned long long)promotion_exchanged, (unsigned long long)promotion_cancelled);
    for (auto &job : promotion_jobs) {
        if (job.copied) { (void)cudaEventSynchronize(job.copied); (void)cudaEventDestroy(job.copied); }
        for (char *pinned : job.pinned) if (pinned) (void)cudaFreeHost(pinned);
        job = promotion_job{};
    }
    for (auto &copy : promotion_copies) {
        if (copy.ready) (void)cudaEventDestroy(copy.ready);
        copy.ready = NULL; copy.pending = false;
    }
    if (promotion_link.samples && ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
        fprintf(stderr, "ds4: Qwen measured copies=%u link_GBs=%.4f\n",
                promotion_link.samples, promotion_link.seconds_per_byte > 0 ?
                1e-9 / promotion_link.seconds_per_byte : 0.0);
    if (promotion_link.start) (void)cudaEventDestroy(promotion_link.start);
    if (promotion_link.stop) (void)cudaEventDestroy(promotion_link.stop);
    promotion_link = {};
    promotion_active = NULL; promotion_busy = 0;
    if (promotion_exchanged && ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0))
        fprintf(stderr, "ds4: Qwen background first_hits=%llu\n", (unsigned long long)promotion_used);
    memset(promotion_unread, 0, sizeof(promotion_unread));
    promotion_used = 0;
    promotion_job_bytes = promotion_cancelled = promotion_exchanged = 0;
}

/* The buffers are optional: without them the caller keeps CPU misses. */
static bool promotion_prepare(uint64_t bytes) {
    if (promotion_job_bytes) return bytes <= promotion_job_bytes;
    for (auto &job : promotion_jobs)
        if (cudaMallocHost((void **)&job.pinned[0], bytes) != cudaSuccess ||
            cudaMallocHost((void **)&job.pinned[1], bytes) != cudaSuccess ||
            cudaEventCreateWithFlags(&job.copied, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError(); promotion_stop(); return false;
        }
    if (!ds4_read_queue_start(&promotion_queue, PROMOTION_WORKERS, promotion_run, NULL)) { promotion_stop(); return false; }
    promotion_job_bytes = bytes;
    return true;
}

static bool promotion_start(unsigned layer, unsigned in, unsigned out, const uint64_t base[3],
                            const uint64_t sizes[3], const size_t slots[3], bool ahead) {
    // Spare staging workers may overlap a copy. Do not accumulate a queue
    // of predictions behind the transfer stream when PCIe is saturated.
    if (ahead && promotion_busy >= PROMOTION_WORKERS) return false;
    for (auto &job : promotion_jobs) {
        if (job.state != promotion_job::FREE) continue;
        job.layer = layer; job.in = in; job.out = out;
        for (unsigned w = 0; w < 3; ++w) {
            job.bytes[w] = sizes[w];
            job.in_off[w] = base[w] + in * sizes[w];
            job.out_off[w] = base[w] + out * sizes[w];
            job.slots[w] = slots[w];
            job.source[w] = ram_slots[ram_slot_by_offset.at(job.in_off[w])].device_ptr;
            job.store[w] = NULL;
        }
        job.ahead = ahead;
        job.state = promotion_job::STAGING;
        promotion_busy++;
        if (ds4_read_queue_submit(&promotion_queue, &job.task, &job)) return true;
        promotion_free(job);
        return false;
    }
    return false;
}

/* Queue both transfers and publish the incoming triplet as resident. */
static int promotion_exchange(promotion_job &job, const void *map, cudaStream_t copy) {
    int ok = 1;
    auto &link = promotion_link;
    const bool sample = reuse_cost && !link.bytes;
    if (sample) {
        if (!link.start && !cuda_ok(cudaEventCreate(&link.start), "Qwen link timer start")) return 0;
        if (!link.stop && !cuda_ok(cudaEventCreate(&link.stop), "Qwen link timer end")) return 0;
        if (!cuda_ok(cudaEventRecord(link.start, copy), "Qwen promotion start")) return 0;
    }
    promotion_active = &job;
    for (unsigned w = 0; w < 3 && ok; ++w) {
        const char *ptr = NULL;
        ok = expert_cache_get(map, job.in_off[w], job.bytes[w], copy, &ptr, job.slots[w]) && ptr;
        stable_offsets.erase(job.out_off[w]);
        stable_offsets[job.in_off[w]] = true;
    }
    promotion_active = NULL;
    if (!ok || !cuda_ok(cudaEventRecord(job.copied, copy), "Qwen background promotion queued")) return 0;
    job.state = promotion_job::COPYING;
    if (sample) {
        if (!cuda_ok(cudaEventRecord(link.stop, copy), "Qwen promotion stop")) return 0;
        for (unsigned w = 0; w < 3; ++w) link.bytes += job.bytes[w] * (job.store[w] ? 2 : 1);
    }
    promotion_unread[job.layer][job.out] = false;
    promotion_unread[job.layer][job.in] = true;
    promotion_exchanged++;
    if (ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE_TRACE", 0)) {
        uint64_t upload = 0, download = 0;
        for (unsigned w = 0; w < 3; ++w) {
            upload += job.bytes[w];
            if (job.store[w]) download += job.bytes[w];
        }
        fprintf(stderr, "ds4: Qwen exchange layer=%u admit=%u victim=%u h2d=%llu d2h=%llu\n",
                job.layer, job.in, job.out, (unsigned long long)upload, (unsigned long long)download);
    }
    return 1;
}

/* Runs after all contributions of a layer. Its resident experts were last
 * read before the router fence, except the ones pinned by this epoch. */
static int promotion_advance(const void *map, unsigned layer, cudaStream_t copy) {
    if (!promotion_busy) return 1;
    bool issued = false;
    bool copying = false;
    if (reuse_ahead) for (const auto &job : promotion_jobs)
        if (job.state == promotion_job::COPYING) copying = true;
    for (auto &job : promotion_jobs) switch (job.state) {
        case promotion_job::FREE: break;
        case promotion_job::STAGING:
            /* A later hybrid router fence retires previous layer reads.
             * Publish on the owner's event before its next reader, even
             * when another layer provided the opportunity to issue. */
            if (job.ahead ? copying : job.layer != layer) break;
            if (!ds4_read_queue_done(&promotion_queue, &job.task)) break;
            if (!job.still_valid()) { promotion_cancelled++; promotion_free(job); break; }
            if (!promotion_exchange(job, map, copy)) return 0;
            if (job.ahead) {
                if (!promotion_record(job.layer, copy)) return 0;
                copying = true;
            } else issued = true;
            break;
        case promotion_job::COPYING: {
            const cudaError_t status = cudaEventQuery(job.copied);
            if (status == cudaErrorNotReady) break;
            if (!cuda_ok(status, "Qwen background promotion state")) return 0;
            if (!job.has_store()) { promotion_free(job); break; }
            job.state = promotion_job::STORING;
            /* A full queue leaves the job for the next call. */
            if (!ds4_read_queue_submit(&promotion_queue, &job.task, &job)) job.state = promotion_job::COPYING;
            break;
        }
        case promotion_job::STORING:
            if (ds4_read_queue_done(&promotion_queue, &job.task)) promotion_free(job);
            break;
    }
    return !issued || promotion_record(layer, copy);
}
