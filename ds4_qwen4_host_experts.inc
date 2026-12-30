/* CPU placement of the BF16 experts of the Qwen4-35B drafter. Included by
 * ds4.c after the graph helpers; ds4_layer_weights owns the copied planes. */
typedef struct {
    const uint16_t *weights;
    const int32_t *selected;
    const float *x;
    float *mid, *part;
    uint32_t T;
    bool down;
} qwen4_host_moe_job;

/* Work items are output rows of one (token, slot) pair. */
static void qwen4_host_moe_rows(void *opaque, uint64_t row0, uint64_t row1) {
    const qwen4_host_moe_job *job = opaque;
    const uint32_t E = DS4_N_EMBD, F = DS4_N_FF_EXP, NE = DS4_N_EXPERT;
    const uint32_t used = DS4_N_EXPERT_USED, slots = used + 1u, rows = job->down ? E : F;
    const uint64_t expert = (uint64_t)E * F, plane = expert * (NE + 1u);
    for (uint64_t r = row0; r < row1; r++) {
        const uint64_t pair = r / rows;
        const uint32_t row = (uint32_t)(r % rows), t = (uint32_t)(pair / slots), slot = (uint32_t)(pair % slots);
        const uint64_t e = slot == used ? NE : (uint32_t)job->selected[(uint64_t)t * used + slot];
        const uint16_t *gate = job->weights + e * expert;
        if (job->down) {
            ds4_qwen4_cpu_bf16_dot(gate + 2u * plane + (uint64_t)row * F, NULL,
                                   job->mid + pair * F, F, job->part + pair * E + row, NULL);
        } else {
            float a, b;
            ds4_qwen4_cpu_bf16_dot(gate + (uint64_t)row * E, gate + plane + (uint64_t)row * E,
                                   job->x + (uint64_t)t * E, E, &a, &b);
            job->mid[pair * F + row] = ds4_qwen4_cpu_silu_run(a) * b;
        }
    }
}

/* The drafter only proposes tokens; the target verifies each one. Running its
 * experts here leaves their VRAM to the experts of the target. */
static bool qwen4_graph_host_moe(ds4_qwen4_gpu_graph *g, const ds4_layer_weights *l, uint32_t T) {
    const uint32_t E = DS4_N_EMBD, F = DS4_N_FF_EXP, used = DS4_N_EXPERT_USED, slots = used + 1u;
    const uint64_t pairs = (uint64_t)T * slots, n_sel = (uint64_t)T * used, n_x = (uint64_t)T * E;
    float *buffer = malloc((n_x + pairs * (F + (uint64_t)E)) * sizeof(float) + n_sel * sizeof(int32_t));
    if (!buffer) return false;
    int32_t *selected = (int32_t *)(buffer + n_x + pairs * (F + (uint64_t)E));
    qwen4_host_moe_job job = {l->host_experts, selected, buffer, buffer + n_x,
                              buffer + n_x + pairs * F, T, false};
    bool ok = ds4_gpu_tensor_read(g->selected, 0, selected, n_sel * sizeof(int32_t)) &&
              ds4_gpu_tensor_read(g->mixed, 0, buffer, n_x * sizeof(float));
    for (uint64_t i = 0; ok && i < n_sel; i++)
        ok = selected[i] >= 0 && (uint32_t)selected[i] < DS4_N_EXPERT;
    if (ok) {
        ds4_parallel_for(pairs * F, qwen4_host_moe_rows, &job);
        job.down = true;
        ds4_parallel_for(pairs * E, qwen4_host_moe_rows, &job);
        ok = ds4_gpu_tensor_write(g->part, 0, job.part, pairs * E * sizeof(float)) &&
             ds4_gpu_qwen4_moe_reduce_tensor(g->blk, g->part, g->weights, g->sh_gate_logit, NULL,
                 g->R, g->inj, T, used, slots, E, DS4_N_HC);
    }
    free(buffer);
    return ok;
}

typedef struct { uint8_t *dst; const uint8_t *src; uint64_t bytes; } qwen4_host_copy;
enum { QWEN4_HOST_COPY_CHUNK = 1u << 20 };

static void qwen4_host_copy_rows(void *opaque, uint64_t row0, uint64_t row1) {
    const qwen4_host_copy *copy = opaque;
    const uint64_t begin = row0 * QWEN4_HOST_COPY_CHUNK;
    uint64_t end = row1 * QWEN4_HOST_COPY_CHUNK;
    if (end > copy->bytes) end = copy->bytes;
    if (begin < end) memcpy(copy->dst + begin, copy->src + begin, end - begin);
}

/* Failure is not an error: the drafter then uses the GPU expert cache. */
static bool qwen4_host_experts_load(const ds4_model *m, ds4_layer_weights *l) {
    const ds4_tensor *routed[] = {l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps};
    const ds4_tensor *shared[] = {l->ffn_gate_shexp, l->ffn_up_shexp, l->ffn_down_shexp};
    const uint64_t expert = (uint64_t)DS4_N_EMBD * DS4_N_FF_EXP * sizeof(uint16_t);
    const uint64_t plane = expert * (DS4_N_EXPERT + 1u);
    for (unsigned i = 0; i < 3u; i++)
        if (!routed[i] || !shared[i] || routed[i]->type != DS4_TENSOR_BF16 ||
            shared[i]->type != DS4_TENSOR_BF16 || routed[i]->bytes != expert * DS4_N_EXPERT ||
            shared[i]->bytes != expert) return false;
    uint64_t available = 0;
    if (!ds4_linux_nonmovable_memory(&available) || available < 3u * plane + (UINT64_C(8) << 30)) return false;
    const double started = now_sec();
    void *storage = NULL;
    if (posix_memalign(&storage, 2u << 20, 3u * plane)) return false;
    (void)madvise(storage, 3u * plane, MADV_HUGEPAGE);
    uint8_t *dst = storage;
    for (unsigned i = 0; i < 3u; i++) {
        const uint8_t *src = (const uint8_t *)m->map;
        qwen4_host_copy copy = {dst + i * plane, src + routed[i]->abs_offset, routed[i]->bytes};
        ds4_parallel_for_min_rows((copy.bytes + QWEN4_HOST_COPY_CHUNK - 1u) / QWEN4_HOST_COPY_CHUNK,
                                  qwen4_host_copy_rows, &copy, 1);
        memcpy(dst + i * plane + routed[i]->bytes, src + shared[i]->abs_offset, expert);
    }
    l->host_experts = storage;
    fprintf(stderr, "ds4: Qwen NextN experts hosted on the CPU, %.2f GiB RAM, %.1f ms startup\n",
            3.0 * plane / 1073741824.0, (now_sec() - started) * 1000.0);
    return true;
}
