/* Qwen4-35B GDN integration test with real Unsloth Q6 weights and ggml CPU. */
#include "../ds4.c"
#include <assert.h>
#include "ggml.h"
#include "ggml-cpu.h"

enum { E = 2048, HK = 16, HV = 32, D = 128, K = 4, C = (2 * HK + HV) * D };
enum { PREFILL = 40, VERIFY = 3, STATE = HV * D * D, HIST = (K - 1) * C };

static ds4_gpu_tensor *alloc_f32(size_t n) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n * sizeof(float));
    assert(t);
    return t;
}

static void check(const char *label, const ds4_gpu_tensor *t, const float *ref,
                  size_t n, float limit) {
    float *got = xmalloc(n * sizeof(float));
    assert(ds4_gpu_tensor_read(t, 0, got, n * sizeof(float)));
    float max_error = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float err = fabsf(got[i] - ref[i]);
        if (!isfinite(err)) ds4_die("nonfinite GDN output");
        max_error = fmaxf(max_error, err);
    }
    printf("%s: %.8g (limit %.8g)\n", label, max_error, limit);
    free(got);
    assert(max_error <= limit);
}

static void check_state(const char *label, const ds4_gpu_tensor *state, const float *ref) {
    /* The CPU reference uses [head,key,value], unlike the CUDA and ggml scan. */
    float *transpose = xmalloc(STATE * sizeof(float));
    for (size_t h = 0; h < HV; h++) {
        for (size_t v = 0; v < D; v++) {
            for (size_t k = 0; k < D; k++)
                transpose[(h * D + v) * D + k] = ref[(h * D + k) * D + v];
        }
    }
    check(label, state, transpose, STATE, 5e-5f);
    free(transpose);
}

static void check_ggml_scan(const ds4_qwen4_gpu_graph *g) {
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){.mem_size = 12u << 20});
    assert(ctx);
    struct ggml_tensor *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HK, PREFILL);
    struct ggml_tensor *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HK, PREFILL);
    struct ggml_tensor *v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, HV, PREFILL);
    struct ggml_tensor *decay = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, HV, PREFILL);
    struct ggml_tensor *beta = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, HV, PREFILL);
    struct ggml_tensor *state = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, D, HV);
    float *packed = xmalloc(PREFILL * C * sizeof(float));
    assert(ds4_gpu_tensor_read(g->qkv, 0, packed, PREFILL * C * sizeof(float)));
    assert(ds4_gpu_tensor_read(g->ga, 0, decay->data, ggml_nbytes(decay)));
    assert(ds4_gpu_tensor_read(g->gb, 0, beta->data, ggml_nbytes(beta)));
    memset(state->data, 0, ggml_nbytes(state));
    for (size_t t = 0; t < PREFILL; t++) {
        const float *row = packed + t * C;
        float *qr = (float *)q->data + t * HK * D;
        for (size_t i = 0; i < HK * D; i++) qr[i] = row[i] * sqrtf(D);
        memcpy((float *)k->data + t * HK * D, row + HK * D, HK * D * sizeof(float));
        memcpy((float *)v->data + t * HV * D, row + 2 * HK * D, HV * D * sizeof(float));
        for (size_t h = 0; h < HV; h++) {
            float *a = (float *)decay->data + t * HV + h;
            *a = logf(*a);
        }
    }
    free(packed);
    struct ggml_tensor *out = ggml_gated_delta_net_ext(ctx, q, k, v, decay, beta, state,
                                                      NULL, NULL, NULL, NULL, false);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    assert(ggml_graph_compute_with_ctx(ctx, graph, 2) == GGML_STATUS_SUCCESS);
    check("ggml prefill state", g->layer_lin_state[0],
          (const float *)out->data + PREFILL * HV * D, STATE, 5e-5f);
    ggml_free(ctx);
}

static void check_views(const ds4_layer_weights *l) {
    assert(l->lin_qkv_gate && l->lin_beta_alpha);
    assert(l->lin_qkv.abs_offset == l->lin_qkv_gate->abs_offset);
    assert(l->lin_qkv.dim[1] == C && l->lin_gate.dim[1] == HV * D);
    assert(l->lin_gate.abs_offset == l->lin_qkv_gate->abs_offset + C * (E / 32 * 34));
    assert(l->lin_qkv.bytes + l->lin_gate.bytes == l->lin_qkv_gate->bytes);
    assert(l->lin_beta.abs_offset == l->lin_beta_alpha->abs_offset);
    assert(l->lin_beta.dim[1] == HV && l->lin_alpha.dim[1] == HV);
    assert(l->lin_alpha.abs_offset == l->lin_beta_alpha->abs_offset + HV * (E / 32 * 34));
    assert(l->lin_beta.bytes + l->lin_alpha.bytes == l->lin_beta_alpha->bytes);
}

static void run_rows(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_layer_weights *l,
                     const float *x, uint32_t rows) {
    assert(ds4_gpu_tensor_write(g->mixed, 0, x, (uint64_t)rows * E * sizeof(float)));
    assert(ds4_gpu_begin_commands());
    assert(qwen4_graph_linear(g, m, l, 0, rows));
    assert(ds4_gpu_end_commands());
}

static void check_packed_hc(const ds4_model *model, const ds4_layer_weights *layer) {
    enum { ROWS = 16, STREAMS = 4, RANK = 256, WIDTH = STREAMS * E };
    const ds4_tensor *packed = layer->hc_attn_down_inject;
    assert(packed && layer->hc_attn_down.bytes + layer->hc_attn_inject.bytes == packed->bytes);
    assert(layer->hc_attn_inject.abs_offset == packed->abs_offset + layer->hc_attn_down.bytes);

    ds4_qwen4_gpu_graph g = {0};
    g.R = alloc_f32(ROWS * WIDTH);
    g.xn = alloc_f32(ROWS * WIDTH);
    g.lo = alloc_f32(ROWS * RANK);
    g.inj = alloc_f32(ROWS * STREAMS * STREAMS * 8);
    g.mixed = alloc_f32(ROWS * E);
    g.blk = alloc_f32(ROWS * E);
    float *residual = xmalloc(ROWS * WIDTH * sizeof(float));
    float *mixed = xmalloc(ROWS * E * sizeof(float));
    float *block = xmalloc(ROWS * E * sizeof(float));
    for (size_t i = 0; i < ROWS * WIDTH; i++)
        residual[i] = (float)((int)((i * 193u + i / WIDTH * 21u) % 509u) - 254) / 1024.0f;
    for (size_t i = 0; i < ROWS * E; i++)
        block[i] = residual[i] * 0.125f;

    assert(ds4_gpu_tensor_write(g.R, 0, residual, ROWS * WIDTH * sizeof(float)));
    assert(ds4_gpu_tensor_write(g.blk, 0, block, ROWS * E * sizeof(float)));
    assert(ds4_gpu_begin_commands());
    assert(qwen4_graph_hc_mix(&g, model, layer->hc_attn_norm, &layer->hc_attn_down,
                             layer->hc_attn_up, &layer->hc_attn_inject, ROWS));
    assert(ds4_gpu_qwen4_hc_combine_tensor(g.R, g.blk, g.inj, ROWS, E, STREAMS));
    assert(ds4_gpu_end_commands());

    for (size_t row = 0; row < ROWS; row++) {
        float inject[STREAMS];
        qwen4_ref_hc_mix(model, residual + row * WIDTH, layer->hc_attn_norm, &layer->hc_attn_down,
                         layer->hc_attn_up, &layer->hc_attn_inject, mixed + row * E, inject);
        qwen4_ref_hc_combine(residual + row * WIDTH, block + row * E, inject);
    }
    check("packed HC mixed input", g.mixed, mixed, ROWS * E, 5e-5f);
    check("packed HC residual", g.R, residual, ROWS * WIDTH, 5e-5f);
    free(block);
    free(mixed);
    free(residual);
    ds4_gpu_tensor *owned[] = {g.R, g.xn, g.lo, g.inj, g.mixed, g.blk};
    for (size_t i = 0; i < sizeof(owned) / sizeof(*owned); i++) ds4_gpu_tensor_free(owned[i]);
}

int main(int argc, char **argv) {
    if (argc != 2) ds4_die("usage: qwen4_35b_gdn_oracle Q6-SHARD-00001");
    ds4_model m;
    ds4_weights w;
    model_open(&m, argv[1], false, false);
    config_validate_model(&m);
    assert(ds4_model_is_qwen4_35b());
    weights_bind(&w, &m, false, 0, UINT32_MAX, false, false);
    const ds4_layer_weights *l = &w.layer[0];
    check_views(l);

    assert(ds4_gpu_init());
    ds4_gpu_set_quality(true);
    assert(ds4_gpu_set_model_fd_for_map(m.fd, m.map));
    check_packed_hc(&m, l);
    ds4_qwen4_gpu_graph g = {0};
    g.mixed = alloc_f32(PREFILL * E);
    g.qkv = alloc_f32(PREFILL * C);
    g.z = alloc_f32(PREFILL * HV * D);
    g.ga = alloc_f32(PREFILL * HV);
    g.gb = alloc_f32(PREFILL * HV);
    g.lin_o = alloc_f32(PREFILL * HV * D);
    g.blk = alloc_f32(PREFILL * E);
    g.layer_lin_state[0] = alloc_f32(STATE);
    g.layer_lin_hist[0] = alloc_f32(HIST);
    g.snap_lin_state[0] = alloc_f32(STATE);
    g.snap_lin_hist[0] = alloc_f32(HIST);
    g.snap2_lin_state[0] = alloc_f32(STATE);
    g.snap2_lin_hist[0] = alloc_f32(HIST);
    qwen4_ref_state ref = {.lin_state = xcalloc(STATE, sizeof(float)),
                          .lin_hist = xcalloc(HIST, sizeof(float))};
    assert(ds4_gpu_tensor_write(g.layer_lin_state[0], 0, ref.lin_state, STATE * sizeof(float)));
    assert(ds4_gpu_tensor_write(g.layer_lin_hist[0], 0, ref.lin_hist, HIST * sizeof(float)));

    float *x = xmalloc((PREFILL + VERIFY) * E * sizeof(float));
    float *out = xmalloc(PREFILL * E * sizeof(float));
    for (size_t i = 0; i < (PREFILL + VERIFY) * E; i++)
        x[i] = (float)((int)((i * 193u + i / E * 21u) % 509u) - 254) / 4096.0f;
    for (size_t t = 0; t < PREFILL; t++) qwen4_ref_linear(&m, l, 0, &ref, x + t * E, out + t * E);
    run_rows(&g, &m, l, x, PREFILL);
    check("prefill output", g.blk, out, PREFILL * E, 5e-5f);
    check_state("prefill state", g.layer_lin_state[0], ref.lin_state);
    check("prefill history", g.layer_lin_hist[0], ref.lin_hist, HIST, 1e-6f);
    check_ggml_scan(&g);

    const float *verify = x + PREFILL * E;
    g.verify_rows_exact = g.snap_after_first = g.snap_after_second = true;
    run_rows(&g, &m, l, verify, VERIFY);
    qwen4_ref_linear(&m, l, 0, &ref, verify, out);
    check_state("verify row 1 snapshot", g.snap_lin_state[0], ref.lin_state);
    check("verify row 1 history", g.snap_lin_hist[0], ref.lin_hist, HIST, 1e-6f);
    qwen4_ref_linear(&m, l, 0, &ref, verify + E, out + E);
    check_state("verify row 2 snapshot", g.snap2_lin_state[0], ref.lin_state);
    check("verify row 2 history", g.snap2_lin_hist[0], ref.lin_hist, HIST, 1e-6f);
    check("verify accepted outputs", g.blk, out, 2 * E, 5e-5f);

    assert(ds4_gpu_tensor_copy(g.layer_lin_state[0], 0, g.snap2_lin_state[0], 0, STATE * sizeof(float)));
    assert(ds4_gpu_tensor_copy(g.layer_lin_hist[0], 0, g.snap2_lin_hist[0], 0, HIST * sizeof(float)));
    g.verify_rows_exact = g.snap_after_first = g.snap_after_second = false;
    /* Replace the rejected third row by a different continuation. */
    const float *continuation = x + (PREFILL - 1) * E;
    qwen4_ref_linear(&m, l, 0, &ref, continuation, out);
    run_rows(&g, &m, l, continuation, 1);
    check("continuation output", g.blk, out, E, 5e-5f);
    check_state("continuation state", g.layer_lin_state[0], ref.lin_state);
    check("continuation history", g.layer_lin_hist[0], ref.lin_hist, HIST, 1e-6f);

    free(out);
    free(x);
    free(ref.lin_state);
    free(ref.lin_hist);
    ds4_gpu_tensor *owned[] = {g.mixed, g.qkv, g.z, g.ga, g.gb, g.lin_o, g.blk,
                               g.layer_lin_state[0], g.layer_lin_hist[0], g.snap_lin_state[0],
                               g.snap_lin_hist[0], g.snap2_lin_state[0], g.snap2_lin_hist[0]};
    for (size_t i = 0; i < sizeof(owned) / sizeof(*owned); i++) ds4_gpu_tensor_free(owned[i]);
    ds4_gpu_cleanup();
    model_close(&m);
    return 0;
}
