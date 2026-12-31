/* Standalone read-only diagnostic, compile in place of ds4.o and ds4_cli.o.
 * Include the pinned runtime to inspect the private cursor and tensors. */
#include "ds4.c"

#define REQUIRE(cond) do { if (!(cond)) { \
    fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #cond, error); exit(1); \
} } while (0)
static char error[512];

static void sync_text(ds4_engine *e, ds4_session *s, const char *text) {
    ds4_tokens prompt = {0};
    ds4_chat_begin(e, &prompt);
    ds4_chat_append_message(e, &prompt, "user", text);
    ds4_chat_append_assistant_prefix(e, &prompt, DS4_THINK_NONE);
    REQUIRE(ds4_session_sync(s, &prompt, error, sizeof(error)) == 0);
    ds4_tokens_free(&prompt);
}

static void generate(ds4_engine *e, ds4_session *s, int *out, int count, bool speculative,
                     int *drafts, float *first_hidden) {
    uint64_t rng = 919279;
    for (int i = 0; i < count;) {
        int first = ds4_session_sample(s, .85f, 20, .95f, .01f, &rng);
        if (!speculative) {
            REQUIRE(ds4_session_eval(s, first, error, sizeof(error)) == 0);
            out[i++] = first;
            continue;
        }
        int pair[2];
        int n = ds4_session_eval_speculative(s, first, count-i, ds4_token_eos(e),
            .85f, 20, .95f, .01f, &rng, pair, 2, error, sizeof(error));
        REQUIRE(n > 0 && n <= 2 && i+n <= count);
        if (drafts && s->glm_mtp_have) {
            drafts[i+n-1] = s->glm_mtp_draft;
            if (i == 0) {
                REQUIRE(n == 1 && s->qwen4_graph.mtp_last_rows == 1);
                REQUIRE(ds4_gpu_tensor_read(s->qwen4_graph.mtp_R, 0, first_hidden,
                        DS4_N_EMBD*DS4_N_HC*sizeof(float)));
            }
        }
        memcpy(out+i, pair, n*sizeof(int));
        i += n;
    }
}

int main(void) {
    ds4_engine_options opt = {.model_path = getenv("DS4_TEST_MODEL"),
        .backend = DS4_BACKEND_CUDA, .qwen4_35b_mtp_experimental = true};
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    REQUIRE(opt.model_path && ds4_engine_open(&e, &opt) == 0);
    REQUIRE(ds4_session_create(&s, e, 512) == 0);
    ds4_qwen4_gpu_graph *g = &s->qwen4_graph;
    REQUIRE(g->mtp_R && ds4_qwen4_layer_is_nextn(DS4_N_LAYER-1));
    const char *next = "Scrivi una funzione Python che unisca due liste ordinate senza duplicati. Includi un esempio dettagliato e commenta ogni riga del codice.";
    const char *previous[] = {"Count upwards.", "Count upwards.", "List animals.", "List animals."};
    enum { rows=28, length=24, prime=40, passes=4 };
    int target[length], generated[prime];
    sync_text(e,s,next);
    generate(e,s,target,length,false,NULL,NULL);
    int drafts[passes][length];
    size_t hidden_bytes = DS4_N_EMBD*DS4_N_HC*sizeof(float);
    float *first_hidden[passes];
    for (int p=0; p<passes; ++p) first_hidden[p] = xmalloc(hidden_bytes);
    for (int p=0; p<passes; ++p)
        for (int j=0; j<length; ++j) drafts[p][j] = -1;
    for (unsigned pass=0; pass<passes; ++pass) {
        sync_text(e,s,previous[pass]);
        unsigned start = g->pos;
        generate(e,s,generated,prime,true,NULL,NULL);
        unsigned end = g->mtp_pos;
        REQUIRE(start == 15 && end >= start+rows);
        const uint32_t il = DS4_N_LAYER-1;
        const size_t kv = DS4_N_HEAD_KV * DS4_N_HEAD_DIM * 2u;
        const size_t sizes[] = {kv,kv,DS4_N_INDEXER_HEAD_DIM*sizeof(float)};
        const char *names[] = {"K","V","IK"};
        unsigned char *before[3], *after[3];
        for (int step=0; step<2; ++step) {
            if (step) {
                sync_text(e,s,next);
                REQUIRE(g->pos == start+rows);
                printf("pass=%u previous_start=%u old_mtp_pos=%u new_pos=%u new_mtp_pos=%u\n",
                       pass,start,end,g->pos,g->mtp_pos);
            }
            ds4_gpu_tensor *cache[] = {g->layer_k_cache[il], g->layer_v_cache[il], g->layer_ik_cache[il]};
            for (int i=0; i<3; ++i) {
                size_t bytes = rows*sizes[i];
                unsigned char *data = xmalloc(bytes);
                REQUIRE(ds4_gpu_tensor_read(cache[i], start*sizes[i], data, bytes));
                if (!step) before[i] = data;
                else after[i] = data;
            }
        }
        for (int i=0; i<3; ++i) {
            unsigned nonzero=0, identical=0;
            for (int r=0; r<rows; ++r) {
                size_t offset = r*sizes[i];
                size_t b=0;
                while (b<sizes[i] && !before[i][offset+b]) b++;
                nonzero += b != sizes[i];
                identical += !memcmp(before[i]+offset, after[i]+offset, sizes[i]);
            }
            printf("%s bytes=%zu previous_nonzero=%u/%d unchanged=%u/%d\n",
                   names[i],sizes[i]*rows,nonzero,rows,identical,rows);
            free(before[i]);
            free(after[i]);
        }
        generate(e,s,generated,length,true,drafts[pass],first_hidden[pass]);
        REQUIRE(!memcmp(generated,target,sizeof(target)));
        printf("target_match=%d/%d\n",length,length);
    }
    for (int p=0; p<passes; ++p) {
        REQUIRE(drafts[p][0]>=0);
        for (int q=p+1; q<passes; ++q) {
            int common=0, changed=0;
            for (int i=0; i<length; ++i) {
                if (drafts[p][i]<0 || drafts[q][i]<0) continue;
                common++;
                changed += drafts[p][i] != drafts[q][i];
            }
            printf("passes=%d,%d first_hidden_bytes=%zu identical=%d first_drafts=%d,%d changed_drafts=%d/%d\n",
                   p,q,hidden_bytes,!memcmp(first_hidden[p],first_hidden[q],hidden_bytes),
                   drafts[p][0],drafts[q][0],changed,common);
        }
        free(first_hidden[p]);
    }
    ds4_session_free(s);
    ds4_engine_close(e);
}
