/* Offline teacher-forced training capture. Each input record is
 * u32 prompt_bytes, answer_bytes, max_origins, then UTF-8 prompt and answer.
 * Only real answer routes and recursively generated draft features are saved. */
static int qwen4_collect_bulk(ds4_engine *e, const char *path) {
    enum { R = QWEN4_MEP4_ROUTE, E = QWEN4_MEP4_DIM, MAX_ROWS = 1064 };
    const char *out = getenv("DS4_QWEN4_MEP_OUT");
    const char *cap = getenv("DS4_QWEN4_MEP_CHUNK");
    const uint32_t chunk = cap ? (uint32_t)atoi(cap) : 512;
    if (!out || !*out || chunk < 1 || chunk > 2048 || e->backend != DS4_BACKEND_CUDA ||
        !ds4_model_is_qwen4_35b() || DS4_N_EMBD != E || DS4_N_EXPERT_USED != 8 ||
        DS4_N_EXPERT != 256 || DS4_N_LAYER != 41 || DS4_N_NEXTN_PREDICT != 1) return 1;
    FILE *in = fopen(path, "rb");
    FILE *fp = in ? fopen(out, "wb") : NULL;
    if (!fp) { if (in) fclose(in); return 1; }
    ds4_qwen4_gpu_graph *g = xcalloc(1,sizeof(*g));
    ds4_gpu_tensor *routes = ds4_gpu_tensor_alloc(chunk*R*sizeof(int32_t));
    ds4_gpu_tensor *weights = ds4_gpu_tensor_alloc(chunk*R*sizeof(float));
    ds4_gpu_tensor *feature = ds4_gpu_tensor_alloc(E*sizeof(float));
    bool ok = routes && weights && feature &&
        qwen4_graph_alloc(g,&e->model,&e->weights,4096,chunk,false,true,NULL,NULL,NULL,0,true) &&
        fwrite("DS4BULK1",1,8,fp)==8;
    int32_t *ids = xmalloc(chunk*R*sizeof(int32_t));
    float *scores = xmalloc(chunk*R*sizeof(float));
    uint8_t *selected = xmalloc(MAX_ROWS*R);
    uint16_t *packed = xmalloc(MAX_ROWS*R*sizeof(uint16_t));
    uint16_t *hidden = xmalloc(MAX_ROWS*4*E*sizeof(uint16_t));
    int32_t *draft = xmalloc(MAX_ROWS*4*sizeof(int32_t));
    unsigned long long total = 0;
    uint32_t seq = 0;
    double trunk = 0., mtp = 0., start = now_sec();
    while (ok) {
        uint32_t head[3];
        size_t got = fread(head,1,sizeof(head),in);
        if (!got && feof(in)) break;
        if (got!=sizeof(head) || !head[0] || !head[1] || head[0]>65536 ||
            head[1]>65536 || !head[2] || head[2]>1024) { ok=false; break; }
        char *user = xmalloc(head[0]+1), *answer = xmalloc(head[1]+1);
        ok = fread(user,1,head[0],in)==head[0] && fread(answer,1,head[1],in)==head[1];
        user[head[0]] = answer[head[1]] = 0;
        ds4_tokens tokens = {0};
        if (ok) {
            ds4_chat_begin(e,&tokens);
            ds4_chat_append_message(e,&tokens,"user",user);
            ds4_chat_append_assistant_prefix(e,&tokens,DS4_THINK_NONE);
        }
        const uint32_t prefix = tokens.len;
        if (ok) ds4_tokenize_text(e,answer,&tokens);
        free(user); free(answer);
        uint32_t n = tokens.len-prefix;
        if (n > head[2]+40) n = head[2]+40;
        if (n<=40 || prefix+n>4096) n = 0;
        const uint32_t origins = n ? n-40 : 0;
        if (n) qwen4_graph_reset(g);
        for (uint32_t p=0, t; ok && n && p<prefix+n; p+=t) {
            t = prefix+n-p;
            if (t>chunk) t=chunk;
            const double a = now_sec();
            g->mep_routes=routes;
            g->mep_route_weights=weights;
            ok=qwen4_graph_forward_prefill_tokens(g,&e->model,&e->weights,tokens.v+p,t,NULL,false);
            g->mep_routes=g->mep_route_weights=NULL;
            if (ok && p+t>prefix) {
                ok=ds4_gpu_tensor_read(routes,0,ids,t*R*sizeof(int32_t)) &&
                   ds4_gpu_tensor_read(weights,0,scores,t*R*sizeof(float));
                /* Capture is layer-major on GPU, token-major on disk. */
                for (uint32_t j=0;ok && j<t;j++) {
                    if (p+j<prefix) continue;
                    for (uint32_t l=0;ok && l<40;l++) {
                        const size_t src=(l*t+j)*8, dst=(p+j-prefix)*R+l*8;
                        ok=qwen4_mep_pack_half(packed+dst,scores+src,8,NULL);
                        for (unsigned k=0;k<8;k++) {
                            int id=ids[src+k];
                            if (id<0 || id>=256) ok=false;
                            selected[dst+k]=(uint8_t)id;
                        }
                    }
                }
            }
            trunk+=now_sec()-a;
            const double b=now_sec();
            for (uint32_t j=0;ok && j<t && p+j<prefix+origins;) {
                const uint32_t pos=p+j;
                if (pos<prefix) {
                    uint32_t m=prefix-pos;
                    if (m>3) m=3;
                    if (m>t-j) m=t-j;
                    ok=qwen4_graph_mtp_steps(g,&e->model,&e->weights,j,tokens.v+pos+1,m,pos,false,NULL,NULL);
                    j+=m;
                    if (ok && (p+j==prefix || j==t)) ok=ds4_gpu_end_commands()!=0;
                    continue;
                }
                const uint32_t i=pos-prefix;
                int next=tokens.v[pos+1];
                for (uint32_t k=0;ok && k<4;k++) {
                    const size_t slot=4*i+k;
                    if (k && next==e->vocab.eos_id) {
                        draft[slot]=-1;
                        memset(hidden+slot*E,0,E*sizeof(uint16_t));
                        continue;
                    }
                    int proposal=-1;
                    float values[E];
                    g->mep_feature=feature;
                    ok=k ? qwen4_graph_mtp_chain_step(g,&e->model,&e->weights,next,pos+k,&proposal)
                         : qwen4_graph_mtp_step(g,&e->model,&e->weights,j,next,pos,true,NULL,&proposal);
                    g->mep_feature=NULL;
                    ok=ok && ds4_gpu_tensor_read(feature,0,values,sizeof(values)) &&
                        qwen4_mep_pack_half(hidden+slot*E,values,E,NULL);
                    next=draft[slot]=proposal;
                }
                /* Subsequent positions overwrite speculative KV rows causally. */
                g->mtp_pos=pos+1;
                g->mtp_last_rows=1;
                j++;
            }
            mtp+=now_sec()-b;
        }
        ok=ok && fwrite(&n,4,1,fp)==1 && fwrite(tokens.v+prefix,4,n,fp)==n &&
           fwrite(selected,R,n,fp)==n && fwrite(packed,R*2,n,fp)==n &&
           fwrite(draft,4*4,origins,fp)==origins && fwrite(hidden,4*E*2,origins,fp)==origins &&
           fflush(fp)==0;
        ds4_tokens_free(&tokens);
        total+=origins;
        fprintf(stderr,"MEP5 seq=%u origins=%llu trunk=%.3f mtp=%.3f sec=%.3f ok=%d\n",
                ++seq,total,trunk,mtp,now_sec()-start,ok);
    }
    free(ids); free(scores); free(selected); free(packed); free(hidden); free(draft);
    ds4_gpu_tensor_free(routes); ds4_gpu_tensor_free(weights); ds4_gpu_tensor_free(feature);
    qwen4_graph_free(g); free(g);
    if (fclose(fp)) ok=false;
    fclose(in);
    return ok ? 0 : 1;
}
