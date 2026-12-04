# Qwen4-35B-A3B · Ottimizzazione inferenza CUDA (M3: T18, T19, T21)

## 1. Audit pre-implementazione e provenienza sorgenti

Prima di modificare kernel, dispatch o scheduling, sono state riesaminate le implementazioni upstream e la ricerca locale del repository:

| Sorgente | Revisione | Percorsi ispezionati | Rilevanza / Assunzioni incompatibili |
| --- | --- | --- | --- |
| **ExMekh (baseline M2)** | `268628d` | `ds4_qwen4_cuda.cuh`, `ds4_qwen4_ring.cuh`, `ds4_qwen4_kv.cuh`, `ds4_cuda.cu`, `ds4.c`, `docs/performance/qwen-flash-prefill-strata-20261008.md`, `docs/diagnostics/qwen4-35b-quantization.md` | Baseline congelata RTX 3090 (`sm_86`, CUDA 12.4.131, PCIe Gen4 ×2). Il modello `UD-Q6_K_XL` ha solo due formati quantizzati pesanti: `Q6_K` (`120` tensori routed = `24,61 GiB`) e `Q8_0` (`432` tensori densi/shared/output/MTP/Engram = `23,85 GiB`), più `24` `BF16` (`0,07 GiB`), `1` `F16` e `335` `F32` (`0,09 GiB`). |
| **Transformers** | `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` | `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (`Qwen4MoeTextGatedDeltaNet`, `Qwen4MoeTextQSAIndexer`, `Qwen4MoeTextAttention`, `Qwen4MoeTextGatedResidual`, `Qwen4MoeTextSparseMoeBlock`) | Contratto matematico: accumulo FP32 per GDN, router softmax FP32, HC `2*sigmoid` e `silu(lo/hc)` prima di `up`, SwiGLU routed + shared expert con gate sigmoid. |
| **llama.cpp / ggml** | `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` (MMQ vendored `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a`) | `ggml/src/ggml-quants.c`, `ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/mmvq.cu`, `src/models/qwen4exp.cpp` | Layout esatto `block_q6_K` (210 B / 256 elementi: `ql[128]`, `qh[64]`, `scales[16]`, `d`) e `block_q5_K` (176 B / 256 elementi). MMQ/MMVQ quantizzano le attivazioni in `Q8_1`/`Q8_K`, introducendo una diversa frontiera di arrotondamento rispetto all'oracle FP32 T06; i kernel vettorizzati FP32 (`value4<14>`, `matrix_reg<14>`, `matrix_half_tile<14>`, `moe_mv` Q6_K/Q8_0) preservano le attivazioni FP32 esatte di DS4. |
| **Strata** | `781d7d55abe30e99eb9394a8601f68536cf99f6c` | `engine/src/prefill/prefill.cpp`, `engine/src/kernels/cuda/native_mmvq.cu`, `engine/src/prefill/moe_fused_iq.cu` | Trasferibili: coupled gate/up/down ring e anticipazione bounded basata su working set (audit Flash `qwen-flash-prefill-strata-20261008.md`: anticipazione indiscriminata su chunk freddo peggiora il primo prefill del −13,6%, mentre hint dal chunk precedente guadagnano +9,9% caldo). Non trasferibili: soglie specifiche Flash (`2560`/`512` esperti `IQ2_XXS`) e doorbell/spin kernel mappati. |

## 2. Profilo baseline congelato (`268628d`, RTX 3090 `sm_86`)

Misure acquisite su `Qwen4-35B-A3B-UD-Q6_K_XL` (`speed-bench/promessi_sposi.txt`, 2 ripetizioni, senza profiler salvo la riga `DS4_QWEN4_TIMING=2`):

### Scomposizione prefill caldo (`T=512`, `pos=0`, 100% hit VRAM, `DS4_QWEN4_TIMING=2`)

| Stadio | Tempo (`ms`) | Quota % | Causa radice identificata |
| --- | ---: | ---: | --- |
| `moe` | **927,9** | **73,8%** | `ds4_qwen4_cuda.cuh:2995` marca `Q6_K` (`14`) e `Q5_K` (`13`) come `fp32_mixed`, bypassando sia `matrix_half_tile` (Tensor Core FP16) sia `matrix_reg` (Tensor Core dual-TF32) e cadendo sul kernel scalare 16×16 `matrix<14>` (`gridDim.z <= 8`, `value<14>` singolo byte per elemento). |
| `gdn` | **149,3** | **11,9%** | `gdn_scan<4,128>` rilegge `q[0..3]` e `k[0..3]` 4× dalla memoria globale (una per riga `r`) con load scalari anziché cache in registri `float4`. |
| `hc_ffn` + `hc_attn` | **70,7 + 68,4 = 139,1** | **11,1%** | `ds4.c:60764` esclude `up->type == DS4_TENSOR_Q8_0` dal percorso GEMM prefill: `hc_mix<8>` rilegge la matrice `hc_up` (`8192×256`) **512 volte** per chunk (90 GB/prefill sprecati). |
| `attn` | 37,8 | 3,0% | QSA denso/sparse su `H=16, Hkv=2, D=256`. |
| `ple` | 3,8 | 0,3% | Engram `pread` + staging pinned già sovrapposti. |
| **Totale** | **1.257,9** | **100%** | **403,31 t/s** caldi (contro potenziale Tensor Core > 1.000 t/s). |

### Baseline throughput (`ds4-bench`, `268628d`)

| Scenario (`268628d`) | Prefill cold (t/s) | Prefill warm (t/s) | Decode warm (t/s) | Note / Anomalie rilevate |
| --- | ---: | ---: | ---: | --- |
| `small_appends` (`16/32/48/64`, 16 gen) | 4,90 / 16,23 / 20,93 / 29,82 | **53,18 / 53,65 / 54,49 / 53,87** | 47,48–49,40 | `T=16..64` caldo lentissimo (18,8 ms/tok) per `matrix<14>` scalare + `hc_mix<8>` per-token. |
| `512 / 1024` (`chunk=256`, 32 gen) | 60,13 / 203,40 | 354,98 / 353,68 | 49,17 / 50,29 | Wall 20,46 s; `ring_groups=0`; 15,37 GiB di `cudaMallocHost` allocati a freddo con `ram_hits=0`. |
| `512 / 1024` (`chunk=1024`, 32 gen) | 71,48 / 236,99 | 405,34 / 400,40 | 50,22 / 49,22 | Wall 15,68 s; `moe_mv<14>` usa `dot<14>` scalare (due passaggi separati su `xt`). |
| `512 / 1024` (`DECODE_GRAPHS=1`) | 70,82 / 234,46 | 404,82 / 405,87 | **46,16 / 46,47** (−7%) | **Bug individuato**: il replay di `island=1` non richiama `decode_async.arm_router`, raddoppiando i readback router (`5.280 → 10.320`). |

## 3. Interventi pianificati e verifica

1. **T19 — Kernel prefill (`value4<14/13>`, `matrix_half_tile<14/13>`, `matrix_reg<14/13>`, HC Q8_0 GEMM, `gdn_scan` vettorizzato)**:
   - Implementazione `value4<14>` (`Q6_K`) e `value4<13>` (`Q5_K`) con decode a 4 elementi contigui (una sola lettura `d`/scale + load coalesced di `ql`/`qh`).
   - Abilitazione `matrix_half_tile<14/13>` (quando `!g_quality_mode`, identico a `Q2_K`/`Q4_K`/`IQ2_XXS`/`MXFP4` su Flash) e `matrix_reg<14/13>` / `matrix_tc<14/13>` (dual-TF32 quasi-FP32 per `--quality` o chiamate dense non-list).
   - Sblocco del percorso GEMM per `hc_up` `Q8_0` su CUDA (`ds4.c:60764`).
   - Ottimizzazione registri `float4` in `gdn_scan`.
   - Verifica su oracle isolato (`tests/test_qwen4_cuda`, `qwen4_mixed_quant_oracle`) e gate live completo (confronto logits full-vocab sia dual-TF32 che FP16-operand).
2. **T19 — Streaming prefill, expert ring, working-set ahead, chunking dinamico e piccoli append**:
   - Bypass dell'allocazione RAM `cudaMallocHost` durante il riempimento iniziale della VRAM (streaming diretto via `ssd_stage_ring` da 16 slot; allocazione RAM pigra solo su demotion/overflow VRAM).
   - Sblocco di `ds4_gpu_qwen4_moe_prefill_ring_tensor` e `ds4_gpu_qwen4_moe_prefill_ahead` anche per policy `recent`/`decay` (mai anticipazione su chunk 0 freddo).
   - Selezione dinamica del chunk prefill in `qwen4_prefill_capacity` (evitando 8192 = ~5,9 GiB scratch su GPU 24 GiB) e valutazione sweep `128..4096` + piccoli append `1..64`.
3. **T18 — Kernel decode, CUDA Graphs e routing GPU-resident**:
   - Dot superblock vettorizzato FP32 per `Q6_K` (`TYPE == 14`) e `Q8_0` (`TYPE == 8`) in `moe_mv` (singolo passaggio fuso su `xt` per gate+up) e `matvec_q6_k` in `matvec_dispatch`, più rimozione dello `switch(shared_type)` interno nel ramo shared expert e abilitazione fusione `hc_combine_norm_tensor` per `Q8_0`.
   - Fix del bug di re-arm router su replay di `DECODE_GRAPHS` island 1, abilitazione e verifica invalidazione su eviction/restore.
   - Tabella GPU-resident `dev_layer_ptrs` per layer 100% residenti in VRAM (riduzione readback router a zero quando tutti gli esperti del layer risiedono in VRAM senza pressione di eviction).
4. **T21 — Streaming e compressione cache QSA**:
   - Misura costo reale per token KV + indexer, profili qualificati 128K/256K con KV streaming + prefix caching/rewind, e valutazione compressione KV Q8/FP8 con oracle isolato + parità live.

*(I risultati A/B misurati e le decisioni KEEP/REJECT saranno aggiunti qui sotto dopo ciascun intervento.)*

## 4. T18 — Ripristino del riarmo router nel replay CUDA

### Confronto prima della modifica

- **ExMekh**, `268628d` con il diff T19 locale, binari congelati in
  `/tmp/ds4-qwen4-t18` con SHA-256 nel file `baseline-sha256.txt`.
  `ds4.c:qwen4_graph_decode_island` replica lo swap HC sul replay
  dell'isola 1 ma salta `ds4_gpu_qwen4_router_topk_tensor`.
  `ds4_qwen4_cuda.cuh:DecodeAsync` aggiorna `router_armed` lato host
  nell'encoder del top-k. La coppia gate/up legge gli ID e li rende
  riutilizzabili dal down soltanto se il router è armato per quel buffer.
  `ds4_cuda.cu:ds4_gpu_decode_graph_begin` restituisce 1 soltanto dopo
  il lancio riuscito. L'audit locale
  `docs/performance/qwen-flash-strata-audit-20261007.md` mostra perché
  verificare replay effettivi e parità contro un riferimento eager
  indipendente. La correzione dei banchi GDN lì descritta riguarda gli
  indirizzi catturati, mentre qui manca un effetto host.
- **Transformers**, `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter,Qwen4MoeTextSparseMoeBlock`.
  Il router calcola il softmax FP32 e seleziona il top-k per token.
  Gli esperti consumano gli stessi indici e punteggi prodotti dal router.
  L'implementazione eager non ha questa cache host e non determina il
  meccanismo CUDA per riutilizzare gli ID.
- **llama.cpp/ggml**, `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `src/models/qwen4exp.cpp` delega a `build_moe_ffn`.
  `ggml/src/ggml-cuda/ggml-cuda.cu:ggml_cuda_graph_check_compability,ggml_cuda_graph_evaluate_and_capture`
  esclude il fallback MUL_MAT_ID con sincronizzazione host e lancia i
  nodi registrati senza rieseguire l'encoder. `tests/test-backend-ops.cpp`
  copre MUL_MAT_ID e fusione, anche righe singole, ma non il riuso della
  selezione fra letture di expert streaming di ExMekh. Conservare il
  confine fra isola registrata e trasferimenti eager è trasferibile.
- **Strata**, `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/qwen35/q36_engine.cu:graph_run,reset_graphs` separa la
  cattura dal lancio e distrugge gli eseguibili quando invalida i banchi.
  `engine/tests/cuda/ink_topk_gpu_test.cu` e
  `engine/tests/cuda/native_moe_gated_test.cu` coprono primitive router
  e MoE in altre geometrie. Il lavoro CPU dentro la lambda non si
  ripete al replay. Il doorbell delle pipeline Strata non ha il
  contratto gate/up e down con cache host di questo runtime.
- **Scelta**. Sul replay riuscito dell'isola 1, riarmare lo stesso
  buffer della selezione tramite la primitiva già usata dall'encoder.
  Conservare il confine e l'aritmetica dei kernel. Ricatturare a ogni
  token eliminerebbe il beneficio del grafo. Ricatturare anche il
  readback richiederebbe modificare il confine di sincronizzazione.
  L'abilitazione predefinita si valuta dopo le prove di prestazioni,
  replay e ripristino.

### Misura prima della modifica

RTX 3090, Q6_K_XL, teacher-forced, contesti 512 e 1024, allocazione 2048,
chunk 1024, 32 token di decode per frontiera, due sweep per processo.
`DS4_CUDA_QWEN4_TIERED_CACHE=1`, `CACHE_STATS=1`,
`DS4_BENCH_TIER_DECODE=1`. I CSV e stderr sono in
`/tmp/ds4-qwen4-t18/baseline-{0,1}.*`. I readback sommano le due
ripetizioni. I tempi per kernel di Nsight non sono disponibili localmente.

| Baseline T19 | Readback | Prefill caldo 512 / append 512 (t/s) | Decode caldo 512 / 1024 (t/s) | Primo token caldo 512 / 1024 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Eager | 5.280 | 1.228,84 / 1.186,46 | 50,94 / 51,14 | 19,344 / 21,126 |
| CUDA Graph | 10.317 | 1.216,43 / 1.185,63 | 43,72 / 46,66 | 22,126 / 21,296 |

### Verifica della correzione

| Variante dopo la ricompilazione | Readback | Prefill caldo 512 / append 512 (t/s) | Decode caldo 512 / 1024 (t/s) | Primo token caldo 512 / 1024 (ms) |
| --- | ---: | ---: | ---: | ---: |
| T19 congelato, eager | 5.280 | 1.298,96 / 1.251,60 | 53,36 / 52,73 | 19,060 / 19,623 |
| T18, eager | 5.280 | 1.288,67 / 1.266,57 | 53,68 / 52,78 | 19,473 / 19,144 |
| T18, grafi, prova 1 | 5.280 | 1.263,98 / 1.254,28 | 45,53 / 55,91 | 18,955 / 18,119 |
| T18, grafi, prova 2 | 5.280 | 1.261,77 / 1.260,71 | 47,00 / 55,55 | 18,505 / 19,103 |

I grafi corretti rimuovono il secondo readback e recuperano throughput
rispetto alla precedente implementazione dei grafi. Il vantaggio rispetto
a eager dipende dalla frontiera: +5,2–5,9% a 1024 e −12,4–15,2% a 512.
Conservare la correzione e mantenere il flag esplicito. I dati misurano il
tempo fino al primo token della sola fase decode, oltre alle due fasi di
throughput. Il benchmark non misura la latenza HTTP end-to-end.
`tests/test_qwen4_cuda` passa con cache a livelli e verifica dei victim.
La prova dei banchi GDN passa con replay effettivi. Il gate congelato
`tests/test_qwen4_35b_live.py --sparse` passa sia sul binario T19 eager
sia sul candidato con grafi, inclusi parità bitwise fra modalità di
storage e ID greedy QSA.

Con cache esperti VRAM 512 MiB e RAM 1 GiB, eager e grafi producono lo
stesso testo e 40 step logprob identici. Il log con grafi conta 80
catture, 2.849 eviction VRAM e 1.640 readback. Questa prova esercita
eviction durante il decode. Il ripristino di un checkpoint server
richiede una prova separata.

## 5. T18/T19 — Proiezioni dense Q8_0 sugli append corti

### Confronto prima della modifica

- **ExMekh**, `268628d` con T19 e riarmo router T18. Il binario di
  confronto è `/tmp/ds4-qwen4-t18/ds4-bench-graph-fix`.
  `ds4_qwen4_cuda.cuh:dense_project,matvec_dispatch,matvec_q8` ha
  GEMV vettoriale fino a 8 righe, dual-TF32 per 9–31 e GEMM da 32.
  Il nuovo profilo con `DS4_QWEN4_TIMING=2` su 16 righe calde misura
  197–204 ms sugli append a pos 16, 32, 48, di cui 130–134 ms nel
  complesso HC-attn, GDN, attenzione e HC-FFN. Sono tempi per stadio,
  senza attribuzione al singolo kernel. Il report locale
  `docs/diagnostics/qwen4-35b-quantization.md` fissa l'oracle sui pesi
  GGUF e dati FP32. Il Flash Strata prefill audit
  `docs/performance/qwen-flash-prefill-strata-20261008.md` studia
  batching e ring degli esperti; quei guadagni non stimano le
  proiezioni dense di questo intervento.
- **Transformers**, `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextGatedResidual,Qwen4MoeTextSparseMoeBlock`.
  La proiezione lineare opera separatamente per token. La sequenza
  RMSNorm, proiezione down, SiLU, proiezione up, sigmoid resta fuori
  dal cambiamento. Transformers non stabilisce il raggruppamento
  della somma di prodotti sui blocchi GGUF Q8_0.
- **llama.cpp/ggml**, `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `ggml/src/ggml-cuda/mmvq.cu:calc_nwarps,mul_mat_vec_q_switch_ncols_dst`,
  `ggml/src/ggml-cuda/ggml-cuda.cu` e
  `tests/test-backend-ops.cpp`. Le specializzazioni per più righe
  riusano i pesi con limiti di forma/banda. La via `vec_dot_q8_0_q8_1`
  quantizza le attivazioni ed è incompatibile con l'oracle FP32 di DS4.
- **Strata**, `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/kernels/cuda/native_mmvq.cu:q8_0_rows1,launch_multi`,
  `engine/src/kernels/q8_gemv_bench.cpp` e
  `engine/tests/cuda/hc_q8_stream_test.cu`. Le soglie sono misurate
  per architettura e caso d'uso. Su CUDA Strata segnala spill per
  9–16 colonne nella sua variante MMVQ e usa Tensor Core INT8 o
  tile da 8 nella via di ripiego. La geometria e gli intermedi Q8_1
  sono diversi. Verificare le risorse della specializzazione FP32
  locale e confrontare il risultato end-to-end.
- **Scelta**. Riutilizzare il GEMV Q8_0 con gruppi fino a 16 token
  e asse Y per il secondo gruppo, mantenendo nello stesso lancio
  le righe 9–31. Limitare il percorso agli input vettorialmente
  allineati. I pesi vengono decodificati come nella variante
  esistente. L'ordine della riduzione differisce dal dual-TF32:
  verificare le tolleranze congelate del test denso prima del
  gate live. Le alternative sono tile da 8, oppure mantenere il
  fallback dual-TF32 se il vantaggio non si conferma.

### Risultato e audit della divergenza

Il test isolato FP64 sui medesimi input supera il limite esistente
per 16, 17 e 31 righe, con errore assoluto massimo 3,80e-7.
`cuobjdump` riporta 76 registri e 0 byte di stack o memoria locale
per `matvec_q8<16>` (risorse statiche, senza misure di occupancy).
Sul modello intero le mediane calde, 8 frontiere su due sweep, sono
82,68 → 176,85 t/s con append da 16 e 147,37 → 249,00 t/s con
append da 31. Il profilo a 16 righe scende a circa 90–92 ms sugli
append caldi. Il gate live congelato passa, ma la verifica sulle
stesse 8 frontiere perf trova un cambio greedy a 31 token. Anche
a 32 token, ottenuti con due append da 16, il massimo assoluto sui
logits è 3,74 e l'RMS 0,7065.

Per questa differenza sono stati riesaminati per la stessa fixture
`dense_project,matvec_q8,matrix_tc` nel candidato locale su
`268628d` e la diagnostica `qwen_router` di `ds4.c`.
Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
`modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter,Qwen4MoeTextExperts`,
conferma che una scelta diversa al confine del top-k cambia
l'insieme dei contributi sommati. Strata
`781d7d55abe30e99eb9394a8601f68536cf99f6c`,
`engine/src/kernels/cuda/native_mmvq.cu:q8_0_rows1,launch_multi`,
mantiene la stessa somma per confrontare tile diversi. L'equivalenza
bitwise dichiarata per quella coppia Q8_1 non si trasferisce al
passaggio DS4 dal dual-TF32 al GEMV. Il tracciamento sui medesimi 31
token mostra una differenza iniziale di 3,10e-6 nel vettore di
attenzione del layer 0. Al layer 11, token indice 18, si osserva il
primo insieme top-8 divergente ricalcolato dai logits del router.
Al layer 39 la differenza massima nel residuo HC medio è 2,09.

Il riferimento CPU separato llama.cpp
`a4e5552dbbb8128d5a3335b7dafba40a45a24eac`, grafo trunk
`src/models/qwen4exp.cpp` e wrapper `llama_decode`, restituisce ID
198 per gli stessi 31 token. DS4 restituisce 22506 con dual-TF32 e
8440 con il candidato. L'RMS contro llama.cpp è rispettivamente
0,8486 e 0,8588. Questi esiti sono coerenti con il gate differenziale
full-vocabulary già aperto in
`docs/diagnostics/qwen4-35b-text-runtime.md`.

**Decisione**. Ritirare il dispatch sperimentale 9–31 dal binario
di lavoro. Conservare il benchmark e le catture dei tre percorsi in
`/tmp/ds4-qwen4-t18`. Un nuovo candidato deve conservare l'ordine
di riduzione qualificato, oppure passare un gate indipendente
sufficientemente ampio da qualificare la nuova aritmetica. La
correzione dei grafi è indipendente da questo esperimento.

## 6. T21 — Profilo iniziale KV/QSA FP16 senza compressione

Il trunk ha 10 layer QSA. Per token e layer, K e V FP16 costano
`2 * 2 * 256 * 2 = 2048` byte. L'indexer ha 512 byte per cella
FP32 e 256 byte FP16 per blocco di quattro celle (64 byte per
token). Totale QSA 26.240 byte/token per il trunk, esclusi GDN,
position ID, margini di allocazione e workspace. NextN aggiunge
un proprio layer solo quando attivo.

RTX 3090 e paginazione FP16, 32.768 righe residenti, chunk 1024.
Ogni prova usa **3.072 token effettivi** e 16 token di decode
teacher forced. La colonna del planner riguarda le allocazioni
per la capacità, senza esercitare ancora l'intero contesto.

| Capacità allocata | KV VRAM dal planner | Prefill cold (t/s) | Decode (t/s) | Primo token decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| 4.096 | 0,10 GiB | 314,21 | 48,63 | 21,974 |
| 131.072 | 1,33 GiB | 280,16 | 45,99 | 22,083 |
| 262.144 | 2,04 GiB | 231,36 | 44,90 | 22,794 |

Per esercitare i page miss si usano 2.052 righe residenti a 4.096
di capacità, prefill 3.072, chunk 256, 24 token teacher forced.
Il dump di tutti i 248.320 logits al prefill e dopo 24 forward
decode è identico byte per byte fra KV residente e paginato.
Il paginato muove 120.741.888 byte KV H2D durante il decode.
In questa configurazione deliberatamente sotto pressione, il
prefill scende da 289,34 a 79,80 t/s, il decode da 50,43 a 31,23
t/s e il primo token decode passa da 22,645 a 33,488 ms.
CSV, dump e stderr in `/tmp/ds4-qwen4-t21`.

### Audit per una prova isolata di compressione

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextQSAIndexer,Qwen4MoeTextAttention`.
  La selezione QSA e il contenuto K/V sono percorsi distinti. La
  frontiera iniziale comprime soltanto K/V dopo RoPE e lascia la
  selezione prefissata per misurare l'errore dei valori.
- llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `src/llama-memory-hybrid-idx.cpp` ammette tipi di cache distinti
  per K e V, con una cache indicizzatrice separata che condivide
  le celle logiche. I suoi blocchi quantizzati e i kernel di score
  non definiscono la rappresentazione FP16 paginata di DS4.
- Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/qwen35/q36_engine.cu:KvMode,kv_scale_bytes`, usa
  una scala FP32 per head/cella nel caso chiamato `fp8 (int8)`.
  È INT8 simmetrico e la cache di partenza è FP32, quindi i
  risparmi DS4 su K/V FP16 sono diversi. La prova distingue
  INT8 da FP8 E4M3FN con la stessa granularità di scala.
- ExMekh `268628d` e diff locale M3.
  `ds4_qwen4_kv.cuh:kv_io,kv_truncate_cache` e
  `ds4.c:qwen4_session_save_payload` espongono byte logici FP16
  senza serializzare il placement fisico.
  `tests/test_qwen4_kernels.c:test_kv_streaming` copre le
  pagine e la pubblicazione, non l'errore di quantizzazione.
  Confrontare in isolamento i campioni prelevati da un checkpoint
  Qwen4-35B. Le query sintetiche e gli indici prefissati misurano
  propagazione nell'attenzione a parità di selezione. La
  valutazione live resta una condizione separata.

### 128K effettivi, ripristino e prova isolata delle codifiche

Il profilo KV FP16 raggiunge 131.072 token effettivi con chunk 1024,
capacità 131.200, 32.768 righe residenti, staging e prefetch KV
attivi. Questo run precede il cambio di default del prefill routed
della sezione 8. Segue decode teacher-forced da 16 token per frontiera.
La misura di prefill riguarda gli append da 32.768. Il wall totale
(509,39 s, RSS massimo 19,32 GiB) include replay dei prefissi oltre
il limite snapshot del benchmark e non si ricava sommando le fasi.

| Frontiera | Prefill (t/s) | Decode (t/s) | Primo token decode (ms) | KV H2D durante il decode |
| --- | ---: | ---: | ---: | ---: |
| 32.768 | 500,78 | 42,12 | 27,966 | 1.548.288 B |
| 65.536 | 569,53 | 34,75 | 44,726 | 186.466.304 B |
| 98.304 | 484,53 | 33,86 | 39,224 | 204.144.640 B |
| 131.072 | 411,73 | 33,20 | 40,257 | 219.578.368 B |

Il server paginato (2.052 righe residenti, capacità 8.192, grafi
attivi) ha servito un prompt da 2.613 token con 40 token greedy
in 26,385 s a freddo, 1,381 s riprendendo il prefix dopo un
prompt divergente e 5,312 s dopo riavvio a processo spento.
Entrambe le riprese riusano 2.612 token e danno lo stesso testo.
Il log conferma il caricamento da disco e la cattura delle isole
dopo il riavvio. La risposta HTTP di questo profilo non esponeva
`logprobs`, quindi la prova server verifica testo e riuso. La
parità numerica FP16 è nel confronto paginato/residente sopra.
Il test CUDA della paginazione ha inoltre esercitato il rewind
logico con riga speculativa ancora da pubblicare.

Il primo oracle offline comprime le cache K e V di un checkpoint
reale del 35B con scala FP32 per testa e cella. Confronta l'attenzione
FP64 sugli stessi 2.048 indici, senza quantizzare il selettore QSA.
320 query riproducibili combinano un seed sintetico con una riga di
K della stessa testa. Codifiche da 260 B per testa/cella contro
512 B FP16, ossia −49,2% per K/V e −38,4% sul totale teorico
QSA che include l'indexer.

| Codifica | Errore relativo mediano dell’output (norma L2) | Max relativo | Max delta score | Argmax score invariato |
| --- | ---: | ---: | ---: | ---: |
| INT8 simmetrico | 0,1909% | 2,1345% | 0,07581 | 317/320 |
| FP8 E4M3FN scalato | 0,6324% | 4,5549% | 0,18987 | 312/320 |

Questo confronto favorisce INT8 per un eventuale candidato K/V
con scale per testa e cella. La quantizzazione dell'indexer e
la parità live sono esperimenti separati. La compressione rimane
fuori dal runtime. Dati di supporto in `/tmp/ds4-qwen4-t21`.

## 7. T18 — Riduzione FP32 Q6_K per warp

### Profilo e confronto prima della modifica

La sonda locale `DS4_QWEN4_TIMING=2` estesa temporaneamente a
T=1, con grafi disattivati, 512 token di prefill, 24 decode,
due sweep, misura nello sweep caldo circa 11 ms per MoE,
2,0–2,3 ms HC-attn, 2,2–2,5 ms HC-FFN e 3,1–3,5 ms GDN
nelle righe 528–535 fuori dal picco a 529. Questi tempi sono
sincronizzati per stadio, senza contatori SM. Si parte dal MoE.

- **ExMekh**, `268628d` con T19 e riarmo router T18.
  `ds4_qwen4_cuda.cuh:moe_mv,dot,matvec` accumula Q6_K per
  lane in ordine `lane + 32 * k`; gate e up percorrono
  separatamente gli stessi FP32. `ds4_cuda.cu:dev_q6_K_value`
  definisce e implementa il layout. L'oracle e le tolleranze
  sono in `docs/diagnostics/qwen4-35b-quantization.md`.
  La divergenza della sezione 5 impone di preservare l'ordine
  delle FMA e della somma warp in questo esperimento.
- **Transformers**, `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextExperts`.
  Gate e up leggono lo stesso token. SiLU del gate precede
  il prodotto con up; down agisce sul prodotto intermedio.
  La granularità di riduzione GGUF rimane un contratto DS4.
- **llama.cpp/ggml**, `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `ggml/src/ggml-cuda/mmvq.cu` (`vec_dot_q6_K_q8_1`),
  `ggml/src/ggml-quants.c:dequantize_row_q6_K`,
  `tests/test-backend-ops.cpp` (matrici Q6 e MUL_MAT_ID).
  I pesi hanno scale firmate per 16 valori. Il dequant è
  trasferibile. Il dot intero con attivazioni Q8_1 cambia la
  frontiera FP32 congelata e resta escluso.
- **Strata**, `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/kernels/cuda/native_mmvq.cu:q6_q8_dot_sc,kIlPf_80`
  e `engine/src/kernels/native_expert_parity.cpp` e
  `native_multi_parity.cpp`. Le varianti riducono le dipendenze
  di load mantenendo le loro somme Q8_1. La tecnica di sollevare
  le letture comuni fuori dal loop del dot è confrontabile.
  L'operatore dp4a e il tuner per CMP 170HX non si trasferiscono
  al dot con attivazioni FP32 esatte.
- **Scelta**. Srotolare le otto sezioni di ciascun superblocco
  mantenendo la progressione `lane + 32 * k`. Riutilizzare la
  decodifica già qualificata e la lettura del token nel pair.
  Usare un warp sum per accumulatore come prima. La variante
  contigua `float4` altererebbe l'ordine di somma e richiederebbe
  una nuova qualifica numerica.

### A/B del dot e nuova discrepanza dell'oracle

Build comparabili sulla RTX 3090, due coppie, 3 sweep per processo,
mediana delle 4 misure calde di ciascuna variante. Ai contesti
512/1024 il decode passa rispettivamente da 52,88/52,83 a
59,98/60,53 t/s (+13,4%/+14,6%). Tutti i logits ai due prefill e
dopo 32 forward teacher-forced sono bit-identici. Il gate live
con grafi, storage e QSA sparse passa.
Il profilo sincronizzato a 512 token scende da 11,3 a 8,2 ms
mediani per lo stadio MoE su 24 righe calde. La sonda
successiva usa il default dual-TF32 e il dot nuovo. Non
attribuisce occupazione o banda SM misurata. Staticamente
`cuobjdump` mostra 40 registri gate/up in entrambi i binari,
34→40 per down.


L'oracle `tests/qwen4_mixed_quant_oracle.c` ha tuttavia
rivelato sul prefill T=40 del layer 0 Q6_K una regressione
precedente al dot. Il limite congelato è
`0,001 + 0,00005 * abs(expected)`. Baseline T19 ricostruita
senza il nuovo dot e candidato restituiscono entrambi
`−0,947130203` per il gate/up che attende `−0,948275387`
(delta `0,001145184`). Entrambi passano T=1. Con
`DS4_CUDA_QWEN4_MOE_TF32=1` entrambi passano tutte le
fixture e danno gli stessi massimi. Sul layer 0
gate/up `1,145e-5`, down `4,335e-6`. Conservare il
dot Q6_K. Qualificare separatamente il dispatch T19.

## 8. T19 — Precisione prefill dopo il nuovo riscontro

### Audit prima del cambio di default

- **ExMekh**, `268628d` e diff locale T19.
  `ds4_qwen4_cuda.cuh:matrix_dispatch,matrix_half_tile,matrix_reg`
  ha aggiunto Q5_K e Q6_K al tile con conversione di attivazioni
  e pesi in FP16. `ds4_qwen4_ring.cuh` usa lo stesso
  dispatch. `268628d` non ammette questi due tipi nel ramo FP16.
  L'oracle e le soglie congelate sono in
  `docs/diagnostics/qwen4-35b-quantization.md`. Il gate live
  storage e greedy passa con FP16 ma non rileva quest'errore
  locale. Il profilo Qwen4 T19 non può promuovere quel ramo
  con il solo gate live.
- **Transformers**, `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextExperts,Qwen4MoeTextSparseMoeBlock`
  specifica proiezioni, SwiGLU, router softmax FP32 e
  riduzione. Non introduce la conversione GGUF in FP16 e
  non fornisce il limite dell'oracle quantizzato.
- **llama.cpp/ggml**, `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `ggml/src/ggml-quants.c:dequantize_row_q5_K,dequantize_row_q6_K`,
  `ggml/src/ggml-cuda/mmq.cu,mmvq.cu` e
  `tests/test-backend-ops.cpp`. Le implementazioni quantizzate
  lavorano con tipi di attivazione diversi. Il confronto trasferibile
  è il dequant FP32 con prodotti in FP64 usato dall'oracle DS4.
- **Strata**, `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/prefill/moe_fused_iq.cu` (`STRATA_PF_FUSED_Q6K`,
  `sw_supported` e packing dei blocchi),
  `engine/tests/cuda/prefill_fused_q36_test.cpp`. Il percorso
  fused Q6_K è opt-in e dipende da forma, tipi di accumulo e
  capability NVIDIA. Il suo contratto di quantizzazione non
  supera per implicazione la soglia DS4.
- **Scelta**. Selezionare per default il già esistente dual-TF32
  per il prefill routed Q5_K/Q6_K, mantenendo la selezione
  sperimentale FP16 con `DS4_CUDA_QWEN4_MOE_TF32=0`.
  La precisione esplicita `--quality` continua a prevalere.
  Rieseguire l'oracle senza variabili di precisione, il gate
  full-model indipendente e il profilo warm/cold. Compensare
  il residuo FP16 in una nuova variante richiederebbe una
  qualifica distinta.

### Default dual-TF32 verificato

Senza flag di precisione, l'oracle passa tutte le fixture e
conferma il massimo Q6_K gate/up `1,145e-5`. Passano anche
la suite CUDA completa in cache a livelli con verifica dei
victim e il gate live greedy/storage/QSA sparse con grafi.
Build CUDA `sm_86` senza warning. La build dell'oggetto
CPU-only segnala il parametro inutilizzato di
`session_vision_position_rows`, già presente in `268628d`.

| Regime warm, 2 sweep utili | Prefill 512 t/s | Append 512 a frontier 1024 t/s | Decode 512 / 1024 t/s | Primo token decode 512 / 1024 ms |
| --- | ---: | ---: | ---: | ---: |
| Default dual-TF32 | 688,47 | 677,92 | 60,36 / 60,13 | 16,777 / 17,979 |
| FP16 sperimentale | 1.300,85 | 1.248,45 | 61,48 / 61,69 | 16,511 / 16,639 |

La nuova selezione sacrifica il picco di prefill FP16 per
rispettare la soglia già in vigore. I numeri iniziali T19
oltre 1.200 t/s si riferiscono alla modalità sperimentale.
Il primo token qui misura la fase decode del benchmark.
Per la latenza HTTP end-to-end vedere la prova di
ripristino server nella sezione 6.

## 9. T21 — Separazione delle allocazioni QSA e NextN

### Audit prima del cambio

- **ExMekh**, `268628d` e diff locale M3.
  `ds4.c:qwen4_graph_alloc,qwen4_session_save_payload,qwen4_session_load_payload`,
  `ds4_qwen4_plan.h:ds4_qwen4_plan_kv_bytes` e
  `ds4_qwen4_kv.cuh:ds4_gpu_qwen4_kv_alloc`.
  La cache NextN residente viene allocata anche senza MTP (il
  sweep 256K dichiara 7,05 GiB di cache totali invece dei circa
  6,4 GiB di payload QSA del trunk). Il planner la esclude quando
  MTP è disabilitato. Quando MTP è abilitato insieme alla
  paginazione, il planner addebita erroneamente l'host mirror
  anche al NextN e conta solo le righe residenti del trunk
  per quel layer. L'allocatore usa pagine da quattro righe
  arrotondate verso l'alto. L'audit locale
  `qwen-flash-prefill-strata-20261008.md` e il gate della
  sezione 6 distinguono placement, memoria logica e replay.
- **Transformers**, `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextAttention,Qwen4MoeTextForCausalLM`.
  Il target usa la propria cache. Il ramo non carica il
  modulo MTP e non determina il layout dei checkpoint GGUF.
- **llama.cpp/ggml**, `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `src/models/qwen4exp.cpp:graph_mtp` e
  `src/llama-memory-hybrid-idx.cpp` separano il grafo NextN
  e la cache KV dell'indexer. Non usano l'ABI payload DS4
  con numero di righe NextN e payload condiviso tra modalità.
- **Strata**, `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/qwen35/q36_engine.cu` (loading `m.has_mtp` e
  budget per sessione verso la fine del main). La capacità
  contempla il layer MTP solo se il modello lo ha caricato.
  Le larghezze e i costi della cache del drafter Qwen3.6
  differiscono da Qwen4. Il test locale
  `tests/test_qwen4_plan.c` controlla il ledger. La prova
  T21 di restore e `test_kv_streaming` coprono layout logico.
- **Scelta**. Omettere il cache layer NextN se la sessione non
  alloca il drafter, conteggiare il NextN attivo come residente
  e lasciare al trunk l'host mirror paginato. Conservare l'ABI
  del checkpoint, anche leggendo con MTP disattivato file che
  contengono righe draft. Correggere l'arrotondamento delle
  plane paged. Append DMA e page table restano costi di
  workspace separati da questa misura delle plane logiche.

### 256K con default dual-TF32 e verifica del nuovo restore

Il profilo allocato a 262.144 righe ha eseguito 262.112 token
reali (margine per il decode), 16 forward teacher-forced,
32.768 righe KV residenti, chunk 1024, stage e prefetch attivi.
Prefill `296,07 t/s`, decode `33,19 t/s`, primo token
decode `38,629 ms`. Il decode ha trasferito
`254.263.296 B` di KV H2D. Wall `14m 16,16s`,
RSS massimo `24,84 GiB`. Il binario include dual-TF32 e il
dot Q6_K. È precedente alla rimozione della cache NextN
dormiente.

Test specifico del nuovo planner: con 1.048.576 token e
32.768 righe residenti distingue mirror host trunk di
20 GiB da cache NextN attiva interamente residente in VRAM.
Un contesto non allineato di 4.097 righe verifica
l'arrotondamento a 4.100 soltanto per le plane paged.
La capacità non MTP evita circa 0,64 GiB di allocazione
NextN a 256K e 2,56 GiB a 1M, valori derivati dal layout.

Su CUDA un harness ha ripristinato checkpoint preesistenti
con e senza righe NextN usando una sessione target-only.
16 token successivi e posizione del checkpoint coincidono
con il lettore precedente su entrambi i file. Il nuovo
writer salva zero righe NextN dopo il restore target-only.
La suite CPU del planner e i test cache/rank passano.

L'ammissione reale CUDA a 1.048.576 celle passa con budget
RAM esperti di 8 GiB, chunk 256, 3.072 token effettivi e
16 forward. Il planner riporta 6,27 GiB KV/indexer VRAM,
28,00 GiB pageable totali e 0,14 GiB pinned. Il run breve
misura 129,52 t/s prefill e 53,17 t/s decode. Questo prova
l'allocazione a capacità 1M con sole 3.088 righe esercitate.
L'oracle CUDA dell'indexer confronta inoltre due query con
262.144 blocchi e maschera al bordo 1.048.576. Errore
massimo di score `3,57e-6` contro FP64, entro il criterio
esistente. I 512 blocchi selezionati coincidono con
l'oracle CPU anche con una sentinella causale. Il gate
su 1.048.576 token effettivi resta aperto.

### Replay live con K/V quantizzati

Da un checkpoint Q6 reale con 2.656 righe si modificano
soltanto K/V dei dieci layer d'attenzione. Si applicano
INT8 o E4M3FN per testa/cella, si riconvertono in FP16 e
si caricano le plane risultanti nel runtime CUDA paginato.
Il controllo ripristina lo stesso checkpoint originale.
In entrambi i candidati i 16 ID greedy e il successivo
argmax (ID 23) coincidono con il controllo. Su 248.320
logits finali, INT8 produce max delta `1,49249` e RMS
`0,26587`. FP8 E4M3FN produce max `2,97587` e RMS
`0,61909`. Le grandezze non rientrano nella parità
bitwise del profilo KV FP16. Il test non misura un
throughput della cache compressa, poiché archivia e
trasferisce le plane FP16 del replay. La compressione
non viene abilitata nel runtime.



## 10. T18 — Candidato combine + RMSNorm HC Q8_0

Il profilo sincronizzato della sezione 7 misura 2,2–2,5 ms
per HC-FFN nella maggioranza delle righe di decode calde.
L'inventario reale UD-Q6_K_XL contiene 41 tensori
`hc_ffn_down_inject.weight` Q8_0. Il percorso attuale
ha quindi combine, RMSNorm e iniezione separati su tutti i
layer del trunk.

- **ExMekh**, `268628d` e diff locale M3.
  `ds4.c:qwen4_graph_ffn_swaps,qwen4_graph_ffn_front`
  limita il percorso con swap a F16.
  `ds4_qwen4_cuda.cuh:hc_combine,hc_norm,ds4_gpu_qwen4_hc_combine_norm_tensor`
  chiama una copia e due kernel anche quando il wrapper
  combinato viene usato. Il wrapper Metal in
  `ds4_metal.m:ds4_gpu_qwen4_hc_combine_norm_tensor`
  conserva buffer originale e buffer successivo distinti.
  Il test `tests/test_qwen4_kernels.c:test_decode_fusions`
  controlla risultato, guardie e aliasing.
- **Transformers**, `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextGatedResidual,Qwen4MoeTextDecoderLayer`.
  La combinazione residuale usa `2*sigmoid`, prima di
  RMSNorm a gruppi e dell'iniezione successiva. Il kernel
  CUDA deve conservare il confine FP32 del residuo.
- **llama.cpp/ggml**, `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `src/models/qwen4exp.cpp:build_hc_combine,build_hc_mix`.
  Il post combine fuso mantiene il residuo in ogni stream.
  Il mix esegue poi RMSNorm, scala e split di down/inject.
  Il nodo fuso ggml non determina il partizionamento
  CUDA di DS4 per gli otto contributi d'iniezione.
- **Strata**, `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/qwen35/q36_engine.cu` e
  `engine/tests/cuda/hc_q8_stream_test.cu`. L'engine Qwen3.6
  non copre il residuo a quattro stream di Qwen4. Il test
  HC Q8 riguarda un'altra pipeline e non sostituisce un
  confronto bitwise sul mix DS4.
- **Scelta**. Provare una specializzazione CUDA T=1 Q8_0
  con buffer distinti. Calcolare lo stesso FMA residuale
  durante la riduzione RMS e nell'ottavo di output di
  ciascun blocco, senza cambiare la topologia della
  riduzione dell'iniezione. Sbloccare il tipo Q8_0 nel
  chiamante CUDA. Verificare anche la chiave e lo swap
  host rispetto ai grafi.

### Decisione e confronto PLE overlap

Il candidato HC passa il confronto isolato bitwise per
residuo, iniezione e guardie con pesi Q8_0 a larghezza
2048. I logits del modello sono bit-identici su entrambe
le frontiere prima e dopo 24 forward. Passa anche il gate
live con grafi. Nei quattro campioni caldi per frontiera,
la mediana decode passa da 65,90/65,80 a 65,07/65,53 t/s.
I campioni si sovrappongono ed entrambe le mediane di
throughput sono inferiori. La latenza del primo token
a 1024 scende da 16,341 a 15,723 ms. La variante resta
un esperimento in `/tmp/ds4-qwen4-t18/hc`.

A/B separato dell'opzione PLE overlap esistente, con
grafi disattivati e il bundle in uso. Il decode caldo
passa da 65,91/66,39 a 65,60/65,47 t/s alle frontiere
512/1024. I dump numerici sono bit-identici. Queste
misure non giustificano una nuova selezione per default.

## 11. A/B del bundle senza il candidato HC

Baseline `268628d` ricompilata da sorgenti fissate e bundle
T19/T18 con default dual-TF32 e separazione della cache NextN.
Stessa RTX 3090, checkpoint Q6_K_XL, teacher-forced, chunk 1024,
capacità 2048, 32 token di decode, tre sweep per processo.
Le mediane provengono dai due sweep caldi. I grafi restano
disattivati in entrambe le configurazioni.

| Versione | Prefill 512 t/s | Append 512 a frontier 1024 t/s | Decode 512 / 1024 t/s | Primo token decode 512 / 1024 ms |
| --- | ---: | ---: | ---: | ---: |
| Baseline `268628d` | 452,69 | 456,81 | 55,36 / 54,54 | 18,116 / 18,641 |
| Bundle con separazione NextN | 738,58 | 734,95 | 66,41 / 65,50 | 15,248 / 16,351 |

## 12. Revisione del contratto dei buffer GDN

Nel diff CUDA su `268628d`, `ds4_qwen4_cuda.cuh:gdn_scan`
sceglie load e store `float4` in base al solo head dim 128.
Una vista FP32 con offset di un elemento è valida per
`ds4_gpu_tensor_view`, ma lascia il puntatore disallineato
per un accesso a 16 byte. Anche i reinterpret cast sugli array
locali confondono l'allineamento di float e float4.

Confronto pre-modifica: Transformers
`a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextGatedDeltaNet`,
fissa ricorrenza e ordine matematico, senza promettere
allineamento delle viste CUDA DS4. llama.cpp
`a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
`ggml/src/ggml-cuda/gated_delta_net.cu` e
`tests/test-backend-ops.cpp`, passa stride in elementi
separatamente dal layout dei banchi. Strata
`781d7d55abe30e99eb9394a8601f68536cf99f6c`,
`engine/src/kernels/cuda/native_gdn.cu` e
`engine/src/prefill/gdn_rec_parity.cu`, controlla i propri span
in ingresso, con un ABI e uno stride dello stato diversi.
L'oracle locale in `docs/diagnostics/qwen4-35b-gdn.md`
e il test split/batch usano buffer allineati.

Scelta: il wrapper CUDA abilita la specializzazione vettoriale
solo per basi allineate a 16 byte, snapshot compresi. Il fallback
usa la stessa ricorrenza e le stesse somme scalari. Un confronto
bitwise fra buffer allineati e viste con offset verifica output,
stato finale e i due snapshot su due geometrie di dispatch.

Il test con viste sfalsate di quattro byte riproduceva
`CUDA tensor read failed: misaligned address` prima
della correzione. Con il fallback gli stessi dati
producono output, stato e snapshot bit-identici a buffer
allineati, sia nella variante decode sia nella variante
prefill. La revisione centralizza anche il layout della
metadata temporanea degli esperti: il percorso raggruppato
e il ring ottengono conteggi e puntatori dalla stessa API.
Il ring verifica la capacità prima di acquisire la route.
Il readback esegue già il fence del suo stream e resta
un solo fence esplicito quando si riusa una route.

La notifica di replay usa il backend CUDA per il bookkeeping
del router. Il chiamante del grafo continua a gestire lo
swap dei propri tensori. La build CPU-only compila senza il
precedente warning per il parametro inutilizzato.

Verifica finale su RTX 3090: suite CUDA tiered, alternanza
dei banchi dei grafi, ring, paginazione e oracle indexer
passano. L'oracle mixed-quant usa la soglia già congelata.
La CLI live conserva greedy, parità storage e caso QSA
sparse. Il server ripristina il checkpoint dopo il riavvio
con paginazione e grafi attivi: riusa 2.612 token e conserva
il testo dei 40 token greedy. Passano anche i test CPU per
kernel, planner, ranking, policy cache e n-grammi.
