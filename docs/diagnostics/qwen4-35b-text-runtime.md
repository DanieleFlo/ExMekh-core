# Qwen4-35B-A3B UD-Q6_K_XL, T08–T14

## Confronto prima dell'integrazione

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`,
  `Qwen4MoeTextQSAIndexer`, `Qwen4MoeTextAttention`,
  `Qwen4MoeTextGatedResidual`, `Qwen4MoeTextSparseMoeBlock` e
  `Qwen4MoeTextPLELayer`. Il pool QSA usa media FP32, RMSNorm,
  RoPE della posizione iniziale, ReLU e somma di quattro score.
  Il budget copre 512 blocchi completi, con coda causale separata.
  HC divide entrambe le proiezioni down/inject per il numero di stream
  e applica il peso 2*sigmoid nella somma residua. Il router
  normalizza il peso dei migliori otto esperti.
  [Transformers](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
- llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `src/models/qwen4exp.cpp` (`build_qsa_sel`, `build_layer_attn`,
  `build_hc_mix`, `build_hc_combine`), `conversion/qwen4exp.py` e
  `ggml/src/ggml-cuda/mmq.cu`. L'attention divide le query in gruppi
  KV contigui, con Q/RoPE/gate per testa. L'HC accorpato contiene
  prima le 256 righe down e poi le quattro di iniezione. Queste
  strisce mantengono lo stride di colonne originario e condividono
  l'input normalizzato. MMQ usa una quantizzazione delle attivazioni
  differente dal percorso FP32 qualificato in T06.
  [Grafo llama.cpp](https://github.com/ggml-org/llama.cpp/blob/a4e5552dbbb8128d5a3335b7dafba40a45a24eac/src/models/qwen4exp.cpp)
- Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/kernels/cuda/native_qsa.cu`,
  `engine/src/kernels/cuda/native_qsa_indexer.cu`,
  `engine/src/kernels/qsa_select_long_parity.cpp` e
  `engine/tests/cuda/hc_q8_stream_test.cu`. La selezione lunga e le
  riduzioni per stream sono trasferibili come criteri. I test Flash
  dedicati usano 24 teste query e rango HC 320.
- InferSSD `0123896e7871373323c1a541b2f34443c1dbb036`,
  `engine/src/ssd/model-source.cpp`, `engine/src/ssd/model-pages.cpp`,
  `engine/src/models/qwen4exp-spill.h` e
  `engine/tests/qwen4exp/test-spill-rows.cpp`. I riferimenti ai pesi
  partono da sorgente, offset e dimensione. Il suo runtime ha un
  proprietario diverso per pagine su disco e copie residenti.
- ExMekh `ccb89eb11afa1798b864925fde995d567c204ea5`,
  `ds4.c`, `ds4_qwen4_cuda.cuh`, `ds4_qwen4_ring.cuh`,
  `ds4_qwen4_residency.cuh`, `ds4_resources.h` e `ds4_engram.h`.
  La geometria QSA e le operazioni HC CUDA sono parametriche. Il
  binding esistente lascia i puntatori HC split vuoti per il GGUF
  reale. La convenzione di cache densa richiede offset esatti, anche
  quando una proiezione è una vista di un tensore fisico. Il ring
  Flash conserva gli offset dei pesi quantizzati e misura le copie
  in byte. Il lookup Engram legge righe tramite offset su un
  descrittore separato. Le cache QSA CUDA attuali hanno elementi FP16.
  [Audit Flash](../performance/qwen-flash-prefill-strata-20261008.md) · [Gate T06](qwen4-35b-quantization.md) · [Gate T07](qwen4-35b-gdn.md)

Prima integrazione testuale su CUDA con cache di pesi a dimensione
limitata, Q8_0 Engram su SSD e MTP disattivato. Si riusano le
proiezioni HC e le operazioni QSA esistenti, con prove per la nuova
geometria. I range logici di HC e GDN sostituiscono le relative
matrici fisiche nell'ammissione in VRAM. Il confronto include il
corpus Q6 fissato, la soglia QSA e una posizione oltre 16K. Le
misure di latenza e le alternative di residenza richiedono run
separati.

## Confronto a modello intero

Il primo test CLI con contesto 4096 e MTP disattivato ha prodotto
`4` e ha terminato normalmente. Il backend ha dichiarato 28,36 GiB
di mapping backbone senza pin, 2,44 GiB di pesi fissi e ha letto
7.431.782.400 byte di esperti con I/O diretto. Sono contatori
dell'esecuzione, non una baseline di prestazioni.

Per il caso italiano il modello CPU llama.cpp fissato e il grafo
CUDA ExMekh sono stati eseguiti sugli stessi 43 ID, includendo il
primo token scelto da llama.cpp come continuazione. I 248.320
logits per posizione mostrano 39 top-1 identici su 43 in decode
single-token. L'ultimo token del prompt e il successivo concordano
con gli ID 8482 e 240146. Sul prompt l'errore assoluto massimo sul
vocabolario all'ultima posizione è 2,345 e l'RMS è 0,388. Dopo il
token teacher-forced l'errore massimo è 1,462 e l'RMS è 0,290.

Il confronto isolato T06 usa pesi dequantizzati e attivazioni FP32,
mentre `ggml/src/ggml-cpu/ggml-cpu.c` alla revisione llama.cpp sopra
imposta le attivazioni Q8_K per il dot Q6_K e Q8_0 per il dot Q8_0.
`build_layer_ffn` applica softmax e rinormalizzazione prima
dell'accumulo e usa un gate sigmoid separato per l'esperto condiviso,
come il riferimento Transformers e il grafo ExMekh. Le frontiere di
arrotondamento sono diverse già prima del router dei layer successivi.
Il test live verifica i due ID alla frontiera su input identici e
l'invarianza dei logits rispetto alla residenza. La causa quantitativa
del delta lungo lo stack richiede tracce correlate per layer. Il
gate full-vocabulary resta aperto.

## Engram e staging CUDA

vLLM `2dab11399a5f302f93101fc696284640974564d0`,
`docs/features/engram.md`, sovrappone il trasferimento delle righe
con il calcolo dei layer precedenti. I formati FP8/MXFP4 del suo
staging sono diversi dal Q8_0 del GGUF Unsloth. In ExMekh,
`ds4_qwen4_transfer.cuh` possiede già i buffer pinned e le fence
CUDA che impediscono il riuso anticipato. La PLE può copiarvi
sincronamente le righe F32 decodificate e accodare il trasferimento
H2D sullo stream del grafo. I blocchi piccoli mantengono il percorso
a copia sincrona. Alla fine del prompt di 16.539 token, i 248.320
logits sono identici con la copia sincrona e con lo staging pinned.
Il backend ha registrato 65 trasferimenti H2D dal pool.

## Esiti per task

| Task | Evidenza | Qualifica ancora aperta |
| --- | --- | --- |
| T08 QSA | Il test CUDA a 16/2 teste verifica preparazione Q/K/V, RoPE, pooling, score, selezione e causalità. Il test di attenzione al token 16.401 ha errore massimo 1,51e-6. Con i pesi reali il caso congelato a 2.856 token coincide sul primo token. | Sui 16.539 ID identici entrambi i motori scelgono ID 33 (`B`), con 7 ID comuni nel top-10, errore massimo 3,67 e RMS 0,745 sul vocabolario. Restano aperti il confronto degli indici per layer sul checkpoint e le cache alternative FP16/BF16/quantizzate e mRoPE con projector. |
| T09 HyperConnections | Le viste down/inject non duplicano pesi. L'oracle CUDA del primo layer su 16 righe ha errore massimo 4,53e-6 su mixed e 2,99e-8 sul residuo. | Parità delle attivazioni lungo tutti i layer e profiling di eventuali fusioni. |
| T10 MoE | Il test CUDA 256/top-8 ha errore massimo 2,32e-8 sui pesi softmax. In prefill la cache da 512 MiB e il ring conservano i logits byte per byte. | Analisi dei residui lungo lo stack nel confronto fra motori. |
| T11 Inferenza | CLI CUDA e server generano con contesto 4096 e MTP disattivato. Il server ha restituito `caffè` e `finish_reason=stop`. Il target live controlla il prefill, i primi due token greedy e la residenza attraverso la CLI di produzione. | Gate numerico sull'intero vocabolario. |
| T12 Risorse | L'ispezione conta 760 tensori densi, 120 routed, un embedding, un Engram e 30 tensori MTP. Il planner contabilizza mmap Engram e cache di righe nei ledger esistenti. | Attribuzione di ogni workspace e slot fisico nel planner di suite. |
| T13 Engram | `pread`, mmap lazy e cache limitata di 2048 righe restituiscono gli stessi logits. Il prefill CUDA usa il pool pinned esistente, con alternativa sincrona. | Il campione di 16 righe adiacenti coincide con `preadv`. `io_uring_setup` apre una coda su WSL. Restano da misurare il vantaggio su lookup sparsi e il comportamento al crescere della concorrenza. |
| T14 Esperti | Il backend legge gli esperti selezionati con I/O diretto o buffered. Il ring Q6 ha eseguito 785 gruppi con limite diagnostico 512 MiB e logits identici. Nel run di generazione oltre 16K il processo ha toccato circa 21,2 GiB RSS, sotto i 28,36 GiB del backbone file-backed. | Benchmark controllato delle strategie di I/O e località su workload concorrenti. |

Il confronto lungo usa un prompt di 1.030 righe
`Record {i:04d} records a duplicate inventory line for shelf B.`
seguito dalla domanda su quale scaffale è nominato. Il testo contiene
il template Qwen4 delimitato da `<|im_start|>`. La CLI ora riconosce
questo prefisso come chat già renderizzata. Gli ID sono stati
passati direttamente a llama.cpp tramite la sua API C, con KV FP16.

Un controllo su 48 range di esperti reali nei layer 0, 9, 19 e 39
ha letto 41.287.680 byte con lo stesso SHA-256 per mmap, `pread`,
`preadv` e `O_DIRECT` con buffer e offset allineati. I tempi
osservati nella singola sequenza, incluso il calcolo dell'hash,
erano 29,3, 19,8, 21,4 e 38,5 ms. Questo campione descrive le
condizioni locali e non fissa una politica di I/O per il runtime.

## Riproduzione

```bash
q6=gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
make CUDA_ARCH=sm_86 test-qwen4-cuda test-qwen4-ngrams
make CUDA_ARCH=sm_86 test-qwen4-35b QWEN4_35B_MODEL="$q6"
python3 tests/test_qwen4_35b_live.py --model "$q6" --sparse
./ds4 --cpu --inspect -m "$q6"
```

## Audit della revisione

Prima della correzione, la generazione greedy con `--prefill-chunk 256`
riportava una stima per 256 token e allocava il grafo per 8192. Il percorso
a sessione applicava invece il valore configurato. La correzione condivide
la risoluzione della capienza tra stima, sessione e generazione greedy.
Il valore automatico e l'aritmetica dei kernel restano quelli esistenti.

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`,
  `Qwen4MoeTextGatedDeltaNet.forward`. Il limite di un chunk non
  ridefinisce lo stato ricorrente o la coda della convoluzione.
- llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `src/llama-context.cpp`, limita `n_ubatch` e usa lo stesso
  valore per la riserva del grafo e il batching in inferenza.
- Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/split/src/prefill.cu` e `gdn_prompt.cuh`, separa
  i chunk del prompt e le tile del kernel Flash. Le soglie dei kernel
  specializzati Flash non sono stime per il Qwen4 Q6.
- ExMekh `ccb89eb11afa1798b864925fde995d567c204ea5`, `ds4.c`,
  `qwen4_prefill_chunk_tokens`, `generate_qwen4_metal_argmax` e
  `ds4_session_create`. Si riusa la risoluzione del limite, senza
  cambiare la soglia densa/sparse, l'ordine del grafo o il default.
  [Ricerca sul prefill Flash](../performance/qwen-flash-prefill-strata-20261008.md)

Il dump con `--raw` interpretava i marker speciali anche quando
l'inferenza li tokenizzava come testo. Entrambi i percorsi usano ora
la stessa selezione tra testo letterale, chat già renderizzata e chat
da costruire. Il dump inoltra anche `--ple` al loader leggero.

### Verifiche della revisione

Sulla RTX 3090 il test live Q6 usa la CLI di produzione. Verifica gli
ID di ingresso congelati, il limite effettivo di 32 token in greedy,
i primi due token di decode e la parità byte per byte dei 248.320
logits F32 nelle quattro configurazioni di storage provate. Il caso
sparse da 2.856 token coincide con il primo ID atteso. Il server
CUDA ha restituito `caffè` con `finish_reason=stop` via HTTP.

Il prompt di 16.539 token, rieseguito con chunk 256, riproduce byte
per byte il risultato CUDA precedente. Alla stessa frontiera il
riferimento CPU llama.cpp congelato conferma l'ID greedy 33 e sette
ID comuni nel top-10. L'errore assoluto massimo sul vocabolario è
3,670012 e l'RMS è 0,745299. Il gate full-vocabulary resta aperto.

Nel riepilogo di avvio, la voce "resident model" da 28,35 GiB
riporta l'estensione stimata dei pesi del backbone. Con lo storage
CUDA a livelli il mapping rimane file-backed. La riga "Qwen VRAM
cache" riporta la riserva separata effettiva di 2,44 GiB di pesi
fissi e il budget degli esperti deciso dopo aver allocato il contesto.

Come regressione del runtime condiviso, Qwen3.8-27B con MTP ha
superato 16 test HTTP della Responses API, compresi salvataggio,
ripristino e verifica di checkpoint mancanti o corrotti. Un test
opzionale richiede un report separato del motore ed è stato saltato.
