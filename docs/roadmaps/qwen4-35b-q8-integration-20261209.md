# Roadmap ExMekh per Qwen4-35B-A3B Unsloth Q8_0 su CUDA

**9 dicembre 2026 · Piano di migrazione e qualificazione.** Portare il profilo di prodotto `qwen4-35b` sul GGUF Unsloth `Q8_0`, mantenendo l’inferenza nativa ExMekh su RTX 3090 da 24 GiB (`sm_86`). Il lavoro parte dal runtime già qualificato per Q6 e dalla [roadmap CUDA/Strata T00–T08](qwen4-35b-cuda-strata-20261209.md). La roadmap Q6 resta lo storico dei risultati e dei gate residui. Le verifiche qui sono statiche salvo le misure storiche attribuite alle fonti.

Il primo candidato usa il grafo locale con MTP spento e i percorsi CUDA esistenti che superano i gate Q8. La promozione del profilo dipende dal corretto funzionamento di CLI, server e Agent e dalle misure sul percorso completo della richiesta. Su 24 GiB il backbone richiede una politica esplicita di residenza degli esperti. Il numero di token al secondo di una configurazione a pesi residenti descrive un caso diverso dalla macchina target.

## 1. Artefatti e decisione sul profilo

La scelta iniziale è **`Q8_0` standard**. Unsloth pubblica anche **`UD-Q8_K_XL`**, circa 62,3 GB, con una ricetta di quantizzazione mista e MTP BF16. Il report locale con il nome abbreviato `Q8_K_XL` riguarda quest’ultima variante. Il suo inventario è un precedente per geometria e decoder, mentre la qualifica qui usa gli header dello `Q8_0` selezionato. [Catalogo Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF#gguf) · [Guida Unsloth](https://unsloth.ai/docs/models/qwen4) · [Audit locale dei tipi](../diagnostics/qwen4-35b-quantization.md)

| Artefatto remoto | Byte | SHA-256 pubblicato |
| --- | ---: | --- |
| `Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` | 38.232.743.776 | `6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04` |
| `Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` | 21.760.487.616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `mmproj-F16.gguf` | 899.283.200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |

Riferimenti degli artefatti. [Puntatore LFS shard 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/raw/main/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf) · [Puntatore LFS shard 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/raw/main/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf) · [Projector alla revisione selezionata](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/9bf175881f7277a5721b020e78d42b0983b07cb1/mmproj-F16.gguf)

- **Revisione da congelare.** Unsloth `9bf175881f7277a5721b020e78d42b0983b07cb1` è la revisione dell’aggiornamento MTP del 7 dicembre e l’ultimo commit mostrato sulla directory `Q8_0`. Il commit cambia lo shard 1. Prima di pubblicare il catalogo, rileggere i puntatori alla revisione completa e verificare dimensione e SHA-256 dei file effettivi. Per isolare l’effetto dell’aggiornamento MTP misurare, in una prova dedicata, vecchia e nuova testa con digest del trunk e di tutti gli input condivisi verificati. Il Q6 di riferimento resta alla revisione locale `85a51187d937d87d799be9a10fa30732ee31432c`. [Aggiornamento Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/commit/9bf175881f7277a5721b020e78d42b0983b07cb1) · [Aggiornamento ufficiale Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)
- **Spazio e riuso.** Gli shard Q8 totalizzano 59.993.231.392 byte, circa **55,87 GiB**. Il backbone passa da 30.450.999.392 a 38.232.743.776 byte, **+7,25 GiB sul Q6**. L’Engram e il projector hanno gli stessi digest già in catalogo per il Q6. Il riuso va verificato sui file locali e registrato dal gestore degli artefatti. Durante la migrazione servono circa **35,61 GiB addizionali** per il backbone Q8, più lo spazio di staging effettivo e il margine per i checkpoint. Calcolare lo spazio in base alla strategia di import e agli artefatti già verificati. [Catalogo locale](../../tools/managed_catalog.py) · [Downloader](../../download_model.sh)
- **Identità di prodotto.** Introdurre un selettore esplicito `qwen4-q8` per installazione e qualifica. L’alias pubblico `qwen4-35b` passa al Q8 dopo il gate di rilascio. Per la transizione, il Q6 resta disponibile con i binari congelati di confronto e rollback. Il loader di prodotto ammette Q8_0. La provenienza è distinta per backbone anche in presenza di Engram e projector condivisi. Identificatori HTTP, cronologia testuale e proprietà degli artefatti vanno migrati e verificati nei punti d’ingresso normali.
- **Compatibilità numerica.** I parametri attesi sono hidden 2048, 40 layer trunk, 30 GDN e 10 QSA, 256 esperti con 8 route e uno shared, FFN esperti 512, quattro stream HC, PLE al layer 2, 248.320 logit e un layer NextN. Gli header e il config fissato devono confermarli. Il contesto dichiarato da Qwen è 1.048.576 token. Il limite di prodotto Q8 si ricava dal planner e dalle prove con contesto popolato. [Config ufficiale](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [Model card Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)

## 2. Cosa ereditiamo dal Q6

La base dell’audit è `feature/qwen4-35b` a `3531f716216aeadbaeca0fcd26a7e66b25137354`, con i report M8, il harness HTTP e le modifiche locali visibili il 9 dicembre. Salvare commit e diff effettivi prima di riprodurre le misure. [Roadmap Q6 M0–M8](qwen4-35b-integration.md) · [Qualificazione RTX 3090](../performance/qwen4-35b/m8-qualification.md)

| Lavoro Q6 | Riuso e nuova evidenza richiesta |
| --- | --- |
| M0–M1, T00–T14 | Geometria Qwen4, tokenizer e chat, attach PLE, grafo GDN/QSA/HC/MoE, generazione CLI/HTTP. Nuovo inventario GGUF e fixture numeriche indipendenti generate con gli stessi shard Q8. |
| M2, T15–T17 | Planner, cache VRAM/RAM, ring, raccolta I/O e tre modalità Engram. Cambiano footprint per tipo, capacità in numero di esperti e hit rate. Confermare anche la gestione delle risorse durante park e suite. |
| M3, T18–T21 | Decode graphs e ranghi, prefill grouped e dual-TF32 dove applicabile, KV streaming. Il Q6 provava già proiezioni dense Q8 e Q8 routed sul piccolo blocco NextN. Il trunk a 40 layer cambia il percorso hot e il volume di lavoro. |
| M4, T22–T27 | Reasoning, tool call, history e checkpoint. Verificare che gli stessi messaggi siano serializzati correttamente e che uno stato numerico Q6 venga respinto sul Q8 con riprefill esplicito. |
| M5–M6, T28–T36 | Projector, ordine dei media, richieste vision, native suite e reclamo memoria. Ripetere i casi sotto il nuovo budget e verificare risorse GPU prima e dopo ogni transizione. |
| M7, T37–T40 | Downloader atomico, import, catalogo, worker, launcher, wizard e API. Riprendere questi ingressi e testare aggiornamento e rollback partendo da un’installazione Q6 reale. |
| M8, T41–T46 | Riutilizzare protocolli, corpus e failure injection. I report Q6 lasciano aperti alcuni gate agentici, Flash Q2, Metal/ROCm e release. Ereditare lo stato di ciascuno nel registro Q8. |

Punti di ingresso già localizzati.

- In [ds4.c](../../ds4.c), `model_open_with_ple` accetta solo `general.file_type` Q6_K per la geometria 35B. La validazione dei layer richiede routed Q6_K per il trunk e Q8_0 per NextN. `model_open_qwen4_35b_ple` e `model_attach_qwen4_ple` controllano la tabella Q8_0 e la coppia di shard. Il primo lavoro interessa questi guard e la validazione dei tensori. Estendere l’ammissione attraverso un contratto di profilo, con errori specifici di shard e ruolo.
- In [ds4_qwen4_cuda.cuh](../../ds4_qwen4_cuda.cuh) esistono GEMM/GEMV dense Q8, incluso `ds4_gpu_qwen4_matmul_q8_0_tensor`. [ds4_cuda.cu](../../ds4_cuda.cu) contiene reader Q8_0, percorsi fused e dispatch di famiglie diverse. Verificare la chiamata effettiva per tensore e fase. Seguire prima gate/up, down, aggregazione e shared expert nei rami residente, cache hit e miss. I candidati Flash, GLM o DeepSeek valgono dopo verifica di layout e aritmetica.
- [ds4_qwen4_plan.h](../../ds4_qwen4_plan.h), [managed_memory.py](../../tools/managed_memory.py) e il [profilo CUDA standard](../../config/qwen4-35b-cuda-standard.env) governano riserva, contesto e staging. Il planner gestito usa oggi una riserva densa Q6 di 3,5 GiB. La prima configurazione Q8 deve misurare memoria allocata, impegnata e massima durante il ciclo completo.
- [ds4_kvstore.c](../../ds4_kvstore.c) indicizza anche per modello e quant, e il payload Qwen4 in [ds4.c](../../ds4.c) controlla l’identità di lifecycle. Confermare identità per backbone, PLE effettivo, modalità dei buffer e contenuti visivi. Un lookup riuscito deve anche superare il controllo del payload prima del restore.
- [download_model.sh](../../download_model.sh), [launcher](../../start-ds4-server.sh), [catalogo](../../tools/managed_catalog.py), [server gestito](../../tools/managed_server.py) e [worker](../../tools/managed_worker.py) oggi presentano Q6 come opzione Qwen4. Il ramo esplicito Q8 deve attraversare gli stessi percorsi di installazione, attivazione, gestione dei file e diagnostica.

## 3. DS4 di antirez, Strata e riferimenti numerici

### DS4 di antirez

Revisione letta `807d81acad0eef16bf07fd2b15bc2c502b68e5e3`. Il README e il downloader ora dichiarano Qwen4-35B testuale su Metal, CUDA e ROCm. Il profilo distribuito è `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` da 60,86 GiB, 22,71 GiB prima dell’Engram BF16 da 38,15 GiB. Il loader documenta anche il checkpoint BF16 monolitico o in tre shard. Le prove di streaming della guida Qwen4 usano anche un M5 Max con 4 GB di cache esperti. La pagina generale SSD documenta politiche e limiti per altri modelli e backend. Usare le prove Qwen4 dedicate per valutare la trasferibilità alla 3090. [Streaming upstream](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/docs/SSD_STREAMING.md) · [Guida upstream Qwen4-35B](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/docs/QWEN4_35B.md) · [Downloader upstream](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/download_model.sh)

| Evidenza verificata | Uso nella migrazione Q8 |
| --- | --- |
| `gguf-tools/qwen4_35b_quantize.py` quantizza i tre tensori routed per layer e copia il resto dalla conversione BF16. | Usare la separazione fra ruoli e il corpus di qualifica. Per Q8 costruire gli inventari da entrambi gli shard Unsloth. [Packer](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/gguf-tools/qwen4_35b_quantize.py) |
| `c2c280a9631d3ff3be8e959f131053a45c011acb` usa frammenti FP16 e accumulo FP32, tile 16×8, unpack Q4_K in registri, lettura anticipata di 64 colonne e fallback di layout/quality. Il commit misura 2.080 → 2.330 tok/s a 2K su GB10. | Candidato per costruire un percorso Q8 nativo dopo il profilo. Rivedere stride 34, allineamento e occupazione Ampere. I numeri GB10 descrivono Q4_K e pesi in memoria. [Commit CUDA](https://github.com/antirez/ds4/commit/c2c280a9631d3ff3be8e959f131053a45c011acb) |
| `ddac985bd4e24f54c204e974abbb8aa3bb08d631` collega il production test routed Q4_K sia a CUDA sia a ROCm, ai batch 33, 769, 2049 e 8193. `test_qwen4_ssd_experts.c` confronta gli intermedi e controlla che `pread` legga solo esperti selezionati. | Adattare punti intorno ai confini dei tile e assert su accessi, output e guard. Eseguire fixture Q8 routed e fault test per ogni residenza. [Gate CUDA/ROCm](https://github.com/antirez/ds4/commit/ddac985bd4e24f54c204e974abbb8aa3bb08d631) · [Test streaming](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/tests/test_qwen4_ssd_experts.c) |
| Il reader Engram conserva il decoder BF16 upstream anche fra disco e RAM. Il draft può limitarsi alle prime 98.304 righe, mentre il target verifica tutto il vocabolario. La nota ROCm segnala una differenza sulla scelta dell’ottavo esperto quando i punteggi sono vicini. | Usare le prove di equivalenza per PLE, la verifica completa del target e gli stress test su margini stretti. Misurare il draft ridotto soltanto dopo la prova di equivalenza del verifier. [Reader Engram](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/ds4_engram.c) · [MTP upstream](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/docs/QWEN4_35B.md#generation-with-mtp) |

Prendere da upstream cambi circoscritti e mantenere il grafo e il contratto prodotto locali. Per ogni porting, il report elenca commit, file, algoritmo o codice adattato, licenza, divergenza delle interfacce e prova che il nuovo ramo venga percorso. Un rerun upstream coi suoi GGUF è un confronto tecnico aggiuntivo. Il confronto numerico indipendente Q8 usa gli stessi shard in llama.cpp.

### Strata

Base `v0.2.29` alla revisione `3f72fa282604d2405e00a73c928c5076bc0c0df0`. Il pacchetto `strata-q4-lite` 0.1.77 espone `strata` a geometria `q4_lite` per GGUF e un secondo programma per Compact/Balanced/Ultra in formato `.strata`. Esaminare in quale dei due programmi vive ogni tecnica prima di valutarne il porting. I risultati della release con Q4 e GPU diverse offrono ipotesi e sequenza degli esperimenti. [Selettore dei programmi](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/strata_control/qwen4_family.py) · [Release](https://github.com/Niko1221/Strata/releases/tag/v0.2.29)

- **Prefill Q8 routed.** `engine/src/prefill/moe_fused_iq.cu` include setup per gate/up Q8_0 e down Q8_0. `STRATA_PF_FUSED_Q8GU` è opt-in su CUDA. La configurazione `STRATA_PF_FUSED_KQD` per `q4_lite` ha default selettivi per capability, con default documentato a 12.0. Verificare build reale, `native_supported`, setup del device e ramo preso su `sm_86`. Il percorso int8 usa una precisione delle attivazioni diversa dal riferimento FP32 locale. [Setup e dispatch Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/moe_fused_iq.cu#L3676-L3712)
- **Append e verifier.** `engine/src/kernels/cuda/native_mmvq.cu` contiene casi Q8 e tuning per architettura, con attivazioni Q8_1. Lo studio di righe fuse e riuso di peso è utile per 2–16 colonne. Validare l’eventuale quantizzazione delle attivazioni con tracce separate dal candidato FP32. `engine/src/core/verify.cpp` distingue finestra, self-commit e attesa del verdetto host. Importare la sequenza verificabile delle transizioni. [MMVQ](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/kernels/cuda/native_mmvq.cu) · [Verifier](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/verify.cpp)
- **Cache e contesto.** `engine/src/core/conversation_snapshot.cpp` valida estensione, layout e ownership del backup. `conversation_ckpt_race_test.cpp` è un riferimento per la pubblicazione sotto concorrenza. `expert_cache.cpp` e `vmm.cpp` mostrano operazioni VMM e costi di capacità. Il primo candidato ExMekh riduce le copie nella pipeline sincrona esistente. Una coda o il mapping elastico entrano solo quando i contatori identificano il tratto lento. [Snapshot](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/conversation_snapshot.cpp) · [Test race](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/conversation_ckpt_race_test.cpp) · [VMM](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/vmm.cpp)

### Transformers e llama.cpp/ggml

- **Transformers `99072df78023800debf516bf7f37b92ba39ebfeb`.** Il codice `modeling_qwen4_moe.py` dà l’ordine gate/up, SiLU, down e riduzione pesata, il softmax router FP32, il percorso shared, l’history/state GDN, PLE, HC, maschere QSA e posizioni dei media. Il riferimento locale precedente è `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`. Conservare il riferimento precedente per riprodurre il Q6 e registrare la variazione su indexer e posizioni video prima di rigenerare fixture. Il full-model BF16 Transformers è un oracle semantico su macchina capiente. Per il draft usare anche il riferimento GGUF con NextN. [Implementazione Transformers](https://github.com/huggingface/transformers/blob/99072df78023800debf516bf7f37b92ba39ebfeb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
- **llama.cpp `218c576c89c83293a58d2d6169a93c0ec39c8b1a`.** Leggere `conversion/qwen4exp.py` per mapping e NextN e `src/models/qwen4exp.cpp` per forma dei tensori, varianti gate/up e `graph_mtp`. Questa revisione include correzioni a QKV fusa. Il riferimento Q6 `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` resta riproducibile con le fixture originali. Controllare `ggml-quants.c` per dequantizzazione e `mmvq.cu`, `mmq.cu` e il dispatch CUDA per selezione per shape/tipo/capability. In MMQ e MMVQ il caso Q8_0 può quantizzare le attivazioni a Q8_1. Confrontare prima righe dequantizzate e prodotto FP32, poi usare l’inferenza CUDA di llama.cpp come misura comparativa con il suo contratto di rounding. [Converter](https://github.com/ggml-org/llama.cpp/blob/218c576c89c83293a58d2d6169a93c0ec39c8b1a/conversion/qwen4exp.py) · [Grafo](https://github.com/ggml-org/llama.cpp/blob/218c576c89c83293a58d2d6169a93c0ec39c8b1a/src/models/qwen4exp.cpp) · [MMVQ](https://github.com/ggml-org/llama.cpp/blob/218c576c89c83293a58d2d6169a93c0ec39c8b1a/ggml/src/ggml-cuda/mmvq.cu) · [MMQ](https://github.com/ggml-org/llama.cpp/blob/218c576c89c83293a58d2d6169a93c0ec39c8b1a/ggml/src/ggml-cuda/mmq.cu)

Per ogni intervento e per ogni nuova discrepanza si ripete l’audit sui simboli effettivi di Transformers, Strata, llama.cpp/ggml, DS4 upstream e sul codice e i report locali prima della modifica. Il report registra revisioni, percorsi, ammissione per shape/tipo/capability, differenza osservata, alternative applicabili, scelta e criteri congelati. In caso di regressione catturare il primo input e la prima uscita divergente, riprodurre l’operazione isolata e rilanciare il gate full-model indipendente dopo la correzione. Per eventuali interventi sui modelli immagine della suite, includere l’audit Diffusers richiesto da `AGENTS.md`.

## 4. Fasi di implementazione

| Fase | Priorità | Dipende da | Risultato verificabile |
| --- | --- | --- | --- |
| [Q8-00](#q8-00) · Baseline e manifest | P0 | Artefatti e 3090 | Q6 riprodotto, puntatori verificati, inventario Q8 e oracle GGUF riproducibili |
| [Q8-01](#q8-01) · Loader e CLI | P0 | Q8-00 | Caricamento e inspect Q8, validazione per ruolo e provenienza |
| [Q8-02](#q8-02) · Inferenza Q8 di riferimento | P0 | Q8-01 | Greedy, full logits, contesto sparse e replay verificati su CUDA |
| [Q8-03](#q8-03) · Planner e residenza | P0 | Q8-02 | Configurazione 24 GiB misurata con fallback e contatori SSD/RAM/VRAM |
| [Q8-04](#q8-04) · Latenza delle richieste | P0 | Q8-03 | TTFT misurato e ottimizzato su turni nuovi, append, restore ed edit |
| [Q8-05](#q8-05) · CUDA prefill e decode | P0 | Q8-03, profilo | Dispatch verificati e bundle Q8 misurato su `sm_86` |
| [Q8-06](#q8-06) · QSA e contesto lungo | P1 | Q8-02/03 | Contesto pubblicabile e stato corretto dopo restore |
| [Q8-07](#q8-07) · Speculazione | P1 | Q8-02/05/06 | Verifier qualificato, decisione misurata su MTP e candidati successivi |
| [Q8-08](#q8-08) · Prodotto e regressioni | P0 | Q8-02/03, bundle candidato | Migrazione, vision, Agent, suite e rollback provati |
| [Q8-09](#q8-09) · Promozione | P0 | Gate P0 e contesto pubblicato | Alias stabile su Q8, relazione finale e rollback verificato |

<a id="q8-00"></a>

### Q8-00 · Congelare tre controlli e i dati

- [ ] **A6, riferimento prodotto.** Ripetere T00 e T42 su Q6, RTX 3090 e stessa build congelata, MTP off. Caso storico con 1.928 token di input, 64 generati, hybrid 20 GiB e chunk 512. I valori DS4 pubblicati sono TTFT **13,39 s a processo nuovo / 6,93 s a pesi caldi**, prefill **144,54 / 279,26 tok/s**, decode **49,25 / 54,98 tok/s**. Registrare a parte il profilo standard con budget e chunk effettivi. Le cifre storiche usano page cache WSL fra le coppie. [T42](../performance/qwen4-35b/m8-qualification.md#confronti-esterni-t42)
- [ ] **A8, riferimento implementativo.** Dopo Q8-02 congelare lo stesso Q8, grafo locale, impostazioni conservative e MTP off. Archiviare logit, route, trace di pagina e cache. A8 è il controllo per confronti di kernel e scheduling. A6 è il controllo per qualità e velocità della migrazione.
- [ ] **R8, riferimento indipendente.** Preparare llama.cpp con GGUF Q8 e PLE identici e NextN disattivato. Usare percorso CPU per dequant, operazioni isolate e teacher forcing dove sostenibile. Eseguire anche un riferimento end-to-end con backend, offload, chunk e rounding dichiarati. Registrare rami CPU/GPU, padding del vocabolario, formato dei prompt e codice usato. I test su CPU piccoli restano eseguibili anche quando la macchina di riferimento full-model è occupata.
- [ ] Congelare dimensioni, SHA-256, revisioni, path effettivi, downloader e file projector/drafter. Per un confronto prospettico fra MTP vecchio e nuovo inventariare gli hash per ruolo dei due backbone, così la sola testa può diventare la variabile. Conservare output di inspect, nomi, offset, split, shape, dtype, stride e byte per classe. Usare letture header/range per l’audit iniziale e hashing integrale per l’installazione.
- [ ] Salvare commit, diff, binari e flag di build, versione driver/toolkit, RAM/limiti WSL, SSD e filesystem, modalità cache del sistema, PCIe sotto carico, clock/potenza, allocator, richieste e sampler. Prima prova A/A a due bracci della stessa build per stabilire la dispersione. Preparare testo in italiano e inglese, codice/edit, caso QSA a 2.856 token, chat con tool e caso multimodale del Q6. Conservare i token ID e l’ordine dei media.

**Gate.** Riproduzione A/A documentata, manifest Q8 verificato a revisione fissata, comandi R8 e corpus congelati. Un confronto di regressione riporta esplicitamente le coperture dei riferimenti e le condizioni diverse dalla serie storica.

<a id="q8-01"></a>

### Q8-01 · Loader, tipi e diagnostica

- [ ] Estendere il profilo di storage in `ds4.c`. Discriminare formato GGUF, modello e quantizzazione stabilendo i valori da header e conversione. `general.file_type` usa l’enum di llama, mentre i tensori hanno tipi ggml. Verificare insieme nome/ruolo, shape, dtype, dimensione del blocco, offset e stride attesi. Inventariare embedding, output, GDN, QSA, HC, router, shared, PLE, routed e NextN. Provare esplicitamente gate/up separati e fusi secondo il layout realmente presente.
- [ ] Ereditare la logica di attach dello shard PLE e l’override `--ple`. Provare nome base e alias, dimensione e bounds, offset allineati, split count e indice, nomi/ruoli duplicati, secondo shard mancante/troncato, primo shard errato e incompatibilità di geometria o dtype. Il secondo shard Q6 è riutilizzabile quando il digest corrisponde. Le regole di split continuano ad applicarsi al file associato.
- [ ] Far riportare a inspect il profilo effettivo, i ruoli, gli hash noti e i byte fissi/streamabili. Validare il manifest del prodotto al download/import e l’identità di lifecycle una volta per artefatto. Misurare il costo di eventuale hashing all’avvio e riutilizzare i meccanismi di verifica già presenti. Distinguere le diagnostiche di loader, supporto backend e memoria insufficiente.
- [ ] Provare regressione Q6 con le fixture T05/T06 e un rifiuto esplicito di un formato Qwen4 differente. Verificare che un errore in apertura non pubblichi una sessione o una configurazione incompleta.

**Gate.** Modello Q8 riconosciuto da inspect e CLI, coppia di shard provata, contratti del Q6 conservati. La qualifica del dtype del trunk viene dal manifest, quella del percorso hot dai test della fase successiva. [Diagnostica loader Q6](../diagnostics/qwen4-35b-loader.md)

<a id="q8-02"></a>

### Q8-02 · Percorso corretto e oracle indipendente

- [ ] Partire dalle proiezioni dense Q8 e dal reader routed locale usato nei test NextN Q6. Mappare decode singolo, append multi-riga e prefill grouped a ogni ramo residente e tiered. Tenere il contratto numerico qualificabile con input FP32. Un kernel che fallisce un guard deve arrivare a una variante valida sullo stesso tipo e backend, con contatore o errore diagnostico esplicito.
- [ ] Estendere [qwen4_mixed_quant_oracle.c](../../tests/qwen4_mixed_quant_oracle.c) con righe reali del trunk Q8 e fixture di routing geometricamente complete. Coprire FFN 512, top-8, shared, caso contiguo e non contiguo, molti token sullo stesso esperto, label distinte, tile incompleti, fallback e valori a margine stretto. Confrontare dequantizzazione, router/top-8, gate/up, SiLU, down, combinazione pesata e output HC uno alla volta. Conservare i limiti isolati T06 pubblicati e la modalità di arrotondamento associata. Fissare prima del confronto le soglie per qualsiasi percorso aritmetico aggiuntivo.
- [ ] Generare un manifest Q8 per [test_qwen4_35b_live.py](../../tests/test_qwen4_35b_live.py) e [oracoli esistenti](../diagnostics/qwen4-35b-oracles.md). Identificare modello, sha, commit oracle, tokenizer, template e precisioni. Ripetere breve greedy, i due token controllati, QSA `--sparse` e prefix/restore agli stessi token ID. Acquisire tutti i 248.320 logit alle frontiere, margine del top-1, top-k e routing, stato GDN, history PLE e indici QSA. Per vision catturare griglia, posizioni e ordine. Generare le golden fuori dal codice candidato.
- [ ] Con Q8 identico in tutti i bracci, esigere identità per soli cambi di storage, cache e scheduling quando confrontati sulle stesse frontiere. Per cambi aritmetici usare i limiti congelati e testare il primo scostamento. Confrontare Q8 e Q6 separatamente con teacher forcing, PPL/KL, top-k, corpus agentico e risultati di retrieval. Congelare prima corpus, metrica e criterio di qualità. Registrare i disaccordi di token fra quantizzazioni con il loro margine e l’effetto sul lavoro.
- [ ] Verificare tokenizer ufficiale e modalità già coperte dal Q6, distinguendo ID di controllo e contenuto letterale, `reasoning_effort`/`preserve_thinking`, delimitatori e tool result. Conservare un percorso raw/ID per confrontare motori che renderizzano i messaggi in modo diverso.

**Gate.** CUDA decode/prefill Q8 e restore passano riferimento indipendente, casi di storage e risposta testuale a CLI e HTTP. A8 è congelato prima di attivare nuovi fast path. La cattura BF16 dell’intero modello resta un confronto semantico separato e richiede un ambiente adeguato. [Gate numerici Q6](../diagnostics/qwen4-35b-quantization.md) · [Gate testuale Q6](../diagnostics/qwen4-35b-text-runtime.md)

<a id="q8-03"></a>

### Q8-03 · Planner, I/O e profilo della 3090

- [ ] Derivare `vram_dense_fixed`, budget dinamico e limiti host da byte/Q8 per ruolo, residenza effettiva di NextN, scratch/staging massimo, graph reserve, KV/QSA e vision. Sincronizzare il preventivo di `managed_memory.py` con il planner runtime. Misurare prima allocazione, picco a load, fine prefill, primo decode, save/restore e transizione vision/suite. Usare GiB per budget e byte per contatori.
- [ ] Per dare scala al problema, se tutti e tre i tensori routed usano Q8_0 senza padding aggiuntivo, un esperto contiene `3 × 2048 × 512 × 34 / 32 = 3.342.336` byte, pari a **3,1875 MiB**. Per 40 × 256 esperti, **31,875 GiB** di payload routed trunk. Una selezione a otto route su 40 layer rappresenta **1.020 MiB di pesi routed per token** prima del riuso on-chip e delle cache. Il 34/32 è la dimensione del blocco Q8_0. Le letture SSD e H2D osservate dipendono dai miss, dalla duplicazione degli staging e dal profilo di accesso.
- [ ] Misurare hybrid, resident dove possibile come controllo su ambiente capiente, RAM-tier e SSD stream con limiti espliciti. Provare il profilo Q6 standard come punto di partenza e gradini del budget VRAM/RAM compatibili con WSL. Tenere separati RSS file-backed, pageable, pinned, page cache e memoria di servizio. Rilevare hit rate VRAM e RAM, byte per livello e token, coda e stall, buffer riusati e accessi anticipati che non serviranno. Un hit RAM può togliere il disco dal percorso critico lasciando intatto H2D, come in T41 Q6. [Matrice memoria T41](../performance/qwen4-35b/memory-hierarchy.md)
- [ ] Conservare Engram `pread`/`cached`/`mmap` ove applicabili. Misurare PLE e routed separatamente in avvio e prefill. Provare eviction, richieste concorrenti, trasferimenti incompleti, `EIO`, cancellazione e retry. Attenersi al budget anche per worker del checkpoint, ring, append, vision e ripresa dopo park.
- [ ] Con route trace di Q8 riprodurre le politiche `recent128`, stable e decay già studiate su Q6. Confrontare miss in byte oltre che numero di hit e tempi di selezione della vittima. A/B il candidato che riduce la pausa del primo decode e ITL p95. [Studio cache esperti](../performance/qwen4-35b/expert-cache.md) · [Architettura memoria](../architecture/qwen4-memory-engine.md)

**Gate.** Policy, chunk e contesto operativo dichiarati con memoria osservata e margine riproducibile, niente swap nel profilo target e fallback verificato a budget ridotto. La prova Q8 usa profili a parità di budget e riporta il costo di ogni stato di cache.

<a id="q8-04"></a>

### Q8-04 · Turni nuovi, restore, edit e traffico di checkpoint

- [ ] Seguire **T01 e T02** della roadmap Strata. Su server dedicato con `--diagnostics-jsonl` e directory KV di prova, misurare sequenza `P+A`, `P+B` e ritorno al primo ramo, append di pochi token, edit, tool result e compattazione. Abbinare frontiera scelta, token ripristinati/ricalcolati, D2H, serializzazione, lock, scrittura, attesa restore e tempo al primo contenuto. Conservare separatamente latenza visibile e tempi cumulativi del writer.
- [ ] Provare prima la frontiera effettivamente riutilizzabile e il percorso sincrono con meno copie. Valutare poi eventuale worker con snapshot immutabile, capienza limitata, backpressure, publish atomico, cancellazione, restart, errore disco, reader concorrente e prova di durabilità durante il park. A/B la competizione del writer con staging degli esperti e con una richiesta vision.
- [ ] Usare directory e identità distinte per Q6/Q8 durante il rollout. Provare restart e cross-restore nei due sensi, anche con medesimi nomi di modello e prompt. Quando uno stato appartiene all’altro backbone, il servizio deve poter ricostruire il prefisso dalla cronologia verificata e far comparire il costo di riprefill nella telemetria.

**Gate.** In un ripristino Q8 omogeneo la frontiera produce gli stessi logit e ID del replay. La migrazione conserva lo storico delle conversazioni e rispetta la provenienza delle cache. Le modifiche di checkpoint sono giudicate sul tempo combinato di salvataggio e ripresa. [T01](qwen4-35b-cuda-strata-20261209.md#t01) · [T02](qwen4-35b-cuda-strata-20261209.md#t02)

<a id="q8-05"></a>

### Q8-05 · Prefill e decode CUDA guidati dal profilo

- [ ] **Prefill, T03.** Con `nsys`/eventi e contatori DS4 separare H2D/SSD, conversione, grouped MoE, proiezioni dense e QSA. Per layer e chunk rilevare esperti unici, route/token per esperto, occupazione, pack/copie e interferenza col primo decode. Provare inizialmente chunk 512/1024/2048, con 256 e 4096 se il profilo mostra un confine e il budget lo consente. Verificare dimensioni reali agli attraversamenti dei tile e posizioni sparse. Riusare ring e staging locale prima di aggiungere buffer.
- [ ] **Prefill compute-bound.** Confrontare grouped FP32/dual-TF32 locale dove il guard è valido, una sola dequantizzazione per tile seguita da GEMM e un candidato unpack Q8 in registri ispirato ad antirez. Provare dopo, se giustificato, il percorso Strata o ggml con attivazioni Q8_1. Per ogni candidato misurare conversioni, precisione degli operandi, ordine e FP32 accumulation. Accertare fallback su allineamento e shape. Abilitare dopo aver verificato il ramo realmente percorso. [T03](qwen4-35b-cuda-strata-20261209.md#t03) · [Ottimizzazioni CUDA Q6](../performance/qwen4-35b/cuda-optimization.md)
- [ ] **Decode, T04.** Seguire un token su un hit VRAM, hit RAM e primo miss SSD. Attribuire tempo a router/readback, lookup Engram, H2D, routed, output head, lanci e QSA. Confrontare eager e replay. Ricontrollare chiavi del grafo, stabilità dei puntatori dopo capture e riarmo dopo miss, reclaim o cambio fase. Misurare fusioni Q8 soltanto dove eliminano traffico o lanci rilevati. Misurare output head separatamente dagli esperti e usare i contatori di traffico cache e DRAM della scheda.
- [ ] **Selezione per fase.** Per append da 1/2/4/8/16 e chunk di prefill, salvare una matrice shape/dtype/capability con ramo vincente ammesso, fallback, margine numerico e memoria addizionale. In primo luogo ottimizzare il collo dominante confermato. Poi riprofilare e sommare gli interventi coerenti, anche quando ciascuno vale meno del 2% ma il segnale supera la dispersione. Lasciare un’ablazione del bundle.
- [ ] **Dimensione delle prove.** Riprendere i confini di tile dal test upstream con forme equivalenti Q8, i test cache fault locali e il gate full-model alle stesse frontiere. Fare sia misure a route congelate, per attribuire il costo hardware, sia inferenza libera, per misurare il percorso utente.

**Gate.** I contatori provano che il dispatch candidato è entrato in funzione. Miglioramento attribuito per prefill o decode e controllato anche su TTFT, ITL e tempo richiesta. Correttezza confermata in presenza di cache calda, miss e restore. [T04](qwen4-35b-cuda-strata-20261209.md#t04) · [Audit Strata/Flash](../performance/qwen-flash-strata-audit-20261007.md)

<a id="q8-06"></a>

### Q8-06 · QSA a contesto lungo

- [ ] Chiarire il punto in cui QSA passa dalla frontiera breve alla selezione sparse, usando il caso 2.856 e fixture intorno a boundary di chunk e blocco. Dump per layer di indici selezionati, posizioni e maschere, stato GDN, cache PLE, cache KV e logits. Selezione a due passate e VMM/elastico sono esperimenti distinti.
- [ ] Usare come primo candidato la precisione KV qualificata dal Q6 e il KV streaming locale. Misurare 8K/32K/64K realmente popolati, append, fork e restore dopo riavvio. Estendere a 128K, poi 256K, quando il planner e il profilo lasciano margine. Una singola allocazione con pochi token effettivi misura la capacità allocata. Rilevare byte H2D del KV e miss esperti con contesto popolato. Provare esaurimento budget durante crescita, errore VMM e fallback senza mutare lo stato commesso.
- [ ] Pubblicare il limite qualificato per ciascun profilo e il comportamento oltre limite. Verificare retrieval, tool result e restore al massimo contesto che il lanciatore offre. Collegare ogni eventuale variazione di precisione KV a un nuovo audit e gate dedicato.

**Gate.** Stessa frontiera replay/restore e nessun superamento del budget al contesto di prodotto. Aumentare il limite solo dopo prove effettive. [T05](qwen4-35b-cuda-strata-20261209.md#t05) · [QSA e KV nel profilo Q6](../performance/qwen4-35b/cuda-optimization.md#9-t21--separazione-delle-allocazioni-qsa-e-nextn)

<a id="q8-07"></a>

### Q8-07 · Verifier, nuovo MTP, lookup e DFlash2

- [ ] Entrare da **T06**. Partendo dallo stesso stato Q8, confrontare seriale, verifier a più righe e singolo token Q8. Forzare accettazione piena, primo token respinto, accettazione parziale, EOS/stop e cancellazione. Controllare stato GDN, history PLE, indici QSA, KV e sampler/RNG alla posizione commessa, sulla riga successiva e al restore. Eseguire greedy e sampled separatamente. La verifica usa tutto il vocabolario e compara le decisioni a seed e storia identici.
- [ ] Misurare poi il draft incorporato della revisione fissata a profondità 1/2 e policy adattiva se già esposta. Valutare shortlist 98.304 con fallback al vocabolario completo come esperimento separato. Tenere distinta la nuova testa da ogni differenza del trunk. Riportare costo di prefill e draft, token proposti/respinti/confermati, tok/s confermati, TTFT, ITL, tempo utile e overhead di memoria. Conservare MTP off nel default iniziale finché il replay e le misure del bundle non giustificano il cambio.
- [ ] **T07** dopo qualificazione della frontiera. Prompt lookup su edit ripetitivi con stessa storia e limiti di accettazione. DFlash2 dopo convalida del drafter, tap e snapshot, e memoria misurata sulla 3090. Confrontare quattro bracci target-only, MTP, lookup e DFlash2 su chat, code/edit e tool, con ordine randomizzato o alternato. Pesi del draft, adattatori, input e costo di prefill vanno fissati. Difendere la scelta per carico e pubblicare l’esito di ciascun percorso.

**Gate.** Qualifica indipendente del target dopo rifiuto e rewind. Una modalità speculativa promossa deve migliorare la richiesta utile in condizioni dichiarate e superare i gate del sampler che espone. [T06 e T07](qwen4-35b-cuda-strata-20261209.md#t06) · [Precedenti MTP Q6](../performance/qwen4-35b/mtp.md)

<a id="q8-08"></a>

### Q8-08 · Prodotto, visione, agent e rollback

- [ ] Implementare download, import, rimozione e attivazione Q8 attraverso T37–T40. Entrambi gli shard devono passare verifica prima dell’attivazione. Riutilizzare Engram e projector per digest con la politica di storage già disponibile e provare la rimozione di un profilo mentre l’altro li usa. Eseguire casi con spazio sufficiente per il riuso e insufficiente per copia, concorrenza import/rimozione e retry dopo download troncato. Validare la configurazione prima di sostituire quella attiva.
- [ ] Far passare il candidato tramite launcher, worker e catalogo come un profilo reale. Aggiornare le etichette della UI dal catalogo, controllo capienza e contesto, motivazione dello stato MTP, scelta modello, status e override `DS4_MODEL`. Conservare il percorso di rollback per tornare con un’unica attivazione esplicita al Q6. Provare che un aggiornamento fallito lasci il Q6 disponibile.
- [ ] Riprendere **T08**. Separare first load e restart a file caldi, avvio → ready e ready → primo contenuto. Sequenza testo → immagine singola → due immagini ordinate → tool/ritorno al testo, usando stesso projector, stessi asset e stesso contesto fra A8 e bundle. Ripetere OCR, grafico, PDF, retrieval multimodale, caso a lungo contesto, reclaim ed effettiva ripresa della native suite. Registrare i gate Playwright residui Q6 e ciò che copre il rilascio Q8.
- [ ] Ripetere Chat Completions e Responses API, reasoning, tool-call streaming/non streaming, cancellazione, stop, ritorno da tool, compattazione e dopo restart. Eseguire Quick Chat e Deep Agent con esiti controllabili e due client sfalsati. Verificare in particolare assegnazione tempi di coda, p95 per cliente, rollback e assenza di asset orfani.
- [ ] Rieseguire test di download/managed/launcher, `test_qwen4_35b_vision_live.py`, `test_qwen4_35b_exmekh_live.py`, CLI vision, checkpoint, fault SSD, reclaim e la prova dei 100 cicli di park/resume. Prima delle modifiche condivise congelare smoke e regressioni Flash Next Q2 e Qwen27. Qualificare ogni backend che verrà dichiarato disponibile. Le eventuali ottimizzazioni Metal seguono la [roadmap Metal](metal-inference-performance-20261102.md) e il suo ordine Flash Next Q2 → Qwen3.8-27B, con aggiornamento del registro dopo ogni esperimento. La qualifica di Q8 qui parte da CUDA.

**Gate.** Aggiornamento reale Q6 → Q8 con history, vision e strumenti disponibili, avvio CLI e servizi verificati, prova di rollback con continuazione ricostruita dalla conversazione e usabilità confermata sulla 3090. [T08](qwen4-35b-cuda-strata-20261209.md#t08) · [Vision Q6](../diagnostics/qwen4-35b-vision.md) · [Suite Q6](../performance/qwen4-35b/native-suite.md)

<a id="q8-09"></a>

### Q8-09 · Pubblicare il bundle e spostare l’alias

- [ ] Ripetere la matrice con A6, A8 e bundle finale. Ablare un’opzione alla volta fra cache esperti, ring/chunk, CUDA graphs, KV/QSA e checkpoint, includendo il drafter soltanto quando qualificato. Leggere prefill, decode e richiesta completa separatamente. Confrontare anche il costo dei primi turni dopo migrazione, quando le cache persistenti sono nuove.
- [ ] Scegliere prima degli A/B di promozione i casi primari e la soglia operativa derivata sia da A/A sia dal budget del prodotto. Gli obiettivi proposti sono ridurre TTFT a freddo e in restore rispetto ad A8 e avvicinare il Q6 sulle richieste chiave, conservando funzionalità e memoria entro il budget. Un delta sfavorevole rispetto a Q6 richiede la misura assoluta, il costo all’utente e una decisione esplicita sul trade-off qualità/attesa. I guadagni di microbenchmark da soli lasciano il profilo in qualifica.
- [ ] Dopo il gate, spostare alias, documentazione e help sul Q8. Pubblicare i risultati osservati, configurazione esatta, stato delle funzioni opzionali e rollback. Conservare disponibilità Q6 per il periodo di transizione e rendere eventuale rimozione dei file una scelta esplicita. Eseguire un ultimo avvio con configurazione preesistente, alias nuovo e installazione pulita.

**Gate.** Esiste una configurazione QA riproducibile RTX 3090 con log e manifest, correttezza R8 verificata, qualità e prestazioni misurate contro A6, miglioramenti attribuiti contro A8, migrazione e rollback eseguiti. La configurazione è quella provata dai punti d’ingresso pubblici.

## 5. Protocollo e registro

| Serie | Input e classe di cache | Misure |
| --- | --- | --- |
| Avvio e prompt nuovo | T42, 2K/8K/32K. Processo nuovo e processo già pronto. Specificare page cache WSL e pesi/esperti caldi. | Load/ready, TTFT SSE e primo contenuto, fase prefill dei soli token nuovi, VRAM/RAM/SSD. |
| Append, edit e compattazione | 1/2/4/8/16 righe, cache in RAM e restore a disco, branch e ritorno da tool | Token riusati/ricalcolati, TTFT, durata cattura/pubblicazione/restore/attesa, tempo al prossimo tool. |
| Decode | 64 e 96 token, prompt breve e lungo, casi hit/miss, MTP off come riferimento | tok/s confermati, ITL p50/p95, finestra iniziale e steady-state, stop, byte/attese per livello. |
| Contesto e vision | QSA a 2.856, contesti popolati in progressione, vision → testo, restart | Logit/stati/indici, p95, picchi e baseline legati alla residenza. |
| Agent e due client | Quick Chat, Deep Agent con tool, edit/compattazione, contenuti multipli | Successo del workflow, tempo utile e totale, latenza di coda, memoria, durata e recupero dopo errori. |

Usare due bracci A/A prima di attribuire miglioramenti. Fare almeno cinque coppie interleaved A/B–B/A come T00 e aumentare i campioni se l’effetto è vicino al rumore. Per p95 indicare il numero di richieste o di intervalli misurati. Confrontare i workload a pari input, token e condizioni di memoria e con separazione fra prompt cache e cache dei pesi. In sessione libera riportare anche stop, token emessi e task riusciti. Profilare per trovare la causa, misurare senza profiler e riprofilare il vincitore. Riportare mediana, dispersione, differenze assolute in ms e risorse oltre alle percentuali.

Cominciare dai comandi in T00.1. [`ds4-bench`](../../ds4_bench.c) misura le fasi. [`bench_qwen4_http.py`](../../tools/bench_qwen4_http.py) alterna due configurazioni per il primo caso HTTP a processo nuovo e pesi caldi. Per restore, concorrenza e speculazione usare un replay separato o estendere la copertura del harness e dichiarare come imposta MTP. [`server_audit.py`](../../tools/server_audit.py) ricostruisce le frontiere dai log. Conservare output grezzi, comandi e manifest insieme al report sotto `docs/performance/qwen4-35b/`.

| Voce del registro | Stato iniziale | Prossima evidenza |
| --- | --- | --- |
| Scelta target e ricognizione | Audit statico completato | Verifica puntatori Q8 alla revisione fissata, inventario GGUF e binari Q6/Q8/oracle |
| Q8-00–Q8-03 | Da eseguire | A/A Q6, loader profilo Q8, A8 indipendente e profilo di residenza |
| Q8-04–Q8-06 | Da eseguire | Timeline richiesta e profilo CUDA, più misure su contesto popolato |
| Q8-07 | Da eseguire dopo i gate verifier | Replay rifiuto/rewind, costo per token confermato ed esito per workload |
| Q8-08–Q8-09 | Da eseguire dopo i gate Q8 | Migrazione, bundle alla 3090, regressioni, rollback e cambio dell’alias |

A ogni esperimento aggiungere una riga di registro con data, ID fase, revisioni e hash A/B, unica variabile, ramo eseguito, input, configurazione, criterio numerico, risultati isolati e full-model, mediana/dispersione, risorse e verdetto `KEEP`, `REJECT` o `NEED_MORE_DATA`. Annotare i confronti statici come tali e riportare i risultati nel registro T00–T08 quando si chiude un esperimento condiviso con la roadmap CUDA/Strata. Congelare il bundle e ripetere i gate dopo l’ultima modifica.

## 6. Registro di implementazione

| Fase | Stato | Evidenza |
| --- | --- | --- |
| Q8-00 | Riferimenti congelati | GGUF e projector verificati integralmente. Gate Q6 e cattura indipendente Q8 da llama.cpp archiviati. A6 ricostruito per il confronto finale in `.test-tmp/qwen4-q8/A6-rebuilt/`. |
| Q8-01 | Loader implementato | Inspect GGUF v3 a 912 tensori, architettura e split Q8 confermati. Tipo GGUF 7, routed Q8_0 su trunk e NextN, densi verificati per ruolo. |
| Q8-02 | Primo gate completo passato | Oracle ggml a otto route, tokenizzazione e greedy riferite a R8, sparse a 2.856 token e 248.320 logit identici fra i modi di storage del caso breve. |
| Q8-03 | Riserva misurata | 2,42 GiB fissi su RTX 3090, planner e fixture aggiornati per la geometria effettiva. |
| Q8-04–Q8-05 | Bundle target-only CUDA qualificato | Stable selezionato dopo cinque coppie HTTP su Q8 e due coppie di cambio dominio. La quota su 40 layer recupera 120 slot trunk a parità di budget. Ring da 128 MiB confermato dopo la verifica della memoria del reclaim. |
| Q8-06 | Contesto standard verificato | QSA indipendente a 2.856 token. Capacità di 65.536 verificata con vision e suite. Decodifica misurata a 64.512 token popolati. |
| Q8-07 | Target-only mantenuto | Il pilot MTP su prosa non riduce la latenza. Restano aperti i gate del verifier, prompt lookup e DFlash2. |
| Q8-08 | Migrazione CUDA verificata | Alias, catalogo, launcher, due shard verificati e riuso PLE su inode indipendente. Passano cache cross-quant con riavvio, 100 cicli park/resume, vision, SDK e suite. Q6 resta nelle baseline isolabili. |
| Q8-09 | Profilo CUDA Q8 attivo | Confronti Q6/Q8 a token fissati e cinque coppie HTTP. Il primo turno costa 2,43 s in più, il secondo a pesi caldi risparmia 2,03 s. I confronti Q8 vs Q8 attribuiscono il beneficio della policy stable e del bundle. |

[Audit e gate numerici Q8](../diagnostics/qwen4-35b-q8-migration.md) · [Misure CUDA e confronti A/B](../performance/qwen4-35b/q8-cuda-20261209.md)
