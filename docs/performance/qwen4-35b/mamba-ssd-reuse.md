# Qwen4 Q8_0 · Previsione GPU e residenza basata sul prossimo riuso

Base `2fca07c8`. [Misure precedenti](mamba-ssd-hierarchical-prefetch.md). Il ring precedente trasforma una lista top-90 in staging effimero. Svuota le copie a fine layer e non conserva il valore del riuso. Nel live classico e Mamba asincrona con lo stesso limite usavano 7,05 e 6,83 GB di H2D predittivi poi instradati. I tempi cold erano 44,70 e 44,91 s. Il risultato non dimostra l'inutilità della rete. Mostra che una classifica di hit generica, copiata in staging, cambia poco il lavoro sul percorso critico. Il vecchio benchmark CUDA era un prototipo isolato. I test lunghi non qualificavano decode di tool con previsione attiva.

## Ricerca prima dell'implementazione

- [Belady 1966](https://dblp.org/rec/journals/ibmsj/Belay66.html) minimizza i miss con futuro perfetto, unità uniformi e sostituzione alla domanda. [FOO/PFOO](https://arxiv.org/abs/1711.03709) usa intervalli fra referenze e min-cost flow per l'oracle con oggetti eterogenei. Qui una tripletta Q8_0 ha dimensione uniforme, ma copiare da RAM o dal file presenta costi diversi.
- [Landlord](https://arxiv.org/abs/cs/0205033) incorpora dimensione e costo di ricarica. [Lykouris e Vassilvitskii](https://proceedings.mlr.press/v80/lykouris18a.html) e [Wei](https://arxiv.org/abs/2005.13716) mostrano il rischio di sostituire una politica robusta con l'oracolo appreso. La garanzia richiede uno specifico modello di cache e non si trasferisce a questo scheduler. Conserviamo il nucleo stabile e ammettiamo soltanto sostituzioni con margine positivo.
- [Learning Relaxed Belady](https://www.usenix.org/conference/nsdi20/presentation/song) valuta decisioni di evizione e byte miss, oltre all'accuratezza del prossimo uso. [Hawkeye](https://www.cs.cmu.edu/~18742/papers/Jain2016.pdf) usa l'ottimo sul passato ed evidenzia dipendenza dal tipo di accesso. Pesi SSD, cache OS e input tool richiedono misure a parte.
- [SeqMoE](https://arxiv.org/html/2609.12978), sezioni 5–8, usa Mamba, selezione per scadenza, probabilistic Belady, stati per slot e un dispatch con buffer stabili. Il suo score sconta la probabilità futura. L'ottimo matroide assume lavori uniformi e capacità cumulativa. La gerarchia locale con letture concorrenti e DMA non rispetta queste ipotesi. [ProMoE](https://arxiv.org/html/2410.22134) dà precedenza alla domanda, con granularità di proiezione perché un DMA già iniziato non si interrompe. [FineMoE](https://arxiv.org/html/2502.05370) e [MoE-Infinity](https://arxiv.org/abs/2401.14361) distinguono località di attivazione, cache e riordino della copia.
- [CUDA, esecuzione asincrona](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/02-basics/asynchronous-execution.html) documenta priorità come hint, non preemption. [CUDA Graphs di PyTorch](https://docs.pytorch.org/docs/2.16/notes/cuda.html) richiede buffer e forme fissi. Riutilizziamo il grafo PyTorch FP32 qualificato, con un processo locale persistente e un client asincrono. Le comunicazioni sono su socket Unix privata. Se la risposta manca entro lo strato, la domanda prosegue. Una porta nativa nello stesso processo resta un confronto distinto.

Fonti per preservare il target. Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter` applica softmax FP32 e top-8. llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:src/models/qwen4exp.cpp:graph_mtp` distingue residuo e token genitore. `ggml/src/ggml-cuda/mmq.cuh` usa il packing proprio per Q8. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp` cancella copie non ancora emesse dopo la domanda. Antirez ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12:ds4.c:qwen4_graph_state_swap{,2}` ripristina le frontiere confermate. Verifiche locali `ds4_qwen4_ring.cuh`, `ds4_qwen4_cuda.cuh:stage_experts_tiered,expert_cache_get` e `ds4_qwen4_reclaim.cuh`. Il kernel MoE, la quantizzazione e l'ordine di somma restano nel loro percorso esatto.

## Candidato

Il worker valuta tutti i 120 passi e tutti i 256 esperti per layer. Dalla softmax ottiene una stima del rischio per passo `1 − (1 − p)^8`. L'indipendenza è un'approssimazione, poiché il router seleziona otto ID distinti e gli usi sono correlati. Per blocchi di otto, calcoliamo la sopravvivenza senza riferimento e il valore scontato del prossimo uso. Ricorrenza `V_i = (1 − S_i) + λ·S_i·V_{i+1}` con `V_15=0`. Ogni passo contribuisce. Quando la posizione avanza, si seleziona il blocco residuo della previsione. Oltre +120 decade alla politica ordinaria. La riserva fisica resta fra richieste e turni. La validità statistica della previsione non presume di conoscere un futuro output di tool.

Promuovere per ora alla domanda confermata. Una tripletta Q8 entra solo se manca, ha riuso previsto superiore alla vittima e supera una soglia di margine. Una vittima completa deve essere dello stesso layer, fuori dalla domanda corrente e fuori dal nucleo stable protetto. L'unità economica è gate/up/down. Preservare demozione su RAM, reclaim e slot già in uso. Puntatori, byte e proiezioni devono corrispondere alla route reale. Il primo esperimento separa la ritenzione dalle copie speculative del ring e misura quanti trasferimenti consecutivi dello stesso esperto evita. La retention influenza il costo del miss successivo e non viene dedotta da Recall@K.

## Audit della cattura dopo il primo screening

A 2.049 token, 64 token verificati, con il budget VRAM identico di 6.927 MiB, MTP misura 78,29 token/s di prefill e 12,27 di decode. Con GPU e refresh ogni otto token, 78,35 e 11,80. I byte H2D ripetuti in decode+MTP calano di 50.135.040 su 8.743.550.976. È un singolo screening. I tre workload H2D hanno classificazione interna con una soglia di righe e contatori separati. La differenza del tempo da una sola prova non isola la causa.

Il router di Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter` restituisce ID top-8 ordinati per probabilità con la sua politica di arrotondamento. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp` usa le route vere per cancellare lo staging fuori domanda. Il riuso portabile è quello degli ID veri, nello stesso ordine. Il dispatch di llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:ggml/src/ggml-cuda/ggml-cuda.cu:ggml_cuda_mul_mat_id` raggruppa le righe per ID in un percorso GGML diverso. Ricostruire gli ID da liste raggruppate rischia di cambiare l'ordine degli slot. Il percorso locale `stage_experts_tiered` ha già `decode_async.route_ids()` dopo l'evento CUDA; il ring e `qwen4_moe_mm` hanno `route_host` dalla lettura esistente. Riusare l'array prima che il layer successivo lo sovrascriva elimina le copie D2D per layer e il readback aggregato per ciclo. Tenere il metodo originale per i layer che non materializzano gli ID in host. Qualificare con confronto integrale, slot per slot, contro la lettura indipendente del tensore selezionato e quindi ripetere il gate full-model.

## Replay causale dell'ammissione

Il problema di ottimizzazione è evitare il **prossimo** caricamento dopo la domanda corrente. Valutare il blocco all'inizio include richieste che il runtime ha già confermato. Nella previsione usata per l'espulsione è più coerente saltare fino alla fine del batch. È il confine di decisione di Belady e SeqMoE, con la differenza che la domanda locale è un insieme di esperti per gruppo. Le revisioni e i punti di dispatch sono quelli già indicati. Il kernel e i byte della domanda in corso non cambiano. L'algoritmo originale del candidato rimane il controllo dell'esperimento.

Replay con otto risposte e 512 route future ciascuna da uno shard esistente, origini ogni 32 token o a ogni gruppo maggiore. Inizializzazione causale da 201 token, cache uniforme con 53 oppure 82 slot per layer, RAM sorgente assunta sempre disponibile e nucleo stabile protetto. Conteggio di una mancanza per esperto distinto e gruppo. Nel controllo con futuro esatto si possono ammettere più esperti e usare anche il nucleo stabile. È un limite superiore al miglioramento di questa simulazione, con più libertà del candidato. Manca una calibrazione indipendente di tracciato, I/O e latenza.

| Gruppo, 53 slot | Classico | Mamba dall'inizio | Mamba dopo il batch | Dopo il batch, coda mantenuta | Futuro esatto |
|---|---:|---:|---:|---:|---:|
| 1 | −17,44% | −19,04% | −19,33% | −19,33% | −70,45% |
| 8 | −10,40% | −11,49% | −12,16% | −12,16% | −53,72% |
| 64 | −2,56% | −3,05% | −3,37% | −3,37% | −20,15% |
| 128 | −0,79% | −1,02% | 0% | −1,10% | −8,78% |
| 256 | −0,15% | −0,23% | 0% | −0,23% | −2,61% |

Tutte le percentuali sono riduzioni dei miss rispetto alla cache fissa. Il beneficio marginale decresce quando il kernel raggruppa molti token: nel caso 256, anche il riferimento con futuro esatto ha poco margine. Per provare l'estensione usiamo il valore dell'ultimo tratto di 40 token come segnale di persistenza, dopo il batch e fino a distanza 512, senza fabbricare nuove query della rete. Il candidato base usa la stessa ricorrenza da +1 a +120. I due toggle sperimentali servono ad attribuire l'effetto alla scelta del blocco e alla coda. Il checkpoint contiene solo 120 posizioni in `routing120/models.py:Forecaster`. Per una stima realmente condizionata alla posizione a +121 e oltre serve la testa addestrata prevista dalla roadmap.

## Uso sul branch sperimentale

Il worker riusa il codice di training dal worktree `codex/qwen4-mtp-expert-prediction`, nella directory `mtp_training` sul `PYTHONPATH`. Servono il runtime PyTorch CUDA del laboratorio, `best.pt` di SSD-L e il pack nativo già verificato per ExMekh. SHA-256 del checkpoint `0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542`. Il worker mantiene grafo e pesi su GPU e pubblica su socket Unix privata. Il chiamante raccoglie la sola history committata, aggiorna dopo il commit di MTP e lascia avanzare Qwen durante la previsione. I punteggi non riscrivono i router. Una previsione mancante lascia servire la domanda ordinaria.

```bash
socket_dir=$(mktemp -d .test-tmp/q4gpu.XXXXXX)
socket="$PWD/$socket_dir/predict.sock"
PYTHONPATH="$TRAINING_DIR:$PWD/tools" "$LAB_PYTHON" -B tools/qwen4_mamba_gpu_worker.py \
    --checkpoint "$SSD_L_BEST_PT" --socket "$socket"
```

Dopo `forecast worker ready`, con il profilo CUDA Q8 tiered e la politica stable, eseguire il target con `--qwen4-35b-mtp-experimental` e queste variabili.

```bash
export DS4_QWEN4_MAMBA_PACK="$SSD_L_PACK"
export DS4_QWEN4_MAMBA_GPU_SOCKET="$socket"
export DS4_QWEN4_MAMBA_REUSE=1
export DS4_QWEN4_MAMBA_DECODE_STRIDE=32
```

Controllo classico con `DS4_QWEN4_MAMBA_CLASSIC=1`, residenza e acquisizione identiche. Il braccio B abilita soltanto MTP. Il braccio A usa `--no-mtp`. Il worker resta presente anche nei controlli per pareggiare la memoria. I toggle `DS4_QWEN4_MAMBA_AFTER_EMBEDDING=1`, `DS4_QWEN4_MAMBA_AFTER_BATCH=1` e, insieme al secondo, `DS4_QWEN4_MAMBA_REUSE_TAIL=1` isolano momento di submit, esaurimento del batch e persistenza oltre il limite addestrato. `DS4_QWEN4_MAMBA_ROUTE_TAP=0` torna all'acquisizione originaria. `DS4_QWEN4_MAMBA_ROUTE_AUDIT=1` confronta entrambe le catture a costo delle copie aggiuntive.

## Screening hardware e task live prima del riuso del readback

RTX 3090, 24.576 MiB, WSL2, inferenza Qwen4-35B Q8_0 sparse, chunk 256, esperti con limite 6.927 MiB. Il gate indipendente CLI completa. A parità di frontiera, tutti i bracci del test riproducono esattamente i 248.320 logit dopo prefill e dopo 64 token, e i 64 token. Il confronto isolato CPU/GPU copre cinque forme di input, in ogni blocco tutte le 40 × 256 valutazioni, con scarto massimo `5,59e-7` e insiemi uguali a 32/64/90. Il round-trip CUDA Graph e socket misura circa 2,85–2,97 ms a caldo negli input isolati.

| Braccio, prompt 2.049 token | Prefill, token/s | Decode, token/s | Promozioni | Pubblicazione mediana in prefill | Pubblicazione mediana in decode |
|---|---:|---:|---:|---:|---:|
| MTP | 78,29 | 12,27 | — | — | — |
| Classico, prima di embedding, refresh 8 | 77,73 | 11,79 | 109 | strato 0 | strato 1 |
| GPU, prima di embedding, refresh 8 | 78,35 | 11,80 | 246 | strato 0 | strati 3–4 |
| GPU, dopo embedding, refresh 8 | 78,21 | 11,78 | 246 | strato 1 | strato 3 |
| GPU, prima di embedding, refresh 32 | 77,98 | 11,93 | 79 | strato 0 | strato 1 |
| GPU, nessun refresh in decode | 78,13 | 11,80 | 40 | strato 0 | strato 1 dalla coda di prefill |

Su questo prefill la sottomissione prima degli embedding arriva tipicamente al primo router con 3,41 ms di mediana, contro 6,49 ms e lo strato 1 dopo gli embedding. Il refresh 32 è il più veloce fra le configurazioni GPU del singolo screening. Tale confronto è indicativo e i valori non dimostrano un ottimo universale.

I tool eseguono operazioni su file reali in directory temporanee. L'inventario legge due rapporti e salva i totali, l'edit applica un ticket e verifica impostazioni protette. Tutti gli esiti e la sequenza di richieste sono controllati dal relativo oracolo. Le pagine dei due shard GGUF sono campionate con `mincore` e risultano a zero prima dei bracci cold. La cache Windows sottostante non è controllata. Il tempo end-to-end include prefill, decode e strumenti. Il decode tool è calcolato da `prompt done` a `finish=tool_calls` nel server per le sole richieste che invocano strumenti. Gli argomenti possono arrivare in un'unica delta HTTP, perciò il loro timestamp misura quando il client può usare il tool.

| Task | Braccio | Cold, s | Warm, s | Prefill cold/warm, token/s | Decode tool cold/warm, token/s |
|---|---|---:|---:|---:|---:|---:|
| Inventario | MTP | 72,57 | 64,34 | 38,36 / 43,12 | 6,15 / 7,02 |
| Inventario | MTP + classico | 73,60 | 64,32 | 37,95 / 43,23 | 6,00 / 6,97 |
| Inventario | MTP + GPU | 74,01 | 64,23 | 37,61 / 43,26 | 6,04 / 7,00 |
| Edit | MTP + classico | 38,44 | 30,76 | 21,36 / 27,83 | 7,27 / 8,55 |
| Edit | MTP + GPU | 38,51 | 30,98 | 21,36 / 27,86 | 7,24 / 8,40 |

L'inventario produce 104 token in ciascuna esecuzione. Il tempo da richiesta all'argomento del primo tool a freddo è 23,50 / 24,33 / 24,79 s per B/classico/GPU. L'avvio server aggiunge rispettivamente 2,34 / 2,05 / 2,35 s. Il worker è già pronto. Entrambe le politiche di riuso completano 26 valutazioni nell'inventario, con mediane end-to-end di 0,426 ms per il classico e 4,682 ms per la GPU.

Il testo italiano senza strumenti esegue due richieste da 160 token per braccio, in due terne con ordine ruotato. I risultati HTTP sono identici per testo, stop e conteggi. Le velocità sono rapporti fra token e tempi server aggregati per replica, seguiti dalla mediana fra le due repliche. Il TTFT è misurato al primo contenuto. Nel report JSON, il confronto di work e output del runner è vuoto.

| Braccio | Prefill, token/s | Decode testuale, token/s | Due repliche, decode token/s | Cicli MTP a replica |
|---|---:|---:|---:|---:|
| Target | 24,21 | 10,83 | 10,73 / 10,93 | 0 |
| Target + MTP | 24,16 | 9,66 | 9,42 / 9,89 | 203 |
| Target + MTP + GPU | 23,82 | 9,73 | 9,62 / 9,83 | 203 |

La stima di circa 40 token/s in prefill o in una finestra breve non descrive il decode interattivo di questi task. Nel benchmark nativo con storia più lunga il decode è vicino a 12 token/s e la coda CPU/PCIe/SSD cambia fra i prompt. Nelle tool call ripartire i token fra l'arrivo del blocco completo degli argomenti e la fine HTTP produce numeri privi di significato. Il runner ora restituisce null per quella metrica nelle tool call e riporta il tempo interno del server.

## Estensione osservata oltre la coda addestrata

Su 16 origini con i 512 token veri disponibili, congelando la classifica media di +81…120 e confrontando il conteggio pesato classico sulla stessa storia. Recall calcolata come frazione dei riferimenti effettivi nei primi K esperti per layer, senza usare K nell'ammissione. È uno screening da un solo shard di laboratorio. Le origini possono essere vicine al dominio di addestramento. L'accuratezza su append di tool e paginazione a contesto lungo è un esperimento distinto.

| Finestra | Recall@32/64/90 classico | Recall@32/64/90 Mamba o coda mantenuta, % |
|---|---:|---:|
| +1…8 | 70,48 / 85,72 / 91,47 | 78,65 / 91,97 / 96,15 |
| +33…64 | 68,19 / 83,91 / 90,07 | 70,04 / 86,06 / 92,38 |
| +91…120 | 63,88 / 79,95 / 86,53 | 66,15 / 82,92 / 89,96 |
| +121…160 | 63,24 / 79,53 / 86,35 | 67,30 / 83,25 / 90,04 |
| +193…256 | 60,10 / 76,83 / 84,16 | 64,05 / 80,35 / 87,55 |
| +257…384 | 56,74 / 72,83 / 80,70 | 59,55 / 75,54 / 83,24 |
| +385…512 | 54,11 / 69,94 / 77,81 | 57,51 / 73,46 / 81,30 |

La variante che smorza la coda verso il classico perde parte del margine dopo +160. L'estensione mantenuta non assegna scadenze apprese oltre +120. Nel replay a gruppi di 256 il vantaggio su cache fissa vale circa lo 0,23% dei miss. Il vantaggio rispetto alla politica GPU che valuta il valore dall'inizio è 1 miss su 51.129.

La [matrice precedente CPU asincrona a 128K e 256K](mamba-ssd-hierarchical-prefetch.md#protocollo-128k-e-256k-sulla-rtx-3090) conserva le misure di Recall@32/64/90 e residenza per due quote VRAM, con RAM runtime, page cache e miss file separati. La matrice GPU di questo rapporto usa fino a 8.192 posizioni allocate e non sostituisce quei dati.

## Riutilizzo della lettura del router e sweep finale CUDA

Il percorso CUDA legge già gli ID per preparare trasferimenti e liste. L'osservatore copia la porzione utile da quel buffer host. Il fallback conserva la cattura precedente per layer che non materializzano gli ID in host. In audit, tutti i 2.360 passaggi di layer nel gate a chunk 256 usano il buffer host e coincidono con la cattura indipendente. La configurazione a 128 ne usa 2.680. Quella a 64 ne usa 3.200. Tutti i bracci a chunk 256 riproducono il target congelato bit per bit. A chunk 64 e 128 i candidati riproducono i rispettivi B con la stessa partizione. Passa anche il gate CLI indipendente per tokenizzazione, greedy, storage e sparse.

| Quota esperti | Chunk | Politica | Prefill, token/s | Decode, token/s | H2D ripetuti prefill + decode + MTP, GB |
|---|---:|---|---:|---:|---:|
| 6.927 MiB | 256 | MTP | 78,58 | 11,59 | 48,126 |
| 6.927 MiB | 256 | GPU, lettura separata | 77,66 | 12,19 | 48,084 |
| 6.927 MiB | 256 | GPU, lettura riusata | 79,51 | 12,27 | 48,084 |
| 6.927 MiB | 256 | GPU, dopo batch con coda fino a +512 | 79,96 | 12,31 | 48,074 |
| 6.927 MiB | 128 | MTP | 57,65 | 12,75 | 74,357 |
| 6.927 MiB | 128 | GPU | 57,10 | 12,42 | 74,318 |
| 6.927 MiB | 64 | MTP | 39,47 | 14,58 | 114,429 |
| 6.927 MiB | 64 | GPU, dopo batch | 39,21 | 15,07 | 114,415 |
| 10.390 MiB | 256 | MTP | 98,74 | 14,51 | 30,254 |
| 10.390 MiB | 256 | GPU | 98,10 | 14,61 | 30,211 |

Il test da 2.049 + 64 token è un campione per configurazione. Il controllo MTP a quota bassa e chunk 256 passa da 12,27 nel primo giro a 11,59 nel secondo, quindi lo scarto fra giri è simile a quello del confronto di decode più favorevole. La cattura riusata elimina operazioni ridondanti misurate e lascia invariati i byte H2D e le 79 ammissioni rispetto alla cattura separata. Il guadagno end-to-end richiede replica.

Le capacità previste sono 2.173 e 3.259 esperti completi, con 6.519 e circa 9.778 slot di proiezione effettivamente occupati nei log. I valori RAM di circa 7.905–7.914 e 7.951–7.997 sono slot di proiezione, per circa 8,9–9,0 GB riservati. Il totale letto tramite il percorso file scende da 66,33 a 50,78 GB aumentando la quota. Include le letture servite dalla page cache. La politica GPU risparmia 42.336.256 byte di H2D ripetuti in entrambi i confronti base. Il braccio con coda risparmia ulteriori 10.027.008 byte a quota bassa. Il prefill a chunk 64 trasferisce 127,96 GB di esperti contro 60,69 GB a chunk 256 con la medesima quota. Fra i tre chunk provati, 256 ha il prefill più veloce.

## Valutazione delle scelte

1. Il precedente ring premiava le copie anticipate anche quando il trasferimento era già assorbito dal calcolo o il prossimo layer avrebbe richiesto gli stessi pesi. Il rapporto fra byte anticipati e inviati è un contatore intermedio. I nuovi gate attribuiscono il risultato a byte ripetuti, tempi a fine prefill, decode e completamento del task.
2. Il classico usa meno tempo per calcolare e si adatta rapidamente agli output dei tool. Nel replay testuale Mamba ha più segnale sul prossimo uso. La matrice live mostra risultati vicini fra classico e GPU. Serve calibrare costo ed errore sul miss marginale, per fase, usando route di append tool distinte dai dati di addestramento.
3. La politica proposta protegge una metà del nucleo stable e promuove alla domanda, dalla RAM, al massimo una tripletta per layer e origine. Evita la copia da SSD su una semplice previsione. I limiti rendono il confronto leggibile e restringono quanto può decidere Mamba. La grande distanza dal futuro esatto nei piccoli gruppi del replay motiva una stima del costo del prossimo miss e una decisione accoppiata delle due quote. La latenza attesa deve pesare separatamente PCIe e file, includendo il caso in cui il caricamento è già nascosto.
4. Il prefill raggruppato a 256 righe ha un margine di riuso più piccolo. Frammentarlo per seguire ogni orizzonte aumenta le riletture. La finestra lunga può governare la permanenza in RAM e la conservazione attraverso turni, con la domanda confermata davanti a eventuale read-ahead. SSD→RAM predittivo e port CUDA nello stesso processo rimangono esperimenti distinti.

### Edit live con acquisizione finale

Entrambi i bracci applicano e verificano il ticket, eseguono quattro tool call e generano 111 token per task. I 114 cicli MTP complessivi hanno 102 prime accettazioni per braccio. Il runtime riusa 5.280 letture di route per il braccio GPU. Conta 577 promozioni e 544.800.768 byte in meno di trasferimenti ripetuti sommando cold e warm.

| Braccio | Cold, s | Warm, s | Primo argomento cold, s | Prefill cold/warm, token/s | Decode tool cold/warm, token/s |
|---|---:|---:|---:|---:|---:|
| MTP | 37,93 | 31,06 | 22,00 | 21,77 / 27,75 | 7,31 / 8,39 |
| MTP + GPU | 38,65 | 30,93 | 22,34 | 21,28 / 27,84 | 7,22 / 8,45 |

L'attivazione GPU rimane sperimentale. La GPU valuta la rete mentre Qwen prosegue e il punteggio può proteggere un esperto oltre un intervallo senza domanda. Nel confronto dei task, ridurre i caricamenti e migliorare il tempo end-to-end sono due risultati con margini diversi.

Il test testuale finale ripete una terna con le stesse richieste. A/B/G misurano 24,13 / 24,27 / 23,98 token/s di prefill e 10,66 / 9,91 / 10,17 token/s di decode. Il confronto strict coincide per tutte le richieste. G riusa 8.320 letture ID. Il passaggio da B a G recupera parte dello scarto dal target in questa terna. L'ordine ruotato del primo sweep e la nuova acquisizione sono registrati separatamente.

### Avvio del worker e memoria device

Tre processi nuovi, con inizializzazione CUDA, caricamento dei pesi, warm-up e cattura del grafo, pubblicano la socket dopo 2,720 / 1,992 / 1,909 s. La cache del checkpoint sul filesystem non è stata svuotata. Le prove cold dei task verificano la cache Linux dei GGUF e usano il worker già pronto. Sono due misure distinte. I pesi occupano 47,37 MiB. Dopo aver inizializzato il contesto CUDA, il worker misura 57,53 MiB di tensori allocati, 81,36 MiB di picco, 126 MiB di riserva PyTorch e 198 MiB di calo della memoria libera GPU. Le differenze delle letture globali fra processi in WSL includono il driver e il rilascio asincrono del contesto precedente. I due giri con idle stabile mostrano 452–458 MiB complessivi, mentre il primo parte dalla memoria del contesto in rilascio.

### Riproducibilità e chiusura

- Base `2fca07c8fb45c4fee06aae681e91bdb118bf54e3`, laboratorio `cc187445ca41633856b738a7edcffa19e5c5a99d`, training SSD-L con hash indicato sopra. SHA-256 dello shard di replay `dc313515716266bcf47aa7e6f5439edc1e7ee8b543ca0abd385852bb3b54348b`. Revisioni upstream nella sezione di ricerca.
- CUDA Qwen compilata con nvcc 12.4 per `sm_86`. Worker PyTorch 2.14.1+cu130 con runtime CUDA 13.0. Driver NVIDIA 617.42, kernel WSL2 6.18.58.1. I GGUF di riferimento sono quelli di `.test-tmp/qwen4-mamba/P0.OHRCpz/shards.sha256`. Il profilo è `P0.OHRCpz/profile.env`.
- Artefatti locali in `.test-tmp/qwen4-mamba`. `R0-reuse.ULvbfo` contiene la parità isolata CPU/GPU. `R1-matrix.1PU0Gn` contiene il primo sweep, `run.sh`, i log e i risultati HTTP strict. `R2-route-tap.gkNpew` contiene la build finale, due quote VRAM, sweep 64/128/256, confronto dei logits, edit e testo HTTP, i due replay, dettagli di avvio e `results.json`. Le liste complete dei comandi e degli hash sono accanto ai log. I benchmark CUDA sono seriali con il worker residente in tutti i bracci. Le prove CLI di velocità sono screening con page cache iniziale non pareggiata.
- Passano `make test-qwen4-reuse-gap test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget test-read-queue test-qwen4-expert-cache test-qwen4-plan`. Il unit test fa sopravvivere un esperto oltre il rank 90 a una domanda intermedia, poi lo demuove cambiando il forecast. Verifica hardware a parte nelle sezioni CUDA. Integrazione GPU a 128K/256K e altri backend `NOT_VERIFIED_ON_HARDWARE` per questa politica.
- Rimossi gli oggetti intermedi e deduplicate le frontiere identiche. Restano i tre eseguibili CUDA finali, circa 216 MiB in totale, per riprodurre le prove o estenderle ai contesti lunghi. Modello, fixture di riferimento, CSV e record delle richieste sono conservati. Il worker di qualifica è terminato e le socket di prova sono state rimosse.
