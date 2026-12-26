# Qualifica live delle teste Mamba SSD e dei task lunghi

Base inferenza `f5cf7f7af66415c48cd9d0434efcb73bffb4ad4a`. Base training `2fc2bd1b93c369b64b1aa537f0b83c2c1f409bf4`. La ripresa mantiene i checkpoint appresi e l'encoder già verificato. Il criterio di adozione richiede esiti dei task invariati, parità con il percorso esatto e vantaggio ripetibile sul tempo o sui trasferimenti utili.

## Audit prima della modifica di dispatch

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, `Qwen4MoeTextTopKRouter,Qwen4MoeTextGatedDeltaNet` e llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:src/models/qwen4exp.cpp` definiscono il calcolo causale e gli esperti effettivi. I token futuri noti entrano esclusivamente nella previsione delle copie. L'ordine aritmetico dei kernel e il router reale restano quelli di Qwen4. [Audit delle revisioni](mamba-ssd-reuse.md) · [Segnale dei token per il routing](https://arxiv.org/abs/2612.13265).
- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp` e antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12:ds4_cuda.cu:cuda_model_stage_read_from` illustrano durata dei buffer e priorità della domanda. La geometria e il formato della ricetta Strata Qwen4 V100 differiscono dal Q8_0 locale. Si riusa il ring ExMekh `ds4_qwen4_ring.cuh:ds4_gpu_qwen4_moe_prefill_ranked`, che considera RAM, page cache e copie in volo entro un budget derivato a runtime. [Profilo Strata](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md) · [SeqMoE](https://arxiv.org/abs/2609.12978) · [PDScope](https://arxiv.org/abs/2610.39216).
- Scheduler locale `ds4.c:qwen4_graph_forward_tokens` e `ds4_qwen4_mamba_observe.inc:qwen4_mamba_select,qwen4_mamba_poll`. La versione nuova del socket aggiunge fino a 1.024 ID del prompt inviati in un buffer privato del worker. La testa scelta restituisce due classifiche dense per layer. La prima valuta l'unione prevista entro il chunk corrente. La seconda valuta il riuso residuo nei token noti dopo il chunk. L'aggregazione usa il costo additivo `-log(1-p)` ricavato dai logits di presenza per finestra e pesa la frazione di finestra inclusa. L'ipotesi di indipendenza fra finestre è una stima per il ranking. Il massimo per layer normalizza il risultato senza saturare gli esperti con probabilità alta. Per lo staging si usano tutti i 256 valori. I cutoff di recall restano metriche.
- Versione 1 del socket e decode restano sui punteggi originali. Se la testa non dispone del suo intero orizzonte con token noti, la versione 1 resta utilizzabile. Un messaggio fallito si limita a disattivare la previsione per quella frontiera. Prompt con immagini e stato non equivalente restano esclusi. La validità è legata all'origine compensata dal reset già usato da ExMekh. I primi dati osservati possono essere vuoti all'inizio del prefill. La prova CUDA usa lo staging effettivo con gli stessi limiti nei tre bracci. Verifica prima la parità numerica e poi l’esecuzione dei task live.

- Riduzione dei trasferimenti della previsione a prompt noto. Il checkpoint nel ramo training `2fc2bd1b93c369b64b1aa537f0b83c2c1f409bf4:mtp_training/routing120/runtime_prefill_heads.py:prepare` usa profondità MTP e feature nulle. Il worker usa lo stesso input nella cattura del CUDA Graph. Il protocollo originale `f5cf7f7af66415c48cd9d0434efcb73bffb4ad4a:tools/qwen4_mamba_gpu_worker.py:Predictor.predict` deve ricevere quei dati per il decode. Per la richiesta con token noti, si possono fissare gli zeri una volta su GPU e inviare solo route, maschera e ID del prompt. Si evita la copia di 417.843 byte tra processi per richiesta. Il risultato numerico atteso si verifica con il test del protocollo, il riferimento isolato e il gate full-model. L'audit precedente su Transformers, Strata, llama.cpp e antirez/ds4 resta applicato ai kernel riceventi, dei quali qui si mantengono le operazioni.


## Prime prove CUDA delle due teste

Il gate indipendente Qwen4 Q8_0 passa tokenizzazione, greedy prefill/decode, parità con lettura da storage e caso QSA a 2.856 token. Le tre prove CLI con prefill da 2.049 token, chunk 256 e 64 token generati producono gli stessi dump completi. I due SHA-256, uguali nei tre bracci, sono `dba6eef026bac8c53ee7401bdfe032770839120d71e83d5a00e2ea9d7366b0ee` al termine del prefill e `57a9a4bce63507951b3f0dedb63218c1f2d153b30c72db258678a5b01e56fc32` al termine del decode. Le copie identiche condividono i blocchi fisici.

| Braccio | Prefill | Decode | Previsioni della testa | Layer mediano di pubblicazione | Tempo worker mediano |
| --- | ---: | ---: | ---: | ---: | ---: |
| MTP + SSD-L, controllo | 77,88 t/s | 11,83 t/s | — | — | — |
| +512 | 75,82 t/s | 11,87 t/s | 7 | 1 | 6,76 ms |
| +1024 | 74,66 t/s | 12,09 t/s | 5 | 1 | 9,74 ms |

A origine zero le nuove teste arrivano al layer 0. Nelle altre origini il modello esegue il primo layer mentre la previsione è in corso o pronta per essere raccolta. Il tempo fra invio e pubblicazione misura il punto di osservazione nel loop. Il tempo worker include IPC e attesa del processo che serve la GPU. Nessuno dei due coincide con tempo aggiunto sul percorso critico.

| Braccio | Recall@32/64/90 nei primi 120 token | Recall@32/64/90 nei 256 token | H2D anticipato | H2D poi usato |
| --- | --- | --- | ---: | ---: |
| Controllo SSD-L | 81,58 / 92,87 / 96,50% | 80,72 / 92,37 / 96,11% | 2,086 GB | 1,725 GB |
| +512 | 80,42 / 91,21 / 95,35% | 79,69 / 90,84 / 95,01% | 2,086 GB | 1,845 GB |
| +1024 | 79,68 / 90,50 / 94,68% | 78,89 / 90,16 / 94,36% | 2,086 GB | 1,812 GB |

Queste metriche usano i 156 record appaiati per posizione e layer in cui entrambe le teste avevano storia e orizzonte completo. La +512 offre circa 120 MB in più di copie utili a parità di staging, ma l’H2D complessivo del benchmark sale da 70,55 a 71,88 GB. Anche la quota automatica in RAM differisce fra i lanci. La misura evidenzia come coprire più esperti mancanti nello staging possa convivere con un throughput più basso e una Recall@K inferiore. Distingue tre domande operative, la qualità della classifica complessiva, i trasferimenti realmente utili e i millisecondi risparmiati. Per attribuire un effetto alla ritenzione dopo il chunk servono ablation staging-only e retention-only con pressione RAM parificata. Tenere entrambe le teste opt-in.




### Primo inventario live con le teste

Tutte le modalità completano letture, scrittura sul filesystem e conferma con gli stessi argomenti, conteggi e output. Il massimo contesto è 2.232 token. L’append effettivo è di 1.752 token e le teste sono pubblicate a partire dalla posizione 408. Prime pubblicazioni al layer 1 in entrambe le configurazioni.

| Braccio | Task iniziale | Task caldo | Prefill append iniziale / caldo | Decode tool nell’append, iniziale / caldo |
| --- | ---: | ---: | ---: | ---: |
| Controllo SSD-L | 73,48 s | 63,14 s | 34,59 / 33,63 s | 5,68 / 6,01 t/s |
| +512 | 71,87 s | 62,72 s | 34,45 / 33,38 s | 5,75 / 6,01 t/s |
| +1024 | 72,45 s | 63,04 s | 34,37 / 33,52 s | 5,71 / 5,98 t/s |

Un solo confronto a pressioni RAM automatiche e stato iniziale `cold_unknown`. Le variazioni nel prefill tool sono inferiori a 0,25 s e non replicano il rallentamento misurato nel prefill CLI. Il beneficio osservato nel task non basta per adottare un nuovo default. Dati in `heads/inventory/report.json`.



### Recall appaiata nel vero append tool

Sui 117 record comuni posizione × layer del giro tool con orizzonte integro per entrambe le teste, la quota RAM è 8.500 MiB e il ring anticipa 1,564 GB in ciascun braccio. Il campione riguarda il payload di inventario a 2.232 token complessivi, con un append di 1.752. Lo stesso confronto cold e warm produce le stesse classifiche e route, mentre cambia la disponibilità delle copie agli eventi.

| Braccio | Recall@32/64/90, primi 120 | Recall@32/64/90 su tutto il blocco | H2D anticipato poi usato |
| --- | --- | --- | ---: |
| Controllo SSD-L | 49,65 / 70,83 / 81,64% | 49,99 / 70,87 / 81,57% | 1,487 GB |
| +512 | 43,60 / 63,87 / 75,09% | 42,61 / 62,67 / 73,74% | 1,467 GB |
| +1024 | 40,75 / 60,57 / 72,20% | 39,62 / 59,04 / 70,60% | 1,451 GB |

Le teste sono state addestrate su un corpus pilota di documenti. Le righe di inventario, i delimitatori dei tool e il criterio di costo cumulato possono cambiare la distribuzione osservata rispetto al controllo. Il confronto non separa queste cause. Le regressioni sul ranking nel tool rafforzano la scelta di non attivare le teste di default. Una testa successiva va qualificata con intere sessioni tool tenute fuori dal training e supervisione sul costo dei miss per tier, oltre alla presenza. [Log delle tre modalità](../../../.test-tmp/M-long-sgz5tp6z/heads-cold/).


### Diagnosi dello stato cold del worker

Nel benchmark delle teste `mincore` riporta 131.944 pagine del primo shard residenti e zero nel secondo anche dopo `POSIX_FADV_DONTNEED`. Sono circa 515 MiB, coerenti con il mapping della tabella Q8_0 che `2fc2bd1b:mtp_training/routing120/runtime_prefill_heads.py:FrozenQwenEmbedding.metadata` percorre per verificarne lo SHA-256. Il campione è `cold_unknown`. La pagina del manuale Linux separa `MADV_DONTNEED` sul mapping da `POSIX_FADV_DONTNEED` sul file. Il primo rimuove il riferimento del processo per una mappa a sola lettura. Il secondo permette al benchmark di controllare l’effettiva residenza Linux con `mincore`. L’audit di llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:src/llama-mmap.cpp` separa mapping e prefetch attraverso range lazy, con un obiettivo di gestione della residenza simile. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp` separa la lettura dall’uso in GPU. Non si trasferiscono modifiche al router di Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` o ai kernel di ExMekh. Si mantiene il mapping esatto e si rilasciano solo i riferimenti locali alle pagine dell’embedding dopo la verifica. Si qualificano l’hash, il lookup identico nel GGUF e il nuovo campione `mincore` prima di interpretare i tempi cold. [madvise](https://man7.org/linux/man-pages/man2/madvise.2.html) · [posix_fadvise](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html) · [Mapping di llama.cpp](https://github.com/ggml-org/llama.cpp/blob/bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec/src/llama-mmap.cpp).


Il commit training `b21009b43dcf52a0a16acd2d094d5d559b67ce68` contiene il loader e i moduli sorgente minimi del worker, verificati con un checkout isolato. Sul fixture Q8_0 a offset non allineato, hash e lookup sono identici e il campione passa da 1.089 a zero pagine dopo il rilascio del mapping e la richiesta di eviction del file. La ripetizione `qualify_heads_cold.py` riavvia il worker per ogni misura HTTP, parifica la quota RAM del laboratorio a 8.500 MiB e prova anche la +512 con invio dopo gli embedding. La quota adattiva resta quella usata nella matrice rappresentativa. I checkpoint e i GGUF conservano le identità precedenti.



### Replay del valore della residenza

Il replay precedente `f5cf7f7a:docs/performance/qwen4-35b/mamba-ssd-followup.md` mostra che ammettere più candidati riduce i miss simulati e aumenta le sostituzioni. Nel test hardware la stessa ammissione libera aumenta i trasferimenti. H-OPT impone la scadenza del prossimo accesso e precedenza alla domanda, con un peso per le code. Lykouris e Vassilvitskii dimostrano il vantaggio di combinare un controllo classico con l’oracolo in cache a pagine omogenee. La garanzia teorica non si applica direttamente quando demozione, richieste batched e tier introducono costi diversi. PreScope ottimizza il prefetch considerando la contesa fra layer. I suoi risultati con layout e carichi diversi non determinano il budget di ExMekh. [H-OPT](https://arxiv.org/abs/2612.35846) · [Competitive Caching](https://proceedings.mlr.press/v80/lykouris18a.html) · [PreScope](https://arxiv.org/abs/2509.23638).

La variazione offline mantiene route Transformer, geometria e sorgente invariate. Per ogni esperto e frontiera stima il primo uso successivo al gruppo: `p_t = 1 - (1 - q_t)^8`, `P(T=t) = p_t ∏_{s<t}(1-p_s)`. Il valore sconta `P(T=t)` con emivita di 32 token e confronta il trasferimento evitabile con il costo della sostituzione. Usa tutti i 120 passi e tutti i 256 esperti. Il confronto usa gli stessi slot, ancore e pin del replay precedente, quote 53 e 82, e include un controllo classico, la versione Mamba a blocchi e l’oracolo vincolato. Il costo normalizzato è `miss + ρ × sostituzioni` per confrontare sensibilità al traffico. `ρ` è ipotetico e non è una stima hardware. Un eventuale passaggio al runtime richiede costo per tier misurato e audit della sostituzione nativa.




### Limite offline per evitare ricariche

Un esperto richiesto alle posizioni `i` e `j` produce un intervallo di riuso `[i,j)`. Tenerlo residente per tutto l’intervallo elimina una futura ricarica. Se due intervalli si sovrappongono, ognuno consuma uno slot. Si preallocano le ancore, si crea un nodo per frontiera e si invia una unità di flusso per slot disponibile. Un arco di bypass fra frontiere successive costa zero. Ogni arco di riuso ha capacità uno e costo pari al negativo della ricarica evitata. Il flusso di costo minimo dà il limite offline dei benefici in questa geometria con triplette di taglia uguale. Tratta la fine del gruppo come il punto di rilascio degli slot. I costi nel confronto pesato sono unità simulate, classificate dallo storico iniziale. PCIe condiviso, latenza esposta, pin fisici e deadline di copia introducono vincoli aggiuntivi nel runtime. Il limite offline quantifica margine di miglioramento, senza prevedere token/s. [Scheduling di cache e prefetch con flusso](https://www.sciencedirect.com/science/article/abs/pii/S0166531620300699).


Il replay su quattro record e quattro layer campionati (0, 13, 26 e 39) ha 256 celle sperimentali. Con costo uniforme, il flusso coincide sempre con il criterio di scartare l’esperto usato più lontano nel futuro. Con miss in RAM pari a 1 e miss file pari a 5, il flusso riduce il costo simulato del 10,6–15,7% rispetto allo stesso criterio, pur usando identica capacità, ancore e lista completa di usi futuri. Per esempio, a quota 53 e gruppo 4 si passa da 10.664 a 9.207 unità. A quota 82 e gruppo 4 si passa da 7.261 a 6.123. I costi distinti favoriscono la conservazione di un esperto costoso da ricaricare anche se un altro esperto verrà usato leggermente prima. Il passo per un candidato online è stimare il costo esposto del tier raggiungibile dopo l’espulsione, poi applicarlo alla distribuzione del prossimo uso. La recency e i residenti fissati proteggono contro errore di previsione e pressione di RAM. Questi risultati sono un limite offline relativo al modello simulato, senza implicazioni dirette sui tempi del task. [Risultati a costi uniformi e pesati](../../../.test-tmp/M-long-sgz5tp6z/replay-reuse-flow.csv).

### Risultato del replay del prossimo uso

Quattro record tenuti fuori dal controllo iniziale. La geometria 2/4 approssima i piccoli gruppi del verifier. Le unità sono triplette mancanti / sostituzioni. La stessa funzione esegue domanda, pin e soglie in tutti i bracci. La variante usa una posizione dopo il gruppo, mentre il controllo legge la posizione prima del gruppo. Il confronto include l’effetto congiunto di granularità e ancoraggio.

| Gruppo / slot per layer | Classico, 1 swap | SSD-L a blocchi, 1 swap | Prossimo uso, 1 swap | Prossimo uso, 4 swap | SSD-L a blocchi, tutti | Prossimo uso, tutti |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 / 53 | 126.430 / 2.472 | 123.540 / 2.360 | 123.527 / 2.343 | 107.235 / 6.176 | 97.245 / 10.355 | 97.570 / 9.756 |
| 2 / 82 | 81.467 / 2.414 | 77.875 / 2.383 | 77.788 / 2.362 | 60.901 / 6.226 | 51.535 / 10.440 | 51.789 / 9.889 |
| 4 / 53 | 111.797 / 2.466 | 109.769 / 2.342 | 109.305 / 2.304 | 96.756 / 5.996 | 90.560 / 9.852 | 90.835 / 8.988 |
| 4 / 82 | 71.943 / 2.403 | 68.641 / 2.381 | 68.270 / 2.357 | 55.256 / 6.120 | 48.885 / 10.127 | 49.086 / 9.398 |
| 128 / 53 | 39.007 / 540 | 38.884 / 560 | 38.853 / 561 | 38.331 / 1.302 | 38.362 / 1.455 | 38.284 / 1.389 |
| 256 / 53 | 26.230 / 213 | 26.217 / 252 | 26.213 / 249 | 26.140 / 545 | 26.146 / 579 | 26.135 / 574 |

Con una sostituzione per finestra il vantaggio rispetto alla politica Mamba esistente è al massimo circa 0,54% sui miss per gruppi 2 e 4. Ammettere quattro candidati aumenta le sostituzioni di circa 2,6 volte. La variante senza limite paga meno espulsioni del controllo corrispondente e incrementa leggermente i miss nel verifier. Per gruppi lunghi, un costo di sostituzione equivalente a un miss rende la modalità aggressiva peggiore del criterio conservativo. Mantenere lo scheduler attuale e limitare le ammissioni finché il replay per tier non può attribuire costo direttamente alla coda. Misure dei gruppi 1/8/128/256 in `replay-next-use.csv` e 2/4 in `replay-next-use-verifier.csv`. Il documento non attribuisce a queste stime vantaggi misurati sulla GPU.

Con chunk di 2.048, la testa +512 o +1024 vede solo la prima parte dei token del blocco, e non può valutare la ritenzione dopo il blocco corrente. La misura CLI precedente mostra 77–78 token/s per chunk 256 contro circa 201 per chunk 2.048. Suddividere il prefill per farlo coincidere con il training sacrificherebbe il riuso batched già disponibile. Per un intervento efficace sul percorso lungo, conviene separare il calcolo dei pesi di un blocco dal momento in cui si inviano e valutare prefetch di layer futuri con tempo di arrivo misurabile. Il confronto necessario è staging di copie con scadenze contro un controllo con gli stessi slot e la stessa banda, distinguendo la ritenzione dopo il router. Le code devono dare precedenza ai pesi richiesti. Le due teste live hanno benefici troppo piccoli per stabilire una scelta su tale percorso.




### Calibrazione della presenza oltre la recall

La distribuzione normalizzata dell’SSD-L dà un punteggio marginale per ciascun esperto e passo. La formula attuale `1-(1-p)^8` è un’approssimazione con ripetizione, mentre il router attiva otto esperti distinti. Il Gumbel Top-k è un modo per campionare senza ripetizione da probabilità note. Campionarlo in inferenza aggiungerebbe costo e non riprodurrebbe il router esatto. Nel replay abbiamo provato un’alternativa deterministica `q=1-exp(-αp)` con una costante scelta affinché `Σq=8`, e il controllo `q=min(8p,1)`. Per tener conto della correlazione fra passi si applica un fattore globale all’aggregazione della log-survival, scelto su quattro record e misurato sugli altri quattro. [Gumbel Top-k](https://proceedings.mlr.press/v97/kool19a.html).

| Orizzonte | Brier SSD-L corrente | Brier SSD-L ricalibrato | Brier marginali a somma 8 ricalibrati | Recall@32/64/90 corrente |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0,05366 | 0,05393 | 0,05373 | 81,34 / 92,95 / 96,59% |
| 32 | 0,09335 | 0,09029 | 0,09220 | 74,63 / 88,67 / 93,84% |
| 64 | 0,11025 | 0,10497 | 0,10390 | 72,60 / 87,16 / 92,69% |
| 90 | 0,11351 | 0,10641 | 0,10562 | 71,78 / 86,53 / 92,23% |
| 120 | 0,11684 | 0,10850 | 0,10803 | 70,79 / 85,69 / 91,57% |

Per 120 passi la ricalibrazione stima 104,66 esperti distinti per layer contro 105,67 osservati. La recall cambia meno di 0,02 punti percentuali con il vincolo sulla cardinalità. Questo rende la calibrazione plausibile quando un valore assoluto decide se una copia costa più del miss evitato, ma lascia quasi invariato l’ordinamento. Non applicare automaticamente il fattore alle nuove teste, che hanno già una supervisione di presenza per intervalli e un’altra distribuzione di input. Replay CPU, 5.040 record di configurazione da otto segmenti, senza nuovo addestramento. [Dati](../../../.test-tmp/M-long-sgz5tp6z/replay-presence-calibration.csv).


### Ammissione pesata e costo della gerarchia

Quattro record dell’analisi online separati dai primi quattro. In base allo storico iniziale, i 128 esperti più frequenti di ogni layer sono attribuiti alla RAM (costo 1), gli altri al file (costo 5). Per rappresentare una stima attenuata, il valore di ritenzione usa la radice quadrata del costo. Il prezzo delle ricariche è simulato e la RAM è statica. Queste condizioni permettono di misurare la direzione dell’effetto, senza stimare tempi assoluti.

| Gruppo / quota | Prossimo uso, max 4: miss / costo | Con costo, ammissione dopo ogni miss | Con costo, candidati già in RAM |
| --- | ---: | ---: | ---: |
| 2 / 53 | 107.235 / 258.391 | 115.848 / 231.388 | 115.729 / 333.245 |
| 2 / 82 | 60.901 / 184.233 | 64.770 / 166.314 | 75.156 / 292.672 |
| 4 / 53 | 96.756 / 232.220 | 105.465 / 202.893 | 103.173 / 290.609 |
| 4 / 82 | 55.256 / 166.236 | 59.091 / 146.531 | 66.398 / 253.834 |

Il criterio pesato può accettare più miss a basso costo per evitare ricariche da file. Con la RAM statica la regola di ammettere solo pesi in RAM rimuove proprio i candidati costosi, e il vantaggio si perde. Con quattro ammissioni il costo pesato del primo candidato scende del 9,7–12,6% e aumenta il numero grezzo di miss. La prova non include il costo della sostituzione. [Replay pesato](../../../.test-tmp/M-long-sgz5tp6z/replay-weighted-next-use.csv).

Il percorso attuale `f5cf7f7a:ds4_qwen4_reuse.cuh:expert_reuse_apply` accetta solo triplette confermate e interamente in RAM e protegge dai miss da file che bloccherebbero la coda critica. `ds4_qwen4_ring.cuh:ds4_gpu_qwen4_moe_prefill_ring_tensor` trasferisce invece in staging una mancanza su domanda, con eventi prima di riutilizzare i buffer. Una variante per il prefill potrebbe promuovere una copia già in staging, mediante D2D in uno slot residente scelto all’arrivo del router. La copia D2D deve attendere la disponibilità dello slot, preservare la demozione asincrona, mantenere la sorgente fino al completamento e pubblicare la tripletta intera. La seconda variante prenota lo slot vuoto prima della copia demand e scrive direttamente lì, usando la stessa istanza di trasferimento. Per decidere servono trace di vittime, costi e attese per tier misurati sul percorso critico, più un gate di streaming, reclaim e parità. Restano valide le proprietà di priorità e durata di Strata e antirez/ds4 discusse nell’audit precedente. La prova offline non autorizza lo scheduling aggressivo né una modifica ai pesi o alla matematica dei kernel.


### Ripetizione con cold start verificato

Prima di ogni server entrambe le shard risultano a zero pagine Linux, anche dopo l’avvio del worker. Quota RAM controllata 8.500 MiB. L’inventario conserva argomenti ed esito identici. Le tabelle distinguono il tempo del primo avvio del worker da quello del server. I risultati cold sono processi nuovi e shard Linux fredde. I tempi delle letture reali del sistema host restano separati.

| Braccio | Worker / server | Inventario cold / warm | Prefill append cold / warm | Decode tool append cold / warm |
| --- | ---: | ---: | ---: | ---: |
| Controllo SSD-L | 2,41 / 2,03 s | 74,02 / 68,25 s | 34,84 / 34,64 s | 5,16 / 5,22 t/s |
| +512 | 2,60 / 2,02 s | 72,56 / 68,09 s | 34,75 / 34,46 s | 5,24 / 5,28 t/s |
| +1024 | 2,82 / 2,15 s | 75,46 / 68,35 s | 35,27 / 34,68 s | 5,10 / 5,18 t/s |

Nel benchmark CLI ripetuto a quota identica il controllo misura 78,20 token/s di prefill. La +512 misura 74,83 prima degli embedding e 74,94 dopo. I due invii conservano sette pubblicazioni su sette, con layer mediano 1 e logits identici. La +1024 misura 74,32 token/s. Spostare l’invio influisce poco su questo carico. Il prefill tool breve mostra un vantaggio di 0,08–0,17 s per la +512 nella seconda prova. Il prefill testuale mostra invece una regressione in entrambe le prove. Manteniamo il controllo SSD-L e i due flag sperimentali. [Dati e log](../../../.test-tmp/M-long-sgz5tp6z/heads-cold/).



### Audit dell’ablation staging e ritenzione

Nella build `353483e8`, `ds4_qwen4_ring.cuh:ds4_gpu_qwen4_moe_prefill_ring_tensor` salta tutta la ritenzione di un layer quando il piano ranked ha occupato almeno uno slot. Questo impedisce di usare il punteggio dopo il chunk anche per gli esperti che non sono stati anticipati. Gli offset con copie anticipate sono memorizzati per esperto in `ring_ahead.copied`. Il ring può ammettere una sola tripletta confermata fra le altre, escludendo interamente i candidati già anticipati per non richiedere un secondo H2D. La ritenzione conserva i pin del gruppo corrente, il nucleo stabile per layer, i controlli sulla presenza in RAM e gli eventi del copy stream. La variante separata permette di distinguere l’effetto delle due classifiche. Rimane possibile confrontare il dispatch con stato precedente, con solo staging, con sola ritenzione e con entrambi.

Nel replay di Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp:42–57`, issuer e consumer devono concordare su quali eventi attendere prima di riusare i buffer. Il percorso `antirez/ds4@68112aaa8e8edefd8657d7f7a648c8f98666ed12:ds4_cuda.cu:cuda_model_stage_read_from` distingue offset allineati e letture buffered. In ExMekh si riutilizza la stessa copia prestabilita, con o senza promozione, e si mantiene la sorgente corrente di ogni proiezione. In Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter` top-k e routing assumono esattamente il valore del router. In llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:src/models/qwen4exp.cpp:1244` `build_moe_ffn` riceve `n_expert_used` dal modello. Qui si cambia il possesso dei pesi immutabili dopo il router, conservando il loro ordine di lettura, il calcolo Q8_0, le somme e l’ordine di pubblicazione degli eventi del ring. [Strata](https://github.com/Niko1221/Strata/tree/3f72fa282604d2405e00a73c928c5076bc0c0df0) · [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec/src/models/qwen4exp.cpp).


Configurazioni del confronto con `DS4_QWEN4_MAMBA_PREFILL_HORIZON=512` e worker avviato con entrambe le teste. `auto` conserva la politica preesistente: se lo staging ha successo si usa la lista per il blocco corrente. In assenza di staging il runtime può applicare la ritenzione al blocco successivo. `off` esclude il punteggio di ritenzione della testa quando è disponibile. `combined` consente alla ritenzione di considerare anche i layer che stanno usando il ring, escludendo i candidati con byte già anticipati. L’opzione `DS4_QWEN4_MAMBA_GPU_PREFILL=0` permette di isolare la ritenzione. Se l’orizzonte completo non è noto, il percorso precedente continua a gestire la frontiera.

| Braccio | Staging ranked | Modalità ritenzione |
| --- | --- | --- |
| Controllo dell’ablation | 1 | `auto` |
| Solo staging | 1 | `off` |
| Solo ritenzione | 0 | `combined` |
| Entrambi | 1 | `combined` |

La build CUDA e i quattro contratti memoria CPU passano. Il test di gap verifica che il candidato con valore maggiore, già anticipato, non sia ricaricato, mentre un esperto confermato senza copia anticipata può occupare lo slot. La matrice lunga usa il binario congelato precedente e non include questa ablation. La build sul branch sperimentale ha usato CPU a priorità bassa mentre era attivo il giro caldo B a 256K con quota stretta. Il controllo GPU per la variante combinata viene eseguito separatamente. [Log build](../../../.test-tmp/M-long-sgz5tp6z/combined-build.log).



Il gate indipendente e quattro confronti CLI da 2.049 + 64 token sono passati con hash dei logits e token identici. Ogni braccio pubblica sette previsioni della +512. Il prefill misura 77,13 / 78,03 / 81,74 / 78,47 token/s in ordine controllo, staging, ritenzione, combinato. Le promozioni effettive sono 79 in ogni braccio e avvengono tutte al decode. Le valutazioni con score disponibile passano da 341 nel controllo a 615 con la combinazione. In questi input nessuna ammissione della nuova coda prefill supera i vincoli di quota, vecchiaia e domanda. I risultati misurano il costo dei percorsi e dello staging, senza stabilire un vantaggio della ritenzione. Il nuovo test isolato esercita la combinazione a politica efficace con una tripletta già anticipata, e verifica che resti esclusa dalla promozione. L’inventario HTTP viene rilanciato in quattro processi separati dopo che il primo avvio ha rifiutato il gruppo di quattro bracci. La replica usa lo stesso inventario e riavvia il worker per ogni cold start. [Log dell’ablation](../../../.test-tmp/M-long-sgz5tp6z/combined-heads/).


La ripetizione HTTP per braccio passa con zero pagine dei due shard Linux residenti all’avvio, stessi argomenti ed esiti a 2.232 token complessivi. La combinazione effettua 185 promozioni nelle frontiere in cui lo staging risulta attivo. Il braccio di sola ritenzione ne effettua 188 nelle frontiere della testa. Il test di gap verifica che le promozioni non usino i pesi già copiati per il gruppo.

| Braccio | Task cold / warm | Prefill append cold / warm | H2D esclusivo per richiesta, cold / warm |
| --- | ---: | ---: | ---: |
| Controllo dell’ablation | 73,82 / 68,45 s | 34,70 / 34,70 s | 145,57 / 140,72 GB |
| Solo staging | 73,68 / 68,12 s | 34,70 / 34,54 s | 145,57 / 140,72 GB |
| Solo ritenzione | 72,27 / 67,57 s | 34,08 / 33,93 s | 143,96 / 139,20 GB |
| Combinato | 73,98 / 68,16 s | 34,72 / 34,34 s | 144,54 / 139,75 GB |

L’effetto più favorevole nel singolo inventario viene dalla ritenzione, con circa 1,5 GB di H2D in meno negli intervalli contabilizzati rispetto allo staging e un append caldo più rapido di 0,61 s. La combinazione riduce il traffico di circa 1 GB mantenendo la latenza quasi uguale. Questi risultati, il rallentamento CLI della +512 contro SSD-L e la recall inferiore nel tool lasciano le teste e il percorso combinato sperimentali. [Dati e gate del task HTTP](../../../.test-tmp/M-long-sgz5tp6z/combined-heads/http-ablation/).

## Matrice tool a contesto lungo

> **Correzione del 26 dicembre.** Le colonne H2D per richiesta misurano i soli intervalli contabilizzati dal server. Nelle sette celle con MTP escludono l’intera fase MTP. A include il decode ordinario. Per confrontare i byte totali tra configurazioni usare il [riepilogo per fase a fine processo](mamba-ssd-traffic-review.md#confronti-corretti). Tempi e token/s restano validi. I log storici non permettono di ripartire i byte MTP tra freddo, caldo e prosa.

La fixture inventario effettiva usa due file letti tramite tool prima della scrittura del totale. 2.660 o 5.280 righe archivio per file mirano a un massimo del prompt interamente elaborato vicino a 128K o 256K. Il runner registra la lunghezza effettiva. I bracci A target, B MTP e C MTP + Mamba SSD usano il medesimo binario di controllo, la frontiera tool opt-in, chunk 2.048, due quote esperti, warm-up uguale del worker e le stesse fixture. Ogni sessione misura un processo appena avviato con Linux file cache campionata, seguito dal secondo task sequenziale sullo stesso processo. Il timeout di lettura esteso riguarda il client dei benchmark. [Risultati precedenti](mamba-ssd-followup.md).

### Calibrazione e prima cella verificata

Inventario multistep con lettura dei due report, scrittura sul filesystem e conferma finale. Le righe di archivio sono ripetitive e servono a parificare i contesti. Il workflow e gli effetti dei tool sono eseguiti e verificati. La distribuzione testuale dell’archivio può favorire la località e non rappresenta una misura generale su documenti lunghi. Il tokenizer Qwen4 conta 131.053 token nei due file da 2.660 righe e 262.053 nei due file da 5.280 righe, prima dei delimitatori dei tool.

| Cella | Stato Linux dei pesi | Prompt massimo | Prefill append tool | Decode nell’append | Primo argomento tool lungo | Task |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128K, quota auto, B, freddo | 0 di 14.646.786 pagine residenti prima dell’avvio | 131.552 | 131.072 token in 410,98 s | 7,57 token/s | 418,31 s | 440,25 s |
| 128K, quota auto, B, caldo | Secondo task sullo stesso server | 131.552 | 131.072 token in 397,33 s | 9,85 token/s | 402,97 s | 415,49 s |

Avvio server 2,35 s. Nel primo turno breve la stessa cella misura 9,94 / 19,29 token/s e 18,09 / 8,91 s al primo argomento. I token/s provengono dai token emessi e dalla durata di decode del server, perché lo stream può restituire gli argomenti tutti insieme. Il risultato atteso `{ALDER: 50, BIRCH: 42, TOTAL: 92}` è confermato in entrambi i task. Il dato cold riguarda la page cache Linux in WSL. Rimane il limite della cache del sistema Windows. Il binario di controllo ha SHA-256 `9c2dfe2e9562f1beee8d5598d91ae2a7ed631ff08297a49fd49797aeb2a0dada`.


Le misure successive usano lo stesso modello, profilo e workload. Alla quota automatica, A target-only completa l’inventario 128K in 421,22 s cold e 396,18 s warm, contro 440,25 e 415,49 s con B MTP. Il decode del turno lungo misura 8,71 e 12,09 token/s con A, contro 7,57 e 9,85 con B. Il follow-up di sola prosa a 131.615 token con A misura 16,13 token/s dopo il primo delta. Il braccio B iniziale precede l’aggiunta del follow-up alla fixture.

C a 256K con quota automatica completa entrambi gli inventari a prompt massimo 262.552 token. Il prefill di 262.072 token misura 1.553,46 / 1.538,33 s cold/warm e il decode del turno 7,76 / 9,30 token/s. Task 1.584,25 / 1.556,93 s. Il follow-up di prosa a 262.615 token misura 13,31 token/s a caldo. Le due celle lunghe iniziali con C campionano a multipli di 2.048. Il prefisso 408 sposta le frontiere e impedisce il campione della residenza. La cella C a 128K con quota fissa campiona la frontiera effettiva 131.480. Il benchmark CLI precedente conserva Recall@32/64/90 e conteggio dei tier su tutte le quattro coppie contesto-quota. [Cella 128K target](../../../.test-tmp/M-long-sgz5tp6z/live-128-auto-A/inventory/report.json) · [Cella 256K Mamba](../../../.test-tmp/M-long-sgz5tp6z/live-256-auto-C/inventory/report.json).


### Primo confronto completo, 128K con quota automatica

| Braccio | Inventario cold / warm | Prefill append cold / warm | Decode tool append cold / warm | H2D esclusivo per richiesta, cold / warm | Picco esperti VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · target | 421,22 / 396,18 s | 392,59 / 379,62 s | 8,71 / 12,09 t/s | 805,87 / 795,29 GB | 14,47 GiB |
| B · MTP | 440,25 / 415,49 s | 410,98 / 397,33 s | 7,57 / 9,85 t/s | 824,40 / 817,99 GB | 14,08 GiB |
| C · MTP + SSD-L | 408,94 / 385,14 s | 379,36 / 367,56 s | 8,13 / 10,08 t/s | 757,56 / 740,12 GB | 14,08 GiB |

Esiti e transcript dell’inventario identici. Nei due inventari 128K, B e C verificano gli stessi 106 primi draft e ne accettano 96. Nel turno lungo sono 25 su 29 in tutte le combinazioni. Il vantaggio di C nel task si osserva con le medesime accettazioni MTP. C impiega il 7,11% / 7,30% in meno di B e riduce l’H2D osservato negli intervalli contabilizzati dell’8,11% / 9,52%. Anche rispetto ad A termina prima in questa coppia (circa 2,9% / 2,8%). A conserva il vantaggio sul decode tool e sul follow-up di sola prosa a caldo, 16,13 contro 14,31 token/s. Nei due bracci MTP con stessa capacità nominale automatica il picco di VRAM esperti coincide. Il braccio A dispone di circa 0,39 GiB di esperti in più. La quota bloccata è necessaria per isolare questa differenza. Le conclusioni riguardano il singolo inventario su una RTX 3090. [Matrice aggiornata](../../../.test-tmp/M-long-sgz5tp6z/matrix-summary.md) · [Dati 128K C](../../../.test-tmp/M-long-sgz5tp6z/live-128-auto-C/inventory/report.json).




### Capacità fisica e significato dei cutoff

Una tripletta gate/up/down Q8_0 della geometria locale occupa 3.342.336 byte. Le 10.240 triplette richiederebbero circa 31,88 GiB per i soli esperti, già oltre i 24 GiB fisici della RTX 3090. La memoria disponibile dopo pesi fissi, PLE, KV e spazi di lavoro determina le quote effettive. Il percorso ranked con SSD-L passa 256 punteggi per layer. Può copiare in VRAM le triplette ammissibili entro il pool di staging e inoltrare letture limitate a RAM runtime o page cache per il resto. Per ogni layer termina quando ha esaurito budget di staging, richieste di lettura e advice. La versione stabile ammette in residenza solo candidati confermati dalla domanda, sotto le sue condizioni di protezione. Le recall a 32/64/90 usano i cutoff solo a fini diagnostici. Un miss file indica una proiezione non disponibile interamente nelle altre copie campionate. La lettura fisica si valuta con i contatori separati del processo.


### Collegamento PCIe locale sotto carico

Con la RTX 3090 al 72–98% di utilizzo durante il prefill 256K con quota 10.390 MiB, otto interrogazioni NVML in WSL indicano PCIe Gen4 ×2 corrente e Gen4 ×16 massimo. Una lettura nativa Windows conferma Gen4 ×2 con utilizzo 97%. Anche le proprietà PnP del dispositivo riportano 2 corsie correnti e 16 massime, sotto la porta CPU Intel A70D. Il manuale MSI della MAG Z790 TOMAHAWK MAX WIFI documenta la porta grafica primaria fino a ×16 e la riduzione a ×8 con l’SSD in M2_1. La ripartizione riportata dal manuale lascia aperta la causa delle due corsie osservate. [Manuale MSI](https://download.msi.com/archive/mnu_exe/mb/MAGZ790TOMAHAWKMAXWIFI_EN.pdf#page=29). `nvidia-smi dmon -s t` osserva più campioni RX fra 3.474 e 3.582 MB/s. Il tetto teorico Gen4 ×2 con codifica 128b/130b e senza overhead dei pacchetti è circa 3,94 GB/s per direzione. La larghezza corrente e i burst di RX documentano quanta pressione possono esercitare i trasferimenti aggiuntivi su questa macchina. La causa della negoziazione e le prestazioni con una configurazione fisica diversa restano da accertare. Questo dato non attribuisce da solo la differenza di throughput decode, che dipende anche da KV, MTP e fase. [Limite per direzione PCI-SIG](https://pcisig.com/sites/default/files/files/PCI-SIG-Seamless_Transition_to_PCIe_5.0_in_System_Implementations_FINAL.pdf#page=6) · [Specifiche dei contatori NVIDIA](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [Campione NVML](../../../.test-tmp/M-long-sgz5tp6z/pcie-link-under-load.csv) · [RX/TX osservati](../../../.test-tmp/M-long-sgz5tp6z/pcie-dmon-under-load.log).



### Interpretazione del throughput a contesto lungo

Nel turno di append con C, il traffico KV su PCIe passa da 82,62 GB a 128K a 463,11 GB a 256K con quota automatica e finestra KV residente di 32.768. L’H2D degli esperti passa da 722,24 / 715,22 GB cold/warm a 1.468,46 / 1.450,72 GB. Nel prefill 256K di C, la mediana dei chunk passa da 349,40 a 117,44 t/s tra la prima e l’ultima fascia da 32K token a freddo. La configurazione del KV e la lunghezza effettiva del contesto vanno quindi registrate anche quando l’esperimento cambia solo la residenza degli esperti.

| Braccio e contesto | H2D esperti decode e verifica per token | Ricariche incluse | Tetto aritmetico del solo link ×2 |
| --- | ---: | ---: | ---: |
| 128K auto A | 104,88 MB | 102,40 MB | 37,55 t/s |
| 128K auto B | 148,59 MB | 142,84 MB | 26,50 t/s |
| 128K auto C | 129,47 MB | 124,88 MB | 30,42 t/s |
| 256K auto C | 143,49 MB | 139,02 MB | 27,45 t/s |

Le quote derivano dal riepilogo `Qwen reuse traffic` in `ds4_qwen4_cuda.cuh:expert_transfer`. La seconda colonna somma i byte delle fasi decode e verifica. Le ricariche contano offset già visti dopo l’avvio del server, incluso il prefill. Per la tabella si dividono i byte per i token completati, includendo il follow-up di prosa dove presente. A e C includono 128 token del follow-up, mentre B copre solo i 208 token dei due inventari. Perciò è una diagnosi del limite di trasferimento per il carico osservato, con un tetto che assume link sempre occupato ed esclude il costo di KV, calcolo e attese. Nei carichi effettivamente misurati servono meno copie ripetute per avvicinarsi a 40 t/s. Un dato di 40 t/s ottenuto con più residenza, su testo breve o con una connessione differente non è la stessa misura.



### Riesame del drafter ufficiale

Qwen `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` sostituisce le parti 31–33 del checkpoint BF16. Il GGUF locale deriva dal manifest Unsloth `9bf175881f7277a5721b020e78d42b0983b07cb1`, che include l’MTP del 7 dicembre. Il sidecar Q8_0 fisso a `3260a77d6f04ad2a5b227b1915b6a1d148140fad` contiene 32 tensori, 30 in `blk.40` più head e embedding condivisi. L’header del sidecar e il GGUF locale hanno nomi, forme e tipi uguali per tutti. Il confronto integrale è serializzato con i benchmark e calcola l’hash di ciascun tensore e dell’intero sidecar in streaming. I file GGUF locali restano in sola lettura. I risultati dell’issue Strata includono hardware e versioni diverse del verifier, quindi non sono evidenza di throughput per il carico locale. [Aggiornamento ufficiale](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) · [Drafter Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/MTP) · [Check Strata](https://github.com/Niko1221/Strata/issues/8644).



Le celle iniziali riportano il tempo al primo frammento di argomenti, come registrato dal client SSE. Il percorso `ds4_server.c:openai_tool_emit_args_fragment` può spedire JSON parziale. Le celle avviate dopo la modifica del client registrano in più il primo oggetto JSON completo. I due tempi sono campi distinti nello snapshot e nei dati di richiesta.


Il confronto integrale è terminato con 32 tensori identici al byte, inclusi embedding e head condivisi. SHA-256 del sidecar `09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6`. Vale per questi due artefatti Q8_0. Conferma che la matrice usa i pesi aggiornati già incorporati. Un confronto con il sidecar separato misurerebbe le differenze di caricamento e residenza a parità di pesi. Verifica senza copia del sidecar su disco. [Hash per tensore e comandi](../../../.test-tmp/M-long-sgz5tp6z/mtp-sidecar-payload.json).

A 256K con quota 10.390 MiB, il braccio B completa entrambi gli inventari (1.673,79 / 1.661,25 s cold/warm) e il follow-up di sola prosa a 262.615 token (8,94 t/s). Il turno tool lungo misura 6,30 / 7,03 t/s e il suo prefill 1.641,98 / 1.638,74 s. Gli esperti occupano un picco di 10,15 GiB in VRAM e 29,06 / 29,75 GiB in RAM. La RAM più ampia riduce la dipendenza dal file in questa cella. A e C alla stessa quota sono rinviati. [Cella 256K B, quota fissa](../../../.test-tmp/M-long-sgz5tp6z/live-256-10390-B/inventory/report.json).



Il primo campione live per C a 128K con quota 10.390 MiB arriva alla frontiera 131.480, negli ultimi 2.048 token dell’append. Prima del consumo, su tutti i 40 layer, Recall@32/64/90 è 58,97 / 79,66 / 88,69% sui primi 120 token e 55,92 / 76,91 / 86,27% sull’intero chunk. Il catalogo è 3.202 VRAM, 6.302 RAM runtime, 16 page cache Linux e 720 miss file. Per il top-90 le attribuzioni sono 1.766 / 1.797 / 1 / 36. Il campione assegna ogni tripletta al più lento dei suoi tier disponibili e non misura letture fisiche. I risultati CLI sulla prosa della tabella precedente sono un altro input. [Campione tool](../../../.test-tmp/M-long-sgz5tp6z/128-10390-first-tiers.log).


A caldo, C 128K con quota stretta mantiene la stessa Recall@32/64/90. Il catalogo diventa 3.184 VRAM, 6.612 RAM runtime, 6 page cache e 438 miss file. L’inventario impiega 449,85 / 437,84 s cold/warm e il decode del turno lungo 6,57 / 7,12 token/s. I primi oggetti JSON completi dell’append arrivano a 426,15 / 422,79 s. Il follow-up di prosa a 131.615 token misura 10,13 token/s. Alla quota automatica C misurava 14,31 token/s sulla stessa prosa. Questa è la differenza osservata fra i due budget della stessa modalità nel singolo inventario. [Dati 128K C, quota stretta](../../../.test-tmp/M-long-sgz5tp6z/live-128-10390-C/inventory/report.json).


A 128K con quota fissata, il target (A) passa in 460,44 / 448,57 s cold/warm, con prefill dell’append in 429,76 / 425,98 s. Nella stessa cella, C completa circa il 2,3–2,4% prima di A. Il decode tool di A misura 7,08 / 7,43 t/s e la prosa calda 10,45 t/s, contro 6,57 / 7,12 e 10,13 con C. [Dati 128K A, quota stretta](../../../.test-tmp/M-long-sgz5tp6z/live-128-10390-A/inventory/report.json).

### Chiusura della matrice estesa

Il 26 dicembre 2026 la coda è stata chiusa dopo 9 delle 12 configurazioni, ciascuna con un inventario a freddo e uno a caldo. L’ultima misura B 256K automatica è terminata regolarmente. Tutte le 18 esecuzioni hanno verificato il file e la risposta finale. Nelle coppie di seguito coincidono i turni, i nomi e gli argomenti dei tool, il testo di risposta del task e i conteggi dei token. La prosa è misurata separatamente.

| Contesto e quota | Braccio | Task s freddo / caldo | Prefill append s | Decode tool token/s | Prosa calda token/s | H2D esclusivo per richiesta, GB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128K, 10.390 MiB | A | 460,44 / 448,57 | 429,76 / 425,98 | 7,08 / 7,43 | 10,45 | 1.027,49 / 1.020,50 |
| 128K, 10.390 MiB | B | 463,53 / 452,00 | 431,02 / 429,09 | 6,50 / 7,20 | 9,96 | 1.011,75 / 1.007,79 |
| 128K, 10.390 MiB | C | 449,85 / 437,84 | 417,71 / 415,01 | 6,57 / 7,12 | 10,13 | 962,99 / 957,60 |
| 256K, auto | B | 1.647,31 / 1.592,91 | 1.616,49 / 1.574,01 | 7,59 / 8,65 | 12,96 | 1.651,45 / 1.655,30 |
| 256K, auto | C | 1.584,25 / 1.556,93 | 1.553,46 / 1.538,33 | 7,76 / 9,30 | 13,31 | 1.504,46 / 1.477,27 |

Con quota fissa a 128K, C riduce il tempo totale rispetto a B del 2,95% / 3,13% e rispetto ad A del 2,30% / 2,39%. Il vantaggio è nel prefill. A resta più rapido in generazione. A 256K con quota automatica C impiega il 3,83% / 2,26% in meno di B e riduce i byte H2D negli intervalli contabilizzati dell’8,90% / 10,76%. Il picco di VRAM esperti è 13,01 GiB per B e 13,04 GiB per C. Manca A per questa coppia. Una misura per condizione non consente di stimare la variabilità.

Restano fuori dalla coda A 256K automatico, A e C 256K a quota fissa e la ripetizione per aggiungere la prosa a B 128K automatico. I dati CLI di recall e residenza rimangono separati dalle misure HTTP. [Matrice archiviata](../../../.test-tmp/M-long-sgz5tp6z/matrix-summary.md) · [Dati 128K B](../../../.test-tmp/M-long-sgz5tp6z/live-128-10390-B/inventory/report.json) · [Dati 256K B](../../../.test-tmp/M-long-sgz5tp6z/live-256-auto-B/inventory/report.json).

### Confronto da 30 minuti

Usare la [checklist breve](mamba-ssd-checklist.md#confronto-operativo-da-30-minuti) per il prossimo confronto. Si conserva 128K perché la terna alla stessa quota di laboratorio rientra nel tempo richiesto. Solo il prefill a freddo di B a 256K automatico ha già richiesto 26 min 56 s. Il tempo previsto a 128K, ricostruito dalle misure della tabella, comprende 1.373,82 s di task, 6,78 s di avvii dei server e 51,40 s di prosa. In totale 1.432 s, più avvio del worker e gestione. La prosa storica seguiva il secondo inventario. La sua durata dopo il primo è una stima.

Dalla radice del worktree di inferenza in WSL, con gli artefatti locali congelati, eseguire un solo comando per la terna.

```bash
timeout --signal=INT --kill-after=30s 27m python3 -B .test-tmp/M-long-sgz5tp6z/run_30m.py
```

Il limite include preparazione, worker e tutti i server. In caso di timeout chiudere il confronto come parziale con i dati già salvati per ciascun braccio. Il lanciatore locale usa le configurazioni 128K a quota fissa, assegna un nuovo socket al worker SSD-L e crea uno scratch `q30-*`. Il worker resta inattivo per A e B e in C usa il profilo v1 con stride 32. Le teste sperimentali +512 e +1024 restano escluse. L’ordine con seed 35 è A, B, C. Le pagine dei due GGUF sono controllate in Linux prima di ciascun avvio. Rimane il limite di osservabilità della cache Windows.

Il [client versionato](../../../tools/bench_qwen4_mamba_live.py) usa `--runs 1 --single-pass --text-followup --archive-lines-per-report 2660 --seed 35 --request-timeout 600` con i tre motori nello stesso `--engines`, una directory `--output` nuova e due `--cold-shard`. Il timeout HTTP limita una lettura, quello esterno l’intera prova. `--single-pass` salva la prosa a sessione calda in `cold.text_followup` e omette il secondo task. Il tempo dell’inventario si ferma prima della prosa. L’opzione è facoltativa. Senza di essa resta il secondo task a caldo. Un follow-up richiesto e fallito rende la prova incompleta.

Controlli effettuati sulla base `8d2c351a5557d5b5ffd9964bd5fd7e64165cf49a`. Il comando con `--dry-run` ha verificato profili, binario e percorsi. `python3 -B .test-tmp/M-long-sgz5tp6z/test-single-pass.py` ha riprodotto le risposte HTTP salvate, eseguendo i tool locali su file identici. Le prove con e senza prosa, brevi e complete, e il caso di errore simulato sono passati. Con prosa le richieste passano da 21 a 12. Il protocollo breve non è stato cronometrato in un nuovo ciclo GPU. [Log dei replay](../../../.test-tmp/M-long-sgz5tp6z/test-single-pass.log).

A fine prova estesa risultano chiusi worker, campionatore e coda. Nessun socket live residuo. `dedup-completed-fixtures.py` ha verificato 36 input con quattro contenuti distinti, condividendo i duplicati a parità di SHA-256. Nessun file sopra 128 MiB nello scratch di questa matrice. SHA-256 del [riepilogo JSON](../../../.test-tmp/M-long-sgz5tp6z/matrix-summary.json) `58847479648c9b598af2e8a077b16226c5f87bad3b6495bfe8efb8d1b0a7afdf`. SHA-256 del [manifest](../../../.test-tmp/M-long-sgz5tp6z/matched-fixture-sha256.json) `a8a872a7188a2836b7733e33b7631934b74b0bb750cd48f06cbb0acaf3222329`.

### Evidenza riproducibile

Scratch `.test-tmp/M-long-sgz5tp6z`. `run_inventory.py` riproduce la prima cella. `run_matrix.py`, `run_matrix_cell.py` e `matrix-progress.jsonl` registrano gli altri bracci in serie, includendo codici di uscita. Ogni cella conserva comando, profilo, risultato JSON e log CUDA. `qualify_heads.py` registra revisioni dei binari e comandi di qualifica dei due checkpoint. `token-calibration.json` conserva la misura del tokenizer. La prosa segue il task caldo nella stessa conversazione, tranne nella prima cella B 128K automatica. I conteggi per livello e Recall@32/64/90 delle quattro combinazioni già completate in CLI sono nel [rapporto precedente](mamba-ssd-followup.md#sweep-e-contesti-lunghi). La prova tool aggiunge il comportamento della richiesta e del task a quei conteggi. Un valore di file read non equivale a I/O fisico SSD.

Verifica CPU del protocollo in `test-worker-protocol.py` e `worker-protocol.log`. Passano il messaggio decode originale, le due geometrie di prefill, il rifiuto di tag e orizzonti non supportati e la lettura troncata. Build CUDA e contratti `test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget test-qwen4-reuse-gap` in `head-build-final.log`. La build è Linux CUDA. Metal e ROCm rimangono `NOT_VERIFIED_ON_HARDWARE` per questo cambiamento.
