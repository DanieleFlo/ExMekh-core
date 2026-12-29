# Chiusura della checklist Mamba SSD-L

Base `e7623137df28804bfa3298c3b476ff549e0e4c7c`, branch `codex/qwen4-mamba-ssd-inference`. [Checklist](mamba-ssd-checklist.md) · [Qualifica Q4FIT1](mamba-ssd-fit1-qualification.md). Mantengo il perimetro streaming. Il solo MTP e la qualifica end-to-end con tutti i pesi residenti sono esclusi su indicazione dell’utente. Il limite viene applicato a ogni confronto, con celle lunghe separate.

## Audit prima della misura

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:718–720`. Il router reale sceglie gli otto ID dopo softmax FP32. La ricerca deve confrontare i miss rispetto a quegli ID, senza cambiare selezione, somme o arrotondamento.
- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/src/core/expert_cache.cpp:247–261,678,781–793` e `engine/src/core/mtp.cpp:2022`. Il catalogo di residenza e il prefisso confermato sono confini distinti. Copertura, packing degli esperti e checkpoint di Strata differiscono dal ring Q8_0 locale.
- llama.cpp/ggml `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `ggml/src/ggml-cuda/ggml-cuda.cu:3073,3099,3337,3430,3626` e `common/speculative.cpp:416–431`. La sincronizzazione tra stream usa eventi produttore e consumatore. Le copie di tensori interi non identificano la vittima MoE. Il cutoff del draft non decide quali byte caricare.
- antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_cuda.cu:3564–3577,3760,3861`. Un wait sul copy engine può essere già nascosto dai kernel precedenti. Il suo tempo di servizio non è la latenza esposta.
- ExMekh `ds4_qwen4_ring.cuh:ring_tier_report,ring_ranked_report,ds4_gpu_qwen4_moe_prefill_ring_tensor`, `ds4_qwen4_cuda.cuh:expert_read_publish,expert_transfer,expert_account_h2d` e `ds4_qwen4_reuse.cuh:expert_reuse_apply`. La qualifica precedente osservava byte a livello di richiesta e completamento del lotto al router. Per chiudere il saldo servono offset delle copie, primo uso effettivo, numero di proiezioni mancanti e durata delle dipendenze GPU. Due marker sullo stream di calcolo delimitano l'attesa del gruppo mentre il percorso di copia resta invariato. Si raccolgono anche i tempi host prima della pubblicazione delle letture. Gli eventi sono opzionali e il confronto appaiato riguarda il gruppo. Un singolo offset non riceve tutta la latenza condivisa del gruppo. [Misura isolata precedente](mamba-ssd-hardware-adaptive.md#trasferimenti-e-prossimo-uso).

Prevedere un passaggio senza copie anticipate con gli stessi ranking, uno con limite stretto e uno con un limite più alto. Usare Q4FIT1 solo nei confronti di decode già pertinenti. Congelare fixture, peso, quota e ordine prima di leggere le misure.

## Feedback di ritenzione prima della modifica

Riesame mirato sulle revisioni indicate sopra. Transformers `modeling_qwen4_moe.py:718–720` separa la route osservata dalla sua predizione. Strata `expert_cache.cpp:781–793` mantiene le posizioni degli esperti; il suo cache seal non rappresenta le sostituzioni a domanda di Qwen4. llama.cpp `common/speculative.cpp:416–431` e antirez/ds4 `ds4.c:63482,63669` dimostrano l’importanza di aggiornare con stato causale valido. I loro controlli MTP non gestiscono la ritenzione per esperto. Nel nostro motore `ds4_qwen4_reuse.cuh:expert_reuse_apply` verifica triplette complete, RAM e copie già staged. `ds4_qwen4_cuda.cuh:decode_async_prefetch_misses` accoda la domanda prima dell’ammissione. Si prova nello scratch un tetto che si riduce quando osserva più debiti che crediti nella finestra precedente. Nel verifier conta la prima route, che viene confermata, senza cambiare le route eseguite. Le righe di prefill sono già note. Si preservano le esclusioni per slot in uso, staging e reclaim. La sonda misura i due cambi separatamente quando il profilo lo consente. [Replay precedente](mamba-ssd-plan-experiments-20261227.md#tetto-per-layer-con-riscontro-dalle-richieste-successive).

## Copie fisiche e attesa esposta

La sonda registra ogni upload con offset, byte, epoca e forma di lavoro. Per ogni lettura completata registra il tempo di servizio e i millisecondi realmente attesi dall'host al momento della pubblicazione. Nel ring misura con due eventi CUDA l'attesa sullo stream del consumatore per ciascun lotto. Se il gruppo ha più copie, la somma dei tempi dei singoli trasferimenti è diversa dall'attesa misurata sul consumatore. Le righe di anticipo registrano posizione, layer, esperto, proiezione, tier di origine, indice del primo utilizzo e numero di usi. La disponibilità al router è quella dell'evento del lotto.

Stesso binario, quota esperti 10.390 MiB, stride 8, chunk 256, Q4FIT1. Tre richieste includono un briefing su un documento da 1.931 token, codice e prosa. Tutti gli otto bracci hanno firma HTTP `e53ca8d4d837d58582e239e394c1103975256a2d48932d5cec729aa37932f870`. La fase tracciata e il controllo senza sonda hanno ordini fissati separatamente. La verifica del cold start usa pagine Linux dei due shard. La cache dell'host Windows e quella del disco non sono azzerate.

| Sonda | Cold start Linux verificato | Totale HTTP s | H2D esperti GiB | Attesa sullo stream del ring ms | Anticipi VRAM inutilizzati MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Ranking senza slot | sì | 78,67 | 154,402 | 1.418,19 | 0 |
| SSD-L, 1 slot | sì | 75,44 | 154,447 | 1.691,71 | 47,81 |
| SSD-L, 4 slot | sì | 76,62 | 154,600 | 1.648,16 | 197,62 |
| +512, 4 slot | sì | 74,38 | 154,669 | 1.898,74 | 219,94 |
| +1024, 4 slot | pagine residue | 73,27 | 154,649 | 1.937,07 | 216,75 |

La quota descrive il budget configurato degli esperti. Il picco GPU misurato nei cinque bracci varia da 16.509 a 16.878 MiB. Le fasi di I/O e calcolo si sovrappongono. La somma dei wait CUDA descrive le dipendenze del ring di ogni esecuzione. La latenza applicativa si valuta separatamente. Rispetto al controllo, l'attesa ring cresce di 273,52 ms con uno slot e di 229,97 ms con quattro. L'anticipo con quattro slot sposta sul copy stream più di 3,7 GB, ma il totale H2D cresce di circa 212 MB. Gli upload utili sono in buona parte copie che sarebbero avvenute comunque.

Una lettura anticipata SSD→RAM può diventare utile anche quando nessun H2D è ancora pronto. Per uno slot si sono letti 580.452.352 byte speculativi e 397.737.984 non hanno avuto un uso nella finestra osservata. Per quattro slot i valori sono 537.001.984 e 392.167.424. Gli accessi successivi alla finestra possono trovare ancora il peso in RAM. Con quattro slot il log registra inoltre 981.532.672 byte di sole richieste `fadvise` senza uso nella finestra. Separare quei suggerimenti dal traffico letto. La mediana dell'intervallo tra invio del ring e route passa da 11,61 a 14,33 ms. Nel braccio con quattro slot, la proiezione a offset 15.533.060.448, epoca 16, resta in attesa di pubblicazione sull'host per 37,54 ms. È un campione reale per offset. Il controllo registra un massimo di 26,22 ms, a un offset diverso. Il confronto non assegna la differenza di sorgente allo stesso peso.

L'esposizione del lotto con uso anticipato, la prontezza al router e l'utilità misurata rispondono a domande diverse. Per quattro slot, 1,67 GB anticipati H2D sono utilizzati con evento già pronto e 1,82 GB con evento ancora in volo. I 775 lotti che consumano byte anticipati misurano 785,66 ms di attesa complessiva condivisa. La telemetria consente di delimitare l'attesa evitabile per il gruppo. Un delta causale per proiezione richiederebbe ripetere la stessa frontiera escludendo solo quella copia. Si usa il saldo per offset e l'attesa del lotto nelle decisioni di questa qualifica.

Per la scelta di scheduling, il dato decisivo è che le copie asservite a previsioni con lead time più ampio competono per le stesse risorse. Se una proiezione avviata prende lo spazio di X e serve ancora X, si paga la ricarica. Se una copia predittiva arriva in coda prima di una domanda costosa, dare priorità alla domanda dopo l'invio non cancella il DMA già accodato. Per la produzione mantengo la domanda come primo criterio e le guardie di triplette, RAM e staging. Uso tutti i punteggi per la ritenzione. I cutoff 32/64/90 restano diagnostici. Il ramo di costo atteso per tier è stato provato in [replay a parità di budget](mamba-ssd-hardware-adaptive.md#trasferimenti-e-prossimo-uso). La piccola riduzione stimata non giustifica il nuovo punteggio live dopo questa misura di coda.

## Routing osservato prima dei layer tardivi

Due replay separano i documenti interi tra train, calibrazione e test. Da otto documenti imparo la distribuzione condizionata delle route dei primi quattro layer sui 36 successivi. La calibrazione sceglie una miscela del 12,5%. Il replay con storico migliora da 7,72% a 8,56% di recall dei quattro candidati sui miss a quota 53 entro 64 token, da 6,56% a 7,32% a quota 82. Nel confronto più informativo, le teste sfruttano già gli embedding Qwen Q8_0 congelati, la loro proiezione lineare e la storia SSD-L. Congelo la stessa miscela e confronto la +1024 con e senza le route uscite dal layer 4, su 24 frontiere riservate. Le route usate nella stima provengono dal blocco che si sta elaborando. Il segnale sarebbe disponibile solo dopo il layer 4.

| Finestra | Quota 53, testa | Quota 53, testa più route | Quota 82, testa | Quota 82, testa più route |
| --- | ---: | ---: | ---: | ---: |
| 0–64 | 9,224% | 9,048% | 9,198% | 8,855% |
| 0–128 | 9,125% | 8,981% | 9,490% | 9,043% |
| 0–256 | 8,977% | 8,727% | 9,418% | 9,160% |

La tabella densa condizionata contiene 9.437.184 valori, equivalenti a 18 MiB se replicati sul device in FP16. Dopo la testa migliorare la base classica non basta. Il segnale ritarderebbe la decisione e riduce la recall nei sei confronti. Archivio il condizionamento di questa forma. Le feature NextN per il decode hanno una [misura appaiata separata](mamba-ssd-fit1-qualification.md#ultima-feature-nextn-a-parità-di-route). Non ho addestrato una testa unificata con tutte le sorgenti. I dati della +512 e +1024 oltre +120 mostrano ancora miglioramenti offline. Il confronto live precedente su append e lo scheduling osservato decidono la promozione.

## Controllo senza sonda e cold start

| Slot di stage | TTFT documento s | Decode documento t/s | Decode codice t/s | Decode prosa t/s | Totale richieste s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 42,67 | 7,68 | 10,40 | 14,52 | 73,43 |
| 1 | 42,95 | 7,85 | 10,42 | 14,65 | 73,75 |
| 4 | 43,18 | 7,79 | 10,47 | 15,17 | 73,41 |

Gli shard conservano 3.594–3.599 pagine nel primo file e zero nel secondo, contati mentre il worker è già attivo. L'avvio server richiede 2,21–2,31 s. L'avvio del worker con le due teste richiede 3,81 s, una sola volta prima della matrice. La differenza fra 0 e 4 slot è 28 ms nel totale. Il TTFT del documento va nell'altra direzione. La latenza più breve nel gruppo tracciato non si ripete senza la sonda. Il limite di 4 e le due teste restano opzioni di ricerca.

## Risoluzione del punteggio temporale

La sonda riduce la probabilità di sopravvivenza su passi da 1, 2, 4 e 8, con sconto proporzionale alla distanza. Trasmette gli stessi 15 piani ai confini da otto token, così il confronto non cambia IPC o il formato visto dal motore. Usa l'intero orizzonte di 120 token. Il controllo usa il gruppo da otto; entrambi mantengono lo stride di lancio 8 e lo stesso fit della verifica MTP. Le quattro prove partono con shard freddi. Tutte le firme di testo, argomenti ed esito del task di modifica coincidono.

| Ordine e profilo | Codice t/s | Prosa t/s | Righe tool t/s | Task s | Totale s | Mediana worker ms | Mediana pubblicazione ms | H2D GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diretto, 8 | 7,50 | 11,99 | 12,08 | 26,64 | 57,44 | 5,62 | 9,08 | 113,461 |
| Diretto, 1/2/4/8 | 7,30 | 11,94 | 12,88 | 25,80 | 57,25 | 5,94 | 9,60 | 113,492 |
| Inverso, 1/2/4/8 | 6,48 | 11,99 | 12,90 | 25,69 | 59,17 | 5,64 | 9,28 | 113,477 |
| Inverso, 8 | 6,18 | 11,95 | 12,91 | 25,81 | 59,90 | 5,47 | 8,33 | 113,458 |

Il dettaglio riduce il totale tra 0,19 e 0,73 s e alza il traffico di 19–31 MB. Il tempo del worker e quello fino alla pubblicazione aumentano in entrambe le coppie. La differenza tra i due controlli è 2,46 s. Mantengo l'intervallo da otto in produzione. L'ablation precedente rileva [un guadagno offline al primo token di circa 0,11 punti](mamba-ssd-plan-experiments-20261227.md#risoluzione-a-un-token-e-a-blocchi-da-otto). La cadenza di invio, l'ampiezza dei gruppi temporali e gli slot di staging sono tre parametri distinti.

## Criterio di verifica MTP

Q4FIT1 confronta il tempo per token utile. Per una, due e tre righe target il numeratore dei token confermati attesi è rispettivamente 1, 1 + q₁ e 1 + q₁ + q₁q₂. Se il primo prolungamento non supera il costo previsto si ferma prima del successivo. Lo stato di NextN continua ad avanzare quando serve a mantenere legale un eventuale rientro. Distingue q₂ condizionata alla conferma di q₁ e usa l'unione degli offset mancanti per stimare il costo.

Il margine congelato è 1%, selezionato su 56 decisioni allineate su due documenti, mantenendo la soglia maggiore a pari tempi. È un margine sui costi previsti. La probabilità minima cambia con il costo della riga, le route e le copie in corso. Il confronto include logistica, frequenze condizionate e feedback economico. Il secondo classificatore ha pochi esempi osservabili e il benchmark indipendente resta decisivo. [Training, Brier e parità C/Python](mamba-ssd-mtp-fit.md#addestramento-e-calibrazione). [Confronti puliti e cold start](mamba-ssd-fit1-qualification.md). Oltre due proposte non si procede con gli snapshot correnti. Il callback dei tool mantiene un massimo di una proposta. La promozione generale del profilo non è sostenuta dal task breve a quota automatica.

## Due sessioni e ricariche per offset

Due client sovrappongono l'inventario e una modifica di file. Il server alterna il lavoro delle due sessioni sulla stessa RTX 3090. Entrambi i bracci iniziano con i due shard freddi. Entrambi eseguono Mamba sulle route senza MTP. Il piano passa da zero a uno slot anticipato. Il ripristino della frontiera tool riesce una volta in ciascun braccio. Dopo la disconnessione di un'ulteriore richiesta, un'altra risposta produce i 12 token previsti. Firme identiche di inventario, modifica e seguito testuale. Il campionamento VRAM avviene ogni 200 ms.

| Slot | Due task s | Picco VRAM MiB | H2D GB | Miss campionati | Domande su triplette parziali | Recall sui miss @32 / @64 / @90 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 89,20 | 18.396 | 209,191 | 73.314 | 154 | 20,98 / 40,96 / 55,41% |
| 1 | 90,53 | 18.791 | 212,446 | 75.821 | 80 | 20,62 / 41,23 / 55,41% |

Le triplette parziali nel catalogo sono 37 con una proiezione e 34 con due a zero slot. A uno slot sono 32 e 32. Sono somme su 358 e 357 frontiere layer, rispettivamente. La recall sopra è condizionata dal miss di almeno una proiezione e va tenuta separata dalla recall su tutti gli esperti selezionati. I due bracci hanno traiettorie di residenza e interleaving diversi. La differenza fra recall@32 e latenza non misura l'effetto isolato di una soglia.

Il saldo fisico totale peggiora di 3,254 GB e 1,33 s con uno slot, mentre le ricariche di vittime seguite dal log diminuiscono. Con lo slot si vedono 2.142 offset ricaricati dopo sostituzione che non figurano nelle ricariche di vittime del controllo, per 2,951 GB. Il controllo contiene altri 2.748 offset, per 3,941 GB. Il movimento netto cresce perché al saldo delle vittime si sommano copie temporanee, altri miss e letture non consumate nel blocco. L'offset 7.142.231.136 viene trasferito tre volte nel controllo e 23 volte con lo slot. Delle 23, 17 copie ricaricano quell'offset dopo una sostituzione osservata. In entrambi i bracci il log registra una sola lettura da file di quella proiezione. La maggior parte del delta è nel passaggio successivo verso la GPU. Il caso esemplifica il modo in cui una cache può spendere più banda dopo avere scelto correttamente altri esperti.

Con il limite di uno slot, su 1,193 GB di letture SSD→RAM speculative, 0,986 GB non sono richiesti dal blocco. Tra RAM o page cache e VRAM, 264,0 MB anticipati non sono consumati nel blocco. La somma dell'attesa CUDA del ring passa da 18.073,16 a 18.140,04 ms. La procedura registra il primo utilizzo e distingue oscillazione del catalogo, trasferimento inutile e byte rinviati al tier successivo.

## Timeline comune a server e worker

Nella sonda precedente la pubblicazione usa il timestamp di invio e l'evento del lotto registra la dipendenza effettiva del ring. Per collegare anche il worker CUDA, aggiungo una replica diagnostica con il clock monotono WSL per acquisizione della frontiera, ingresso nella coda, elaborazione, IPC, pubblicazione e primo consumo. Quattro eventi CUDA sullo stream del worker delimitano H2D, grafo e D2H. L'attività del modello è campionata insieme ai tempi di attesa dello stream del ring. Gli eventi del worker misurano durate locali al device. I timestamp host delimitano l'invio e il completamento osservato; quel bracket può comprendere altri kernel o attese di scheduling.

La scelta dei punti segue il confronto upstream dell'audit iniziale, in particolare la barriera tra produttore e consumatore di ggml CUDA e il commit del prefisso verificato di Strata. Nella build locale i punti sono `qwen4_mamba_select`, `qwen4_mamba_predict`, `qwen4_mamba_use`, `qwen4_mamba_reuse_scope` e `ds4_gpu_qwen4_moe_prefill_ranked`. Nel worker la sonda circonda `Predictor.predict` e `score_request`. La misura del costo netto resta quella senza sonda.


La replica a shard freddi conserva la firma del test di codice, prosa e modifica. Il join di clock accoppia tutti e 48 gli invii a worker, pubblicazione e uso osservato dal motore.

| Fase | Previsioni | H2D worker ms | Grafo CUDA ms | Output worker ms | Fine worker → pubblicazione ms | Pubblicazione → primo consumo ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode di codice e prosa | 26 | 0,196 | 2,003 | 1,071 | 3,781 | 0,064 |
| Decode con tool | 19 | 0,194 | 2,359 | 1,192 | 1,667 | 0,052 |
| Prefill con tool | 3 | 0,226 | 2,256 | 0,220 | 1,995 | 0,051 |

Le durate sono mediane. L'output worker comprende l'eventuale calcolo delle probabilità per il prefisso e la copia D2H. L'attesa nella coda host ha mediana 0,029–0,052 ms. Due previsioni del prefill risultano pubblicate al layer 0 e una al layer 1. Con gli strumenti, 17 delle 19 pubblicazioni in decode avvengono sui layer 2–4. In molti casi il tempo dopo la risposta del worker supera quello della copia stessa. La pubblicazione viene osservata al poll del modello. Anticipare il poll può cambiare la scadenza del primo uso, mentre anticipare una copia già in coda può ritardare la domanda. Lo stride 8 e lo staging misurato restano controlli distinti. [Join grezzo e campioni](../../../.test-tmp/mamba-checklist-close/paired-timeline/joined.json).

## Tetto di ritenzione con feedback sulle vittime

La sonda confronta il limite fisso 4 con il controllo per origine, sessione e layer. Entrambi promuovono solo in presenza del percorso di domanda ammesso, e rispettano il nucleo stabile e le esclusioni per proiezioni in staging, copie in uso e RAM incompleta. Nelle verifiche a due o tre righe il controllo stima la persistenza dalla prima route confermata. L'intero verifier usa tutti gli esperti selezionati. Un ingresso ottiene credito quando torna utile. Una vittima costituisce debito al prossimo uso, con costo maggiore se mancava anche la copia in RAM. Se la finestra chiude negativa il cap si dimezza fino a 1. Due finestre favorevoli a cap raggiunto consentono di rialzarlo fino a 4. Al cambio di storia o al rewind i contatori ripartono.

Il test CPU verifica X–Y–X, accredito una sola volta, debito per vittima, riduzione e ripristino del cap, cambio sessione e rewind. I controlli preesistenti esercitano triplette in uso, RAM incompleta, deduplicazione e reclaim. La sonda preserva la stessa firma del task e dei testi in entrambi gli ordini. Il gate indipendente Qwen4 Q8_0 passa per tokenizzazione, storage, greedy e sparse. Il suo scopo è la parità del binario anche sul percorso ordinario.

| Profilo | Totale s | Task modifica s | Tool decode t/s | H2D totale GB | H2D MTP GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 fisso, tracciato | 57,03 | 25,56 | 13,22 | 112,673 | 39,728 |
| Adattivo, tracciato | 57,33 | 25,65 | 13,08 | 112,920 | 40,173 |
| Adattivo, senza tracing | 58,51 | 25,95 | 12,76 | 112,905 | 40,162 |
| 4 fisso, senza tracing | 55,65 | 25,51 | 13,26 | 112,691 | 39,727 |

Shard freddi verificati nei quattro bracci. La sonda osserva 29 transizioni 4→2, cinque 2→1 e un ritorno 2→4. Nel confronto tracciato scendono sia i byte promossi sia quelli di ricarica delle vittime monitorate. I byte totali aumentano in entrambe le coppie. Nella replica pulita la modifica richiede 0,44 s in più e il totale cresce di 2,86 s. La politica reagisce ai debiti osservati, ma può rinunciare a ritenzioni utili e far crescere i miss del percorso normale. La prima riga confermata fornisce un aggiornamento causale; pesa poco i draft effettivamente accettati nel caso favorevole. Archivio il controllo e il filtro conservativo in questa forma. Resta la protezione del prossimo riuso già presente nel motore.

## Ritenzione al confine del prefill e append del tool

Confronto lo stesso inventario con chunk 256, un solo slot, testa +512 e ritenzione della testa spenta o combinata al ring. La firma di strumenti, file e testo successivo coincide. Il turno centrale riparte dalla posizione 408 e aggiunge 1.752 token. L'append successivo aggiunge 72 token a posizione 2.160. Il controllo ha entrambi gli shard freddi; il secondo braccio ha pagine residue. Uso il confronto temporale per descrivere le esecuzioni e il tracciato degli offset per isolare le copie osservate.

| Ritenzione | Inventario s | Prefill lungo s | Tool decode t/s | H2D prefill GB | H2D MTP GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spenta | 62,48 | 29,21 | 8,95 | 133,396 | 42,032 |
| Combinata | 58,85 | 28,60 | 9,43 | 131,638 | 42,023 |

La ritenzione combinata promuove 154 triplette nei primi cinque chunk del lungo risultato del tool. Lo score destinato al riuso dopo il chunk richiede token oltre il confine del chunk. L'ultima fascia torna alla previsione SSD-L. Per contare le seconde copie osservo gli stessi offset trasferiti durante il prefill del turno e successivamente nel suo decode. È un conteggio fisico del riuso mancante, distinto dai miss teorici.

| Confine | Spenta, offset | Combinata, offset | Spenta, GB ricopiati nel decode | Combinata, GB |
| --- | ---: | ---: | ---: | ---: |
| Dopo il prefill iniziale | 4.524 | 4.524 | 7,128 | 7,128 |
| Dopo il risultato lungo del tool | 3.166 | 3.298 | 5,412 | 5,710 |
| Dopo l'append di 72 token | 36 | 36 | 0,040 | 0,040 |
| Dopo il prompt della prosa successiva | 3.637 | 3.632 | 6,188 | 6,180 |

La diminuzione osservata è concentrata nel prefill. I byte complessivi del decode cambiano di soli 8,9 MB e la ricarica al confine del risultato lungo aumenta di 297,5 MB. Il cap di staging, l'assegnazione temporale degli slot e la nuova previsione cambiano quali pesi rientrano nella domanda. La misura verifica l'ipotesi dopo un append reale. Il guadagno richiesto sulle seconde copie non si conferma. La ritenzione combinata resta sperimentale. [Replay sui primi otto token](mamba-ssd-plan-experiments-20261227.md#ritenzione-al-confine-tra-prefill-e-decode) · [Ablation HTTP precedente](mamba-ssd-live-qualification.md#audit-dellablation-staging-e-ritenzione).

## Replay MTP a parità di frontiera

L'intervento è una sonda confinata allo scratch. Prima dell'override ho verificato il top-k del target nella revisione Transformers indicata sopra, la separazione fra prefisso proposto e confermato in Strata `engine/src/core/mtp.cpp:2022` e la distinzione tra ipotesi e media di accettazione in llama.cpp `common/speculative.cpp:416–431`. Il percorso di rollback locale resta in `ds4_session_qwen4_spec_cycle_inner`. Nessun cambio a kernel o layout. Si forza solo il numero di proposte legalmente valutabili dopo `qwen4_prefix_prepare`, e si confrontano catalogo GPU/RAM e logits. Il callback dei tool ammette una sola proposta: un tentativo con due deve lasciare la scelta legale, con un marker separato. Gli offset delle tre proiezioni NextN sono determinati dalla directory dei tensori GGUF.


Le frontiere a posizione 912 e 1.664 sono fissate prima del confronto da due documenti diversi. I tre processi per documento iniziano con shard freddi; il secondo documento inverte l'ordine 2/1/0. I sei confronti arrivano con lo stesso hash del catalogo esportato per ciascun documento e gli stessi logits iniziali. Gli ID delle righe confermate, estesi con decode ordinario alla stessa lunghezza, e tutti i logits finali coincidono. Il catalogo è evidenza di stessa residenza logica di partenza. La cache esterna e la schedulazione di I/O possono variare.

| Frontiera | Proposte | Token confermati | H2D target MB | H2D NextN MB | Attesa host osservata ms | Ciclo con sonda ms | ms/token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 912 | 0 | 1 | 233,96 | 20,05 | 43,68 | 239,61 | 239,61 |
| 912 | 1 | 2 | 481,30 | 36,77 | 60,96 | 509,81 | 254,91 |
| 912 | 2 | 3 | 701,89 | 56,82 | 52,79 | 617,77 | 205,92 |
| 1.664 | 0 | 1 | 183,83 | 3,34 | 10,51 | 196,73 | 196,73 |
| 1.664 | 1 | 2 | 254,02 | 20,05 | 13,48 | 259,79 | 129,90 |
| 1.664 | 2 | 2 | 431,16 | 23,40 | 19,83 | 385,91 | 192,96 |

Il replay pesa anche l'utilità sequenziale. A posizione 912 la prima proposta viene accettata al 100% in quel ciclo e aumenta comunque il costo per token. La seconda recupererebbe il costo nel controfattuale misurato a tre righe. Alla seconda frontiera, la prima proposta abbassa il costo per token. La seconda viene respinta dopo avere già trasferito 177,14 MB target aggiuntivi e aumenta la latenza rispetto a una proposta. È il motivo per cui l'accettazione prevista va combinata con i costi e per cui uno stop strettamente marginale può rinunciare a un prefisso più lungo favorevole. Il risultato su due frontiere non cambia la soglia calibrata né il default. Il controllo registra byte e servizio di ogni lettura, insieme all'attesa esposta al momento della pubblicazione. Nel primo ciclo il p95 del wait host per lettura è tra 0,88 e 1,33 ms sul target e tra 1,87 e 4,29 ms su NextN. Il costo di serializzazione adattivo contiene circa 11–14 ms della sonda del catalogo. Il confronto senza logging rimane quello della qualifica HTTP. I marker del ring misurano il blocco effettivo del consumatore nei gruppi di prefill. Per il verifier di decode la sonda usa le letture col proprio orologio host e l'ordine di invio, senza assegnare il tempo CUDA condiviso a singole proiezioni.

Nel test separato, dopo il reclaim di 1.073.741.824 byte, ho forzato la sequenza 0→1→2→0 ai medesimi quattro indici prima e dopo il ripristino. Le sequenze hanno confermato rispettivamente 1→2→3→1 token. Il caso con un token residuo ritorna uno. Anche il mismatch deliberato del parent ritorna uno. I 15 token, i logits al restore e i logits finali sono identici bit per bit. La prova verifica il comportamento documentato dello stato ricorrente attraverso il ripristino e le valutazioni successive. Il confronto con e senza tracing, transcript e file, resta quello della [qualifica Q4FIT1](mamba-ssd-fit1-qualification.md#ripristino-e-mismatch-del-padre).


Sul task di modifica reale, alla prima decisione vincolata in posizione 383, zero e una proposta partono dallo stesso catalogo esportato. Entrambi i cicli confermano un solo token. La proposta singola porta da 137,04 a 267,39 MB di H2D target, con 13,37 MB NextN in entrambe le prove. Il ciclo con sonda passa da 108,27 a 228,35 ms. La durata include l'hash del catalogo. Con due proposte richieste, la guardia ne blocca l'esecuzione oltre il massimo di una e rimane la scelta zero del controllo. Tutti e tre i server partono con shard freddi; il transcript e il file finale hanno la stessa firma. Il terzo braccio verifica il limite del callback. [Replay dei tool](../../../.test-tmp/mamba-checklist-close/controlled-tool/results.json).

[Righe di replay](../../../.test-tmp/mamba-checklist-close/controlled/results.json) · [Confronto fra fasi](../../../.test-tmp/mamba-checklist-close/analysis-extra.json) · [Transizioni e hash](../../../.test-tmp/mamba-checklist-close/controlled/transition-result.json).

## Verifiche e riproduzione

L'inferenza rimane sul branch `codex/qwen4-mamba-ssd-inference`. Per il worker uso le definizioni `routing120` del branch di training `codex/qwen4-mtp-expert-prediction` a revisione `b21009b43dcf52a0a16acd2d094d5d559b67ce68`. Checkpoint SSD-L congelato `0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542`. Gli shard GGUF e il pack restano quelli del [manifest archiviato](../../../.test-tmp/q4-plan-urnynefh/revisions.json). Le teste +512/+1024 usano gli embedding Qwen congelati, con proiezione lineare addestrata separatamente. Nei nuovi run nessun aggiornamento dei pesi del predittore.

I quattro contratti memoria CPU passano. Passano anche `test-qwen4-reuse-gap`, `test-qwen4-mtp-prefix` e gli 11 test Python mirati al parser MTP, al fit e ai limiti del verifier. Il gate indipendente CUDA Qwen4 Q8_0 passa con parità numerica greedy, prefill, decode, storage e sparse sul binario tracciato e su quello del limite per layer. Le prove hardware sono su RTX 3090 con PCIe Gen4 ×2. I contratti CPU non qualificano altri backend.

GroundControl restituisce audit e lint wiki senza problemi e senza specifiche attive nel worktree. La verifica generale `spec run` si ferma nella raccolta pytest per dipendenze mancanti nel suo Python. Il rilancio della raccolta con l'ambiente applicativo trova 641 test e conserva 10 errori di raccolta, fra cui plugin pytest, moduli di test e Transformers richiesto dalla qualifica Metal. Quella verifica generale non costituisce un gate passato. [GroundControl](../../../.test-tmp/mamba-checklist-close/groundcontrol-run.log) · [Raccolta alternativa](../../../.test-tmp/mamba-checklist-close/app-collect.log) · [Gate CUDA](../../../.test-tmp/mamba-checklist-close/gate.log) · [Contratti CPU](../../../.test-tmp/mamba-checklist-close/cpu.log).

## Validazione a 128K e 256K

RTX 3090, quota esperti 10.390 MiB, chunk 4.096, Q4FIT1 con passo SSD-L 8. Task di inventario con letture di file, append del risultato, scrittura del riepilogo e risposta testuale successiva. I due shard hanno zero pagine Linux residenti all'inizio di entrambe le celle. Le firme del workflow, del file e del testo coincidono con i riferimenti dei rispettivi contesti. Il limite è 27 minuti per cella, a partire dal lancio del server benchmark con worker pronto.

| Contesto | Token del prefill lungo | Prefill s | Decode tool t/s | Decode testo t/s | Inventario s | H2D esperti GB | Picco GPU MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 131.072 | 279,91 | 6,94 | 9,38 | 311,95 | 604,08 | almeno 21.359 |
| 256K | 262.072 | 1.390,46 | 5,19 | 8,28 | 1.423,10 | 1.054,13 | 23.067 |

| Contesto | Worker freddo s | Avvio server s | Primo output utile tool s | Primo output del turno lungo s | TTFT del testo di seguito s | Durata della cella s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 4,06 | 2,33 | 19,35 | 287,91 | 4,71 | 334,25 |
| 256K | 3,47 | 2,43 | 17,68 | 1.401,15 | 4,26 | 1.447,26 |

Il primo output utile dei tool è il primo evento di argomenti, misurato dalla richiesta. La preparazione del worker e del server aggiunge circa 6,40 s o 5,90 s a un avvio completo. Il picco GPU a 128K è un minimo osservato, perché i campioni iniziano nell'ultima parte del run. A 256K sono disponibili 1.440 campioni da un secondo durante il lavoro del server. I byte H2D riportati riguardano gli esperti, separati dal traffico KV. Il test nuovo confronta due contesti. I controlli senza speculazione o con diverse quote si trovano nei confronti appaiati precedenti. [A e Q4FIT1 a 128K](mamba-ssd-fit1-qualification.md#inventario-freddo-a-128k) · [Quote e baseline a 256K](mamba-ssd-plan-experiments-20261227.md#matrice-a-freddo-completata).

La cattura `DS4PF01` preserva posizione assoluta, ID token e 320 ID di route per riga. Sono 6.767 righe fino alla posizione 131.614 a 128K e 13.199 fino a 262.614 a 256K. Dal blocco lungo si salva la coda delle route effettivamente mantenuta dall'osservatore; i vuoti fra questi segmenti sono espliciti. Le due sessioni, i documenti lunghi e gli append sono conservati insieme come coorte di sola valutazione. Nessuna di queste catture entra nel fit. I due inventari condividono la famiglia di fixture, quindi si tengono nello stesso gruppo nelle analisi future. La preparazione precedente del fit contiene inventari brevi dello stesso tipo. Non si può usare questa coppia per stimare trasferimento a una famiglia di tool indipendente.

Il worker impiega una mediana dal lato server di 3,315 ms nel prefill lungo a 128K e 3,299 ms a 256K. In entrambe le celle il punteggio risulta disponibile al layer 0 per il prefill del risultato lungo. Il tempo fino alla pubblicazione comprende la coda di lavoro e il punto di poll. Le mediane rispettive sono 82,40 ms e 53,55 ms. In decode tool la mediana del worker è 5,98 e 5,93 ms, quella fino alla pubblicazione 9,17 e 10,61 ms. Il profilo protegge il decode mediante stride 8 nel carico qualificato. Il prefill lungo resta dominato dall'elaborazione dei chunk.

### Recall e residenza a due quote

Il campione di catalogo precedente usa esperti completi sui 40 layer target, ai chunk finali delle frontiere lunghe. Le misure di runtime della nuova esecuzione hanno il proprio log. I cutoff sono statistiche sui ranking, mentre VRAM, RAM, page cache e file sono stati rilevati a quelle frontiere distinte.

| Contesto | Quota esperti | Recall@32 | Recall@64 | Recall@90 | VRAM | RAM | Page cache | File/SSD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 10.390 MiB | 58,97% | 79,66% | 88,69% | 3.202 | 6.302 | 16 | 720 |
| 128K | Automatica | 58,97% | 79,66% | 88,69% | 4.391 | 1.649 | 3.861 | 339 |
| 256K | 10.390 MiB | 37,97% | 58,78% | 72,08% | 3.202 | 6.339 | 9 | 690 |
| 256K | Automatica | 37,97% | 58,78% | 72,08% | 4.038 | 1.672 | 4.051 | 479 |

[Diagnostica storica con cataloghi e quote](mamba-ssd-hardware-adaptive.md#contesti-lunghi-e-pagine-fredde) · [Report grezzo 128K](../../../.test-tmp/mamba-checklist-close/long128/inventory/report.json) · [Report grezzo 256K](../../../.test-tmp/mamba-checklist-close/long256/inventory/report.json).

La base sperimentale includeva il guard locale già presente per saltare le teste senza consumatori. Il suo diff è salvato separatamente nello scratch. Gli hash principali sono `f597141f539f8528ec29b5eea725ce6044ceeacffc382478a20cf64796dbc4e3` per il server di misura, `f1f9f34a8d2e6c381d9de61f99f25de790663a104089f268d14299789c2f310c` per il gate indipendente e `ff2ab91e868ae825cfa89bef9a52a5e98771ad05ffa05236c8a158e0e3e0d5e3` per la sonda sul tetto. Le altre revisioni e impronte sono nel [manifest](../../../.test-tmp/mamba-checklist-close/manifest.json).

I comandi salvati sono nei file `build-cuda.json`, `build-host.json`, `gate-command.json` e nei `setup.json` delle matrici. Nel medesimo worktree si può riprodurre la compilazione con `python3 -B .test-tmp/mamba-checklist-close/build.py cuda` e il comando corrispondente con `host`. I runner HTTP `suite.py`, `pressure.py`, `granularity.py`, `feedback.py` e `retention.py` conservano esattamente i profili, il lock GPU, il modello e le fixture. Usare una nuova directory di esperimento per non sovrascrivere le evidenze. I comandi per i due contesti sono conservati nelle rispettive celle. [128K](../../../.test-tmp/mamba-checklist-close/long128/command.json) · [256K](../../../.test-tmp/mamba-checklist-close/long256/command.json).

Rimossi 683,0 MiB di binari e oggetti intermedi. Restano 214,3 MiB di sorgenti delle sonde, tracce, input e risultati. Nessuna copia di checkpoint nello scratch della qualifica. [Rimozioni verificate](../../../.test-tmp/mamba-checklist-close/cleanup.json).

## Decisione

Chiusa la qualifica M0–M10 nel perimetro streaming. Mantengo l'ammissione attuale e il controllo a gruppi da otto. Q4FIT1 rimane selezionabile con Mamba. La maggiore recall offline giustifica esperimenti di ritenzione mirati, mentre gli upload anticipati richiedono un saldo positivo fra byte evitati, ricariche delle vittime e attesa sul consumatore. Le prove estese a hardware diverso, a un modello completamente residente e alla speculazione oltre due proposte non fanno parte di questa qualifica.
