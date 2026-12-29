# Esperimenti aperti del piano Qwen4-35B Q8_0

27-28 dicembre 2026 · [Checklist](mamba-ssd-checklist.md) · [Ultima verifica](mamba-ssd-closeout-review.md)

## Riesame delle sorgenti prima dei cambi al runtime

Il riferimento ExMekh per le prove brevi è `251fb8900db5b98097f2a98eaa84767e282fbe9f`. Per estendere la matrice confronto lo stesso binario congelato da SHA-256 `9c2dfe2e9562f1beee8d5598d91ae2a7ed631ff08297a49fd49797aeb2a0dada` con i dati già acquisiti. Una prova per configurazione, inventario a freddo e prosa, fino a trenta minuti per processo. I tempi delle precedenti repliche a caldo rimangono nel rispettivo protocollo.

### Drafter ufficiale

Il commit Qwen `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` aggiorna gli shard MTP. Il figlio `c93e56b88723044caa5fb44d752795e41f7a0cc8` modifica solo `README.md`. Il [confronto per tensore precedente](mamba-ssd-live-qualification.md#riesame-del-drafter-ufficiale) ha già confermato 32 tensori identici fra il NextN incorporato in GGUF Q8_0 e il sidecar Q8_0 pubblicato. Il percorso `ds4.c:ds4_engine_open` del 35B accetta oggi solo NextN incorporato e rifiuta `opt->mtp_path`. Un test con caricamento separato richiede un percorso di mapping e dispatch indipendente. La stima MTP corrente usa quindi il drafter aggiornato già presente. [Cronologia Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B/commits/main) · [Diff del figlio](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/c93e56b88723044caa5fb44d752795e41f7a0cc8).

| Sorgente | Applicabilità locale |
| --- | --- |
| Strata `642d27b6a5a3e8acfd5db6ee241a3ac509275efa`, `docs/QWEN4_35B.md`, `engine/include/strata/prefill/routed_stream.hpp` nel precedente snapshot `3f72fa282604d2405e00a73c928c5076bc0c0df0` | Il nuovo documento copre più backend e spill. Le condizioni pubblicate per batch MTP e residenza dipendono da tier, geometria e backend. Resta trasferibile il vincolo di mantenere le copie fino all’ultimo evento del consumatore. [Revisione Strata](https://github.com/Niko1221/Strata/commit/642d27b6a5a3e8acfd5db6ee241a3ac509275efa). |
| antirez/ds4 `3386db4074203644fe089be721aa20a4c8069b7a`, `docs/SPECULATIVE_DECODING.md`, e `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_cuda.cu:cuda_model_stage_read_from` | La documentazione separa il costo di preparazione della cache NextN dal caricamento degli esperti. I test nuovi della revisione riguardano DeepSeek e Mistral. I costi dei profili Q4/BF16 pubblicati non qualificano il nostro Q8_0. [Documentazione del verifier](https://github.com/antirez/ds4/blob/3386db4074203644fe089be721aa20a4c8069b7a/docs/SPECULATIVE_DECODING.md). |
| llama.cpp `fa786e7e98e32a671afe3bdae7fefb98f21f2d8c`, `src/models/qwen4exp.cpp`, e snapshot `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `ggml/src/ggml-cuda/{ggml-cuda.cu,mmq.cuh}`, `tests/test-backend-ops.cpp` | Il percorso BF16 delle attivazioni cambia il contratto numerico e resta fuori da questa prova. Il modello esporta la frontiera NextN prima del mixer finale, e il kernel MoE mantiene distinto l’indice di ciascuna riga. L’issue di replay MTP ha quantizzazione e configurazione multi-GPU differenti. [Commit BF16](https://github.com/ggml-org/llama.cpp/commit/fa786e7e98e32a671afe3bdae7fefb98f21f2d8c) · [Issue replay](https://github.com/ggml-org/llama.cpp/issues/33673). |
| Transformers `6368664fd8ed7853c222ca878bb3210842a905a2`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` | Il dispatch del router softmax verso Triton è una variazione del backend. La selezione top-k e il confine di conversione restano il riferimento del modello. Mantengo pesi, router e dtype del percorso Q8_0. [Commit router](https://github.com/huggingface/transformers/commit/6368664fd8ed7853c222ca878bb3210842a905a2). |

### Residenza e uso della rete per fase

In `ds4_qwen4_reuse.cuh:expert_reuse_apply`, `ds4_qwen4_residency.cuh:stable_reset` e `ds4_qwen4_cuda.cuh:stage_experts_tiered` il percorso limitato ammette una tripletta richiesta già disponibile in RAM. La stessa finestra chiude poi il layer. L’opzione `REUSE_ALL` modifica anche il fallback sul miss e non realizza un confronto a una sola variabile. Il test esistente verifica protezione attraverso un intervallo e invalidazione al ripristino. Il candidato espone tetti 1/2/4 per finestra sul solo percorso a domanda. Ogni gruppo può ammettere al massimo una tripletta. Restano le guardie su memoria disponibile, esperti richiesti, pool di staging e copie in uso.

Il confronto C/K precedente mostra un vantaggio in prosa con Mamba e un costo nel prefill. Qui aggiungo un profilo sperimentale che usa lo storico per il prompt e la rete durante il decode. Il passaggio alla generazione richiede la prima previsione utile anche prima della normale scadenza dello stride. Il profilo separato senza feature MTP permette di misurare il costo della lettura della feature senza alterare la profondità e il verificatore. Si conserva la parità del modello su input isolati e tramite il gate indipendente e si confrontano quote uguali e stessi tool. Due repliche cambiano l’ordine dei bracci.

I criteri di adozione sono esito funzionale e numerico, riduzione delle attese esposte o del tempo di generazione e assenza di una perdita ripetibile sul task. L’audit precedente ha mostrato che peso dei byte e tempo end-to-end possono divergere. La [prova lunga di riuso tra layer](mamba-ssd-qualification-20261227.md#due-blocchi-da-2048-token) resta una stima del potenziale prima del costo dei buffer e dell’attenzione.

## Replay del budget di promozione

Otto sequenze teacher-forced con stesso prefisso e quote da 53 e 82 posti per layer. Ho riusato il predittore congelato e adattato il replay esistente ai limiti del candidato. A ogni gruppo può entrare al massimo un esperto mancato che il replay considera in RAM. La vittima priva di copia RAM pesa 1,25 volte. Il costo simulato di un miss via file vale cinque unità, quello RAM una. La classe RAM è fissata dal ranking iniziale. È un modello di costo, senza migrazioni reali, letture fisiche o timing. [Script](../../../.test-tmp/q4-plan-urnynefh/replay-budget.py) · [Dati per traccia](../../../.test-tmp/q4-plan-urnynefh/replay-budget.csv).

| Slot per layer | Punteggio | Riduzione costo miss con tetto 1 | Tetto 2 | Tetto 4 |
| ---: | --- | ---: | ---: | ---: |
| 53 | Storico | 5,49% | 7,12% | 7,87% |
| 53 | Mamba, blocchi da 8 | 6,04% | 7,86% | 9,21% |
| 82 | Storico | 4,31% | 5,65% | 6,34% |
| 82 | Mamba, blocchi da 8 | 4,96% | 6,47% | 7,47% |

Il replay qui conta gruppi da due token. Con 82 posti, passando da 1 a 4 Mamba aumenta le promozioni da 4.141 a 8.632. La selezione per prossimo uso continuo e quella a fasce variabili restano entro 0,07 punti percentuali dal controllo a otto token in questa simulazione. Il futuro esatto riduce il peso dei miss del 62,33% e 72,41% con 53 e 82 posti e tetto libero. Il divario comprende la libertà di sostituire senza il limite di ammissione del candidato. Non giustifica da solo un cambio immediato alla granularità del worker.

## Finestra utile delle teste addestrate

Ricalcolo sui 24 prefissi di quattro documenti tenuti fuori. Embedding del GGUF Q8_0, SSD-L, manifest, input e due checkpoint verificati per SHA-256. Per una finestra che taglia un bin ho attribuito la sua frazione temporale al log di mancato utilizzo nel bin. È un’approssimazione uniforme all’interno della fascia. I token futuri noti sono gli unici input futuri, le route del futuro entrano nelle metriche. [Script](../../../.test-tmp/q4-plan-urnynefh/head_horizons.py) · [2.784 righe di risultati](../../../.test-tmp/q4-plan-urnynefh/head-horizons.csv).

| Finestra | Criterio | Recall@32/64/90 | Recall@4 sui miss a quota 82 | Copie inutilizzate su 160 per frontiera |
| --- | --- | --- | ---: | ---: |
| 0–120 | Storico | 61,78 / 77,59 / 84,62% | 6,77% | 80,92 |
| 0–120 | Testa +512 | 63,12 / 79,60 / 87,27% | 10,31% | 60,96 |
| 0–120 | Testa +1024 | 62,03 / 78,97 / 86,86% | 10,14% | 59,67 |
| 0–512 | Testa +512 | 59,77 / 77,15 / 85,39% | 9,77% | 24,00 |
| 0–512 | Testa +1024 | 59,57 / 76,94 / 85,33% | 9,52% | 23,67 |
| 512–640 | Coda +512 | 54,70 / 73,01 / 81,93% | 9,76% | 61,54 |
| 512–640 | Testa +1024 | 55,12 / 73,40 / 82,60% | 9,93% | 59,08 |
| 640–768 | Coda +512 | 53,70 / 72,08 / 81,14% | 9,50% | 64,58 |
| 640–768 | Testa +1024 | 54,32 / 72,97 / 82,42% | 9,54% | 61,46 |
| 768–1024 | Coda +512 | 53,23 / 71,30 / 80,65% | 9,30% | 43,62 |
| 768–1024 | Testa +1024 | 50,51 / 71,16 / 80,71% | 9,61% | 42,96 |

Per 0–120 la +512 cattura più eventi mancanti e riduce i falsi positivi rispetto allo storico. Oltre 512 la testa lunga migliora di poco le prime fasce rispetto a prolungare il tasso dell’ultimo bin della +512. Sul bin finale il vantaggio si riduce o cambia segno a seconda del cutoff. La misura in millisecondi deve ancora attribuire il costo delle copie anticipate e la loro scadenza. La scelta del cutoff o dell’orizzonte non può basarsi sulle sole recall.

### Costi per ciclo del verificatore

Il modello 35B sperimentale usa il percorso `ds4_session_qwen4_spec_cycle_inner`. Il campionamento con callback dei tool obbliga la verifica a due righe. Senza callback, il candidato esistente sceglie fino a tre righe con `DS4_QWEN4_MTP_AUTO_COST` usando millisecondi per token confermato. L’[audit del verifier](mamba-ssd-runtime-qualification.md) documenta il vincolo numerico di conservare l’attenzione per riga. I riferimenti aggiornati sopra distinguono lettura dei pesi del draft, verifica e replay. Aggiungo tempi a parete facoltativi per replay iniziale, target singolo, verifica, rollback e nuovo draft. Le sezioni usano i punti di ritorno già esistenti, senza sincronizzazioni CUDA aggiunte. Il tempo residuo include campionamento, commit e contabilità. I denominatori sono token confermati e righe verificate. L’esperimento di scelta del budget resta valido solo con profilo disattivato per i confronti di latenza.

### Proiezione condivisa o separata

Tre seed a parità di encoder congelato e documenti, addestramento congiunto delle due teste e stesso ordine dei batch. Entrambe partono dalla stessa proiezione iniziale. Il controllo separato la aggiorna due volte in matrici indipendenti. Il candidato condiviso ha una sola matrice. Si seleziona l’epoca sulla media della BCE di validazione, poi si misura sul test. [Script](../../../.test-tmp/q4-plan-urnynefh/ablate-projections.py) · [Artefatto delle tre repliche](../../../.test-tmp/q4-plan-urnynefh/projection-ablation.json).

| Proiezione | Parametri delle due teste | BCE test media +512 | BCE test media +1024 |
| --- | ---: | ---: | ---: |
| Separata | 497.840 | 0,55220 | 0,65968 |
| Condivisa | 399.536 | 0,55144 | 0,66052 |

Il risparmio è di 98.304 parametri. L’effetto di predizione è piccolo e cambia fra seed nelle singole teste. Mantengo i checkpoint separati già qualificati per il confronto live, che usa pesi identici alle prove precedenti. Questa ablation CPU non misura la latenza del worker e non esporta nuove teste.

## Ablation delle fasce e cadenza

Stesse otto tracce del replay della residenza, gruppi da due token, una promozione per gruppo e tetto 2 nella finestra. Per misurare il contributo di una fascia azzero solo i suoi hazard, conservando il resto del punteggio. Il trigger adattivo usa l’intersezione delle route dei due intervalli precedenti da otto token e può inviare dopo 16 token di storia nuova, con un massimo di 64 token fra invii. Non guarda le route future per decidere quando aggiornare. L’oracolo e i dati registrati restano gli unici riferimenti futuri del replay. [Comando del replay](../../../.test-tmp/q4-plan-urnynefh/replay-cadence.py) · [Dati](../../../.test-tmp/q4-plan-urnynefh/replay-cadence.csv).

| Cadenza | Variazione del costo miss con 53 posti | Con 82 posti | Previsioni |
| --- | ---: | ---: | ---: |
| 32 token | 0% | 0% | 128 |
| 8 token | −3,11% | −1,90% | 512 |
| 64 token | +2,26% | +1,74% | 64 |
| Trigger sulle route | −0,19% | −0,33% | 123 |

L’effetto della rimozione delle fasce +9–32, +33–64 e +65–120 resta tra −0,01 e +0,07% del costo simulato. Rimuovere +1–8 riduce il peso dei miss di 0,16% e 0,06% nelle due quote, compatibile con sovrapposizione fra punteggio e domanda appena servita. Su questo campione, una cadenza più frequente modifica più decisioni di una granularità più fine a cadenza identica. La prova non include contesa oppure durata delle richieste GPU.

### Futuro esatto a uguale limite

Ho ripetuto l’oracolo limitando l’ammissione a una tripletta richiesta già in RAM per gruppo, fissando quota, soglia e tetto per finestra. Il punteggio stima un uso entro 120 token con decadimento di 32 token e il successivo utilizzo esatto dopo il gruppo. Sui 53 posti, il costo diminuisce del 6,71%, 9,75% e 12,76%, contro 6,04%, 7,86% e 9,21% di Mamba. Sugli 82 posti le riduzioni sono 5,50%, 7,86% e 9,79%, contro 4,96%, 6,47% e 7,47%. La previsione può quindi guadagnare ancora, soprattutto con più sostituzioni. La differenza a tetto uguale è molto più piccola dell’oracolo senza limite. [Comandi e replay](../../../.test-tmp/q4-plan-urnynefh/replay-matched-oracle.py) · [Dati](../../../.test-tmp/q4-plan-urnynefh/replay-matched-oracle.csv).

## Prima cella a 256K completata

Il braccio A con quota automatica ha completato l’inventario in 1.638,35 s, con 262.552 token di prompt al massimo e 262.072 token nel prefill lungo. Quel turno decodifica a 7,05 token/s. La prosa successiva raggiunge 13,54 token/s. Zero pagine dei due shard Linux residenti all’avvio. Il file finale e la firma dell’inventario coincidono con i bracci a 256K già misurati. Il totale include il prefill del risultato reale degli strumenti.

| 256K, quota automatica | Inventario freddo | Decode tool lungo | Prosa |
| --- | ---: | ---: | ---: |
| A · Qwen | 1.638,35 s | 7,05 t/s | 13,54 t/s dopo l’inventario |
| B · Qwen e MTP | 1.647,31 s | 7,59 t/s | 12,96 t/s dopo inventario caldo |
| C · Qwen, MTP e Mamba | 1.584,25 s | 7,76 t/s | 13,31 t/s dopo inventario caldo |

I tempi di inventario usano tutti la partenza fredda. Il confronto della prosa richiede tenere conto della differenza di stato. C impiega circa il 3,30% in meno di A e il 3,83% in meno di B sul task freddo. La quota adattiva può variare fra avvii. [Matrice con le firme](../../../.test-tmp/q4-plan-urnynefh/matrix-verified.csv) · [Nuovo risultato A](../../../.test-tmp/q4-plan-urnynefh/live-256-auto-A/inventory/report.json).

### A a 256K con quota fissa

A completa l'inventario freddo in 1.684,51 s rispetto a 1.673,79 s del B archiviato. Entrambi riservano 10.893.787.136 byte per gli esperti, quota nominale 10.390 MiB. Il delta di 10,72 s vale +0,64% rispetto a B. Il prefill lungo è 1.650,61 s per A e 1.641,98 s per B. A misura 7,10 token/s nel decode del turno lungo contro 6,30 di B. La prosa di 128 token dopo il task A, con 262.553 token di prefisso recuperati, misura 10,79 token/s; la prosa archiviata per B segue la ripetizione calda. Le due firme dell'inventario coincidono e gli shard GGUF partono con zero pagine Linux residenti. Il processo A ha impiegato 1.707,68 s inclusi avvio del worker di controllo, teardown e prosa. [A freddo, dati grezzi](../../../.test-tmp/q4-plan-urnynefh/live-256-10390-A/inventory/report.json) · [Matrice verificata](../../../.test-tmp/q4-plan-urnynefh/matrix-verified.csv).

## Pubblicazione negli esperimenti C/K già eseguiti

Ho riletto i quattro log a quota automatica e associato la pubblicazione alle fasi HTTP osservate, usando i confini `prompt start` e `prompt done`. Il tempo tra invio e pubblicazione include attesa, IPC e intervallo prima del prossimo controllo nel loop. L’osservazione tardiva può quindi rivelarsi utile ai layer successivi. [Timeline](../../../.test-tmp/q4-plan-urnynefh/prediction-timeline.csv) · [Parser](../../../.test-tmp/q4-plan-urnynefh/timeline.py).

| Metodo e fase | Previsioni | Mediana worker | Mediana invio → pubblicazione | Pronte al layer 0 |
| --- | ---: | ---: | ---: | ---: |
| Storico, prefill | 10 | 0,46 ms | 4,58 ms | 10 |
| Mamba, prefill | 10 | 5,66 ms | 46,88 ms | 3 |
| Storico, decode | 18 | 0,43 ms | 4,73 ms | 2 |
| Mamba, decode | 18 | 3,54 ms | 8,35 ms | 1 |

La curva precedente con Qwen concorrente e input congelati misura −0,37% sul prefill con replay periodico del grafo, entro la differenza fra giri. La raccolta separata aggiunge misure di preparazione, upload, grafo e lettura delle tre reti. Distinguo il costo interno del worker dal costo esposto alla richiesta. [Coppie con carico concorrente](mamba-ssd-hierarchical-prefetch.md).

### Testa censurata per il prossimo utilizzo

Ho riusato l’encoder SSD-L e gli embedding Qwen congelati. La testa stima la probabilità di primo uso in ciascun bin solo per esperti ancora senza evento, con censura a destra a 512 o 1.024. Stesse fixture e selezione dell’epoca sulla partizione di validazione. Sul test, la log-loss condizionale della +512 è 0,45240 / 0,44915 / 0,45714 sui tre seed. La testa di presenza attuale, interpretata come hazard, misura 0,44890. La +1024 condizionale misura 0,53785 / 0,53687 / 0,54235, contro 0,52769. Scarto questo candidato sulla coorte attuale. I confronti live continuano a usare i pesi di presenza validati. [Script](../../../.test-tmp/q4-plan-urnynefh/train-right-censored.py) · [Log-loss e Brier per fascia](../../../.test-tmp/q4-plan-urnynefh/right-censored-next-use.json).

## Recall e collocamento già verificati a entrambe le quote

Il seguente controllo usa il chunk finale CLI e le stesse route per ciascuna quota. Recall sugli eventi di routing nei primi 120 token. Il tier di un esperto completo è quello più lento fra le proiezioni gate, up e down. Miss file indica la disponibilità via file al campionamento. I byte letti fisicamente dipendono anche dalla page cache e dal filesystem.

| Contesto e quota | Recall@32/64/90 | VRAM | RAM del runtime | Page cache Linux | Miss file |
| --- | --- | ---: | ---: | ---: | ---: |
| 128K, automatica | 84,42 / 94,75 / 97,53% | 4.160 | 0 | 5.658 | 422 |
| 128K, 10.390 MiB | 84,42 / 94,75 / 97,53% | 3.160 | 0 | 6.588 | 492 |
| 256K, automatica | 84,77 / 94,70 / 97,52% | 4.164 | 526 | 4.945 | 605 |
| 256K, 10.390 MiB | 84,77 / 94,70 / 97,52% | 3.258 | 5.535 | 93 | 1.354 |

Questi conteggi sommano a 10.240 esperti in tutte le righe. Le quote cambiano la residenza. Nel campione CLI le recall restano identiche alla stessa lunghezza. Il [campione del task tool di 128K](mamba-ssd-live-qualification.md#chiusura-della-matrice-estesa) ha una distribuzione diversa, con 58,97 / 79,66 / 88,69% sui primi 120 token. Registro le osservazioni HTTP come un carico separato. [Quattro campioni CLI](mamba-ssd-followup.md#sweep-e-contesti-lunghi).

## Valore del prossimo uso con costo per livello

Per ogni layer, costruisco dagli output Mamba un hazard per token per tutti i 256 esperti, con `h(e,t) = 1 - (1 - p(e,t))^8`. L'indipendenza degli otto routing è un'approssimazione. Dopo la domanda appena eseguita, il replay calcola la ricorrenza `V(t) = h(t) + 2^(-1/H) (1-h(t)) V(t+1)` fino al passo 120. Il punteggio della vittima moltiplica questo valore per il costo del miss in RAM, page cache o via file. Il candidato ha già una tripletta RAM e deve essere presente nella domanda effettiva. Il saldo usa il confronto con un margine, un solo scambio per gruppo da due e due scambi per finestra da 32. Le quote sono 53 e 82 per layer. Assegno i livelli in modo riproducibile con una parte dei residenti VRAM senza copia host e vario i rapporti di costo. Le quattro tracce di sviluppo vengono da `trace-00001.m5`, partizione di validazione. Le quattro tracce di misura vengono da `trace-00002.m5`, partizione test. [Script del replay](../../../.test-tmp/q4-plan-urnynefh/replay-economics.py) · [816 esiti](../../../.test-tmp/q4-plan-urnynefh/replay-economics.csv) · [Aggregazione](../../../.test-tmp/q4-plan-urnynefh/summarize-economics.py).

| Slot per layer | Costo RAM / page cache / file | Riduzione costo con controllo a blocchi | Valore del prossimo uso | H scelto |
| ---: | --- | ---: | ---: | ---: |
| 53 | 1 / 1 / 1 | 16,56% | 17,11% | 64 |
| 53 | 1 / 1,5 / 2,5 | 11,88% | 12,74% | 32 |
| 53 | 1 / 1,5 / 5 | 8,11% | 10,15% | 32 |
| 82 | 1 / 1 / 1 | 21,19% | 21,68% | 120 |
| 82 | 1 / 1,5 / 2,5 | 13,69% | 14,56% | 64 |
| 82 | 1 / 1,5 / 5 | 8,58% | 10,67% | 120 |

Le percentuali sono rispetto alla residenza iniziale senza cambi. Con 82 posti e file lento, il valore del prossimo uso diminuisce il costo simulato del 2,29% rispetto al controllo a blocchi, pur causando 74 miss aggiuntivi. Salva 23.654 accessi che la residenza fissa avrebbe dovuto caricare, ne perde 6.756 che la residenza fissa avrebbe servito e lascia inutilizzati 472 nuovi ammessi su 3.781 entro la fine della traccia. Il risultato mostra che anche il solo conteggio dei miss può ordinare male due politiche. La scelta di `H` varia con quota e prezzo ipotizzato. I risultati simulano la disponibilità dei livelli. La prova tiene fissi i livelli host sul futuro, senza stimare sovrapposizione, demozioni, latenze di coda né SSD fisico. Per applicare il criterio nel motore servono costi esposti e residenza osservati sullo stesso traffico. Conservo la prima [prova entro la sola validazione](../../../.test-tmp/q4-plan-urnynefh/replay-economics-val-only.csv) per confrontare la sensibilità del risultato alla partizione.

## Costi osservati del ripristino e attese del motore

Nell'inventario già archiviato, la frontiera ripristinata è 131.480 o 262.480 token, a seconda del contesto, e l'append successivo elabora 72 token. Il checkpoint del ricorrente occupa fino a 63,09 MiB per frontiera nelle due taglie. A 128K, i processi A/B/C con inventario cold e warm registrano 6–7 catture, 52,98–66,28 ms complessivi, e due ripristini, 2,76–3,09 ms complessivi. A 256K con quota automatica i processi B e C registrano 64,52 e 69,89 ms complessivi di cattura e 4,19 e 4,56 ms per due ripristini. L'inventario A in passaggio singolo registra quattro catture per 39,10 ms e un ripristino di 2,26 ms. I valori includono le catture inutilizzate. La misura del costo sotto pressione concorrente è separata. [Contatori per processo](../../../.test-tmp/q4-plan-urnynefh/server-costs.csv) · [Confronto breve con prefill completo](mamba-ssd-inference-audit.md#prefisso-dopo-una-chiamata).

I tempi di `expert_read_ms` sommano il lavoro dei lettori anche quando concorrenti. `expert_h2d_ms` include il tempo host di preparazione, invio CUDA e alcuni percorsi sincroni. `gpu_wait_ms` misura a parete il tratto di attesa dello staging decode del motore e include lavoro host nello stesso intervallo. Nel confronto storico B/C a 256K automatico risulta 26,38 / 25,44 s per intero processo. Il totale di selezione delle vittime, 246,84 / 240,86 ms, comprende gli altri percorsi cache. Per i vecchi contatori HTTP, la numerazione delle richieste non attribuisce l'intero MTP. Nessuna somma fra questi tempi fornisce i millisecondi risparmiati sul percorso critico per singola copia. [Codice dei contatori](../../../ds4_qwen4_cuda.cuh) · [Script di estrazione](../../../.test-tmp/q4-plan-urnynefh/server-costs.py).

### Costo isolato del socket locale

Ho misurato 300 scambi per formato, alternando l'ordine e usando le stesse dimensioni dei frame di richiesta e risposta del worker reale. Il thread destinatario riceve ogni blocco con `recv_into` e risponde con un frame preallocato. Non esegue il predittore. Decode completo: 482.372 byte in ingresso, 614.408 in uscita, mediana 0,182 ms, p95 0,285 ms. Con ingresso senza feature il traffico scende a 64.580 byte e la mediana a 0,141 ms. Con 8 o 24 feature inviate in formato sparso le mediane misurate sono 0,226 e 0,218 ms. Le due teste prefill, che rispondono con 81.928 byte, misurano 0,113 e 0,101 ms. Il test copre il trasporto isolato. I ritardi di pubblicazione osservati nel carico reale possono dipendere dalla disponibilità del worker e dal momento in cui il server controlla il suo risultato. Il risparmio medio teorico di eliminare questo trasporto è inferiore a 0,006 ms per token con aggiornamento ogni 32. Valutare un port nativo per coabitazione CUDA solo dopo aver identificato un'attesa esposta maggiore. [Microbenchmark](../../../.test-tmp/q4-plan-urnynefh/ipc-local.py) · [Misure](../../../.test-tmp/q4-plan-urnynefh/ipc-local.csv).

## Copie predittive pronte, in volo e poi inutilizzate

Ho separato i byte H2D dello staging per l'evento CUDA del lotto al momento in cui sono note le route. `ready=1` indica che tutte le copie del lotto sono completate. `ready=0` con staging attivo indica che il lotto non è completo, anche se alcune proiezioni possono essere già arrivate. La domanda confermata identifica i byte usati. La differenza fra H2D e usati identifica i byte consumati da staging inutile nel chunk. Le ultime due colonne riportano richieste di prelettura e lavoro RAM avviato, quindi non sono byte letti fisicamente da SSD. [Parser](../../../.test-tmp/q4-plan-urnynefh/staging-accounting.py) · [Per processo](../../../.test-tmp/q4-plan-urnynefh/staging-accounting.csv) · [Per layer e posizione](../../../.test-tmp/q4-plan-urnynefh/staging-timeline.csv).

| Inventario, controllo a freddo e caldo nello stesso processo | Pronti e usati, GB | In lotto incompleto e usati, GB | Inutilizzati, GB | File advice, GB | Richiesti ai lettori RAM, GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| SSD-L originale, coda nota | 5,618 | 2,360 | 0,445 | 1,431 | 0,170 |
| Testa +512 | 5,324 | 2,493 | 0,565 | 1,116 | 0,172 |
| Testa +1024 | 5,431 | 2,433 | 0,518 | 1,768 | 0,175 |
| Storico, coppia K/P a limite uguale | 4,931 | 2,122 | 2,470 | 0,013 | 0,079 |
| Mamba, stessa coppia K/P | 4,864 | 1,970 | 3,267 | 0,090 | 0,275 |

In quest'ultima coppia Mamba anticipa circa 0,58 GB in più, ma i byte di pesi pronti e poi richiesti calano di circa 67 MB. Una previsione futura più informativa può cambiare quali copie si fanno, quanto presto partono, quali vittime vengono riutilizzate e la concorrenza per PCIe. Per il prefisso noto la +1024 avvia circa 0,34 GB di advice in più rispetto al controllo. Il confronto non qualifica una nuova finestra per SSD. Anche il rapporto di byte pronti è un limite superiore al beneficio, perché una parte del carico ordinario sarebbe stata già nascosta dietro i kernel. La differenza appaiata dei tempi end-to-end rimane il gate. [Coppia K/P e limiti](mamba-ssd-hierarchical-prefetch.md#confronto-di-informazione-scadenze-e-ammissione).

## Matrice a freddo completata

Il 27 dicembre hanno terminato tutte e quattro le esecuzioni aggiuntive, ciascuna entro 30 minuti. Il gate numerico del binario candidato ha passato tokenizzazione, greedy, parità fra percorsi di memoria e frontiera di prefill sparse. Le prove estese usano il binario storico congelato. I test minori qui sotto usano quello candidato. Le risposte, gli argomenti e il file finale `ALDER=50, BIRCH=42, TOTAL=92` coincidono fra i bracci a parità di contesto. Per le celle completate il 27 dicembre, la cache Linux di entrambi gli shard ha zero pagine prima dell'avvio. Il test non misura la cache Windows sottostante. [Matrice e firme](../../../.test-tmp/q4-plan-urnynefh/matrix-verified.csv) · [Gate CUDA](../../../.test-tmp/q4-plan-urnynefh/gate.log).

| Quota fissa 10.390 MiB, 256K | Inventario freddo | Prefill lungo | Decode tool lungo | Prosa di 128 token |
| --- | ---: | ---: | ---: | ---: |
| A · Qwen | 1.684,51 s | 1.650,61 s | 7,10 t/s | 10,79 t/s |
| B · Qwen e MTP | 1.673,79 s | 1.641,98 s | 6,30 t/s | 8,94 t/s dopo replica calda |
| C · Qwen, MTP e Mamba | 1.657,07 s | 1.624,66 s | 6,57 t/s | 9,86 t/s |

C conclude l'inventario freddo in 1,63% in meno di A e in 1,00% in meno di B. Il prefill lungo scende di 25,95 s rispetto ad A. Il decode del turno lungo perde 7,42% rispetto ad A e guadagna 4,36% rispetto a B. A e C usano la stessa quota e un solo inventario freddo seguito da prosa. In A/C il totale H2D di processo scende da 1.951,15 a 1.857,63 GB, −4,79%, mentre la prosa scende da 10,79 a 9,86 token/s. I 3.912,00 GB del processo B includono inventario freddo e caldo, quindi per quel braccio uso tempi e contatori del turno di interesse. L'avvio del server a quota fissa misura 3,02 / 2,42 / 5,10 s per A/B/C. Il primo output del primo tool dopo avvio misura 25,27 / 21,52 / 25,11 s. Nel follow-up B a 128K automatico, il task misura 435,89 s, +128 token di prosa a 13,33 token/s. La prosa è una richiesta di continuazione, con il prefisso del tool in cache.

### Recall e residenza a entrambe le quote nelle frontiere HTTP

Alla fine del prefill che arriva a 262.480 token, il log C a quota fissa contiene un campione di 40 layer. La tabella include anche il campione corrispondente a 128K, frontiera 131.480. Recall su 38.400 eventi dei primi 120 token in ciascun chunk diagnostico, usando la tripletta completa per determinare il tier.

| Campione HTTP | Recall@32 | Recall@64 | Recall@90 | VRAM | RAM del runtime | Page cache Linux | Miss file |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K, 10.390 MiB | 58,97% | 79,66% | 88,69% | 3.202 | 6.302 | 16 | 720 |
| 128K, automatica | 58,97% | 79,66% | 88,69% | 4.391 | 1.649 | 3.861 | 339 |
| 256K, 10.390 MiB | 37,97% | 58,78% | 72,08% | 3.202 | 6.339 | 9 | 690 |
| 256K, automatica | 37,97% | 58,78% | 72,08% | 4.038 | 1.672 | 4.051 | 479 |

Dei 3.600 esperti nel top 90 dei 40 layer, 1.868 sono in VRAM, 1.718 sono servibili dalla RAM del runtime e 14 passano dal file. Nel top 32 i conteggi sono 897 e 383, tutti servibili da VRAM o RAM. Le due quote e le due lunghezze hanno anche [quattro campioni CLI](#recall-e-collocamento-già-verificati-a-entrambe-le-quote). Il workload influenza la recall: alla fine del prompt tool la distribuzione osservata è diversa dal CLI. [Log HTTP](../../../.test-tmp/q4-plan-urnynefh/live-256-10390-C/inventory/01-C/server.log).

Con quota automatica a 128K, la replica C completa il task in 426,48 s contro 435,89 s di B, −2,16%. Il prefill lungo scende da 404,95 a 395,20 s. Le copie di processo scendono da 870,68 a 805,22 GB, −7,52%, a parità di firma, uno stesso giro freddo e prosa. Il decode del turno lungo passa da 7,83 a 7,43 t/s e la prosa da 13,33 a 12,34 t/s. La quota effettiva di C è 14.950.268.928 byte per gli esperti, 15,60 MB in meno di B. Il picco dell'intera GPU è 23.658 MiB su 438 campioni con PCIe Gen4 ×2. I conteggi alla frontiera prendono in considerazione lo stato effettivo della cache di quel chunk, che varia con la quota. [Nuova replica C](../../../.test-tmp/q4-plan-urnynefh/live-128-auto-C-tier-sample/inventory/report.json) · [Picco VRAM e PCIe](../../../.test-tmp/q4-plan-urnynefh/live-128-auto-C-tier-sample/gpu-samples.csv) · [Campioni completi dei 40 layer](../../../.test-tmp/q4-plan-urnynefh/http-tier-samples.csv).

Con quota automatica a 256K, C replica l'inventario freddo in 1.622,25 s con stesso output, rispetto a 1.638,35 s di A e 1.647,31 s di B. Il risultato C è tra questi controlli e il precedente C da 1.584,25 s. La variazione di C fra le due esecuzioni è 38,00 s. Le due quote automatiche effettive di C raggiungono 13,77 e 14,00 GB in VRAM per gli esperti, mentre A raggiunge 14,59 GB. Nel nuovo C il turno lungo misura 1.590,08 s di prefill e 7,33 token/s di decode tool. La prosa di continuazione misura 11,77 token/s, rispetto a 13,54 di A applicato allo stesso protocollo in passaggio singolo. Il picco dell'intera GPU è 23.514 MiB su 1.623 campioni a PCIe Gen4 ×2. I due shard hanno zero pagine Linux residenti. Il processo registra 1.197,44 GB di `rchar` e 35,22 GB di `read_bytes` durante l'inventario. [Replica C a 256K](../../../.test-tmp/q4-plan-urnynefh/live-256-auto-C-tier-sample/inventory/report.json) · [Picco e link](../../../.test-tmp/q4-plan-urnynefh/live-256-auto-C-tier-sample/gpu-samples.csv).

### Letture file e letture attribuite a un dispositivo Linux

Per ogni richiesta completa uso il delta di `/proc/PID/io` del server già raccolto dal client. `rchar` conta i byte passati attraverso le chiamate di lettura e può includere pagine già residenti. `read_bytes` è il contatore Linux delle letture servite dal livello a blocchi per quel processo. Entrambi includono anche letture del motore diverse dalle proiezioni degli esperti. Su WSL il dispositivo virtuale può essere servito dalla cache di Windows. Le letture SSD fisiche dell'host richiedono un'altra misura. [Dati per inventario](../../../.test-tmp/q4-plan-urnynefh/matrix-process-io.csv).

| C, inventario | Linux `rchar`, GB | Linux `read_bytes`, GB |
| --- | ---: | ---: |
| 128K, quota fissa, freddo | 47,11 | 38,69 |
| 128K, automatica, freddo con campione tier | 586,10 | 35,05 |
| 256K, quota fissa, freddo | 47,24 | 38,89 |
| 256K, automatica, freddo archiviato | 1.176,51 | 35,28 |
| 256K, automatica, replica a caldo archiviata | 469,34 | 1,49 |

Nelle prove automatiche più pesi possono passare spesso da file e page cache, anche a fronte di meno letture attribuite al dispositivo Linux. Contare le chiamate di lettura o i miss file come traffico SSD fisico attribuirebbe al supporto un collo di bottiglia che in parte è nel percorso RAM e nelle copie host.

## Selezione per fase e tetto delle sostituzioni

Due ordini del task d'inventario da 12 righe, stesso recupero del prefisso, stessi shard freddi, byte di residenza esperti in VRAM identici e stessa firma per tutte le 22 prove. Le somme di H2D per fase e richiesta coincidono con il totale di processo. `C` usa Mamba, `K` lo storico, `H` lo storico nel prefill e Mamba in decode, `N` maschera solo le feature MTP rispetto a `C`. [CSV verificato](../../../.test-tmp/q4-plan-urnynefh/short-verified.csv) · [Comandi e interruttori](../../../.test-tmp/q4-plan-urnynefh/tests.json).

| Confronto appaiato | Variazione fine task nei due ordini | Variazione decode tool | Variazione prosa | Variazione H2D decode e MTP |
| --- | ---: | ---: | ---: | ---: |
| H contro C | +4,44% / +0,03% | −5,39% / −3,89% | +0,01% / −3,80% | −0,07% / −0,07% |
| K contro C | +4,91% / +0,65% | −5,22% / −4,04% | −1,14% / −3,08% | +0,90% / +0,91% |
| N contro C | +1,20% / +0,45% | +1,22% / −1,47% | −2,60% / −1,50% | +0,01% / +0,01% |
| C tetto 2 contro C tetto 1 | −2,05% / +1,35% | +0,52% / +0,19% | +1,50% / +0,01% | −0,87% / −0,87% |
| C tetto 4 contro C tetto 1 | −1,31% / −0,48% | +4,29% / +6,58% | +2,77% / +2,94% | −2,59% / −2,59% |
| K tetto 4 contro K tetto 1 | +0,34% / −0,67% | +1,64% / −0,29% | −1,71% / −0,87% | −0,09% / −0,08% |

In questo caso il candidato a tetto 4 con Mamba fa 1.397–1.398 promozioni, contro 476. Il risparmio di decode e MTP è 1,237 GB per prova. Il prefill varia fra −0,63% e +0,62%. È la configurazione da verificare su un task indipendente prima di scegliere un default. Il tetto 2 mostra un effetto incoerente sul tempo del task. Il dispatch ibrido H perde nel decode rispetto a C. L'ablation N conferma nei log l'assenza di feature MTP nella previsione, con il verifier attivo e la stessa firma. Il tempo misurato dà una ragione per conservare le feature nel candidato.

## Fusione e sovrapposizione nel percorso Q8_0

Nel prefill del trunk, il ring su due buffer riusa le tre proiezioni quantizzate per le righe che chiedono lo stesso esperto. Il copy stream pubblica un evento per il gruppo. Lo stream di calcolo lo aspetta e restituisce un evento dopo l'ultimo consumatore del buffer. Sul profilo Ampere, `matrix_dispatch` seleziona `matrix_reg<8>` per il routed Q8_0. Le tile leggono i Q8_0 e materializzano il valore locale prima delle MMA TF32 con correzione di precisione. Gate/up e SwiGLU condividono il percorso quando applicabile. Nel ring Q8_0 il caricamento è già quantizzato anche attraverso PCIe. [Ring CUDA](../../../ds4_qwen4_ring.cuh#L558) · [Dispatch routed](../../../ds4_qwen4_cuda.cuh#L3327).

Le proiezioni dense Q8_0 hanno un percorso distinto, `dense_q8_blas`, che prepara componenti FP16 alte e basse, riusa la tile di pesi e preserva la geometria di accumulo dei sottogruppi da 256 righe. I percorsi dense F16 includono già varianti `cp.async`. Per cambiare queste proiezioni occorre preservare i confini di precisione verificati e misurare il contributo end-to-end oltre le copie degli esperti. Il confronto sui chunk include 256–4.096 righe e il ring da 128/256 MiB appaiato a chunk 2.048. [Proiezioni dense](../../../ds4_qwen4_cuda.cuh#L3677) · [Confronti precedenti Q8, formati e limiti](q8-cuda-20261209.md#esperimento-p1--chunk-capacità-del-ring-e-ram-intermedia).

### Tetto per layer con riscontro dalle richieste successive

Il replay registra il primo accesso a ciascun candidato ammesso e a ciascuna vittima nella finestra. Annulla la registrazione precedente per un esperto se un altro scambio ne cambia la residenza prima di quell'accesso. Alla frontiera riduce il tetto se il costo delle vittime richieste supera quello dei candidati riusati. Due finestre favorevoli consecutive con tetto esaurito consentono di risalire. Il confronto include avvio con tetto 1 e 4. Le quattro tracce di `trace-00011.m5` sono verificate separatamente dopo la prima coorte di test. [Script](../../../.test-tmp/q4-plan-urnynefh/replay-feedback.py) · [Dati per traccia](../../../.test-tmp/q4-plan-urnynefh/replay-feedback.csv).

| Coorte di test | Posti per layer | Tetto 4 fisso, costo contro tetto 1 | Adattivo da 4, costo contro tetto 1 | Promozioni fisso / adattivo |
| --- | ---: | ---: | ---: | ---: |
| 00002 | 53 | −2,21% | −2,05% | 6.029 / 5.278 |
| 00002 | 82 | −2,64% | −2,40% | 5.513 / 4.889 |
| 00011 | 53 | −2,88% | −2,33% | 4.307 / 3.952 |
| 00011 | 82 | −2,95% | −2,32% | 3.843 / 3.650 |

Il riscontro riduce le sostituzioni del 5–12% rispetto al tetto 4, rinunciando a parte del vantaggio sui miss in entrambe le coorti. Avviarlo a 1 fa crescere il tetto medio fino a circa 1,7–2,0 e ottiene riduzioni del costo di 1,13–1,28%. Il primo criterio richiedeva più di un riuso per crescere dal tetto 1, rendendo quell'avvio incapace di adattarsi. Il controllo corretto usa due finestre come conferma. La decisione live attuale resta a tetto fisso. Per introdurre il riscontro serve verificare che la riduzione di promozioni compensi le ricariche aggiuntive e il lavoro di contabilità.

## Letteratura per scegliere la politica di trasferimento

- **ProMoE, v3, §§4–5.** GoodPred misura accuratezza e arrivo utile. La coda assegna priorità alla domanda appena il router la conferma e suddivide i trasferimenti nei tre pesi dell'esperto. Sul nostro ring il gate è già la sorgente della domanda effettiva. Un eventuale nuovo scheduler deve limitare il lavoro speculativo già inviato alla GPU e poter scartare quello ancora nella coda host. L'ordine di calcolo e riduzione di Qwen4 resta quello esatto. [ProMoE](https://arxiv.org/html/2410.22134v3#S5).
- **COPE, v1, §§4–6.** Il replay collega quote e route ai tempi misurati di sequenze che comprendono caricamento, kernel e sincronizzazione. La combinazione di tempi atomici non riproduce da sola la contesa. La valutazione è su A100, 4090 e 5090 e presuppone che i pesi entrino nella RAM host. Per trasferirne il metodo qui, i profili devono includere i miss del file, il link ×2 e le copie KV simultanee. [COPE](https://arxiv.org/html/2610.33404v1#S4).
- **Weighted paging con predizioni e costi ignoti.** L'oracolo a costi diversi è più pertinente di Belady con peso uniforme. Il prezzo di una vittima dipende anche dalla copia RAM effettivamente disponibile e dalla coda. Nei replay sopra il costo è ancora un'ipotesi. La qualifica del motore richiede campionare tempi delle copie a domanda, condizionati per tier e carico, e verificare il saldo end-to-end. [Learning-Augmented Weighted Paging](https://arxiv.org/abs/2011.09076v2) · [Online Weighted Paging with Unknown Weights](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8f9d459c19b59b5400ce396e0f8c23e0-Abstract-Conference.html).
- **Cadenza e composizione dei segnali.** La predizione parsimoniosa motiva aggiornamenti quando possono cambiare una scelta reale. MoE-Infinity studia la stabilità del working set per richieste individuali, per cui lo storico locale resta un controllo pertinente. ST-MoE sfrutta anche correlazioni tra layer tramite hardware dedicato. Il lavoro di Madan et al. prova anche a eseguire esperti predetti. Il confronto ExMekh usa sempre gli esperti selezionati dal router originale e mantiene la matrice di parità. [Parsimonious Learning-Augmented Caching](https://proceedings.mlr.press/v162/im22a.html) · [MoE-Infinity](https://arxiv.org/abs/2401.14361v3) · [ST-MoE](https://arxiv.org/html/2606.15453v1#S4) · [Speculating Experts](https://arxiv.org/abs/2603.19289v1).

Per un singolo gruppo, il criterio utile è il ritardo evitabile quando una copia manca al consumo, meno il tempo sottratto a domanda e KV e il costo delle nuove ricariche della vittima. Con i 3,315 GB/s isolati misurati sul link, una proiezione Q8_0 da circa 1,11 MB richiede circa 0,34 ms di sola banda. Quattro triplette già accodate rappresentano circa 4 ms di servizio anche senza un ritardo lato host. La priorità del CUDA stream è un suggerimento di scheduling e non interrompe il lavoro già avviato. Per questo la futura prova di deadline deve confrontare un budget di byte in volo esplicito, con la stessa politica di residenza, e misurare quanto tempo rimane esposto. [Calibrazione H2D](mamba-ssd-inference-audit.md#collegamento-tra-host-e-gpu) · [CUDA 12.4.1, stream priority](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-runtime-api/group__CUDART__STREAM.html).

## Repliche delle teste sul task con strumenti

Il confronto usa l'inventario da 35 righe per file, prompt e quota da 10.390 MiB uguali. Tutte le sei prove completano il file e hanno la stessa firma. Il worker carica entrambi i checkpoint in tutti i bracci. Il profilo delle teste aggiunge quattro slot di staging per layer e i contatori di collocamento. È una misura del bundle di prefill. Quattro processi partono con 2.573–2.736 pagine Linux residue, riportate come `cold_unknown`. Nel primo ordine C e +512 partono entrambi con zero pagine. [Dati e output](../../../.test-tmp/q4-plan-urnynefh/short-verified.csv) · [Contatori dei lotti](../../../.test-tmp/q4-plan-urnynefh/staging-accounting.csv).

| Ordine e profilo | Inventario | Prefill | H2D di processo | H2D di staging inutilizzati |
| --- | ---: | ---: | ---: | ---: |
| Andata, C | 58,48 s | 49,76 s | 176,29 GB | 0 GB |
| Andata, +512 | 62,30 s | 53,16 s | 178,94 GB | 0,555 GB |
| Andata, +1024 | 62,78 s | 53,34 s | 178,94 GB | 0,548 GB |
| Inverso, +1024 | 63,11 s | 54,12 s | 178,93 GB | 0,541 GB |
| Inverso, +512 | 62,22 s | 53,37 s | 178,94 GB | 0,551 GB |
| Inverso, C | 62,20 s | 52,63 s | 176,29 GB | 0 GB |

La +512 rallenta il prefill del 6,82% nell'appaiamento con shard freddi. Nel secondo ordine la differenza di task è sotto 0,03%. La +1024 conclude dopo C in entrambi gli ordini. I profili con teste e staging fanno circa 2,64–2,65 GB H2D in più. Le promozioni comuni scendono da 593–594 a 343–344. Le due teste pubblicano al layer 1 in 15 osservazioni su 16. Le mediane del worker sono 5,48–7,83 ms per +512 e 8,59–9,47 ms per +1024. Fra invio e pubblicazione le mediane sono 54–57 ms. Il test separato sul primo prefill confronta l'invio prima o dopo gli embedding e l'uso per sola ritenzione.

### Byte per token emesso e attesa host nel test del tetto

Nell'inventario da 12 righe i tre turni emettono 48, 55 e un token, seguiti da 128 token di prosa. In entrambi gli ordini, la somma delle copie degli esperti durante decode e verifica per token emesso scende da 205,58 MB col tetto 1 a 203,79 MB col tetto 2 e 200,25 MB col tetto 4. Le copie ripetute allo stesso offset scendono rispettivamente da 196,33 a 194,54 e 191,00 MB per token. Il tratto `gpu_wait_ms` del motore scende da 20.794 a 20.217 ms e da 21.231 a 20.446 ms tra tetto 1 e 4 nei due ordini. La selezione delle vittime resta fra 137 e 142 ms per processo. Questi tempi sono a parete lato host sul percorso di staging. Il totale include anche il lavoro che attende le letture e la preparazione dei puntatori. [Scomposizione per processo](../../../.test-tmp/q4-plan-urnynefh/server-costs.csv).

## Segnalazione di lavoro inutile nelle teste di prefill

Il 28 dicembre, esaminando il rallentamento del bundle delle teste, ho individuato un caso indipendente dalla maggiore precisione del punteggio. Il produttore in `ds4_qwen4_mamba_observe.inc:qwen4_mamba_select` richiede la testa se ha un suffisso noto lungo quanto il suo orizzonte. Il primo output entra nello staging solo se `DS4_QWEN4_MAMBA_GPU_PREFILL=1`, in `ds4.c:qwen4_graph_forward_prefill_tokens`. Il secondo output entra nella ritenzione solo se il termine dell'orizzonte è dopo il termine del chunk e la ritenzione della testa è abilitata. Con staging spento, una testa +1024 lanciata su 2.048 righe non ha quindi un consumatore. Le prove estese a 128K e 256K non usano le teste, quindi questa inefficienza non spiega il confronto della matrice.

L'audit delle sorgenti di questa iterazione resta il riferimento per ordine e correttezza. Transformers `6368664fd8ed7853c222ca878bb3210842a905a2` conserva la semantica del router confidente. Strata `642d27b6a5a3e8acfd5db6ee241a3ac509275efa` e il precedente `routed_stream.hpp` separano il lavoro speculativo da quello richiesto, come il ring locale. Antirez `3386db4074203644fe089be721aa20a4c8069b7a` e llama.cpp `fa786e7e98e32a671afe3bdae7fefb98f21f2d8c` non consumano l'output delle nostre teste. La verifica riguarda quindi il dispatch locale, senza modifica di pesi, kernel, router o KV. ProMoE separa per lo stesso motivo accuratezza, arrivo e capacità del consumatore. [Audit delle sorgenti](#riesame-delle-sorgenti-prima-dei-cambi-al-runtime) · [ProMoE](https://arxiv.org/html/2410.22134v3#S4).

Il candidato isolato evita l'invio solo quando entrambi i consumatori sono disabilitati per quel chunk. Conserva la storia e segue il comportamento della frontiera temporale precedente. Il confronto previsto è su +1024 a chunk 2.048 con solo ritenzione, con la stessa richiesta e verifica degli output, e su +1024 a chunk 256 dove la testa ha un consumatore. La misura del prefill e il gate full-model sono separati. I binari della coda corrente rimangono congelati per le coppie già avviate.

### Esito della correzione del dispatch

Il candidato isolato ha passato l'oracolo Q8_0 CLI e il caso sparse, poi sei esecuzioni HTTP con lo stesso estratto e 48 token di output. La firma è uguale in ogni coppia. La correzione elimina due chiamate con chunk 2.048 e staging spento, mantiene 15 chiamate con chunk 256 e mantiene due chiamate con staging acceso a chunk 2.048. Il numero di byte H2D di processo coincide esattamente in ogni coppia: 76.532.809.728 quando la testa è inutilizzata, 246.397.009.920 quando serve la ritenzione con chunk 256, 76.556.206.080 quando serve lo staging con chunk 2.048. [Gate indipendente](../../../.test-tmp/q4-plan-urnynefh/unused-head/isolated-gate.log) · [Confronti e hash](../../../.test-tmp/q4-plan-urnynefh/unused-head/report.json).

Per la sola ritenzione a chunk 2.048 la richiesta scende da 36,93 a 36,14 s. Il controllo parte con shard freddi. Il candidato ha pagine residue. Uso il confronto per qualificare l'eliminazione delle chiamate e la parità, senza attribuire la differenza di latenza al dispatch. La modifica da integrare restringe il salto ai chunk che consumano interamente l'orizzonte con staging spento. In questo modo conserva anche la semantica del caso distinto `retention=off` con un orizzonte oltre il chunk, in cui il runtime può sopprimere il punteggio precedente alla pubblicazione della nuova testa. Si ripete il gate sul binario finale.

## Profondità MTP nel task con strumenti

A, B a profondità 2 e B a profondità 3 provano due ordini con stessi prompt, file e quota. Tutti gli shard Linux partono freddi. Il riepilogo del motore registra 118 verifiche e 109 primi draft accettati nei bracci B, tasso 92,4%. La firma funzionale coincide. Nel profilo separato, sia la richiesta di profondità 2 sia quella di profondità 3 eseguono 118 cicli a due righe e cinque passi con target singolo. Il callback vincolato impedisce concretamente la seconda proposta aggiuntiva in questo workflow. [Tempi per richiesta](../../../.test-tmp/q4-plan-urnynefh/short-verified.csv) · [Tempi per ciclo](../../../.test-tmp/q4-plan-urnynefh/depth-tool-stages.csv).

| Braccio | Fine inventario, andata / ritorno | Decode tool, andata / ritorno | Prosa, andata / ritorno |
| --- | ---: | ---: | ---: |
| A · target | 47,05 / 47,66 s | 8,70 / 9,23 t/s | 10,21 / 10,31 t/s |
| B · due righe | 45,99 / 47,41 s | 8,88 / 8,76 t/s | 9,89 / 10,09 t/s |
| B · richiesta di tre righe | 47,24 / 47,04 s | 8,54 / 8,51 t/s | 9,99 / 9,96 t/s |

Nel profilo della profondità 2, i 118 cicli a due righe confermano 227 token in 25,67 s. Il tratto di verifica occupa 24,48 s a parete e quello di nuovo draft 1,15 s. I cinque passi a target singolo completano gli altri cinque token emessi. Con la richiesta di profondità 3 le stesse sezioni misurano 24,63 e 1,15 s. Anche con alta accettazione, B usa 48,21 GB di copie durante decode e verifica contro 44,84 GB di A, +7,51%. Il profilo registra i confini host delle chiamate, quindi il tempo di enqueue di un rollback GPU non rappresenta il costo completo del suo evento. Le richieste libere testano le tre righe effettive separatamente.

### Richieste libere di codice e prosa

Per ogni braccio, un processo freddo riceve un task di implementazione Python e poi un prompt indipendente di prosa. Il server restituisce 128 token per richiesta. Output e fingerprint coincidono per ciascun prompt. Due giri in ordine inverso senza tracciamento del ciclo, uno separato con tracciamento. [Tempi HTTP e firme](../../../.test-tmp/q4-plan-urnynefh/depth-verified.csv) · [Cicli profilati](../../../.test-tmp/q4-plan-urnynefh/depth-stage-timing.csv).

| Braccio | Decode codice, mediana e intervallo | Decode prosa, mediana e intervallo | H2D di processo |
| --- | ---: | ---: | ---: |
| Target | 7,22 t/s, 6,92–7,52 | 12,06 t/s, 12,01–12,12 | 57,22 GB |
| Due righe | 7,59 t/s, 7,58–7,59 | 11,30 t/s, 11,07–11,52 | 61,52 GB |
| Tre righe | 7,56 t/s, 7,42–7,70 | 10,83 t/s, 10,62–11,03 | 62,87 GB |
| Adattivo sul tempo per token | 7,40 t/s, 7,38–7,41 | 11,57 t/s, 11,53–11,60 | 61,47 GB |

La verifica a tre righe è effettivamente attiva nella richiesta libera. Nei campioni profilati, il costo a parete per token confermato è 109,56 ms per i cicli a due righe del braccio fisso e 109,02 ms per quelli a tre del braccio fisso. Il profilo adattivo sceglie 127 cicli a due e nove a tre righe, che costano rispettivamente 105,00 e 138,05 ms per token nei campioni scelti. La scelta on-line dipende dalla sequenza, quindi i due gruppi del profilo adattivo non sono campioni intercambiabili. Tra le richieste libere qui verificate, la prosa favorisce il target e il codice beneficia delle due righe nei due ordini. La terza riga e il profilo adattivo non giustificano un cambio generale. Allargare il draft esclusivamente per generare nuove feature Mamba resta un candidato a priorità bassa: l'ablation della feature attuale muove i byte meno dello 0,02% nel decode, mentre gli extra draft aumenterebbero certamente il lavoro del drafter.

Separando il profilo per richiesta, la profondità 2 conferma 1,94 token per ciclo nel codice e 1,70 nella prosa. La profondità 3 conferma 2,76 e 2,14. Alle tre righe il codice conferma più token per ciclo e passa da 130,28 a 126,08 ms per token nei cicli profilati. La prosa passa invece da 88,84 a 91,83 ms. L'adattivo tenta le tre righe solo nel codice in questa traccia. La prima richiesta inizia con shard freddi e la seconda è su processo caldo con prompt indipendente. Il confronto isola la profondità all'interno di ciascuna richiesta, mentre dominio e stato del processo cambiano tra le due. [Cicli per richiesta e costo per token](../../../.test-tmp/q4-plan-urnynefh/depth-by-request-stage.csv).

### Draft aggiuntivi per la sola previsione

Il protocollo attuale SSD-L passa un solo stato NextN per ogni posizione storica. `qwen4_mamba_score_gpu` invia il primo stato disponibile e `Predictor.forward` completa le altre tre posizioni con zeri. Un draft aggiuntivo a parità di primo stato e token confermati non cambia l'ingresso del predittore. Per confrontarlo servirebbero un protocollo a più stati, una ricattura con genitori verificabili e la validazione della rete con tali feature. [Serializzazione nel motore](../../../ds4_qwen4_mamba_observe.inc#L480) · [Ingresso del grafo](../../../tools/qwen4_mamba_gpu_worker.py#L70).

Nel profilo libero a due righe, la fase di nuovo draft occupa in media 8,98 ms per ciclo a parete. È un riferimento per il costo, perché un draft aggiuntivo potrebbe avere forma e costo diversi. Se quel lavoro venisse aggiunto una volta ogni 32 token, richiederebbe circa 0,28 ms per token. Mascherare la feature corrente ha modificato le copie decode e MTP di circa 5 MB su 232 token. Questo confronto e l'assenza di un consumatore per lo stato aggiuntivo fanno scartare F nel protocollo corrente. L'effetto di un futuro predittore a più stati rimane aperto.

## Risoluzione a un token e a blocchi da otto

Sulle coorti test `trace-00002.m5` e `trace-00011.m5` ho confrontato il punteggio su tutti gli esperti non residenti con hazard a passo singolo e con il log-survival medio distribuito entro ciascun blocco da otto. Gli anchor includono +1, +8, +9 e i confini successivi fino a +120. I target sono le route effettive dopo l'anchor. La prova conserva la stessa massa per bin e misura quanto si perde dentro il bin, a parità di modello. [Script](../../../.test-tmp/q4-plan-urnynefh/replay-bucket-boundaries.py) · [14.144 campioni](../../../.test-tmp/q4-plan-urnynefh/replay-bucket-boundaries.csv).

| Finestra dopo l'anchor | Brier a 53 posti, singolo / bin | Brier a 82 posti, singolo / bin | Guadagno recall@4 sui miss |
| ---: | ---: | ---: | ---: |
| 1 token | 0,007852 / 0,007861 | 0,005382 / 0,005388 | 0,106 / 0,108 punti percentuali |
| 2 token | 0,013611 / 0,013627 | 0,009473 / 0,009483 | 0,036 / 0,066 punti |
| 8 token | 0,038950 / 0,038948 | 0,028416 / 0,028414 | 0,002 / 0,000 punti |
| 32 token | 0,086444 / 0,086432 | 0,070921 / 0,070911 | −0,001 / −0,002 punti |

Il vantaggio di precisione più grande è all'inizio, poi cala rapidamente. È coerente con il [replay di ammissione](#replay-del-budget-di-promozione), dove la granularità più fine modifica poco il saldo rispetto a otto. Mantengo la riduzione per bin nel protocollo corrente. La metrica misura il valore dell'informazione più fine. Non attribuisce un guadagno end-to-end.

## Limite della ritenzione dopo un blocco da 2.048

Ho riprodotto i primi due blocchi da 2.048 delle [due tracce CUDA da 4.224 token](mamba-ssd-qualification-20261227.md#due-blocchi-da-2048-token). La cache iniziale seleziona per layer gli esperti usati più spesso nel primo blocco. Metà della quota resta protetta. Gli ingressi possono provenire solo dagli esperti già richiesti e caricati nel primo blocco, anche se indirettamente via staging. Nel secondo blocco conta una copia per esperto mancante, indipendentemente da quante righe lo consumano. Lo storico fonde tutto il primo blocco e la sua ultima finestra da 256. L'oracolo conosce l'unione esatta del secondo. [Replay, hash e comandi](../../../.test-tmp/q4-plan-urnynefh/replay-prefill-next-chunk.py) · [Dati](../../../.test-tmp/q4-plan-urnynefh/replay-prefill-next-chunk.csv).

| Documento | Posti/layer | Miss del secondo blocco | Delta miss, storico con 4 sostituzioni/layer | Delta miss, oracolo con 4 sostituzioni/layer | Delta miss, oracolo a tetto libero |
| --- | ---: | ---: | ---: | ---: | ---: |
| Promessi sposi | 53 | 4.343 | +7 | −3 | −3 |
| Promessi sposi | 82 | 3.231 | +8 | −45 | −51 |
| Roadmap tecnica | 53 | 6.432 | 0 | 0 | 0 |
| Roadmap tecnica | 82 | 5.272 | 0 | 0 | 0 |

Il potenziale del ring che raggruppa due blocchi e la ritenzione in una cache di dimensione fissa sono due effetti diversi. Nel secondo caso gran parte delle vittime residenti verrà comunque richiesta entro 2.048 token. Un ingresso utile può imporre una ricarica altrettanto utile per la vittima. Nel caso favorevole l'oracolo a tetto 4 evita 150,4 MB, circa 45 ms di sola banda alla velocità H2D isolata. Su queste tracce un'altra testa per la sola ritenzione dopo 2.048 non è prioritaria. Il candidato pratico è il chunk nativo più grande, da qualificare sui task e sulle quote reali. Lo staging di prossime copie, che può cambiarne la scadenza pur lasciandone invariato il numero, richiede un confronto distinto.

## Chunk nativi e capacità del ring

Un documento da 4.224 token tenuto fuori, cache Linux fredda prima di ogni processo, stesso binario e stessa riserva esperti di 10.893.787.136 byte. Ho confrontato tutti i 248.320 logit dopo il prefill e dopo 16 nuovi token greedy. I logit sono bit per bit uguali nelle undici esecuzioni. Gli ID coincidono. I byte H2D sotto riguardano il solo prefill. [Comandi e dati grezzi](../../../.test-tmp/q4-plan-urnynefh/chunk-sweep/) · [Parità numerica](../../../.test-tmp/q4-plan-urnynefh/chunks-verified.json) · [Contatori](../../../.test-tmp/q4-plan-urnynefh/chunks-costs.csv).

| Chunk | Ring | Prefill | H2D esperti prefill | Gruppi del ring |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 128 MiB | 61,78 t/s | 174,75 GB | 2.898 |
| 512 | 128 MiB | 87,33 t/s | 118,14 GB | 1.903 |
| 1.024 | 128 MiB | 125,77 t/s | 80,01 GB | 1.252 |
| 2.048 | 128 MiB | 168,17–173,14 t/s | 55,47 GB | 848 |
| 4.096 | 128 MiB | 220,98–225,36 t/s | 39,27 GB | 582 |
| 2.048 | 256 MiB | 170,51–171,16 t/s | 55,47 GB | 454 |

Passare da 2.048 a 4.096 riduce le copie esperti di 16,21 GB, −29,2%, e i gruppi di 31,4%. Nei due ordini del confronto dedicato il throughput sale di 34,0% e 29,5%. Il ring da 256 MiB dimezza circa il numero di gruppi, conserva i byte e perde 1,52% e 0,56% nei due ordini dedicati. Mantengo 128 MiB come controllo. Il chunk nativo da 4.096 è il candidato per il contesto lungo. Il candidato lavora già su un unico blocco causale più ampio nel layer. Le prove lunghe misurano il suo workspace e il costo delle copie KV per capire quanto del guadagno breve resta esposto.

## Profilo isolato di Mamba SSD-L su GPU

Trenta ripetizioni per percorso dopo riscaldamento. Input congelato e risposta bit per bit uguale a `Predictor.predict` per SSD-L e per entrambe le teste. Gli eventi CUDA delimitano upload, replay del grafo e download. Il tempo a parete include la preparazione e l'attesa nel worker. La sonda usa la modalità `torch.inference_mode` del worker. La prima invocazione della sonda è stata fermata da PyTorch perché aggiornava i tensori fuori da quella modalità. [Dati e profilo](../../../.test-tmp/q4-plan-urnynefh/worker-profile/) · [Comando e misure](../../../.test-tmp/q4-plan-urnynefh/worker-profile-retry.log).

| Rete | Preparazione CPU | H2D | Grafo CUDA | D2H | Parete |
| --- | ---: | ---: | ---: | ---: | ---: |
| SSD-L decode | 0,044 ms | 0,162 ms | 1,862 ms | 0,246 ms | 2,518 ms |
| +512 | 0,995 ms | 0,062 ms | 2,073 ms | 0,030 ms | 3,418 ms |
| +1024 | 1,783 ms | 0,073 ms | 2,345 ms | 0,030 ms | 4,462 ms |

L'avvio di SSD-L e il warm-up del grafo occupano 1,263 s. Apertura delle teste e costruzione dei loro grafi altri 0,698 s. Nel processo a tre grafi il picco di allocazioni CUDA PyTorch è 197.717.504 byte. La riserva dell'allocatore raggiunge 373.293.056 byte. La memoria libera del device scende di 463.470.592 byte dopo l'inizializzazione, circa 442 MiB. Il divario con pubblicazione a 54–57 ms nel task HTTP supera il costo isolato della rete. Il primo obiettivo è usare correttamente la finestra di pubblicazione e limitare il lavoro di staging che precede la domanda.

### DMA già accodati davanti alla domanda

108 campioni per modalità incluse otto prove scartate per riscaldamento. Sorgente pinned controllata e proiezioni da 1.114.112 byte. Verificata la copia risultante. Due stream di priorità diversa usano la stessa direzione H2D. Le misure sono p50 e p95 dell'attesa lato host dopo aver accodato la tripletta richiesta. Nessun kernel Qwen in concorrenza. [Script CUDA](../../../.test-tmp/q4-plan-urnynefh/dma-demand-latency.py) · [Misure](../../../.test-tmp/q4-plan-urnynefh/dma-demand-latency.csv).

| Lavoro davanti alla domanda | Attesa mediana | p95 |
| --- | ---: | ---: |
| Nessuna copia speculativa | 1,172 ms | 1,206 ms |
| Una proiezione | 1,518 ms | 1,550 ms |
| Una tripletta | 2,217 ms | 2,248 ms |
| Quattro triplette | 5,363 ms | 5,410 ms |
| Quattro triplette, domanda su stream più prioritario | 5,363 ms | 5,430 ms |

La differenza misurata fra zero e quattro triplette è 4,19 ms. Sulla 3090 con PCIe Gen4 ×2, in questa configurazione la priorità dello stream non evita il lavoro già inviato. Il controller deve quindi imporre il limite di byte in volo prima di inviarli. [Riferimento CUDA 12.4.1](https://docs.nvidia.com/cuda/archive/12.4.1/cuda-runtime-api/group__CUDART__STREAM.html).

## Due sessioni, ripristino e fallback

Sette processi con due sessioni, contesto allocato di 32.768, quota adattiva, inventario e modifica di file simultanei. Tutti partono con shard freddi in Linux. Tutte le coppie di transcript e i side effect verificati coincidono. Il checkpoint recupera 1.056 token nel caso di inventario. Nelle quattro prove con worker attivo o senza Mamba e checkpoint abilitato, il ripristino costa 0,631–1,001 ms. Nel caso senza socket il singolo recupero registra 51,225 ms. [Report dei due client e log server](../../../.test-tmp/q4-plan-urnynefh/session-pressure/).

| Profilo | Fine di entrambi i task |
| --- | ---: |
| Qwen senza checkpoint | 87,81 / 92,53 s |
| Qwen con checkpoint | 65,33 / 66,92 s |
| Qwen con checkpoint e Mamba route-only | 69,63 / 67,41 s |
| Socket Mamba assente, checkpoint attivo | 66,37 s |

Nei due bracci route-only il worker pubblica 25 e 24 previsioni, con MTP disattivato. Nel braccio senza socket il server registra 24 fallback e zero pubblicazioni. Dopo una disconnessione da uno stream incompleto, ognuno dei tre bracci Mamba completa la richiesta successiva di 12 token. La qualifica riguarda i due slot e i due task. La prova separata di reclaim misura la demozione effettiva oltre al checkpoint.

### Riuso delle righe di embedding tra finestre di prefill

Quattro documenti di test, passo 256, sei ripetizioni per documento e configurazione. Il candidato ha una cache circolare in RAM delle sole righe Q8_0 già dequantizzate. Legge dalla cache prima di sostituirne gli slot e conserva l'ordine della media di ciascun bin. Dopo ogni replay il pooling coincide bit per bit. La prova tiene calda la mappatura del GGUF e verifica l'identità dell'embedding. [Comandi e dati](../../../.test-tmp/q4-plan-urnynefh/embedding-reuse.py) · [Misure](../../../.test-tmp/q4-plan-urnynefh/embedding-reuse.csv).

| Testa | Lookup corrente | Cache da 2 finestre | Cache da 4 finestre | Righe dequantizzate, corrente / cache |
| --- | ---: | ---: | ---: | ---: |
| +512 | 0,755 ms | 0,884 ms | 0,806 ms | 1.464,5 / 677,0 per documento |
| +1024 | 1,322 ms | 1,438 ms | 1,499 ms | 1.509,5 / 677,0 per documento |

Entrambe le cache eliminano oltre metà delle dequantizzazioni, ma la copia delle righe dalla cache ai buffer di pooling aumenta il tempo. La memoria dedicata varia da 9,39 a 34,56 MB. Conservo il lookup vettoriale corrente. Il calcolo della proiezione lineare resta nel grafo della testa. Il risultato riguarda i pesi caldi e l'esecuzione CPU del lookup.

## Ramo route-only sul task di modifica

Due ordini a shard Linux freddi, stessa capacità esperti di 10.893.787.136 byte e worker caricato. Il braccio R pubblica otto previsioni con zero feature MTP. Il task scrive gli stessi file, verifica la stessa patch e produce lo stesso fingerprint di A. [Esiti verificati](../../../.test-tmp/q4-plan-urnynefh/edit-verified.csv) · [Comandi](../../../.test-tmp/q4-plan-urnynefh/edit-route-ablation/).

| Braccio | Fine task, andata / ritorno | Mediana dei turni tool, andata / ritorno | H2D decode per task |
| --- | ---: | ---: | ---: |
| A · Qwen | 34,12 / 34,55 s | 10,11 / 10,89 t/s | 16,019 GB |
| R · Qwen e Mamba route-only | 34,34 / 35,38 s | 11,01 / 10,59 t/s | 15,932 GB |

R riduce il trasferimento in decode dello 0,54%, ma termina dopo A dello 0,65% e 2,41%. Il totale di processo rimane circa 66,27 GB in entrambi i bracci. Il prefill e il tempo di preparazione della previsione possono assorbire il vantaggio dei byte risparmiati. Questo test supporta la scelta di non attivare route-only su questi carichi come default.

## Tracciabilità della ripresa

La coda del 27 dicembre si è interrotta dopo la matrice, il gate CUDA e i confronti per fase e tetto. Il 28 dicembre ho ripreso dal confronto delle teste. Il binario candidato della prima riqualifica è SHA-256 `57c1ee851c3e40a350943244b4a678d3b3540bb530f5abac74f63030521066d4`. La revisione del sorgente qualificato è registrata nel manifest. Il profilo originale delle teste interrotto rimane in `interrupted-20261227`. La ripresa mantiene i risultati conclusi e registra cap e codici di uscita per i nuovi gruppi. [Manifest](../../../.test-tmp/q4-plan-urnynefh/revisions.json) · [Coda ripresa](../../../.test-tmp/q4-plan-urnynefh/resumed-queue.log) · [Argomenti](../../../.test-tmp/q4-plan-urnynefh/resumed-tests.json).

La prima invocazione della prova di prefill diretto ha presentato 9.508 token a un server con 8.192 posizioni. Il preflight ha poi congelato un estratto reale di 4.695 token per ripetere tutte le configurazioni sullo stesso input. La prima invocazione del reclaim non è entrata nel motore perché GNU timeout ha rifiutato il formato della durata. Gli errori e i tentativi corretti sono registrati separatamente. [Input congelato](../../../.test-tmp/q4-plan-urnynefh/prefill-task-excerpt.json) · [Ripresa](../../../.test-tmp/q4-plan-urnynefh/recovery-queue.log).

I 22 dump numerici dei chunk hanno due soli hash distinti. Una copia fisica per hash, conservando i percorsi originali come hard link, libera 62.616.870 byte. La verifica numerica ripetuta dopo la deduplicazione passa. [Manifest di deduplicazione](../../../.test-tmp/q4-plan-urnynefh/chunk-dump-dedup.json).

## Primo prefill con e senza staging delle teste

Estratto congelato di 4.695 token prima del rendering della richiesta. Due ordini su `docs/roadmaps/todo-agentic-server-performance.md`, quota esperti identica, chunk 256, modello e worker uguali. Tutti i 14 risultati hanno la stessa firma di testo e token per la richiesta iniziale e per una richiesta successiva indipendente. Il tredicesimo profilo ha completato entro il limite di 30 minuti. Il controllo finale è stato eseguito separatamente dopo la scadenza, con un nuovo worker. Il controllo e il primo giro +512 anticipato iniziano con zero pagine Linux. Le altre teste trovano pagine residue dei GGUF e sono etichettate `cold_unknown`. [Estratto e hash](../../../.test-tmp/q4-plan-urnynefh/prefill-task-excerpt.json) · [Misure e firme](../../../.test-tmp/q4-plan-urnynefh/first-prefill-verified.csv).

| Profilo | Mediana prefill | Mediana primo output | Mediana fine richiesta | H2D complessivo di prefill |
| --- | ---: | ---: | ---: | ---: |
| Controllo SSD-L | 95,15 s | 95,43 s | 110,27 s | 259,85 GB |
| +512, staging prima degli embedding | 94,66 s | 94,94 s | 110,21 s | 260,29 GB |
| +512, staging dopo gli embedding | 95,22 s | 95,50 s | 111,06 s | 260,29 GB |
| +512, sola ritenzione | 95,90 s | 96,19 s | 111,61 s | 259,85 GB |
| +1024, staging prima degli embedding | 95,92 s | 96,21 s | 111,44 s | 260,25 GB |
| +1024, staging dopo gli embedding | 95,07 s | 95,36 s | 111,09 s | 260,26 GB |
| +1024, sola ritenzione | 95,63 s | 95,91 s | 111,61 s | 259,85 GB |

Tutte le teste hanno una storia vuota all'origine iniziale e pubblicano al layer 0 in questo esercizio. Nei chunk successivi la pubblicazione avviene dopo il layer 0. La +512 anticipata, nel solo appaiamento con entrambi gli shard freddi, migliora di 1,01 s il prefill. Nell'altro ordine ottiene 95,33 s di prefill contro 95,29 del controllo con nuovo worker e shard freddi. Lo staging aggiunge 0,41–0,44 GB di copie. La sola ritenzione lascia invariato il conteggio di copie. Non emerge un guadagno ripetibile cambiando il momento di invio. La richiesta successiva ha zero token recuperati e TTFT fra 3,88 e 4,01 s. I processi server partono in 2,11–2,44 s. I due worker con entrambe le teste diventano pronti dopo 3,43 e 4,26 s. Il risultato del recupero dopo il tool è riportato separatamente nella matrice lunga.

### Tetto quattro sul task indipendente di modifica

Due ordini con gli stessi file, budget esperti e controlli funzionali della prova route-only. Tutti gli shard Linux partono freddi. Il worker resta caricato nei controlli. Nei bracci C pubblica otto volte e vede le feature MTP. Il tempo del task include i passi di lettura, modifica e verifica. [Firme, byte e tempi](../../../.test-tmp/q4-plan-urnynefh/edit-verified.csv).

| Braccio | Fine task, andata / ritorno | Decode tool, mediana andata / ritorno | Decode più verifica, GB |
| --- | ---: | ---: | ---: |
| B · MTP | 35,43 / 35,40 s | 10,66 / 10,25 t/s | 17,635 / 17,635 |
| C · MTP, Mamba, tetto 1 | 34,90 / 34,55 s | 10,44 / 10,27 t/s | 17,503 / 17,502 |
| C · MTP, Mamba, tetto 4 | 34,93 / 35,28 s | 10,51 / 10,36 t/s | 17,231 / 17,231 |

Il tetto 4 evita 271–272 MB in decode e verifica, ma introduce 273–276 MB di copie nel resto del processo. Il totale cambia di appena 2–4 MB verso l'alto. L'inventario guadagna in entrambi gli ordini. La modifica dei file con tetto 4 richiede 0,03 e 0,72 s in più di C con tetto 1. Il tetto 4 rimane selezionabile per l'inventario e il tetto 1 resta il controllo generale. La differenza fra fasi rende concreta l'idea di separare il limite del prefill da quello del decode. La sua utilità dipende dalle copie nel prefill e dallo stato che lascia ai primi passi di generazione.

## Reclaim CUDA con Mamba attiva

La sonda usa le API del motore e una sessione Qwen4 Q8_0 a 8.192 posizioni, chunk 256 esplicito, cache tiered stable, quota auto e worker route-only. In ogni processo elabora l'estratto da 4.695 token, salva la frontiera, esegue otto token, ripristina la frontiera e ripete. Due ordini controllo e reclaim, quattro processi con shard Linux freddi. Tutti registrano venti pubblicazioni Mamba. La prima invocazione valida del comando interrotto per opzioni ha evidenziato che la sonda doveva passare il chunk nell'API del motore. La prova finale lo passa esplicitamente. [Sorgente della sonda](../../../.test-tmp/q4-plan-urnynefh/reclaim-probe.c) · [Dati e firme](../../../.test-tmp/q4-plan-urnynefh/reclaim-live/report.json).

| Prova | Byte richiesti al reclaim | Byte liberati | Byte demossi in RAM | VRAM esperti prima / dopo / dopo gli otto token |
| --- | ---: | ---: | ---: | --- |
| Andata | 2.255.798.272 | 2.415.919.104 | 2.081.161.216 | 18.046.386.176 / 15.639.904.256 / 16.290.545.664 |
| Ritorno | 2.253.397.504 | 2.415.919.104 | 2.081.161.216 | 18.025.218.048 / 15.618.736.128 / 16.268.263.424 |

Il percorso demuove prima di liberare gli arena. Il ritorno progressivo degli esperti necessari è visibile nei 650.641.408 byte riallocati fra reclaim e fine decode. I logits del prefill, del ripristino e dell'ultima frontiera dopo otto token coincidono bit per bit fra i quattro processi. Anche gli otto ID coincidono. I profili di reclaim hanno più H2D di decode perché ricaricano parte dei pesi espulsi. Questa è una prova di correttezza e residenza, non un profilo per migliorare il throughput del decode.

### Tutti i punteggi e capacità dei tier

Il worker SSD-L restituisce 15 valori temporali per ciascuno dei 256 esperti di ciascun layer, derivati dai 120 passi. La ritenzione confronta i 256 valori dello strato con tripletta servibile e vittime effettivamente sostituibili. Nello staging GPU, `qwen4_mamba_rank_experts` ordina tutti e 256 gli ID e li passa al ring. Un limite `DS4_QWEN4_MAMBA_TRANSFER_TOP` ha effetto se viene impostato esplicitamente. La variante CPU storica del ring usa il formato precedente da 90 ID. I tre cutoff dei log di recall costituiscono un campionamento diagnostico. [Selezione GPU e chiamata al ring](../../../ds4.c#L61572) · [Confronto delle triplette](../../../ds4_qwen4_reuse.cuh#L29).

Il modello ha 10.240 esperti nel trunk. A 3.342.336 byte per tripletta, il catalogo richiede circa 34,23 GB per i soli pesi degli esperti. Nel campione HTTP a quota fissa gli slot in VRAM coprono circa 3.202 esperti completi. Il ring esamina la lista finché rimangono slot di staging o budget per preletture. Gli esperti già residenti non generano una nuova copia. Per gli altri propone le proiezioni mancanti a RAM o page cache entro i limiti, e li promuove a VRAM quando sono accessibili e c'è spazio. Il router effettivo conserva un percorso a domanda per ogni miss. Tenerne uno residente attraverso una lacuna, quando ha più valore della vittima, evita la ricarica al successivo uso. Riempire la VRAM con tutti i candidati nuovi del ranking espellerebbe pesi già disponibili. [Percorso VRAM/RAM/file](../../../ds4_qwen4_ring.cuh#L224) · [Capacità e recall della matrice](#recall-e-residenza-a-entrambe-le-quote-nelle-frontiere-http).

### Ammissione a ogni miss contro bypass

Due coorti di test indipendenti, gruppi da due token, ancoraggio di metà degli esperti residenti e stesso stato dei tier. Il controllo LRU ordina gli ingressi per ultimo uso noto prima della domanda corrente ed espelle la vittima meno recente. Un braccio ammette tutti i miss RAM eleggibili. L'altro ammette al più uno per gruppo e due per finestra da 32. Il braccio SSD-L usa gli stessi limiti del secondo e confronta il valore futuro di candidato e vittima, ammettendo solo se supera il margine. Il controllo senza cambi serve i miss da staging. I costi RAM/page cache/file sono 1/1,5/5, un proxy per il replay. [Script](../../../.test-tmp/q4-plan-urnynefh/replay-bypass.py) · [Dati e conteggi](../../../.test-tmp/q4-plan-urnynefh/replay-bypass.csv).

| Coorte | Posti/layer | LRU a ogni miss, costo contro cache fissa | LRU a tetto 2 | SSD-L con bypass a tetto 2 |
| --- | ---: | ---: | ---: | ---: |
| 00002 | 53 | +21,80% | +1,99% | −8,11% |
| 00002 | 82 | +25,47% | +0,45% | −8,58% |
| 00011 | 53 | +21,59% | +3,59% | −8,22% |
| 00011 | 82 | +20,59% | +0,98% | −7,58% |

A quota 82 nella prima coorte, ammettere ogni miss riduce il loro numero da 80.083 a 72.736 ma fa 23.364 scambi ed espelle 1.910 esperti senza copia in RAM. Con SSD-L il replay termina con 63.111 miss, 3.883 scambi e 688 vittime senza copia in RAM. Se tutte le copie dei residenti iniziali sono disponibili anche in RAM, il [replay di sensibilità](../../../.test-tmp/q4-plan-urnynefh/replay-bypass-residents-ram-backed.csv) riduce il costo anche per l'ammissione estesa. Questo cambio di segno motiva l'uso del livello effettivo della vittima nella decisione. Nessuna di queste percentuali misura il guadagno end-to-end.

## Ritenzione al confine tra prefill e decode

Replay sulle due tracce continue di prefill da 4.224 token. Tratto quattro posizioni di ciascun documento come frontiere. I successivi 120 token osservati sono il riferimento teacher-forced. SSD-L vede solo le ultime 201 route prima della frontiera, senza feature MTP. Gli ingressi sono esperti già richiesti nelle ultime 256 righe e disponibili in RAM. La quota e l'ancoraggio restano fissi. Il replay conta i miss del seguito con quella residenza senza altre promozioni. Il controllo storico usa la frequenza delle ultime 256 righe. L'oracolo usa i prossimi 120 token solo per misurare il massimo di questa politica. [Script](../../../.test-tmp/q4-plan-urnynefh/replay-prefill-to-decode.py) · [Dati e quantità per frontiera](../../../.test-tmp/q4-plan-urnynefh/replay-prefill-to-decode.csv).

| Slot per layer | Finestra | Storico, costo rispetto alla cache fissa | SSD-L | Oracolo |
| ---: | ---: | ---: | ---: | ---: |
| 53 | 8 | −13,91% | −20,89% | −25,06% |
| 53 | 32 | −13,45% | −16,35% | −24,32% |
| 53 | 120 | −11,60% | −12,69% | −24,05% |
| 82 | 8 | −14,08% | −19,50% | −23,60% |
| 82 | 32 | −13,14% | −15,84% | −22,12% |
| 82 | 120 | −10,90% | −12,00% | −21,34% |

La tabella usa al massimo quattro sostituzioni per layer alla frontiera. Ai primi otto token SSD-L evita 1.072 e 615 richieste mancanti rispetto alla base, per circa 1.277 cambi complessivi di residenza. Se ogni ingresso richiede una nuova copia H2D dopo il prefill, il numero di copie aggiunte può superare quello risparmiato all'inizio. È più interessante trattenere una tripletta già arrivata dal prefill sul device, assicurando la correttezza degli eventi e il bilancio di memoria. È un replay su route di prompt, con budget fisso e costo per tier ipotizzato. I dati non misurano il comportamento dopo una tool call reale.

## Chunk da 4.096 sull’inventario a 128K

Singolo confronto a freddo con il log archiviato del chunk da 2.048, stesso binario, modello, quota esperti da 10.390 MiB, prompt e file finali. I due shard hanno zero pagine residenti in Linux prima del server. Il prefill lungo elabora 131.072 token in entrambi i profili. La firma dell'inventario coincide. Il nuovo profilo misura 20.977 MiB di picco complessivo della GPU in campioni da un secondo. [Confronto, quote e firma](../../../.test-tmp/q4-plan-urnynefh/wide-128-10390-C/wide-comparison.json) · [Log grezzi](../../../.test-tmp/q4-plan-urnynefh/wide-128-10390-C/inventory/report.json).

| Chunk | Inventario freddo | Prefill lungo | Decode tool nel turno lungo |
| ---: | ---: | ---: | ---: |
| 2.048 | 449,85 s | 417,71 s | 6,57 t/s |
| 4.096 | 314,97 s | 280,69 s | 6,13 t/s |

L'inventario chiude 134,88 s prima, −29,98%, grazie al prefill, −32,80%. Il decode del turno lungo rallenta del 6,61%. I contatori completi del vecchio processo includono la replica calda, mentre il nuovo processo esegue un solo inventario e prosa. Il confronto dei byte deve usare intervalli equivalenti. Lo sweep breve conserva i logits bit per bit. A 128K la verifica riguarda la firma funzionale del task.

La coda è stata fermata su richiesta al termine del 128K. Il confronto con chunk da 4.096 a 256K, il gate della versione finale della correzione di dispatch e gli esperimenti sulla profondità della coda DMA non sono partiti. [Registro di arresto](../../../.test-tmp/q4-plan-urnynefh/wide-suite.log).
