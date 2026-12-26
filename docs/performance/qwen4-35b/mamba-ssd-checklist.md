# Checklist per Qwen4-35B Q8_0 con Mamba SSD su GPU

Branch `codex/qwen4-mamba-ssd-inference`. Revisione di partenza `e74a36a608498cd81d6133905215a6be0c029ae4`. Il modello predittivo di riferimento è Mamba-2 SSD-L. I risultati storici qui riportati sono punti di confronto. Spuntare una voce dopo aver registrato revisione, comando, evidenza e risultato. Se un'ipotesi viene scartata, chiudere la voce registrando il criterio fallito e il relativo dato.

## Confronto operativo da 30 minuti

**Una sola terna a 128K, con la stessa quota di VRAM.** A usa Qwen4 senza MTP, B aggiunge MTP, C aggiunge a B la previsione Mamba SSD-L su GPU. Il tempo totale dell’inventario è la misura principale. C/B isola l’effetto della predizione, B/A quello di MTP e C/A il guadagno complessivo.

| Minuti | Operazione |
| --- | --- |
| 0–1 | Verificare il binario e i due GGUF. Avviare il worker una volta, inattivo per A e B. |
| 1–25 | Eseguire A, B e C in serie, circa 8 minuti ciascuno. Per ciascuno avviare un server nuovo, leggere due report con i tool, scrivere il totale e chiedere fino a 128 token di prosa nella stessa conversazione. |
| 25–27 | Margine per I/O e avvii. Al minuto 27 interrompere il gruppo di prova, con 30 secondi di tolleranza per la chiusura. |
| 27–30 | Verificare gli esiti e presentare i dati salvati. Segnare come incompleti i bracci interrotti. Nessun recupero automatico. |

- [x] Verificare il budget sui tempi storici. I tre inventari a freddo richiedono 22 min 54 s in totale. Con avvii server e prosa si stimano **23 min 52 s** più worker e gestione. Il replay del client e il controllo della configurazione sono passati.
- [ ] Al prossimo confronto usare il [comando con limite di durata](mamba-ssd-live-qualification.md#confronto-da-30-minuti). Tenere fissi 2.660 record per file, 131.072 token nuovi, chunk 2.048 e 10.390 MiB di esperti sulla macchina di prova. La quota di produzione rimane adattiva.
- [ ] Verificare la cache Linux a freddo, gli stessi argomenti e il file finale con ALDER 50, BIRCH 42 e totale 92. Separare avvio, TTFT, prefill, decode tool, primo JSON completo, tempo del task e prosa a caldo. Leggere H2D e residenza dai log. Per C riportare Recall@32/64/90 alla frontiera 131.480 usando tutti i 256 punteggi per le decisioni.
- [ ] Confrontare solo esiti validi e appaiati. Indicare il numero di prove. Un campione per braccio serve per orientare la scelta e non basta per cambiare il default.

Il secondo inventario a caldo, la quota alternativa, i 256K e le repliche restano nella [matrice storica](../../../.test-tmp/M-long-sgz5tp6z/matrix-summary.md). I punti M0–M10 sotto descrivono la ricerca estesa e i controlli per modifiche al codice. Il confronto ordinario termina qui.

## Registro della ricerca

| ID | Intervento | Dipendenze | Stato | Note, revisione ed evidenza |
| --- | --- | --- | --- | --- |
| M0 | Congelare fixture, metriche e baseline | | Baseline disponibile | Terne 128K su due quote, confronto B/C 256K auto e B 256K a quota fissa. Stato cold Linux verificato. |
| M1 | Usare la previsione in tutte le decisioni di residenza | M0 | Iterazione | Ammissione senza limite respinta. Dedup riduce H2D del 2,3% nel testo. Ablation staging e ritenzione passa. Costo per tier esplorato in replay. |
| M2 | Misurare Mamba GPU con e senza MTP | M0 | Screening eseguito | A/C e B/D passati su testo, inventario ed edit. |
| M3 | Recuperare il prefisso dopo le tool call | M0 | Qualifica breve passata | 1.056 token recuperati nel task breve. Recupero usato anche negli inventari lunghi, con 128K auto verificato su A/B/C. |
| M4 | Adattare la profondità di verifica MTP al costo degli esperti | M1, M2 | In qualifica | Stima dell’unione calibrata in replay. Politica online 2/3 righe sperimentale. |
| M5 | Preservare la risoluzione temporale della previsione | M0 | Replay eseguito | Finestre fini, prossimo uso e costo pesato confrontati in replay. Calibrazione della presenza migliora la stima assoluta, recall quasi invariata. |
| M6 | Condizionare Mamba sui token noti del prefill | M0, M5 | Pilot su prefill reale | Lookup Q8_0 verificato. Protocollo dei token noti in GPU e gate su append tool passati. Misura della recall mostra regressione sul tool. |
| M7 | Riutilizzare gli esperti tra blocchi di prefill | M0 | Screening eseguito | Misurati 256, 512, 1024 e 2048. Raggruppamento layer-major resta un replay. |
| M8 | Addestrare e verificare le teste prefill fino a +512 e +1024 | M5, M6 | Addestrate e misurate | Due teste con embedding congelati e proiezioni apprese. Qualifica CLI e HTTP passata. Controllo SSD-L preferito per il default. |
| M9 | Misurare il momento di esecuzione e il costo dei kernel Mamba | M0, M2 | Screening eseguito | Misurati stride 2–32, invio prima o dopo gli embedding e pubblicazione al layer 0–1. Invio differito entro la variabilità del pilot. |
| M10 | Confrontare i candidati nel limite di 30 minuti | Interventi candidati | Protocollo pronto | Tre configurazioni, una quota, un inventario ciascuna. Coda estesa chiusa dopo 9 celle su 12. |

[Registro di esecuzione e coordinamento dei branch](mamba-ssd-followup.md) · [Qualifica live, dati cold e decisioni](mamba-ssd-live-qualification.md) · [Matrice dei benchmark lunghi](../../../.test-tmp/M-long-sgz5tp6z/matrix-summary.md).

## M0 — Baseline, condizioni e metriche comuni

| Test testuale RTX 3090 | Decode, token/s | Traffico esperti H2D nel decode per token confermato | Hit in decode |
| --- | ---: | ---: | ---: |
| Qwen4 | 10,66 | 145,76 MB | 86,4% |
| Qwen4 + MTP | 9,91 | 175,11 MB | 87,4% |
| Qwen4 + MTP + Mamba GPU | 10,17 | 172,69 MB | 87,6% |

La terna usa 320 token generati per braccio, contesto allocato di 8.192 posizioni e quota esperti di 6.927 MiB. Il traffico per token include il lavoro di verifica dove MTP è attivo. Mamba riduce il traffico dell'1,4% rispetto a MTP, mentre MTP + Mamba resta al +18,5% rispetto al target. [Report e riproduzione della terna](mamba-ssd-reuse.md#riutilizzo-della-lettura-del-router-e-sweep-finale-cuda).

- [ ] Congelare revisioni di ExMekh, modello GGUF, drafter, pack Mamba, tokenizer, template e harness. Registrare hash, build, driver, runtime CUDA, sistema e configurazione I/O.
- [ ] Riutilizzare fixture di generazione testuale, inventario con scrittura di un riepilogo ed edit multistep con verifica. Congelare input, sequenza attesa di tool call, argomenti, side effect e criterio di completamento.
- [x] Preparare prompt che esercitino effettivamente 128K e 256K con spazio per output e append dei tool. Annotare token elaborati, token recuperati e capacità allocata. Usare le due quote di VRAM anche per i confronti lunghi, annotando la quantità effettiva di memoria e di esperti ammessa dopo KV e workspace.
- [ ] Derivare le quote di produzione da memoria disponibile, pressione di KV, workspace, carichi concorrenti e rischio di reclaim. Trattare le quote fissate in laboratorio come condizioni di confronto. [Orchestrazione adattiva della memoria](../../architecture/adaptive-memory-orchestration.md).
- [ ] Misurare separatamente avvio del server, avvio del worker Mamba, caricamento e warm-up del pack, prima richiesta con file freddi, richiesta calda senza prefisso e richiesta con checkpoint. Registrare la verifica della page cache Linux e il limite della misura per la cache del sistema Windows sottostante.
- [ ] Ruotare l'ordine dei bracci tra le repliche. Usare gli stessi prompt, quote e condizioni iniziali in ciascun confronto appaiato. Registrare repliche, mediana, dispersione e intervallo dell'effetto. Riportare p95 solo con un campione adeguato.
- [ ] Misurare prefill, TTFT, decode testuale, token/s negli argomenti tool, tempo al primo argomento utilizzabile, tempo di esecuzione dei tool e tempo totale al completamento del task.
- [ ] Misurare token proposti, verificati e confermati, costo del draft, verifica, rollback, attesa di SSD e PCIe e sovrapposizione con la GPU. Calcolare byte H2D totali e ripetuti per token confermato.
- [ ] Misurare i **millisecondi di attesa evitati sul percorso critico** rispetto al controllo. Attribuire i trasferimenti anticipati a utili e puntuali, tardivi, già nascosti dal calcolo, duplicati o inutilizzati. Separare le stime del replay dai tempi osservati sulla GPU.
- [ ] Per ciascuna coppia contesto × quota, registrare Recall@32/64/90 per orizzonte e fase, più recall sugli esperti mancanti. Contare esperti distinti completi e proiezioni parziali in VRAM, RAM runtime e page cache. Registrare a parte gli esperti disponibili solo via file, le letture fisiche osservabili e il picco di byte di ogni livello. Esplicitare le copie presenti in più livelli.
- [ ] Congelare il gate numerico e funzionale prima degli interventi. Verificare su input identici gli ID di routing, logits e token secondo i criteri del ramo, poi ripetere il gate indipendente full-model e l'oracolo dei task. Includere rollback, checkpoint e ripresa MTP nelle modifiche che li toccano.
- [ ] Per ogni modifica di kernel, dispatch o scheduling, registrare prima del codice i riferimenti upstream e locali, revisioni, percorsi, differenze e criteri trasferibili. Per semantica e regressioni includere Transformers, Strata, llama.cpp/ggml e le implementazioni pertinenti del repository. Nel riesame periodico partire da MTP, con drafter ufficiale, sidecar, verifica, sampling e ripristino.

## M1 — Residenza guidata dal prossimo uso in VRAM, RAM e SSD

| Task esistente | Promozioni Mamba | Sostituzioni di proiezioni in VRAM | Quota direttamente controllata |
| --- | ---: | ---: | ---: |
| Generazione testo | 387 | 25.244 | 4,60% |
| Modifica tramite tool | 577 | 31.693 | 5,46% |
| Inventario tramite tool | 626 | 31.942 | 5,88% |

Ogni promozione sostituisce tre proiezioni. Nel test testuale dieci previsioni su quaranta layer consentivano al massimo 400 promozioni. Le 387 osservate usano il 96,75% di quel limite. Il denominatore include le sostituzioni registrate durante il test. Il codice attuale esaurisce l'intervento di Mamba nel layer alla prima promozione riuscita e lascia le altre sostituzioni al percorso ordinario. [Politica attuale](../../../ds4_qwen4_reuse.cuh) · [Log e contatori](mamba-ssd-reuse.md#riproducibilità-e-chiusura).

- [ ] Misurare in replay su quali sostituzioni la politica classica e Mamba scelgono vittime diverse, quando le vittime vengono riutilizzate, quale costo producono e quanto la decisione sarebbe cambiata conoscendo il futuro. Usare un controllo a futuro esatto con gli stessi vincoli di quota e ammissione.
- [ ] Per tutti i 256 esperti di ciascun layer, calcolare la distribuzione del prossimo uso, il numero atteso di usi, la scadenza, il livello di memoria effettivo, il costo esposto del miss e l'affidabilità della previsione. Impiegare tutti i 120 passi disponibili. Usare i cutoff 32/64/90 per le statistiche.
- [ ] Provare come punto di partenza `V_e = Σ[t=1..120] P(T_e=t) · C_e(t) · exp(-λt)`. `T_e` è il prossimo uso e `C_e(t)` è il costo esposto evitabile in quella fascia. Stimare tempi, code e margine di sovrapposizione separatamente per RAM, page cache e SSD. Tarare `λ` e il margine fra candidato e vittima su dati di sviluppo.
- [ ] Confrontare sostituzione a ogni miss eleggibile, mantenimento dell'esperto residente e uso temporaneo in staging con bypass dell'ammissione. Considerare la tripletta gate/up/down come unità economica e rispettare gli slot in uso, la priorità della domanda e il reclaim.
- [ ] Verificare il caso A → pausa → A con il percorso di sostituzione effettivo attivo. Aggiungere concorrenza di un altro gruppo di pesi, proiezioni già residenti e copie in volo. Misurare ricariche evitate, promozioni, bypass, evizioni e rientri precoci.
- [ ] Coordinare i due trasferimenti. Pianificare da SSD verso RAM i candidati che hanno tempo per arrivare. Promuovere da RAM verso VRAM quando scadenza, spazio e attesa evitabile giustificano il lavoro. Consolidare le copie duplicate e riservare banda e staging alla domanda.
- [ ] Fare precedere le richieste confermate alle copie predittive. Spezzare o limitare le copie speculative per impedire che DMA già inviati monopolizzino il percorso. Applicare fallback classico se previsione scaduta, assente o poco affidabile.
- [ ] Verificare `EXPERT_POLICY=stable` sotto reclaim. Demuovere i pesi caldi in RAM in modo asincrono prima di liberare la VRAM quando c'è capienza. Controllare che la previsione rispetti il budget di KV, staging, workspace e richieste concorrenti.
- [ ] Promuovere il candidato al test live dopo aver misurato nel replay riduzione dei miss futuri costosi a pari vincoli. Per adottarlo, confrontare attesa effettiva e latenza end-to-end con il classico a parità di budget, qualità e successo del task.

Riferimenti per prossimo uso probabilistico, scadenze e priorità di trasferimento. [SeqMoE](https://arxiv.org/abs/2609.12978) · [H-OPT](https://arxiv.org/abs/2612.35846) · [ProMoE](https://arxiv.org/abs/2410.22134).

## M2 — Separazione fra previsione Mamba e verifica MTP

| Braccio | Verifica MTP | Predizione di residenza | Stato e condizioni specifiche |
| --- | --- | --- | --- |
| A | Disattivata | Classica | Baseline da replicare |
| B | Attiva, profondità fissa | Classica | Baseline da replicare |
| C | Disattivata | Mamba GPU, sole route | Da provare |
| D | Attiva, profondità fissa | Mamba GPU | Baseline sperimentale da replicare |
| E | Adattiva | Mamba GPU | Dopo M4 |
| F | Adattiva | Mamba GPU e draft aggiuntivi usati per prevedere | Dopo M4 |

- [ ] Eseguire C tramite `DS4_QWEN4_MAMBA_ROUTE_ONLY=1`. Verificare nel log che il worker GPU serva prefill e decode e che MTP sia disattivato. Annotare quali feature la rete riceve senza MTP.
- [ ] Eseguire A/B/C/D con stesso budget esperti, stessi input e controllo dell'occupazione del worker. Aggiungere un confronto di avvio con le configurazioni effettive per incorporare il costo reale del worker.
- [ ] Confrontare C−A e D−B per l'effetto della predizione. Confrontare B−A e D−C per il costo e il beneficio della verifica. Valutare un passaggio con le feature MTP mascherate a verifica invariata per misurarne il contributo al predittore.
- [ ] Misurare separatamente decode testuale, decode di tool call e prefill. Registrare tasso di accettazione e unione di esperti distinti mancanti per token confermato. Usare questi valori come input di M4.

## M3 — Prefisso e stato ricorrente dopo le tool call

Dopo `write_summary`, la sessione ha 1.111 token, il nuovo prompt 1.128 e il prefisso comune è di 1.095. In tutte e sei le esecuzioni confrontate, il server riparte da zero e genera un solo token. La richiesta richiede circa 24 s e trasferisce circa 71 GB di esperti verso la VRAM. Una frontiera valida a 1.056 lascerebbe 72 token da elaborare su 1.128, pari al 93,6% di righe di prefill in meno in quella richiesta. [Fixture e log dell'inventario](mamba-ssd-reuse.md#riproducibilità-e-chiusura).

- [ ] Estrarre i token e il testo attorno alla prima divergenza. Verificare template, serializzazione degli argomenti, delimitatori e tokenizzazione al confine. Annotare la causa osservata.
- [ ] Provare un checkpoint prima di generare la tool call. Selezionare la frontiera valida più vicina per lo stesso prefisso e misurare il numero di token ripristinati e ricalcolati. Valutare la canonicalizzazione della sequenza solo se preserva il contratto del template.
- [ ] Ripristinare KV, stato GDN, convoluzioni, stato applicabile di PLE, frontiera MTP e metadati dei token alla stessa posizione. Riallineare o invalidare la storia Mamba e le predizioni già in volo per la continuazione precedente.
- [ ] Verificare logit e output contro il prefill completo. Controllare chiamate multiple, tool con payload lungo, mismatch prima del checkpoint, cache sotto pressione e ritorno al prefill corretto se lo stato manca.
- [ ] Misurare costo di cattura e ripristino, byte di memoria aggiuntivi, tempo fino al primo token e tempo di fine task. Ripetere a 128K e 256K anche con append brevi. [Checkpoint di modelli ibridi in SGLang](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/).

## M4 — Profondità MTP in base a token confermati e lavoro di verifica

- [ ] Profilare la verifica di zero, una e due proposte aggiuntive per ciclo nei task reali. Pesare sul denominatore tempo del draft, verifica, attesa di trasferimento esposta e rollback.
- [ ] Scegliere la profondità che massimizza `E[token confermati] / E[tempo del ciclo]`. Stimare il numeratore con il tasso di accettazione condizionato al prefisso. Contare gli esperti mancanti nell'unione delle route da verificare, tenendo conto di slot residenti, RAM e copie già avviate.
- [ ] Calibrare un limite di affidabilità. Misurare quando l'algoritmo mantiene, estende o riduce la verifica e come reagisce al passaggio da testo a tool call. Conservare output e correttezza secondo il gate congelato.
- [ ] Provare separatamente i draft aggiuntivi per la sola previsione. Registrare il loro costo GPU e il contributo nel ridurre sostituzioni e attese. Confrontare con E a parità di lavoro di verifica.
- [ ] Confrontare E e F con A–D su latenza per token confermato, latenza del task e stabilità del cold start. Registrare per quali carichi conviene `d=0`. [SpecFit](https://arxiv.org/abs/2610.15417) · [H-OPT](https://arxiv.org/abs/2612.35846).

## M5 — Risoluzione temporale della previsione

Il worker valuta tutti i 120 passi e tutti i 256 esperti per layer, poi usa finestre da otto token. In decode una verifica può consumare una o due righe. Verificare l'allineamento fra fine del batch confermato, età della previsione e scadenza del prossimo uso. [Worker GPU](../../../tools/qwen4_mamba_gpu_worker.py) · [Selezione della finestra](../../../ds4_qwen4_mamba_observe.inc).

| Orizzonte | Risoluzione da provare | Uso |
| --- | --- | --- |
| +1…8 | Singolo token | Permanenza immediata in VRAM |
| +9…32 | Ogni 2 token | Scadenze RAM → VRAM |
| +33…64 | Ogni 4 token | Sostituzioni e rientri |
| +65…120 | Ogni 8 token | Conservazione in RAM, domanda futura |
| +121…256 | Finestre aggregate | Preparazione dei prossimi chunk |
| +257…512 | Finestre aggregate | Persistenza con orizzonte lungo e prima testa prefill |
| +513…1024 | Finestre aggregate, da calibrare | Seconda testa prefill per RAM, SSD e riuso tra chunk |

- [ ] Verificare passo per passo le prime finestre, inclusi +1, +8, +9 e fine del batch. Usare la distribuzione residua condizionata alla storia osservata. Misurare gli errori causati dall'arrotondamento per blocchi di otto, soprattutto a verifica di una o due righe.
- [ ] Calibrare la massa sugli esperti effettivamente presenti nel top-8 del router. Confrontare la stima basata su indipendenza con la frequenza osservata di prossimo uso, per layer, fase e distanza. Misurare separatamente il costo di calibrazione.
- [ ] Eseguire riproduzione e benchmark con le granularità candidate e con il controllo a otto token. Registrare impronta di output, durata di previsione, latenza di decisione ed effetto su miss costosi.
- [ ] Convalidare il contributo marginale di ogni fascia con un'ablation che la escluda mantenendo le altre. Usare recall, millisecondi evitati e ricariche per trovare il punto di massima efficienza per fase e livello di memoria.

## M6 — Mamba SSD per il prefill con i token del prompt già noti

- [ ] Misurare sola storia delle route, ID del prompt con embedding appresi e Mamba GPU attuale come controlli. Usare l'embedding dei token del **medesimo Qwen4-35B Q8_0** per il candidato principale. Congelare tabella e SSD-L nel primo confronto. Apprendere una proiezione lineare dalla dimensione effettiva di Qwen4 alla dimensione della testa, poi valutare un eventuale fine-tuning separatamente.
- [x] Verificare che gli ID corrispondano al tokenizer e che le righe dequantizzate coincidano con il lookup scalare di riferimento. Conservare hash di modello, tokenizer e proiezione.
- [ ] In prefill riusare i tensori di embedding già preparati quando pronti, oppure caricare le sole righe dei token noti. Misurare il costo di preparazione, proiezione e VRAM, compreso il primo chunk senza history e il rientro da tool.
- [ ] Condizionare il predittore con embedding dei token futuri noti, storia delle route, feature MTP quando disponibili e routing osservato nei primi layer. Valutare un ingresso compatto per controllare overhead e VRAM e misurare il contributo di ciascun segnale.
- [ ] Avviare la prima previsione appena il segmento di prompt è tokenizzato, sovrapponendola alla preparazione dei tensori di input. Misurare di quanto anticipa la prima scadenza. Aggiornarla con le route dei primi layer quando il costo atteso del miss lo giustifica.
- [ ] Ripetere il confronto su prompt iniziale freddo, prefill lungo, append al ripristino e chunk che includono l'output appena ricevuto da un tool. Includere avvio con storia vuota, assenza di feature MTP e cambio di distribuzione dopo un tool.
- [ ] Per ogni fascia, misurare copertura dei distinti, ordine di primo uso, caricamenti speculativi effettivamente usati e TTFT. Usare il segnale dei token noti per scegliere residenza e priorità delle copie. Il router di Qwen resta la sorgente degli ID effettivamente eseguiti. [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265).

## M7 — Prefill per layer e riutilizzo tra blocchi

| Dimensione chunk nello screening con MTP | Prefill, token/s | H2D esperti durante il prefill |
| --- | ---: | ---: |
| 64 | 39,47 | 127,96 GB |
| 256 | 78,58 | 60,69 GB |

Lo screening precedente usa 2.049 token di input e 64 generati con la stessa quota per le due righe. Il numero di repliche e le condizioni iniziali della page cache limitano il confronto temporale. [Sweep CUDA con Mamba](mamba-ssd-reuse.md#riutilizzo-della-lettura-del-router-e-sweep-finale-cuda) · [Sweep dei chunk nativi](checkpoint-cuda-20261210.md).

- [ ] Confrontare i chunk nativi 256, 512, 1024 e 2048 a parità di prompt e budget misurato. Registrare differenze di workspace, quota esperti effettiva, traffico e occupazione dei copy engine.
- [ ] Provare quattro gruppi da 256 token sullo stesso layer prima di passare al successivo. Separare la dimensione elaborata dai kernel dalla finestra di riutilizzo. Conservare lo stato necessario a rispettare le dipendenze causali di attenzione e GDN.
- [ ] Usare Mamba per stimare l'unione degli esperti, la prima scadenza e il riuso fra gruppi. Caricare una volta i pesi con riuso utile verificando che workspace, staging e reclaim lascino spazio a KV e stato ricorrente.
- [ ] Provare la conservazione dei pesi del prefill finale utili ai primi token di decode e misurare le seconde copie evitate al confine. Controllare se il vantaggio si mantiene dopo un append del tool.
- [ ] Confrontare byte ripetuti, picco di VRAM, attesa PCIe e latenza di prefill a 128K e 256K, compreso cold start. Verificare la parità numerica del cambio di ordinamento sugli stessi input e nel gate full-model.

## M8 — Teste Mamba SSD per il prefill fino a +512 e +1024

| Fascia | Recall@64 classica | Recall@64 con Mamba |
| --- | ---: | ---: |
| +1…8 | 85,72% | 91,97% |
| +33…64 | 83,91% | 86,06% |
| +91…120 | 79,95% | 82,92% |
| +121…160 | 79,53% | 83,25% |
| +193…256 | 76,83% | 80,35% |
| +385…512 | 69,94% | 73,46% |

Replay esistente su 16 sequenze. Il modello è addestrato fino a +120. I valori successivi applicano la persistenza della coda +81…120 come controllo. [Replay degli orizzonti](mamba-ssd-orizzonti-20261224.md) · [Metodo di estensione](mamba-ssd-reuse.md#estensione-osservata-oltre-la-coda-addestrata).

- [ ] Confrontare persistenza della coda, decadimento verso lo storico classico e fine dell'intervento a +120. Verificare se il segnale oltre +120 evita attese a pari capacità e banda.
- [ ] Raccogliere route long-context e tool multistep con un partizionamento che tenga intere sessioni e documenti fuori dal training. Annotare distribuzioni di prefill, decode e append e condizioni di cold start rappresentate nella validazione.
- [ ] Addestrare una testa di presenza dedicata al prefill fino a +512 e una testa distinta fino a +1024, entrambe con embedding Qwen4 congelati e proiezione lineare addestrabile. Condividere l'encoder SSD-L e confrontare proiezione condivisa e separata. Conservare la testa per la distanza al prossimo uso come esperimento di residenza, con supervisione censurata se l'esperto non riappare entro l'orizzonte.
- [ ] Usare gli stessi prefissi e gli stessi documenti tenuti fuori dal training per confrontare +512 e +1024 sui primi 512 token. Per +513…1024 confrontare la testa lunga con persistenza/decadimento della coda +512 e con il classico. Provare finestre +513…640, +641…768 e +769…1024, calibrando separatamente il costo di un miss in VRAM, RAM e SSD.
- [ ] Includere il primo prefill a freddo, blocchi successivi e append da tool. Verificare che i token futuri provengano interamente dal prompt già ricevuto e che le route future siano usate solo come etichette. Tenere interi documenti e sessioni separati fra train, validazione e test.
- [ ] Coordinare la versione del formato dei trace, gli hash dei pesi congelati e il formato delle due teste fra i branch. Integrare una testa nel runtime solo dopo la qualifica sui dati tenuti fuori e una misura appaiata dei tempi sul percorso critico.
- [ ] Provare orizzonti 120, 160, 192, 256, 384, 512, 640, 768 e 1024, con le finestre granulari di M5. Riportare Recall@32/64/90 per fascia, copertura degli esperti mancanti, costo del falso positivo e beneficio sul tempo reale.
- [ ] Scegliere la finestra utile per VRAM, RAM e SSD in ciascuna fase. Documentare a quale orizzonte i trasferimenti o le ammissioni in più annullano il beneficio di nuove previsioni.

## M9 — Esecuzione di Mamba GPU, sovrapposizione e kernel

Nel benchmark testuale il worker riporta dieci esecuzioni per 43,7 ms complessivi di previsione su 320 token generati, pari a 0,137 ms per token come tempo predittivo ammortizzato. Le previsioni diventano disponibili ai layer 1–2. Il profilo di CUDA, IPC e contesa serve a ricavare il costo sul percorso critico. [Runtime e memoria del worker](mamba-ssd-reuse.md#avvio-del-worker-e-memoria-device).

- [ ] Marcare acquisizione della frontiera confermata, invio a Mamba, attività GPU, ritorno del risultato, pubblicazione e primo consumo. Tracciare copy engine, stream CUDA e pause della GPU del modello.
- [ ] Confrontare l'avvio subito dopo la conferma della frontiera, in parallelo con embedding/PLE e primi layer, e prima della verifica successiva quando esistono input validi. In prefill includere l'avvio a partire dai token noti. Misurare i layer coperti e le scadenze mancate.
- [ ] Provare aggiornamenti ogni 2, 4, 8, 16 e 32 token e aggiornamento adattivo alla divergenza del routing, all'append tool e al cambio di fase. Usare anche una modalità a cadenza fissa per confrontare gli stessi input. Tenere traccia delle previsioni scadute e sostituite.
- [ ] Profilare blocchi SSD, proiezione della storia, testa orizzonti, calibrazione/riduzione, uscite e IPC. Misurare peso dei parametri, allocazioni, riserva CUDA Graph, picco dell'intero processo e costo di avvio con worker freddo.
- [ ] Aprire l'esperimento di fusione o port nativo nello stesso processo se il profilo attribuisce una quota concreta di attesa a kernel, materializzazioni o IPC. Usare gli stessi ingressi e pesi, verificare la parità del predittore, quindi verificare richieste intere.
- [ ] Confrontare la cadenza ottima in testo, tool call, prefill breve e lungo. Accettare un aumento di frequenza quando migliora il tempo effettivo con contesa e VRAM misurate.

## M10 — Qualifica e chiusura

- [x] Qualificare checkpoint +512 e +1024 nel prefill CLI e nel workflow inventario. Verificati output, side effect e pubblicazione in tempo per gli append. La prova cold con worker fresco verifica anche l’identità dell’embedding e l’assenza di pagine GGUF residenti prima del server.
- [x] Eseguire i quattro contratti memoria CPU, test reuse-gap e gate CUDA indipendente Qwen4 Q8_0. Le frontiere CLI dei tre bracci e dell’invio dopo embedding sono bit per bit uguali.
- [x] Completare il primo appaiamento A/B/C 128K alla quota automatica e confrontare H2D, decode tool e task cold/warm.
- [x] Completare A/B/C a 128K con 10.390 MiB e B/C a 256K in automatico. Verificare gli stessi esiti nel task a freddo e a caldo. [Risultati e limiti](mamba-ssd-live-qualification.md#chiusura-della-matrice-estesa).
- [x] Fermare la coda estesa. Rimandati a una prova separata A 256K automatico, A e C 256K a quota fissa e la sola replica per la prosa B 128K automatica. Conservare i risultati esistenti.
- [ ] Per i prossimi confronti seguire la [terna da 30 minuti](#confronto-operativo-da-30-minuti). Un test esteso richiede un obiettivo specifico e un budget separato.

### Controlli per la promozione di modifiche al motore

- [ ] Eseguire il gate isolato e il gate indipendente full-model. Per modifiche a policy, planner, lifecycle o memoria, eseguire `make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget` e distinguere i test CPU dalla qualifica hardware con `NOT_VERIFIED_ON_HARDWARE` dove applicabile.
- [ ] Scegliere il dispatch per fase e disponibilità di memoria sulla base delle repliche. Registrare guadagni, regressioni, intervalli di effetto, condizioni operative e motivi per tenere o scartare il candidato.
- [ ] Registrare revisioni, fixture, comandi, hash, dati grezzi, decisione e artefatti da conservare. Usare scratch dedicato per prova, controllare lo spazio su WSL e sul volume Windows prima di scritture grandi e rimuovere i duplicati e i checkpoint effimeri quando l'evidenza è stata acquisita. Verificare la pulizia.

## Registro avanzamenti e scheda per ogni prova

| Data | ID | Stato e decisione | Condizioni e revisione | Note, anomalie e passi successivi | Evidenza |
| --- | --- | --- | --- | --- | --- |
| 26 dicembre 2026 | M1, M3, M6, M8, M10 | Matrice breve e pilot completati | RTX 3090, branch di training 2fc2bd1b | Frontiera tool valida, nuove teste ancora offline, matrice lunga multistep aperta. | [Rapporto](mamba-ssd-followup.md) |
| 26 dicembre 2026 | M6, M8, M9, M10 | Prototipo live e prima cella lunga | RTX 3090, base inferenza f5cf7f7a, checkpoint training 2fc2bd1b | Due code per staging e residenza, protocollo CPU verificato. Inventario B a 128K auto passato a freddo e a caldo. Matrice rimanente serializzata. | [Qualifica live](mamba-ssd-live-qualification.md) |
| 26 dicembre 2026 | M6, M8, M9 | Parità CLI e inventario HTTP completati | RTX 3090, head +512 e +1024, runtime training b21009b4 | I due checkpoint producono gli stessi logits e risultati del controllo. Guadagno tool piccolo, regressione CLI. Verifica delle pagine su fixture passata, ripetizione cold con worker fresco in coda. | [Misure delle teste](mamba-ssd-live-qualification.md#prime-prove-cuda-delle-due-teste) |
| 26 dicembre 2026 | M1, M5, M8, M9, M10 | Replay prossimo uso e cold start verificato | RTX 3090, quote di replay 53 e 82, RAM controllata 8.500 MiB sui test brevi | Il replay premia ammissione limitata quando le sostituzioni pesano. Prefill CLI +512 e +1024 più lento, scarto tool inferiore a 0,5 s. Parità mantenuta e flag sperimentali. Inventario 256K con C verificato sulla quota auto, confronti ancora in corso. | [Rapporto live](mamba-ssd-live-qualification.md) |
| 26 dicembre 2026 | M0, M3, M10 | Matrice 128K auto e verifica del bus | Q8_0, RTX 3090 PCIe Gen4 ×2 sotto carico | Inventario C −7,11% / −7,30% rispetto a B. Con A il decode tool resta più rapido. Larghezza corrente verificata anche su Windows, RX fino a 3.582 MB/s nel campione. | [Confronto 128K](mamba-ssd-live-qualification.md#primo-confronto-completo-128k-con-quota-automatica) |
| 26 dicembre 2026 | M0, M3, M6, M8, M9 | Drafter e ablation verificati | Inferenza 07f3c810, training b21009b4, RTX 3090 | Sidecar e embedded coincidono su 32 tensori. La combinazione evita doppie copie e conserva la parità. Nel tool breve i guadagni di latenza sono piccoli. Le teste restano sperimentali. | [Ablation](mamba-ssd-live-qualification.md#audit-dellablation-staging-e-ritenzione) |
| 26 dicembre 2026 | M0, M10 | Confronto ridotto a 30 minuti | Medesimo binario, A/B/C a 128K, 10.390 MiB | Matrice archiviata dopo 9 celle. Opzione `--single-pass`, 5 replay del client e verifica del comando senza avvio GPU. Durata stimata dai dati precedenti. | [Protocollo](mamba-ssd-live-qualification.md#confronto-da-30-minuti) |

Copiare la scheda sotto il registro e compilare i campi per ogni confronto appaiato.

- **ID, candidato e controllo**
- **Ipotesi, criterio di successo e criterio di arresto**
- **Revisioni upstream e locali, percorsi, assunzioni e differenze rilevanti**
- **Fixture, hash, comando, configurazione, durata delle repliche e ordine dei bracci**
- **Hardware, memoria libera, quote, fase, token effettivi e capacità di contesto**
- **Cold/warm, worker, checkpoint, RAM runtime, page cache e stato del file**
- **Risultato funzionale e gate numerico**
- **Metriche grezze, differenze appaiate e variabilità**
- **Decisione, limiti, anomalie da riprodurre e prossima prova**
- **Log, hash degli artefatti e pulizia dello scratch**
