# Checklist per Qwen4-35B Q8_0 con Mamba SSD su GPU

Branch `codex/qwen4-mamba-ssd-inference`. Revisione di partenza `e74a36a608498cd81d6133905215a6be0c029ae4`. Il modello predittivo di riferimento è Mamba-2 SSD-L. I risultati storici qui riportati sono punti di confronto. Spuntare una voce dopo aver registrato revisione, comando, evidenza e risultato. Se un'ipotesi viene scartata, chiudere la voce registrando il criterio fallito e il relativo dato.

## Confronto operativo da 30 minuti

**Prima ridurre le ricariche degli esperti già richiesti.** A 128K, con 10.390 MiB di VRAM per gli esperti, MTP porta il traffico di generazione da 219,05 a 242,34 MB/token. Mamba lo riduce a 240,26. Sul processo completo MTP con Mamba risparmia il 4,72% rispetto a MTP da solo. Il 99,3% del risparmio viene dal prefill. [Contatori corretti, replay e fonti](mamba-ssd-traffic-review.md).

| ID | Configurazione | Cosa misura |
| --- | --- | --- |
| A | Qwen4 senza MTP | Riferimento |
| B | Qwen4 con MTP | B/A misura il costo della speculazione |
| C | MTP e Mamba SSD-L su GPU | C/B misura l’effetto dell’intero percorso predittivo |
| R | Mamba GPU sulle sole route, senza MTP | R/A verifica se la previsione da sola accelera il decode |
| K | MTP e storico sullo stesso percorso di riuso di C | C/K confronta i punteggi a pari limite di sostituzioni |

### Ordine delle prove

- [x] **Verifica dei rallentamenti.** [Audit su 18 processi in 26 minuti](mamba-ssd-inference-audit.md). A parità di byte, il ramo con le statistiche attive impiega lo 0,93% in più di `main` in media su due coppie. Senza tracciamento, 70,38 s contro 70,23 s. Una sola prova pulita lascia incerta la causa.
- [x] **Prefisso.** In C, 1.128 → 72 token nel terzo prefill, circa 20 s evitate in due ordini. Il benchmark avverte delle ripartenze da zero dopo gli strumenti. Per il confronto K/C mantenere uguale il recupero del prefisso. Era già attivo nei test lunghi.
- [x] **Copie nella verifica.** A recupero invariato, la deduplicazione riduce il traffico di generazione di circa il 4,7% in C e del 4,9% in B. Il miglioramento del decode non si traduce sempre in un task più rapido.
- [x] **Banda.** PCIe Gen4 ×2 sotto carico e 3,315 GB/s per proiezione in un test isolato. Registrare la larghezza negoziata per confronto. Separare i risultati ottenuti con link diversi.
- [x] **Replica a quota automatica e confronto fra rami.** [Qualifica del 27 dicembre](mamba-ssd-qualification-20261227.md). Quattro prove a statistiche di riuso spente e sei sul task di modifica. Due coppie C/K con recupero e deduplicazione identici. C riduce i byte e accelera la prosa. K conclude prima l’inventario nei due ordini.
- [ ] **Confronto per fase.** Misurare lo storico nel prefill e Mamba durante la prosa, rispetto a C e K. Congelare capacità uguale entro la quota rilevata e mantenere il recupero del prefisso. Avviare la misura dall’arrivo della richiesta e registrare il costo delle feature MTP e della pubblicazione GPU. Usa il confronto breve già completato per scegliere il carico, senza ripetere la matrice estesa.
- [x] **Contabilità.** Riconciliate nove configurazioni. Nelle sette con MTP la somma per richiesta omette i byte della fase MTP. Usare il totale di processo per i confronti storici. Confermate le stesse risposte nella terna a quota fissa e nella coppia 256K automatica.
- [x] **Contabilità prima di cambiare la cache.** Le statistiche per richiesta includono l’intero intervallo MTP. Le copie dalla page cache entrano nel totale di prefill. In un processo con testa +512 attiva e in uno senza schemi di strumenti i contatori si riconciliano al byte. [Verifica CUDA](mamba-ssd-qualification-20261227.md#verifica-della-correzione-cuda).
- [x] **Decode breve.** Confrontati A/R e B/C in due giri con recupero del prefisso, stessi strumenti, prosa e quota. Isolata anche la duplicazione delle proiezioni del verifier in B e C. [Audit, tempi e byte](mamba-ssd-inference-audit.md). Una riduzione dei byte non basta a promuovere un default.
- [x] **Replay.** A parità di massimo quattro sostituzioni per layer ogni 32 token, Mamba riduce le mancanze del 5,59% / 8,40% rispetto allo storico con 53 / 82 posti simulati. Vince in 30 sequenze su 32 per quota. [Risultati e limiti](mamba-ssd-traffic-review.md#replay-a-pari-capacità).
- [ ] **Residenza.** Confrontare prima una e due sostituzioni, poi quattro se il costo reale è favorevole. Una per gruppo al massimo, solo su domanda. Applicare gli stessi limiti a K. Conservare il percorso ordinario dei miss. Verificare i rientri delle vittime, le copie duplicate e il caso X → Y → X. [Regole M1](#m1--residenza-guidata-dal-prossimo-uso-in-vram-ram-e-ssd).
- [x] **Prefill, potenziale di riuso.** Due tracce CUDA da 4.224 token permettono il replay di due blocchi da 2.048. Il massimo di copie evitabili è 42–44% con le due quote simulate. Restano da misurare workspace, latenza e parità numerica del kernel. [Replay lungo](mamba-ssd-qualification-20261227.md#due-blocchi-da-2048-token).
- [ ] **Decisione.** Accettare una modifica solo dopo parità numerica e funzionale, riduzione dei tempi della fase interessata e nessun peggioramento ripetibile del task. Un singolo giro orienta la scelta. Conservare il default finché il vantaggio resta entro la variabilità.

### Un solo profilo per confronto

| Profilo | Minuti 0–1 | Minuti 1–25 | Minuti 25–30 |
| --- | --- | --- | --- |
| Diagnosi breve, eseguita | Controllare hash, quota e worker | Inventario con due letture e una scrittura, poi prosa fino a 128 token. Un solo task per A, R, B, C a 8K. Prossimo confronto C/K allo stesso tetto. | Margine, arresto al minuto 27 e controllo dei risultati |
| Qualifica 128K | Stesso controllo | Una terna A/B/C, server nuovo per ciascuno, 2.660 righe per file, 131.072 token nuovi, chunk 2.048, stessa quota di laboratorio di 10.390 MiB. Circa 8 minuti per braccio. | Stesso limite |

- [x] Il [comando di qualifica 128K](mamba-ssd-live-qualification.md#confronto-da-30-minuti) è stato controllato con replay e avvio simulato. Dai tempi storici si stimano 23 min 52 s più worker e gestione. Il comando usa il binario congelato. Per nuovi candidati aggiornare esplicitamente profili, hash e percorso del binario.
- [ ] Nel profilo breve usare una sola scadenza esterna per i gruppi A/R e B/C. Il client accetta al massimo tre motori per chiamata. Usare `--runs 1 --single-pass --text-followup` e la fixture breve da 12 righe per file. Confrontare C/K in un giro dedicato alle sostituzioni. Evitare di accodare i due profili. Al minuto 27 interrompere il gruppo con 30 s di tolleranza. Conservare gli esiti completi, segnalare quelli mancanti, nessun riavvio automatico.
- [ ] Verificare cache Linux a freddo, worker inattivo nei controlli, stessi argomenti e file finale con ALDER 50, BIRCH 42 e totale 92. Annotare avvio, TTFT, prefill, tempo al JSON completo, decode tool, prosa calda, byte H2D e tempo totale. In C a 128K campionare VRAM, RAM, page cache e miss file alla frontiera 131.480. Recall@32/64/90 resta diagnostica. Per le decisioni usare tutti i 256 punteggi.

### Strade da sospendere

- **Ammissioni illimitate e prefetch generalizzato.** Nel primo caso il decode è passato da 55,25 a 86,06 GB. Nel secondo si rischiano copie inutilizzate e contesa con la domanda. Riaprire l’anticipo solo misurando la finestra PCIe libera, i byte aggiuntivi e le attese evitate.
- **Media fissa tra rete e storico.** Sul primo campione lo scarto è −0,04% / +0,42% sui miss. Confrontare i due criteri e ridurre l’intervento quando peggiora il saldo.
- **Altri sweep di stride, fusione Mamba e teste più lunghe.** Le +512/+1024 restano sperimentali. Tornarci se le tracce mostrano attesa del worker o un vantaggio sul blocco successivo. Preservare i checkpoint e il lavoro di training.
- **MTP più profondo come rimedio generico.** La verifica vincolata forza due righe. Lasciare intatto il router. Scartare metodi che saltano esperti richiesti per rispettare un budget.
- **Matrice completa a ogni modifica.** Secondo inventario a caldo, seconda quota e 256K restano nella [matrice storica](../../../.test-tmp/M-long-sgz5tp6z/matrix-summary.md). Le attività sotto sono la ricerca estesa. Le priorità sopra governano il prossimo confronto.

## Registro della ricerca

| ID | Intervento | Dipendenze | Stato | Note, revisione ed evidenza |
| --- | --- | --- | --- | --- |
| M0 | Congelare fixture, metriche e baseline | | Telemetria corretta e verificata | I totali di processo, di fase e per richiesta coincidono nei test seriali. Per tarare la profondità, misurare separatamente draft, verifica, rifiuto e ripristino. |
| M1 | Usare la previsione in tutte le decisioni di residenza | M0 | Ripristino del budget verificato | Riproduzione e correzione del riuso saltato a pari posizione. Passati il gate Q8_0 e la prova con ripristino. Resta il confronto GPU 1/2/4 a pari quota. [Verifica](mamba-ssd-closeout-review.md). |
| M2 | Misurare Mamba GPU con e senza MTP | M0 | Replica con controllo storico | A/R e B/C su inventario e prosa. C/K a quota automatica. Prima di intervenire sul prefill isolare la stessa riserva di cache e la latenza fra invio e pubblicazione. |
| M3 | Recuperare il prefisso dopo le tool call | M0 | Qualifica breve passata | 1.056 token recuperati nel task breve. Recupero usato anche negli inventari lunghi, con 128K auto verificato su A/B/C. |
| M4 | Adattare la profondità di verifica MTP al costo degli esperti | M1, M2 | Condizionato | Misurare prima il costo per token confermato e lo stato NextN. Il callback dei tool vincola la profondità. |
| M5 | Preservare la risoluzione temporale della previsione | M0 | Replay eseguito | Finestre fini, prossimo uso e costo pesato confrontati in replay. Calibrazione della presenza migliora la stima assoluta, recall quasi invariata. |
| M6 | Condizionare Mamba sui token noti del prefill | M0, M5 | Pilot su prefill reale | Lookup Q8_0 verificato. Protocollo dei token noti in GPU e gate su append tool passati. Misura della recall mostra regressione sul tool. |
| M7 | Riutilizzare gli esperti tra blocchi di prefill | M0 | Screening eseguito | Misurati 256, 512, 1024 e 2048. Raggruppamento layer-major resta un replay. |
| M8 | Addestrare e verificare le teste prefill fino a +512 e +1024 | M5, M6 | Addestrate e misurate | Due teste con embedding congelati e proiezioni apprese. Qualifica CLI e HTTP passata. Controllo SSD-L preferito per il default. |
| M9 | Misurare il momento di esecuzione e il costo dei kernel Mamba | M0, M2 | Screening eseguito | Misurati stride 2–32, invio prima o dopo gli embedding e pubblicazione al layer 0–1. Invio differito entro la variabilità del pilot. |
| M10 | Confrontare i candidati nel limite di 30 minuti | Interventi candidati | Ciclo breve chiuso, matrice lunga parziale | A/B/C a 128K in entrambe le quote. Tre celle a 256K e una replica di prosa a 128K sono ancora aperte. [Stato](mamba-ssd-closeout-review.md#stato-del-piano-verificato). |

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

**Esperimento prioritario per il decode.** Sostituire in prova il booleano per layer di `expert_reuse_apply` con un conteggio per origine, sessione e layer. Tenere invariati stride 32, quota, protezioni e gestione dei miss. La sola variabile iniziale è il massimo di 1, 2 o 4 promozioni riuscite. Le promozioni possono usare solo il trasferimento già richiesto. Evitare una seconda copia di un peso presente nello staging o in volo. Il limite è un massimo, senza obbligo di riempirlo. Nessuna copia speculativa aggiuntiva in questa prova.

- [ ] Confrontare sulla medesima sequenza le decisioni della politica candidata e della cache di controllo, simulando in parallelo i soli metadati. Per richiesta calcolare `saldo = byte risparmiati sulle mancanze del controllo − byte aggiunti sulle mancanze del candidato`. Conteggiare una volta ogni copia fisica. Separare le copie per offset, livello di memoria, motivo e gruppo. Attribuire al prefetch anche le copie inutilizzate a fine sessione.
- [ ] Preservare l’esperto X se, dopo la domanda corrente, il suo prossimo riuso ha più valore di quello del candidato Y. Servire Y nello staging quando il beneficio non supera il costo previsto della vittima. Considerare la probabilità di accettazione per la persistenza dei pesi del draft. Il verifier deve comunque eseguire tutti gli esperti selezionati.
- [ ] Aggiungere i casi automatici `X,Y,X`, stessa proiezione richiesta da più righe, rifiuto del draft, copia in volo, RAM incompleta, nuova sessione, rollback alla stessa posizione e reclaim. Azzerare i contatori di sostituzione quando cambia la sessione o si ripristina una frontiera. Se in una finestra chiusa le nuove ricariche superano quelle evitate, ridurre il tetto nel layer interessato. Confrontare col tetto fisso per verificare il costo del controllo. Ripristinare gli slot progressivamente su domanda.
- [ ] Registrare il tempo di selezione e gli eventi di attesa sui flussi CUDA. Passare da due a quattro solo se il saldo rimane favorevole rispetto al tetto precedente e il tempo per token migliora. Se i miss reali non seguono il replay, ricostruire prima le cause di esclusione, le righe speculative e le copie extra.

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

Nelle [prime prove](mamba-ssd-followup.md#matrice-live-di-partenza-e-decisioni-sui-pilot) le lettere C e D indicavano rispettivamente R e C della tabella operativa. I file grezzi conservano i nomi originali. Nel piano corrente C include sempre MTP.

- [x] Eseguire R con `--no-mtp` sul server e `DS4_QWEN4_MAMBA_ROUTE_ONLY=1`. Il primo test testuale registra dieci previsioni e zero cicli MTP.
- [ ] Ripetere A/R e B/C sulla stessa versione con identico budget esperti, stessi input e worker caricato. Verificare le feature realmente disponibili. Distinguere il costo di avvio del worker nelle configurazioni di produzione.
- [ ] Misurare C/K con `DS4_QWEN4_MAMBA_CLASSIC=1` per K. Applicare la stessa capienza, gli stessi candidati, lo stesso staging e lo stesso tetto alle due politiche. Riferire anche le sostituzioni effettive.
- [ ] Valutare a parte le feature MTP mascherate a verifica invariata. Considerare la politica adattiva E solo dopo M4. Rinviare F, che aggiunge draft per la sola previsione.

## M3 — Prefisso e stato ricorrente dopo le tool call

Dopo `write_summary`, la sessione ha 1.111 token, il nuovo prompt 1.128 e il prefisso comune è di 1.095. In tutte e sei le esecuzioni confrontate, il server riparte da zero e genera un solo token. La richiesta richiede circa 24 s e trasferisce circa 71 GB di esperti verso la VRAM. Una frontiera valida a 1.056 lascerebbe 72 token da elaborare su 1.128, pari al 93,6% di righe di prefill in meno in quella richiesta. [Fixture e log dell'inventario](mamba-ssd-reuse.md#riproducibilità-e-chiusura).

- [x] Estratti i token attorno alla prima divergenza. La serializzazione del JSON ha cambiato l’unione BPE fra `=T` e `OTAL`. [Prova di recupero](mamba-ssd-followup.md#prima-prova-m3-e-correzione-della-guardia).
- [ ] Provare un checkpoint prima di generare la tool call. Selezionare la frontiera valida più vicina per lo stesso prefisso e misurare il numero di token ripristinati e ricalcolati. Valutare la canonicalizzazione della sequenza solo se preserva il contratto del template.
- [ ] Ripristinare KV, stato GDN, convoluzioni, stato applicabile di PLE, frontiera MTP e metadati dei token alla stessa posizione. Riallineare o invalidare la storia Mamba e le predizioni già in volo per la continuazione precedente.
- [ ] Verificare logit e output contro il prefill completo. Controllare chiamate multiple, tool con payload lungo, mismatch prima del checkpoint, cache sotto pressione e ritorno al prefill corretto se lo stato manca.
- [ ] Misurare costo di cattura e ripristino, byte di memoria aggiuntivi, tempo fino al primo token e tempo di fine task. Ripetere a 128K e 256K anche con append brevi. [Checkpoint di modelli ibridi in SGLang](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/).

## M4 — Profondità MTP in base a token confermati e lavoro di verifica

**Prerequisito.** Distinguere le righe del target dagli esperti del layer MTP. Per ogni ciclo confrontare gli offset distinti mancanti dell’unione con quelli della sola prima riga. Registrare accettazioni, proposte scartate, ricariche effettive e costo di ripristino. La speculazione conviene se i millisecondi attesi per token confermato scendono rispetto al target. La coppia A/R serve come controllo esterno. Il profilo `DS4_QWEN4_MTP_DEPTH=2` blocca la scelta. Il callback dei tool mantiene profondità 2 anche con la politica 2/3 abilitata. Prima di disattivare e riattivare MTP nella stessa sessione dimostrare la coerenza di NextN e del campionamento. Fino ad allora scegliere la modalità all’avvio.

- [ ] Profilare la verifica di zero, una e due proposte aggiuntive per ciclo nei task reali. Pesare sul denominatore tempo del draft, verifica, attesa di trasferimento esposta e rollback.
- [ ] Scegliere la profondità che massimizza `E[token confermati] / E[tempo del ciclo]`. Stimare il numeratore con il tasso di accettazione condizionato al prefisso. Contare gli esperti mancanti nell'unione delle route da verificare, tenendo conto di slot residenti, RAM e copie già avviate.
- [ ] Calibrare un limite di affidabilità. Misurare quando l'algoritmo mantiene, estende o riduce la verifica e come reagisce al passaggio da testo a tool call. Conservare output e correttezza secondo il gate congelato.
- [ ] Provare separatamente i draft aggiuntivi per la sola previsione. Registrare il loro costo GPU e il contributo nel ridurre sostituzioni e attese. Confrontare con E a parità di lavoro di verifica.
- [ ] Confrontare E e F con A, R, B e C su latenza per token confermato, latenza del task e stabilità del cold start. Registrare per quali carichi conviene `d=0`. [SpecFit](https://arxiv.org/abs/2610.15417) · [H-OPT](https://arxiv.org/abs/2612.35846).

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
- [x] Prima di riordinare i kernel, stimato il peso dei miss comuni per due blocchi da 2.048 in [due tracce contigue](mamba-ssd-qualification-20261227.md#due-blocchi-da-2048-token). La cattura usa chunk 128 e la simulazione raggruppa 2.048 route per lato. Prima del prototipo misurare il costo reale di attivazioni, KV in streaming e workspace aggiuntivo.
- [ ] Solo se il saldo è positivo, eseguire i due blocchi in ordine causale nello stesso layer. Raggruppare le righe per esperto confermato e condividere i pesi fino all’ultimo consumatore. Misurare il costo di trattenere le attivazioni. Preservare ordine di riduzione, GDN, PLE, maschere, KV e checkpoint. Ridurre la finestra se il margine di memoria misurato lo richiede.
- [ ] Per la residenza dopo il blocco confrontare uno storico delle ultime unioni con la previsione della prima parte del blocco successivo. Il punteggio +120 all’inizio di 2.048 token copre meno del 6% del blocco. Non usarlo come probabilità calibrata di riuso dopo il blocco. Se serve un nuovo obiettivo di training, predire la presenza degli esperti mancanti nella finestra successiva e il costo delle ricariche evitate. Usare solo i token noti e la storia disponibile a quella frontiera. Nessuna nuova testa prima di misurare il vantaggio massimo con route future note in replay.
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
- [x] Addestrate e integrate le teste di presenza fino a +512 e +1024 con embedding Qwen4 congelati e proiezioni lineari addestrabili. Checkpoint e loader allineati tra i rami. [Training e integrazione](mamba-ssd-followup.md).
- [ ] Confrontare proiezione condivisa e separata. Conservare la testa per la distanza al prossimo uso come esperimento di residenza, con supervisione censurata se l’esperto non riappare entro l’orizzonte.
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
| 26 dicembre 2026 | M0, M1, M2, M4, M7 | Riviste le priorità | Base 2e4d6c44, 9 sessioni GPU archiviate, 56 ingressi CPU distinti | Riconciliati i byte MTP. A 128K quasi tutto il risparmio è nel prefill. Per il decode verificare R, poi sostituzioni limitate contro K. | [Diagnosi](mamba-ssd-traffic-review.md) |
| 27 dicembre 2026 | M0, M1, M2, M3, M7 | Telemetria CUDA verificata, replica su task e replay lungo | RTX 3090 Gen4 ×2, 8K, quota fissa e automatica | MTP e copie da page cache riconciliati. Mamba riduce byte e accelera la prosa rispetto allo storico, che conclude prima il tool task. Replay a due blocchi da 2.048. | [Rapporto](mamba-ssd-qualification-20261227.md) |
| 27 dicembre 2026 | M0–M10 | Controllo della chiusura | RTX 3090 Gen4 ×2 e test CPU | Corretto il budget di promozione dopo rewind alla stessa posizione. Parità nei controlli ripetuti. Registrati i gate ancora aperti. | [Verifica finale](mamba-ssd-closeout-review.md) |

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
