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

Per le nuove misure, usare A, C a profondità fissa con Mamba e Q4FIT1 con Mamba. Usare R e K per isolare rispettivamente il segnale route-only e la politica di sostituzione. B resta il nome del controllo storico. La prova end-to-end con tutti i pesi residenti è fuori dal perimetro concordato.

### Ordine delle prove

- [x] **Verifica dei rallentamenti.** [Audit su 18 processi in 26 minuti](mamba-ssd-inference-audit.md). A parità di byte, il ramo con le statistiche attive impiega lo 0,93% in più di `main` in media su due coppie. Senza tracciamento, 70,38 s contro 70,23 s. Una sola prova pulita lascia incerta la causa.
- [x] **Prefisso.** In C, 1.128 → 72 token nel terzo prefill, circa 20 s evitate in due ordini. Il benchmark avverte delle ripartenze da zero dopo gli strumenti. Per il confronto K/C mantenere uguale il recupero del prefisso. Era già attivo nei test lunghi.
- [x] **Copie nella verifica.** A recupero invariato, la deduplicazione riduce il traffico di generazione di circa il 4,7% in C e del 4,9% in B. Il miglioramento del decode non si traduce sempre in un task più rapido.
- [x] **Banda.** PCIe Gen4 ×2 sotto carico e 3,315 GB/s per proiezione in un test isolato. Registrare la larghezza negoziata per confronto. Separare i risultati ottenuti con link diversi.
- [x] **Replica a quota automatica e confronto fra rami.** [Qualifica del 27 dicembre](mamba-ssd-qualification-20261227.md). Quattro prove a statistiche di riuso spente e sei sul task di modifica. Due coppie C/K con recupero e deduplicazione identici. C riduce i byte e accelera la prosa. K conclude prima l’inventario nei due ordini.
- [x] **Confronto per fase.** Due ordini appaiati per storico nel prefill e Mamba in decode, Mamba su entrambe le fasi e storico. Quota, deduplicazione e ripristino identici. L’ibrido perde il 3,89–5,39% nel decode tool rispetto a C. [Tempi, byte e controprova feature](mamba-ssd-plan-experiments-20261227.md#selezione-per-fase-e-tetto-delle-sostituzioni).
- [x] **Contabilità.** Riconciliate nove configurazioni. Nelle sette con MTP la somma per richiesta omette i byte della fase MTP. Usare il totale di processo per i confronti storici. Confermate le stesse risposte nella terna a quota fissa e nella coppia 256K automatica.
- [x] **Contabilità prima di cambiare la cache.** Le statistiche per richiesta includono l’intero intervallo MTP. Le copie dalla page cache entrano nel totale di prefill. In un processo con testa +512 attiva e in uno senza schemi di strumenti i contatori si riconciliano al byte. [Verifica CUDA](mamba-ssd-qualification-20261227.md#verifica-della-correzione-cuda).
- [x] **Decode breve.** Confrontati A/R e B/C in due giri con recupero del prefisso, stessi strumenti, prosa e quota. Isolata anche la duplicazione delle proiezioni del verifier in B e C. [Audit, tempi e byte](mamba-ssd-inference-audit.md). Una riduzione dei byte non basta a promuovere un default.
- [x] **Replay.** A parità di massimo quattro sostituzioni per layer ogni 32 token, Mamba riduce le mancanze del 5,59% / 8,40% rispetto allo storico con 53 / 82 posti simulati. Vince in 30 sequenze su 32 per quota. [Risultati e limiti](mamba-ssd-traffic-review.md#replay-a-pari-capacità).
- [x] **Residenza.** Misurati tetti 1/2/4 in due ordini con C e K. Il tetto 4 con Mamba riduce il traffico decode e MTP di 2,59% e migliora il decode tool di 4,29–6,58% nell’inventario. I casi X → Y → X, copia già in staging e tripletta incompleta passano nel test isolato. [Dati e limiti](mamba-ssd-plan-experiments-20261227.md#selezione-per-fase-e-tetto-delle-sostituzioni).
- [x] **Prefill, potenziale di riuso.** Due tracce CUDA da 4.224 token permettono il replay di due blocchi da 2.048. Il massimo di copie evitabili è 42–44% con le due quote simulate. Restano da misurare workspace, latenza e parità numerica del kernel. [Replay lungo](mamba-ssd-qualification-20261227.md#due-blocchi-da-2048-token).
- [x] **Decisione per Q4FIT1.** Mantengo la selezione esplicita. A quota automatica su un task inedito Q4FIT1 rallenta rispetto a Qwen in entrambi gli ordini. A quota ridotta il vantaggio totale è vicino alla variabilità. A 128K migliora il singolo inventario. [Dati e criteri](mamba-ssd-fit1-qualification.md).

### Un solo profilo per confronto

| Profilo | Minuti 0–1 | Minuti 1–25 | Minuti 25–30 |
| --- | --- | --- | --- |
| Diagnosi breve storica, eseguita | Controllare hash, quota e worker | Inventario con due letture e una scrittura, poi prosa fino a 128 token. Un solo task per A, R, B, C a 8K. Prossimo confronto C/K allo stesso tetto. | Margine, arresto al minuto 27 e controllo dei risultati |
| Qualifica 128K storica | Stesso controllo | Una terna A/B/C, server nuovo per ciascuno, 2.660 righe per file, 131.072 token nuovi, chunk 2.048, stessa quota di laboratorio di 10.390 MiB. Circa 8 minuti per braccio. | Stesso limite |

- [x] Il [comando di qualifica 128K](mamba-ssd-live-qualification.md#confronto-da-30-minuti) è stato controllato con replay e avvio simulato. Dai tempi storici si stimano 23 min 52 s più worker e gestione. Il comando usa il binario congelato. Per nuovi candidati aggiornare esplicitamente profili, hash e percorso del binario.
- [x] Profilo di confronto aggiornato. Limite per gruppo e un server nuovo per esecuzione. Il confronto attuale usa A, MTP con Mamba e profilo precedente con Mamba. La coppia con il solo MTP è archiviata. I due inventari lunghi sono celle separate entro 27 minuti ciascuna. [Comandi e dati](mamba-ssd-hardware-adaptive.md).
- [x] Verificati shard Linux freddi, worker inattivo nei controlli, argomenti e file ALDER 50, BIRCH 42, TOTAL 92. Registrati avvio, primo output, prefill, JSON completo quando presente nel log, decode tool, prosa e H2D. Campione a 131.480 per tutti i layer disponibili. I cutoff 32/64/90 restano diagnostici e la politica di sostituzione valuta tutti i 256 punteggi. [Matrice e contatori](mamba-ssd-plan-experiments-20261227.md#matrice-a-freddo-completata).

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

- [x] Binari, GGUF, drafter, pack, tokenizer e harness congelati. Hash dei pesi del GGUF ripresi dall’archivio per evitare di alterare la partenza a freddo. [Manifest dell’iterazione](../../../.test-tmp/q4-plan-urnynefh/revisions.json).
- [x] Fixture congelate per generazione testuale, inventario con scrittura ed edit con verifica. Le prove registrano token, tool, argomenti ed esito del file. [Verifica precedente](mamba-ssd-qualification-20261227.md).
- [x] Preparare prompt che esercitino effettivamente 128K e 256K con spazio per output e append dei tool. Annotare token elaborati, token recuperati e capacità allocata. Usare le due quote di VRAM anche per i confronti lunghi, annotando la quantità effettiva di memoria e di esperti ammessa dopo KV e workspace.
- [x] Quote automatiche dal runtime e quote fissate in laboratorio distinte nei resoconti. Verifiche CPU di reclaim e disponibilità. [Orchestrazione adattiva della memoria](../../architecture/adaptive-memory-orchestration.md) · [Qualifica](mamba-ssd-qualification-20261227.md).
- [x] Misurati separatamente avvio server, avvio e warm-up del worker con pack e teste, prima richiesta, richiesta calda indipendente con zero token recuperati e richiesta con checkpoint. La verifica del freddo riguarda la page cache Linux. [Cold start, prompt indipendente e tempi](mamba-ssd-plan-experiments-20261227.md#primo-prefill-con-e-senza-staging-delle-teste).
- [x] I confronti replicati usano due ordini, gli stessi input e capacità misurata. Indicate condizioni di cache, intervalli o delte appaiate. Le nuove celle della matrice lunga misurano un solo passaggio a freddo per quota. [Repliche](mamba-ssd-plan-experiments-20261227.md#selezione-per-fase-e-tetto-delle-sostituzioni).
- [x] Task reali con prefill, primo contenuto, decode di prosa e tool, primo JSON completo quando presente, tempo di esecuzione dei tool e fine task. [Risultati precedenti](mamba-ssd-qualification-20261227.md). Le repliche lunghe registrano a parte prosa fredda o calda.
- [x] Registrati cicli, accettazioni, token confermati, tempi host di draft, verifica e rollback, attese aggregate di staging e copie ripetute per token. La contesa DMA è misurata separatamente e le misure di fine task restano il riferimento. [MTP](mamba-ssd-plan-experiments-20261227.md#profondità-mtp-nel-task-con-strumenti) · [Attese e copie](mamba-ssd-plan-experiments-20261227.md#costi-osservati-del-ripristino-e-attese-del-motore).
- [x] Misurata l’attesa sullo stream CUDA per gruppo e il wait host di ogni lettura per offset. Il saldo live distingue copie utili pronte, utili in volo e inutilizzate, ricariche e semplice advice. Gli eventi simultanei in un gruppo condividono l’attesa CUDA. [Sonda e confronto senza tracing](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta).
- [x] Campionati Recall@32/64/90 e conteggio di esperti completi in VRAM, RAM runtime, page cache e miss file alle quattro coppie contesto-quota nel CLI. [Tabella](mamba-ssd-plan-experiments-20261227.md#recall-e-collocamento-già-verificati-a-entrambe-le-quote).
- [x] Completati i campioni HTTP VRAM/RAM/page cache/file e Recall@32/64/90 per entrambe le quote a 128K e 256K. Registrati anche i picchi complessivi della GPU nei due nuovi processi. [Quattro campioni sui 40 layer](mamba-ssd-plan-experiments-20261227.md#recall-e-residenza-a-entrambe-le-quote-nelle-frontiere-http).
- [x] Campionati 358 e 357 layer con due sessioni sovrapposte, quote uguali e staging a 0 e 1 slot. Misurate triplette parziali, recall condizionata al miss e picco 18.396 e 18.791 MiB. Entrambi i task e il recupero dopo la disconnessione riescono. [Dati e perimetro](mamba-ssd-checklist-close.md#due-sessioni-e-ricariche-per-offset).
- [x] Gate del binario candidato congelato, test CPU della residenza, CLI Q8_0 sparse e parità bit per bit dei logit nello sweep nativo. Verificati task reali, argomenti e side effect. Recupero di sessione e rollback hanno controlli separati. [Prove](mamba-ssd-plan-experiments-20261227.md#matrice-a-freddo-completata).
- [x] Audit di questa iterazione con sorgenti, revisioni e gate. La revisione ufficiale più recente modifica il README del commit che ha aggiornato i pesi MTP già presenti nel GGUF. Il riesame periodico resta un’attività ricorrente. [Audit](mamba-ssd-plan-experiments-20261227.md#riesame-delle-sorgenti-prima-dei-cambi-al-runtime).

## M1 — Residenza guidata dal prossimo uso in VRAM, RAM e SSD

**Esperimento prioritario per il decode.** Sostituire in prova il booleano per layer di `expert_reuse_apply` con un conteggio per origine, sessione e layer. Tenere invariati stride 32, quota, protezioni e gestione dei miss. La sola variabile iniziale è il massimo di 1, 2 o 4 promozioni riuscite. Le promozioni possono usare solo il trasferimento già richiesto. Evitare una seconda copia di un peso presente nello staging o in volo. Il limite è un massimo, senza obbligo di riempirlo. Nessuna copia speculativa aggiuntiva in questa prova.

- [x] Replay con ricariche evitate e aggiunte nella stessa sequenza. [Saldo e fenomeni osservati](mamba-ssd-traffic-review.md#replay-a-pari-capacità).
- [x] Ricostruito il saldo per offset sul lavoro concorrente e registrate le copie speculative inutilizzate separatamente per RAM, page cache e H2D. Individuate 17 ricariche da vittima per una sola proiezione. [Saldo fisico](mamba-ssd-checklist-close.md#due-sessioni-e-ricariche-per-offset).
- [x] Qualificata la protezione del prossimo riuso e il bypass nelle sequenze X–Y–X. Provato il filtro che accredita soltanto le route certamente confermate nel verifier, con tutte le righe ancora eseguite. Il candidato adattivo peggiora traffico e task, quindi non sostituisce la politica di base. [Decisione e parità](mamba-ssd-checklist-close.md#tetto-di-ritenzione-con-feedback-sulle-vittime).
- [x] Coperti sequenza X–Y–X, accredito unico, debito per vittima, transizioni del tetto, rollback, cambio origine e sessione. Le suite esistenti coprono deduplicazione, proiezioni incomplete o in uso, snapshot e reclaim. La sonda live confronta il controllo con il cap fisso, ripristina il cap dopo finestre favorevoli e conserva gli output. Il ramo non passa la qualifica prestazionale. [Sonda CPU, gate e replica pulita](mamba-ssd-checklist-close.md#tetto-di-ritenzione-con-feedback-sulle-vittime).
- [x] Tempi di attesa lato host, costo di selezione, copie e controlli per i tetti 1/2/4 registrati. Il tetto 4 migliora il decode dell’inventario. Nella modifica dei file le copie risparmiate in decode riappaiono soprattutto nel prefill. Mantengo il tetto 1 come controllo generale. [Inventario](mamba-ssd-plan-experiments-20261227.md#selezione-per-fase-e-tetto-delle-sostituzioni) · [Controprova indipendente](mamba-ssd-plan-experiments-20261227.md#tetto-quattro-sul-task-indipendente-di-modifica).

| Task esistente | Promozioni Mamba | Sostituzioni di proiezioni in VRAM | Quota direttamente controllata |
| --- | ---: | ---: | ---: |
| Generazione testo | 387 | 25.244 | 4,60% |
| Modifica tramite tool | 577 | 31.693 | 5,46% |
| Inventario tramite tool | 626 | 31.942 | 5,88% |

Ogni promozione sostituisce tre proiezioni. Nel test testuale dieci previsioni su quaranta layer consentivano al massimo 400 promozioni. Le 387 osservate usano il 96,75% di quel limite. Il denominatore include le sostituzioni registrate durante il test. Il codice attuale esaurisce l'intervento di Mamba nel layer alla prima promozione riuscita e lascia le altre sostituzioni al percorso ordinario. [Politica attuale](../../../ds4_qwen4_reuse.cuh) · [Log e contatori](mamba-ssd-reuse.md#riproducibilità-e-chiusura).

- [x] Confronto replay con tetti 1/2/4, stesso limite per gruppo, storico, SSD-L, prossimo uso e oracolo libero. [Risultati](mamba-ssd-plan-experiments-20261227.md#replay-del-budget-di-promozione).
- [x] Oracolo con stesso tetto 1/2/4, capacità, soglia e candidati RAM. [Risultati](mamba-ssd-plan-experiments-20261227.md#futuro-esatto-a-uguale-limite).
- [x] Collegate le sostituzioni alle ricariche della stessa proiezione fra i bracci. La sonda conserva tier di origine, tempo di lettura e attesa host per offset e usa eventi CUDA per l'attesa condivisa del gruppo. [Esempio e scala](mamba-ssd-checklist-close.md#due-sessioni-e-ricariche-per-offset).
- [x] Valore di prossimo uso e usi attesi calcolati sui 120 passi e tutti i 256 ID per layer, con scenari RAM/SSD e serie fisiche per offset. I cutoff 32/64/90 servono alla misura. Il punteggio attuale di ritenzione resta il controllo rispetto al peso per tier stimato nel replay. [Calcolo a parità di budget](mamba-ssd-hardware-adaptive.md#trasferimenti-e-prossimo-uso) · [Latenza osservata](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta).
- [x] Replay del valore di prossimo uso sui 120 passi con i costi per tier misurati. Migliore risultato sul test riservato da −0,76% a −1,16% a seconda di quota e sovrapposizione. La promozione della politica dal replay richiede il saldo reale di copie e attese per vittima. [Risultati](mamba-ssd-hardware-adaptive.md#trasferimenti-e-prossimo-uso).
- [x] Confrontati cache fissa, ammissione LRU a ogni miss, LRU con tetto e SSD-L con bypass in due coorti. L’ammissione estesa può aumentare il costo anche con meno miss se espelle esperti senza copia RAM. La tripletta e le guardie restano attive. [Riproduzione e sensibilità](mamba-ssd-plan-experiments-20261227.md#ammissione-a-ogni-miss-contro-bypass).
- [x] Il test di ammissione esercita la sequenza A → pausa → A, la copia già in staging e la tripletta in uso o incompleta. Nel motore live sono misurati promozioni, ricariche allo stesso offset aggregate, contesa e fallback. [Test e misure](mamba-ssd-plan-experiments-20261227.md#selezione-per-fase-e-tetto-delle-sostituzioni).
- [x] Misurati advice, letture fisiche in RAM e upload del ring su stream separati, con slot a budget e deduplicazione. L’anticipo SSD→RAM non porta automaticamente alla promozione VRAM. Il test concorrente mostra più traffico, quindi la nuova politica mantiene solo l’uso sperimentale. [Attese e tier](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta) · [Contesa](mamba-ssd-checklist-close.md#due-sessioni-e-ricariche-per-offset).
- [x] Verificate priorità alla domanda, deduplicazione e limiti di DMA. Quattro triplette già accodate aggiungono 4,19 ms nella sonda isolata. I limiti zero, uno e quattro sono passati dal motore live. Mantengo il fallback classico e il limite vigente per la produzione. [DMA isolato](mamba-ssd-plan-experiments-20261227.md#dma-già-accodati-davanti-alla-domanda) · [Evidenza live](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta).
- [x] Reclaim CUDA stable con Mamba e sessione attiva verificato in due ordini. Liberati 2,42 GB e demossi 2,08 GB in RAM per prova. Ripristino, decode e logits coincidono; gli slot necessari si riallocano su domanda. La prova separata a due sessioni copre i tool e il fallback. [Reclaim CUDA](mamba-ssd-plan-experiments-20261227.md#reclaim-cuda-con-mamba-attiva).
- [x] Chiuso il vaglio del candidato per tier. Il replay migliora il costo stimato di 0,76–1,16%. I confronti live dello staging mostrano più attesa CUDA oppure più byte, senza un miglioramento appaiato robusto del task. Il motore mantiene la politica corrente. [Replay](mamba-ssd-hardware-adaptive.md#trasferimenti-e-prossimo-uso) · [Verifica live](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta).

Riferimenti per prossimo uso probabilistico, scadenze e priorità di trasferimento. [SeqMoE](https://arxiv.org/abs/2609.12978) · [H-OPT](https://arxiv.org/abs/2612.35846) · [ProMoE](https://arxiv.org/abs/2410.22134).

## M2 — Separazione fra previsione Mamba e verifica MTP

Nelle [prime prove](mamba-ssd-followup.md#matrice-live-di-partenza-e-decisioni-sui-pilot) le lettere C e D indicavano rispettivamente R e C della tabella operativa. I file grezzi conservano i nomi originali. Nel piano corrente C include sempre MTP.

- [x] Eseguire R con `--no-mtp` sul server e `DS4_QWEN4_MAMBA_ROUTE_ONLY=1`. Il primo test testuale registra dieci previsioni e zero cicli MTP.
- [x] A/R e B/C replicati nei due ordini sul task di modifica, stesso binario, input, quota e worker residente. R trasmette zero feature MTP. C le usa col verifier attivo. Testo, argomenti e file coincidono. I tempi dipendono dal braccio. [Route-only](mamba-ssd-plan-experiments-20261227.md#ramo-route-only-sul-task-di-modifica) · [MTP e Mamba](mamba-ssd-plan-experiments-20261227.md#tetto-quattro-sul-task-indipendente-di-modifica).
- [x] Confrontati C/K a pari quota e con stessi vincoli di ammissione in entrambi gli ordini. Misurate le promozioni effettive per i tetti 1/2/4. [Risultati](mamba-ssd-plan-experiments-20261227.md#selezione-per-fase-e-tetto-delle-sostituzioni).
- [x] Eseguita l’ablation delle feature MTP mascherate con verifier invariato. La prosa è più lenta di 1,50–2,60% nei due ordini. [Dati](mamba-ssd-plan-experiments-20261227.md#selezione-per-fase-e-tetto-delle-sostituzioni). Le prove di E sono in M4.

## M3 — Prefisso e stato ricorrente dopo le tool call

Dopo `write_summary`, la sessione ha 1.111 token, il nuovo prompt 1.128 e il prefisso comune è di 1.095. In tutte e sei le esecuzioni confrontate, il server riparte da zero e genera un solo token. La richiesta richiede circa 24 s e trasferisce circa 71 GB di esperti verso la VRAM. Una frontiera valida a 1.056 lascerebbe 72 token da elaborare su 1.128, pari al 93,6% di righe di prefill in meno in quella richiesta. [Fixture e log dell'inventario](mamba-ssd-reuse.md#riproducibilità-e-chiusura).

- [x] Estratti i token attorno alla prima divergenza. La serializzazione del JSON ha cambiato l’unione BPE fra `=T` e `OTAL`. [Prova di recupero](mamba-ssd-followup.md#prima-prova-m3-e-correzione-della-guardia).
- [x] Checkpoint prima della generazione, convalida dei token e misura di 1.056 token recuperati. [Prova di recupero](mamba-ssd-followup.md#prima-prova-m3-e-correzione-della-guardia).
- [x] Ripristino dello stato del modello e invalidazione della storia Mamba, con rinnovo del limite alla stessa posizione. [Verifica CPU e CUDA](mamba-ssd-closeout-review.md#verifica-della-correzione-del-budget).
- [x] I controlli senza ripristino e le richieste con append al checkpoint restituiscono lo stesso transcript e side effect. Sette prove a due slot verificano payload degli strumenti, disconnessione e fallback. Due reclaim CUDA verificano i logits e il decode al ripristino della stessa frontiera. [Due sessioni](mamba-ssd-plan-experiments-20261227.md#due-sessioni-ripristino-e-fallback) · [Parità CUDA](mamba-ssd-plan-experiments-20261227.md#reclaim-cuda-con-mamba-attiva).
- [x] Misurati cattura, ripristino e memoria per frontiera, con TTFT e fine task nella matrice. L'append reale riparte da 131.480 o 262.480 token e ne aggiunge 72. [Contatori M3 e confronto breve](mamba-ssd-plan-experiments-20261227.md#costi-osservati-del-ripristino-e-attese-del-motore). [Checkpoint di modelli ibridi in SGLang](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/).

## M4 — Profondità MTP in base a token confermati e lavoro di verifica

**Prerequisito.** Distinguere le righe del target dagli esperti del layer MTP. Per ogni ciclo confrontare gli offset distinti mancanti dell’unione con quelli della sola prima riga. Registrare accettazioni, proposte scartate, ricariche effettive e costo di ripristino. La speculazione conviene se i millisecondi attesi per token confermato scendono rispetto al target. La coppia A/R serve come controllo esterno. Il profilo `DS4_QWEN4_MTP_DEPTH=2` blocca la scelta. Il callback dei tool mantiene profondità 2 anche con la politica 2/3 abilitata. Prima di disattivare e riattivare MTP nella stessa sessione dimostrare la coerenza di NextN e del campionamento. Fino ad allora scegliere la modalità all’avvio.

- [x] Profili liberi e con callback sui tre livelli, con due ordini senza diagnostica e un gruppo di tempi per ciclo. Nella prosa il target misura 12,01–12,12 token/s. Nel task con strumenti la richiesta a profondità 3 continua a usare due righe. [Tempi e condizioni](mamba-ssd-plan-experiments-20261227.md#profondità-mtp-nel-task-con-strumenti).
- [x] Q4FIT1 seleziona il prefisso per costo atteso per token confermato. Stima q₁ e q₂ condizionata e il costo dell’unione dei pesi mancanti, distinguendo proiezioni residenti, RAM e file. [Equazione, training e verifica](mamba-ssd-checklist-close.md#criterio-di-verifica-mtp).
- [x] Calibrato il margine dell’1% su 56 decisioni allineate e fissato il fit prima dei test indipendenti. La soglia di accettazione varia con il costo di quel ciclo. Con il callback il cap è una proposta. Parità HTTP verificata. [Calibrazione](mamba-ssd-mtp-fit.md#addestramento-e-calibrazione) · [Task e cap](mamba-ssd-fit1-qualification.md).
- [x] Valutato il draft aggiuntivo con protocollo corrente. Il worker usa un solo stato per posizione storica, quindi uno stato supplementare senza cambiare input e protocollo non entra nella previsione. Scartato il candidato F in questa forma. [Contratto e costi](mamba-ssd-plan-experiments-20261227.md#draft-aggiuntivi-per-la-sola-previsione).
- [x] Qualificati adattivo, Mamba con verifica fissa, Mamba sole route e Qwen ordinario. La predizione con draft aggiuntivo è stata scartata al vaglio del protocollo, senza estendere il worker per il profilo F. Escluso il solo MTP secondo l’ultimo perimetro. La scelta di k=0 è osservata per ciclo; il confronto diretto con A include il costo di tenere NextN pronto. [Qualifica e decisione](mamba-ssd-fit1-qualification.md) · [Ramo sole route](mamba-ssd-plan-experiments-20261227.md#ramo-route-only-sul-task-di-modifica).

### M4.1 — Scelta sequenziale delle proposte prima del verificatore

[Protocollo, fonti, equazioni e registro](mamba-ssd-mtp-prefix.md). Una riga è sempre il token iniziale. Con `k` proposte ammesse il target verifica `1+k` righe insieme. Scegliere `k=0` conserva la preparazione NextN per il ciclo seguente. Misurare separatamente A con NextN spento.

- [x] Ricostruire la cronologia della feature MTP, del lancio asincrono, delle probabilità per offset e della verifica. Distinguere il routing target osservato a posteriori dalla previsione disponibile alla decisione.
- [x] Esporre nel worker GPU le probabilità per singolo passo necessarie alla scelta. Conservare il valore di riuso sull’intero orizzonte di 120 token, tutti i 256 esperti e il percorso originale a opzione spenta. Validare età, origine, reset e risposta incompleta.
- [x] Stimare per ogni proposta il costo marginale dell’unione degli esperti. Considerare la sovrapposizione con la riga precedente, l’ultima route vera, i byte di gate/up/down già presenti in VRAM, in RAM e da file. Confrontare con traffico reale e costo per ciclo. Verificare anche la deduplicazione.
- [x] Provare regressione logistica online e stima Beta del tasso di accettazione condizionato. Tenere separati posizione, tool e testo. Escludere le proposte prive di esito osservabile e quelle successive al primo rifiuto. In greedy la prima proposta saltata è confrontabile a posteriori con l’argmax della riga obbligatoria. [Esito delle due politiche](mamba-ssd-mtp-prefix.md#primo-confronto-e-audit-del-rallentamento).
- [x] Arresto sequenziale con costi per singola riga ordinaria, quota residua, callback e verifica dopo restore. Le due regressioni e i limiti di costo hanno la parità C/Python sui cicli raccolti. La prova in memoria copre le larghezze 0/1 e quella HTTP copre anche la larghezza 2. [Misure](mamba-ssd-hardware-adaptive.md).
- [x] Calibrare soglia e margine sul train per documento, verificare su richieste disgiunte. Confrontare stop marginale e miglior prefisso globale, a parità di informazioni disponibili. Pubblicare Brier, diagramma di affidabilità, distribuzione di k, p50/p95 e ms per conferma. Nessuna garanzia di assenza di regressioni da una sola soglia. [Margini 0–10% indistinguibili nella coorte osservata](mamba-ssd-mtp-prefix.md#copertura-probabilità-e-costi). Nessuna soglia promossa.
- [x] Ripetere gate indipendente e confronto live con A, B, C fisso, adattivo storico e candidati in due ordini per codice, prosa e strumenti multistep. Riportare TTFT, decode, task, byte, correttezza e overhead. Confronti entro 30 minuti ciascuno. Le nuove celle lunghe sono in [validazione a 128K e 256K](mamba-ssd-checklist-close.md#validazione-a-128k-e-256k).
- [x] Decisione di verifica chiusa a zero, una o due proposte. Il codice libero esercita due proposte, il callback resta a zero o una. L’estensione oltre due richiederebbe snapshot per ogni prefisso e qualifiche di RNG e ripresa; il candidato resta fuori dal perimetro qualificato. [Limiti e gate](mamba-ssd-fit1-qualification.md#ripristino-e-mismatch-del-padre).

#### Verifiche di M4.1 dopo la prima matrice

- [x] Validata la variante prudente con altri due prompt e un ticket TOML. [Otto processi e misure](mamba-ssd-mtp-prefix.md#validazione-su-richieste-disgiunte). Il confronto con C fisso mostra +3,37% nel codice e -2,52% nei tool. Rimane sperimentale.

- [x] Confronto di compatibilità con un input fisso, ripetizione del protocollo originale dopo una richiesta incompleta, verifica dei byte in presenza di copie parziali e controllo della prima e ultima posizione. Il training in `routing120/data.py:Slab.inputs` include l’anchor nella storia e `routing120/train.py:104` usa `anchor+h`. Con l’ultima route a `start−1`, la riga obbligatoria di posizione `pos` usa l’indice zero-based `pos−start`. La proposta successiva usa l’indice immediatamente seguente.
- [x] Usare feedback greedy gratuito per il primo draft escluso e testare il ritorno periodico a una proposta. Escludere gli esiti virtuali dai token confermati. [Configurazione e condizioni](mamba-ssd-mtp-prefix.md#riproduzione-e-condizioni-della-politica).
- [x] Due documenti, due ordini e tre larghezze con hash iniziale del catalogo, token e logits identici. Misurati separatamente byte del target e di NextN e servizio delle letture. Sul callback del task reale sono state eseguite zero e una proposta alla stessa frontiera. La seconda viene bloccata dalla guardia. [Dati e limiti](mamba-ssd-checklist-close.md#replay-mtp-a-parità-di-frontiera).
- [x] Ultima feature NextN confrontata con storia identica e quote 53 e 82. Recall@64 migliora di 0,62 punti al primo passo e 0,64 a otto. L'errore sui miss scende in tre condizioni su quattro. Il motore mantiene la pubblicazione asincrona. [Confronto isolato](mamba-ssd-fit1-qualification.md#ultima-feature-nextn-a-parità-di-route).
- [x] Verificata la sequenza 0→1→2→0 prima e dopo il ripristino, incluso reclaim, cap residuo 1 e mismatch del parent. La sonda preserva token e logits finali. La prova tool separata verifica guardia, transcript e file. I confronti puliti della qualifica decidono di lasciare Q4FIT1 in opt-in. [Replay e gate](mamba-ssd-checklist-close.md#replay-mtp-a-parità-di-frontiera) · [Confronti puliti](mamba-ssd-fit1-qualification.md).

### M4.2 — Addestramento offline e confronto con Qwen ordinario

[Protocollo e risultati](mamba-ssd-mtp-fit.md). Sospeso B su richiesta. Confrontare A, MTP con Mamba a profondità fissa e la scelta appresa con Mamba.

- [x] Misurare la probabilità e il margine del primo draft senza copiare il vocabolario, confrontare con il riferimento e conservare l’argmax.
- [x] Raccogliere durate di A, una e due proposte Mamba. Allineare i prefissi, separare documenti di addestramento e validazione, controllare le etichette censurate.
- [x] Addestrare offline l’accettazione condizionata e il costo in ms. Scegliere il margine su dati separati e bloccare i coefficienti prima delle prove live.
- [x] Confrontare con il vero target, evitare la seconda proposta se la prima non paga e qualificare il passaggio a Qwen senza avanzamenti NextN inutili.
- [x] Verificare su codice, prosa e operazioni multistep, controllare tempi, traffico e correttezza, decidere se adottare.

Esito del 28 dicembre 2026. Due ordini completati, parità sulle otto esecuzioni del test, 1150 decisioni di raccolta riprodotte fra C e Python. Profilo esplicito `fit` con margine 1%, tempo decode −5,43% e totale −2,42% rispetto ad A. Il traffico di decode cala rispetto a C ma supera A del 2,71%, il prefill rallenta dell'1,26%. Nessuna promozione di default. La seconda logistica e la stima dei tempi di A richiedono altre osservazioni. [Dati e limiti](mamba-ssd-mtp-fit.md#decisione).

### M4.3 — Modelli residenti e adattamento a runtime

- [x] Spegnere l’osservatore se il modello non usa lo streaming degli esperti o se tutte le proiezioni risiedono sul device. Verificare anche la riattivazione dopo reclaim.
- [x] Apprendere il costo delle righe ordinarie aggiuntive, ricalibrare i trasferimenti con i contatori osservati e semplificare il modello di accettazione condizionata.
- [x] Eseguire i confronti con Mamba GPU alle due quote, verificare gli inventari a 128K e 256K, ripetere una frontiera dopo reclaim e conservare output, traffico e tempi per fase.
- [x] Perimetro di qualifica confermato. La prova end-to-end con tutti i pesi residenti è esclusa su richiesta. Il controllo della residenza rimane coperto dalle sonde di catalogo e reclaim. La decisione corrente riguarda lo streaming. [Perimetro](mamba-ssd-fit1-qualification.md#perimetro-aggiornato).

[Rapporto e misure della qualifica](mamba-ssd-hardware-adaptive.md).

### M4.4 — Qualifica del candidato Q4FIT1

[Protocollo, risultati e decisione](mamba-ssd-fit1-qualification.md). Il riferimento è il profilo che aveva completato il precedente test pulito in 59,46 s. La verifica adattiva resta attiva con Mamba. La baseline è Qwen ordinario.

- [x] Verificare su prompt inediti e task reale in ordine diretto e inverso con tracing spento. Controllare cold start, tempi per fase, tool call, file finale e quote effettive.
- [x] Ripetuti entrambi gli ordini a quota ridotta e l’inventario lungo a 128K con controllo A. Collezionate latenza del worker e del server, prefill, decode e tool call a freddo.
- [x] Riproduzione di 48 token con mismatch deliberato, reclaim e ripristino alla stessa frontiera. Decisioni osservate a larghezze 0/1/2. ID e logits coincidono con A.
- [x] Esito della candidatura e condizioni di utilizzo registrate. [Rapporto](mamba-ssd-fit1-qualification.md) · [Dati brevi](mamba-ssd-fit1-http.csv) · [128K](mamba-ssd-fit1-long.json).

- [x] Verifica del limite HTTP. Con un token residuo il server Qwen4 usa il forward ordinario senza rigenerare NextN. Firma identica nei nove casi, cicli MTP 32 → 23.
- [x] Fallback dopo tre salti sfavorevoli valutato e scartato. Nelle due prove con quota automatica riduce H2D di decode ma aumenta il tempo medio. Le misure a quota ridotta hanno zero interventi.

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

- [x] Confronto sui confini +1, +8, +9 e successivi. Il dettaglio a un token migliora la recall@4 sui miss di circa 0,11 punti al passo singolo e di meno di 0,07 punti su due token. Il controllo mantiene otto token per blocco. [Analisi per scadenza](mamba-ssd-plan-experiments-20261227.md#risoluzione-a-un-token-e-a-blocchi-da-otto).
- [x] Calibrazione della presenza e confronto a cardinalità otto. Effetto sui miss e sulla recall misurato offline. [Valutazione](mamba-ssd-live-qualification.md#calibrazione-della-presenza-oltre-la-recall).
- [x] Confrontati gruppi uniformi da otto e gruppi 1/2/4/8 su due ordini freddi, su codice, prosa e modifica tramite tool. Stesse firme. I gruppi fini aumentano tempo del worker e byte con un piccolo risparmio di latenza applicativa. Mantengo il controllo da otto. [Risultati](mamba-ssd-checklist-close.md#risoluzione-del-punteggio-temporale).
- [x] Ablation offline delle fasce +1–8 / +9–32 / +33–64 / +65–120 e confronto di cadenza. Nessun vantaggio ampio dai singoli intervalli rimossi. [Replay](mamba-ssd-plan-experiments-20261227.md#ablation-delle-fasce-e-cadenza).
- [x] Verificata l’efficienza sulle configurazioni provate. Lo stride 8 minimizza il tempo totale nel confronto 2/4/8/16/32. Nel prefill il controllo dipende da chunk e disponibilità del tier, con 0/1/4 slot e confronto separato con le teste. Le tabelle riportano il miglior risultato osservato per il carico. [Cadenza](mamba-ssd-hardware-adaptive.md#adattamento-della-cadenza) · [Granularità e attese](mamba-ssd-checklist-close.md#risoluzione-del-punteggio-temporale).

## M6 — Mamba SSD per il prefill con i token del prompt già noti

- [x] Confrontati storia delle route, ID con embedding appresi, SSD-L e embedding Qwen4 Q8_0 congelati con proiezione lineare. [Training, screening e append](mamba-ssd-live-qualification.md).
- [x] Verificare che gli ID corrispondano al tokenizer e che le righe dequantizzate coincidano con il lookup scalare di riferimento. Conservare hash di modello, tokenizer e proiezione.
- [x] La testa carica le sole righe dei token noti. Misurati lookup CPU, proiezione e aggregazione in CUDA Graph, VRAM, primo chunk a storia vuota e append. La cache delle righe risparmia dequantizzazioni e perde tempo nel pooling rispetto al lookup vettoriale. [Misura GPU](mamba-ssd-plan-experiments-20261227.md#profilo-isolato-di-mamba-ssd-l-su-gpu) · [Cache delle righe](mamba-ssd-plan-experiments-20261227.md#riuso-delle-righe-di-embedding-tra-finestre-di-prefill).
- [x] Valutati gli embedding Qwen congelati, la storia delle route e l’ultima feature NextN separatamente. Condizionare la testa +1024 anche con i primi quattro layer perde recall a entrambe le quote sui documenti riservati. Archivio la miscela per il costo e per la perdita sul riferimento più forte. [Ablation](mamba-ssd-checklist-close.md#routing-osservato-prima-dei-layer-tardivi).
- [x] Confrontato l’invio appena il segmento è disponibile e dopo gli embedding, con entrambe le teste e due ordini. La prima previsione è pubblicata al layer 0 con entrambi i punti di invio. L’anticipo non ottiene un vantaggio ripetibile in questo carico. [Esiti](mamba-ssd-plan-experiments-20261227.md#primo-prefill-con-e-senza-staging-delle-teste).
- [x] Provate entrambe le teste su prompt iniziale freddo o con pagine residue, blocchi successivi e append con output di tool. Controllato il caso a storia vuota e il profilo senza feature MTP. [Primo prefill](mamba-ssd-plan-experiments-20261227.md#primo-prefill-con-e-senza-staging-delle-teste) · [Append](mamba-ssd-plan-experiments-20261227.md#repliche-delle-teste-sul-task-con-strumenti).
- [x] Copertura per fascia, modello di primo uso con censura, byte pronti e usati, copie inutilizzate e TTFT confrontati nei dati offline e nei tool. Il router sceglie sempre gli esperti effettivi. [Fasce](mamba-ssd-plan-experiments-20261227.md#finestra-utile-delle-teste-addestrate) · [Copie osservate](mamba-ssd-plan-experiments-20261227.md#copie-predittive-pronte-in-volo-e-poi-inutilizzate) · [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265).

## M7 — Prefill per layer e riutilizzo tra blocchi

| Dimensione chunk nello screening con MTP | Prefill, token/s | H2D esperti durante il prefill |
| --- | ---: | ---: |
| 64 | 39,47 | 127,96 GB |
| 256 | 78,58 | 60,69 GB |

Lo screening precedente usa 2.049 token di input e 64 generati con la stessa quota per le due righe. Il numero di repliche e le condizioni iniziali della page cache limitano il confronto temporale. [Sweep CUDA con Mamba](mamba-ssd-reuse.md#riutilizzo-della-lettura-del-router-e-sweep-finale-cuda) · [Sweep dei chunk nativi](checkpoint-cuda-20261210.md).

- [x] Confrontati chunk 256/512/1.024/2.048/4.096 e ring 128/256 MiB a quota esperti identica. Su 4.224 token, 4.096 riduce le copie di prefill del 29,2% con gli stessi logits. Il ring più ampio cambia i gruppi, senza un guadagno a chunk fisso. [Dati e gate](mamba-ssd-plan-experiments-20261227.md#chunk-nativi-e-capacità-del-ring). Picco complessivo e contesa a contesto lungo vanno con la prova successiva.
- [x] Prima di riordinare i kernel, stimato il peso dei miss comuni per due blocchi da 2.048 in [due tracce contigue](mamba-ssd-qualification-20261227.md#due-blocchi-da-2048-token). La cattura usa chunk 128 e la simulazione raggruppa 2.048 route per lato. Prima del prototipo misurare il costo reale di attivazioni, KV in streaming e workspace aggiuntivo.
- [x] Candidato a due grafi di chunk archiviato in questa qualifica. Il ring nativo con chunk 4.096 risparmia il 29,2% di H2D nello sweep breve con parità numerica. Nel replay della sola ritenzione al confine l'oracolo evita da 0 a 45 ricariche a tetto quattro. Non c'è evidenza sufficiente per introdurre un nuovo ordinamento inter-blocco. [Dati e decisione](mamba-ssd-fit1-qualification.md#decisioni-sui-rami-di-ricerca).
- [x] Misurato il limite della residenza tra blocchi da 2.048 con storico e oracolo a pari quota e vincoli. L’oracolo a tetto 4 evita da 0 a 45 miss del secondo blocco. Il profilo nativo a chunk più ampio resta la priorità per questo carico. [Due tracce e limiti](mamba-ssd-plan-experiments-20261227.md#limite-della-ritenzione-dopo-un-blocco-da-2048).
- [x] Valutate l’unione delle route, la prima domanda e la ritenzione dopo il chunk con la testa +512. Staging e ritenzione condividono il budget e rifiutano una seconda promozione già in staging. In produzione resta il ring nativo con chunk qualificati, guardando a KV e reclaim. [Staging](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta) · [Ritenzione live](mamba-ssd-checklist-close.md#ritenzione-al-confine-del-prefill-e-append-del-tool).
- [x] Provate ritenzione spenta e combinata con append reale. Diminuisce il volume del prefill ma nel turno tool centrale gli stessi offset ripetono 5,710 GB verso la GPU, contro 5,412 GB del controllo. Segue un append da 72 token con stesso traffico di ricarica. Mantengo l’ottimizzazione sperimentale. [Dati e condizioni iniziali](mamba-ssd-checklist-close.md#ritenzione-al-confine-del-prefill-e-append-del-tool).
- [x] Nodo di qualifica dei contesti lunghi. Gli inventari con chunk 4.096 e profilo Q4FIT2 completano a freddo 128K e 256K con firme uguali ai riferimenti. Registrati tempi, H2D e picco VRAM. Gate Q8_0 separato. Per attribuire un effetto al solo chunk a 256K occorre un controllo contemporaneo con chunk 2.048. [Dati e limiti](mamba-ssd-hardware-adaptive.md#contesti-lunghi-e-pagine-fredde).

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

- [x] Confronto offline oltre +120 completato su 24 frontiere riservate. Persistenza, decadimento e ritorno allo storico sono meno efficaci della +1024 sui miss dei candidati nella coda. La misura delle attese evitate a parità di budget resta distinta. [Risultati](mamba-ssd-hardware-adaptive.md#persistenza-oltre-120).
- [x] Catturate route di due inventari veri multi-step a shard freddi, 6.767 righe a 128K e 13.199 a 256K. Conservati per documento intero, sessione e append come coorte di valutazione fuori dal fit. La famiglia di task coincide con quella di alcune fixture brevi precedenti. [Cattura, fasi e manifest](mamba-ssd-checklist-close.md#validazione-a-128k-e-256k).
- [x] Addestrate e integrate le teste di presenza fino a +512 e +1024 con embedding Qwen4 congelati e proiezioni lineari addestrabili. Checkpoint e loader allineati tra i rami. [Training e integrazione](mamba-ssd-followup.md).
- [x] Proiezione condivisa e separata confrontate a tre seed. Parametri 497.840 e 399.536 per le due teste. Mantengo i checkpoint separati nei confronti live. [Ablation](mamba-ssd-plan-experiments-20261227.md#proiezione-condivisa-o-separata).
- [x] Addestrata e valutata offline la testa per tempo al primo uso con censura a destra. Scartata per log-loss peggiore delle teste di presenza a quota di dati uguale. [Risultati](mamba-ssd-plan-experiments-20261227.md#testa-censurata-per-il-prossimo-utilizzo).
- [x] Confrontate le due teste sui primi 512 token e +1024 contro coda +512 nelle tre fasce successive. Recall a 32/64/90, miss a due quote e copie inutilizzate a quattro slot per layer. [Risultati](mamba-ssd-plan-experiments-20261227.md#finestra-utile-delle-teste-addestrate).
- [x] Tempi di servizio isolati misurati per letture a freddo, page cache e RAM, più H2D con sette profondità di coda. Replay di prossimo uso tarato e verificato in due ipotesi di sovrapposizione. La promozione richiede ancora l'attesa osservata dal vivo per singola copia. [Contatori e replay](mamba-ssd-hardware-adaptive.md#trasferimenti-e-prossimo-uso).
- [x] Primo prefill con storia vuota, blocchi successivi e append misurati. Gli ID futuri sono presi dal prompt già ricevuto. Le route future entrano negli obiettivi e nelle metriche delle partizioni per documento. [Provenienza e misure dei due usi](mamba-ssd-plan-experiments-20261227.md#finestra-utile-delle-teste-addestrate) · [Primo prefill](mamba-ssd-plan-experiments-20261227.md#primo-prefill-con-e-senza-staging-delle-teste).
- [x] Trace e checkpoint coordinati fra i rami. Loader congelato, lookup e confronto numerico qualificati su documenti di test. Le opzioni sono sperimentali nei profili. [Qualifica delle teste](mamba-ssd-live-qualification.md).
- [x] Confrontate offline le finestre 120, 160, 192, 256, 384, 512, 640, 768 e 1.024. [Tutte le fasce e due quote](mamba-ssd-plan-experiments-20261227.md#finestra-utile-delle-teste-addestrate).
- [x] Le finestre delle teste sono state collegate agli offset, al primo uso e alla prontezza del lotto. Distinte letture SSD→RAM, upload RAM o page cache→VRAM e soltanto advice. Registrati tempi con e senza sonda. [Copie fisiche e attese](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta).
- [x] Uso un orizzonte SSD-L fino a +120 per la ritenzione e tengo le teste +512/+1024 in prova sul prefill con token noti. Più stage aggiunge copie e attesa senza un guadagno osservabile nella latenza senza sonda. La lettura SSD conserva budget e priorità della domanda. [Curve offline](mamba-ssd-hardware-adaptive.md#persistenza-oltre-120) · [Misure per tier](mamba-ssd-checklist-close.md#copie-fisiche-e-attesa-esposta).

## M9 — Esecuzione di Mamba GPU, sovrapposizione e kernel

Nel benchmark testuale il worker riporta dieci esecuzioni per 43,7 ms complessivi di previsione su 320 token generati, pari a 0,137 ms per token come tempo predittivo ammortizzato. Le previsioni diventano disponibili ai layer 1–2. Il profilo di CUDA, IPC e contesa serve a ricavare il costo sul percorso critico. [Runtime e memoria del worker](mamba-ssd-reuse.md#avvio-del-worker-e-memoria-device).

- [x] Tracciati nello stesso clock host frontiera, invio, attività del worker CUDA, risposta, pubblicazione e primo uso. Tutti i 48 invii della replica sono stati allineati. Gli eventi del copy stream e del consumatore misurano le attese del ring, con VRAM campionata in parallelo. [Timeline e metriche](mamba-ssd-checklist-close.md#timeline-comune-a-server-e-worker).
- [x] Misurate le pubblicazioni attorno a embedding, prefill e primo decode. L’avvio prima degli embedding e quello dopo raggiungono il layer 0 nella prima finestra. Con il task reale, lo storico prefill e Mamba decode perde rispetto a Mamba su entrambe le fasi. [Timeline](mamba-ssd-plan-experiments-20261227.md#pubblicazione-negli-esperimenti-ck-già-eseguiti) · [Due ordini del primo prefill](mamba-ssd-plan-experiments-20261227.md#primo-prefill-con-e-senza-staging-delle-teste).
- [x] Cadenze 2, 4, 8, 16, 32 e automatica provate su codice, prosa e task multistep. Il percorso automatico anticipa dopo una perdita di sovrapposizione tra route confermate, con reset al prompt e al rewind. I profili conservano gli stessi output. Il minimo globale per fase richiede ulteriori repliche. [Cadenza](mamba-ssd-hardware-adaptive.md#adattamento-della-cadenza).
- [x] Profilati preparazione, H2D, grafo CUDA, D2H e IPC per SSD-L, +512 e +1024. Parità con il percorso del worker. Registrati 442 MiB di uso incrementale nel caso a tre grafi e il tempo di avvio a freddo del worker durante la qualifica. [Profilo CUDA](mamba-ssd-plan-experiments-20261227.md#profilo-isolato-di-mamba-ssd-l-su-gpu) · [Avvio reale](mamba-ssd-fit1-qualification.md#risultato-breve-con-quota-automatica).
- [x] Il costo isolato del socket è 0,182 ms in decode e 0,101–0,113 ms in prefill. Il grafo CUDA dura 1,86–2,35 ms. Concentro questa iterazione su quando il risultato viene pubblicato e su quali copie anticipa. [Profilo e motivazione](mamba-ssd-plan-experiments-20261227.md#profilo-isolato-di-mamba-ssd-l-su-gpu).
- [x] Confrontate le cadenze 2/4/8/16/32 e automatica su testo e strumenti, due ordini 8 contro 1/2/4/8 sulla granularità, e chunk nativi nel prefill breve e lungo con costo e VRAM registrati. Il passo 8 e il lancio per chunk restano i riferimenti. Questo usa il minimo osservato fra le configurazioni testate per ciascun carico. [Cadenza](mamba-ssd-hardware-adaptive.md#adattamento-della-cadenza) · [Confronti puliti e copie](mamba-ssd-checklist-close.md#risoluzione-del-punteggio-temporale).

## M10 — Qualifica e chiusura

- [x] Qualificare checkpoint +512 e +1024 nel prefill CLI e nel workflow inventario. Verificati output, side effect e pubblicazione in tempo per gli append. La prova cold con worker fresco verifica anche l’identità dell’embedding e l’assenza di pagine GGUF residenti prima del server.
- [x] Eseguire i quattro contratti memoria CPU, test reuse-gap e gate CUDA indipendente Qwen4 Q8_0. Le frontiere CLI dei tre bracci e dell’invio dopo embedding sono bit per bit uguali.
- [x] Completare il primo appaiamento A/B/C 128K alla quota automatica e confrontare H2D, decode tool e task cold/warm.
- [x] Completare A/B/C a 128K con 10.390 MiB e B/C a 256K in automatico. Verificare gli stessi esiti nel task a freddo e a caldo. [Risultati e limiti](mamba-ssd-live-qualification.md#chiusura-della-matrice-estesa).
- [x] Completate le quattro celle separate A 256K automatico, A/C 256K a quota fissa e B 128K automatico con prosa. Ogni esecuzione dura meno di 30 minuti. [Matrice fredda e limiti della replica](mamba-ssd-plan-experiments-20261227.md#matrice-a-freddo-completata).
- [x] Confronti brevi eseguiti con perimetro congelato, repliche pulite e più carichi. Contesti lunghi in celle separate per acquisire le route con limite 27 minuti. La matrice lunga conclude in 5:34 e 24:07 per cella. In queste prove non si ripete il solo MTP. [Protocollo](#confronto-operativo-da-30-minuti) · [Esiti](mamba-ssd-checklist-close.md#validazione-a-128k-e-256k).

### Controlli per la promozione di modifiche al motore

- [x] Sul candidato della matrice breve passano `test-memory-policy-contracts`, `test-memory-policy-matrix`, `test-qwen4-reclaim-plan`, `test-qwen-image-cache-budget`, `test-qwen4-reuse-gap`, i test server e il gate Qwen4 Q8_0 CUDA con caso sparse. I primi sono controlli CPU. Per gli altri backend il candidato è `NOT_VERIFIED_ON_HARDWARE`. [Compilazione e contratti](../../../.test-tmp/q4-plan-urnynefh/build-stage-profile.log) · [CUDA](../../../.test-tmp/q4-plan-urnynefh/gate.log).
- [x] Gate di residenza prima dell'apertura di Mamba e a prefill concluso. Politica per modelli tiered sulla mappa fisica e sulle proiezioni mancanti. Q4FIT2 e cadenza automatica restano in opt-in dopo la regressione sui tool. Le prove su memoria unificata restano hardware da qualificare. [Esito](mamba-ssd-hardware-adaptive.md).
- [x] Revisione, comandi, hash e misure dei test Q4FIT2 archiviati nel rapporto. Scratch dedicato, verifica spazio WSL e Windows e rimozione dei binari e oggetti intermedi. Restano dati e sorgenti delle sonde. [Chiusura](mamba-ssd-hardware-adaptive.md#riproducibilita-e-chiusura).

### Esito della prima revisione del 28 dicembre 2026

Il ciclo Q4FIT2 era completo per i profili eseguiti. Quella revisione identificava ricerche successive. I millisecondi esposti per singola vittima e le copie in volo richiedono attribuzione dai due stream nel motore. In concorrenza mancava la recall condizionata per le triplette parziali. La larghezza oltre due e il campionamento stocastico richiedono qualifica separata di snapshot e RNG. La granularità di coda e il valore degli orizzonti restavano da isolare per tier dal vivo. I risultati positivi del replay e delle sonde isolate sono registrati con la loro scala, mentre i profili con regressioni misurate restano opt-in. [Evidenza e decisioni](mamba-ssd-hardware-adaptive.md).

### Chiusura della checklist

Misurati su RTX 3090 i costi per tier e le ricariche per offset, due sessioni concorrenti, la ritenzione dopo append, la granularità e la timeline del worker GPU. Conclusi gli inventari a 128K e 256K con shard freddi e raccolti i campioni di route. La frontiera controllata preserva token e logits per le larghezze legali. Q4FIT1 resta in opt-in e i candidati senza un vantaggio ripetibile restano archiviati nello scratch. [Risultati, decisioni e verifiche](mamba-ssd-checklist-close.md).

## Registro avanzamenti e scheda per ogni prova

| Data | ID | Stato e decisione | Condizioni e revisione | Note, anomalie e passi successivi | Evidenza |
| --- | --- | --- | --- | --- | --- |
| 28 dicembre 2026 | M0–M10 | Checklist chiusa nella configurazione streaming | Base inferenza e7623137, training b21009b4, RTX 3090 Gen4 ×2 | Prefill e decode a freddo 128K/256K, replay MTP e carico concorrente completati. Nessun candidato aggiuntivo promosso. | [Rapporto e misure](mamba-ssd-checklist-close.md) |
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
