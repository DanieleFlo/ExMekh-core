> **Aggiornamento del 15 dicembre** · La ricerca in corso e la ripresa seguono il [piano breve](PIANO_BREVE.md) con ingresso `pipeline_breve.py`. Le sezioni originali su Optuna e i vecchi comandi sono conservati per riferimento storico.

# MTP120 · Protocollo ufficiale per gli esperti di Qwen4 Q8_0

[Metodo e riproducibilità](METODO120.md) · [Notebook operativo](Routing120.ipynb) · [Raccolta e stato](Scala5M.ipynb) · [Configurazione](routing120/plan.json) · [Test CPU](test/test_routing120.py)

Un turno indica una posizione nella risposta. Solo la rete che classifica gli esperti viene addestrata. Qwen4 e MTP rimangono congelati. I 40 strati hanno 256 candidati ciascuno e otto esperti veri per posizione. Il metodo restituisce una distribuzione softmax per strato e turno, con target uniforme sui veri otto. Il costo di caricamento effettivo richiede una misura separata nel motore.

## Avvio e ripresa

La raccolta Q8 ha raggiunto 5M di origini a +40. La pipeline chiama `scala5m.py grid` e `scala5m.py full` sotto un solo lock. L'ingresso ufficiale carica [routing120/run.py](routing120/run.py) da disco al momento della chiamata. Il vecchio protocollo di training a 40 turni rimane accessibile esplicitamente come `scala5m.legacy40`. Non avviare separatamente i due sottoprocessi durante una raccolta.

In Ubuntu-24.04, dalla cartella mtp_training, dopo un'interruzione si può usare l'azione **riprendi** del notebook o il coordinatore seguente.

```bash
source /home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/activate
python -u pipeline5m.py >> /home/daniele/ds4/.test-tmp/mtp5m-20261213/pipeline.log 2>&1
```

- Dati e stato in `/home/daniele/ds4/.test-tmp/mtp5m-20261213`. Il manifest esclude i blocchi pendenti. Il segnale della GPU è gestito esclusivamente dal coordinatore alla fine di tutti i training e test.
- Checkpoint, classifiche, CSV e grafici in `/mnt/d/ExMekh-MTP5M/risultati120`. Il volume C che contiene il disco WSL aveva meno di 9 GiB fisicamente liberi durante la preparazione. Il codice controlla il montaggio e lo spazio di D prima della partenza. I dati sono prelevati dalla raccolta esistente e la cache host è limitata dinamicamente. La lettura ripetuta dei blocchi non in cache su D può incidere molto sui tempi.
- Lo stato della singola prova consiste in `run.json`, `metrics.json`, `best.pt` e `last.pt`. Il checkpoint più recente conserva ottimizzatore, scheduler, epoca, configurazione, storico, seed successivo e generatori Torch. L'ordine e le maschere vengono ricostruiti per epoca da seed deterministici. La ripresa avviene dall'ultima epoca intera. Il confronto dell'identità impedisce riprese accidentali con dati o impostazioni differenti.
- L'ambiente di preparazione usa Python 3.13, Torch 2.14.1+cu130 e Optuna 4.9.0. Il training CUDA usa autocast BF16 se supportato, AdamW, clipping e accumulo con microbatch adattivo. Le dimensioni effettive e i tempi si trovano nei risultati. L'ordine delle riduzioni parallele può produrre minime differenze numeriche fra esecuzioni.

## Fasi

| Fase | Dati Q8, sequenze intere | Durata | Criterio |
|---|---|---|---|
| 1 | Circa 200.000 origini | 30 fino a 10, 15 fino a 20, 6 fino a 60 | 690 epoche complessive, nessuna interruzione per plateau |
| 2A | Circa 1M origini | 8 prove Optuna da massimo 20 epoche per configurazione, conferma al batch finale con due seed | Pruning mediano dopo 6 epoche e 3 prove di riferimento |
| 2B | Stesse origini di 2A | 12 prove Optuna da massimo 40 epoche per configurazione, conferma al batch selezionato con due seed | Quattro controlli completi, poi pruning mediano dalla sedicesima epoca |
| 3 | 4M train, 500k validazione, 500k test | 3 architetture distinte da zero per 200 epoche ciascuna | Miglior checkpoint individuale su validazione, nessun early stopping |

Nella prima fase le promozioni conservano l'ultimo stato e il calendario a 60 epoche. Si seleziona il massimo dall'inizio della prova. Un pareggio conserva il checkpoint precedente. La seconda fase prova learning rate, scheduler, dropout, batch, weight decay, clipping, pesi del router e dimensione del blocco ricorsivo. La famiglia vincente è scelta sulla media dei due seed. Se eccezionalmente i sei promossi coprono solo due famiglie, si aggiunge alla ricerca la prima famiglia diversa nella graduatoria a 20 epoche e si registra `reserve.json`. I tre finalisti mantengono il batch confermato e ripartono da zero con un calendario su 200 epoche.

Per le promozioni si usa la media non pesata di 18 valori di Recall. Si combinano K 8, 16, 32 con le fasce 1–4, 5–19, 20–30, 31–40, 41–80, 81–120. Si valuta ogni epoca un pannello fisso di 4.096 origini, con un orizzonte per fascia e rotazione deterministica tra origini. Per i tre best si ricalcola la validazione completa e si congela la classifica prima del test. I sottoinsiemi sono stratificati per split originale, dominio e lunghezza. La colonna del test rimane chiusa durante la ricerca.

## Controllo della selezione

1. **Separazione**. Ogni risposta completa rimane in una sola partizione. ID e hash normalizzati del prompt e della risposta devono essere disgiunti tra partizioni. Anche a cache calda il caricatore rifiuta shard di un'altra partizione. Pesi di frequenza e profilo del classico provengono dal training di ciascuna fase. Gli split 80/10/10 si riferiscono alle posizioni, le finestre della stessa risposta sono correlate.
2. **Somiglianza**. A 5M il controllo automatico verifica anche gli SHA-256 dei file di origine. In `audit.json` conta coppie con Jaccard ≥ 0,80 tra insiemi di gruppi di cinque parole dopo NFKC e casefold. Esamina separatamente prompt e risposte originali, prima dei troncamenti. I testi sotto cinque parole sono conteggiati a parte. Il filtro lessicale può mancare parafrasi e testi senza spazi. La sensibilità esclude dal confronto le risposte di validazione simili al training, e dal test quelle simili al training o alla validazione. Non modifica gli split né la graduatoria.
3. **Checkpoint**. Il pannello distribuisce le origini in proporzione alla lunghezza di ogni risposta con arrotondamento sistematico e un punto casuale per intervallo. Seed, posizioni e orizzonti restano identici tra reti e microbatch nella stessa fase. Il pannello è una stima per epoca. La graduatoria confronta solo i tre checkpoint selezionati su tutta la validazione. A pari punteggio prevalgono meno parametri e poi il nome. L'uso ripetuto della validazione può favorire la configurazione selezionata.
4. **Batch**. In fase 2A Optuna mantiene lo spazio di ricerca concordato. Una volta scelti gli iperparametri di ciascuna configurazione, entrambi i seed vengono verificati con batch 1.024. Se la prova migliore aveva già questo batch si riusa il primo seed, altrimenti serve una conferma aggiuntiva da 20 epoche. Si usa la media delle due conferme per scegliere le famiglie. Non equivale a riottimizzare tutti i parametri a 1.024.
5. **Decisione**. Prima di leggere i target di test, `final/decision.json` fissa il vincitore e gli hash della graduatoria e del checkpoint. La graduatoria registra anche gli hash delle validazioni. Si rifiutano modifiche alla ripresa. `final/test-report.json` conserva lo stesso ordine. Il confronto primario è vincitore contro classico, quello con il secondo è secondario. Le altre curve sono descrittive. Il test non seleziona il modello né l'epoca.
6. **Incertezza**. Per ogni differenza si estraggono con reinserimento 2.000 campioni di risposte intere, accoppiati tra metodi. In ogni campione si ricalcola il composito originale sui denominatori validi per orizzonte. I percentili 2,5 e 97,5 stimano l'intervallo condizionato ai pesi fissati. La stima su validazione è esplorativa. Il test descrive l'incertezza sulle risposte, senza coprire la variabilità tra addestramenti. Se l'intervallo attraversa zero, il vantaggio è incerto. Un effetto che scompare rimuovendo casi simili richiede ulteriore verifica.
7. **Uso reale**. La validazione standard presuppone che sia già disponibile il genitore del primo passo MTP. Per anticipare quel momento usare la sonda senza ciclo corrente. Prima di adottare una rete nel motore verificare su nuove risposte generate da Qwen, latenza p95, budget per strato, trasferimenti evitati e throughput. Un guadagno offline di Recall non dimostra uno speedup.

Riferimenti metodologici · [Cawley e Talbot sulla selezione](https://jmlr.org/papers/v11/cawley10a.html) · [Lee et al. sulla deduplicazione](https://arxiv.org/abs/2107.06499) · [Bootstrap per gruppi](https://journal.r-project.org/articles/RJ-2023-015/).

## Architetture e informazioni disponibili

| Famiglia | S · M · L in milioni di parametri | Uscita |
|---|---|---|
| Linear Sum | 1,53 · 4,36 · 13,95 | Diretta |
| GRU | 1,24 · 4,50 · 12,24 | Ricorsiva |
| Transformer + GRU | 1,31 · 5,03 · 14,35 | Ricorsiva |
| Transformer diretto | 1,21 · 4,63 · 12,77 | Diretta |
| Mamba-2 SSD | 1,26 · 4,58 · 12,42 | Ricorsiva |
| Transformer assiale | 1,27 · 4,90 · 13,82 | Diretta |
| TCN causale | 1,20 · 4,63 · 12,76 | Diretta |
| GRU + attenzione | 1,30 · 4,76 · 13,29 | Ricorsiva |
| Mamba-2 SSD + attenzione | 1,33 · 4,85 · 13,47 | Ricorsiva |
| Transformer encoder-decoder | 1,42 · 5,45 · 11,78 | Diretta, query indipendenti |

Conteggi misurati da PyTorch. Linear Sum aumenta le proiezioni per compensare l'assenza di uno stack temporale. L'encoder-decoder L usa due strati temporali. Le varianti Mamba-2 implementano in PyTorch la forma semiseparabile densa su sequenze corte, ispirata a [Dao e Gu](https://arxiv.org/abs/2405.21060), senza richiedere estensioni CUDA esterne.

- Proiezione condivisa dei quattro vettori MTP da 2.048 componenti. Profondità appresa, prefisso casuale di 2–4 limitato da EOS, memoria da 0 a 50 cicli precedenti più il corrente quando disponibile. Il primo hidden del ciclo t include il genitore già scelto x[t+1]. La prova prima del genitore rimuove tutto il ciclo t.
- Embedding appreso per coppia strato-esperto, riusato dal decoder. Lo storico copre fino a 200 posizioni precedenti più la corrente. Si campionano anche casi senza alcun routing osservato. Le 200 posizioni sono compresse in 25 gruppi di 8 più la posizione corrente separata. Il Transformer usa RoPE su questa coordinata esterna. Il ramo di frequenza e recenza continua a vedere gli eventi singoli.
- Il decoder ricorsivo riutilizza la distribuzione predetta alla fine di ogni blocco come embedding atteso. Nessuna etichetta futura è fornita alla rete. In allenamento si campionano quattro orizzonti per origine con curriculum 8, 32, 64 e 120 e una probabilità del 25% per gruppo di 256 origini con limite 120 anche all'inizio. La valutazione finale usa tutti gli orizzonti validi. L'ultima parte di ogni risposta ha meno target a lunga distanza.
- La previsione di utilizzo nella finestra deriva dalla somma delle distribuzioni per turno. Non viene allenata una seconda rete generativa. Il grafico window verifica un insieme fisso di K esperti per tutta la finestra. Si considerano solo le origini con l'intera finestra disponibile.

## Grafici e confronti

Il [classico ufficiale](CLASSICO120.md) usa un doppio decadimento con emivite di 4 e 64 turni e un profilo di frequenza calcolato sul solo training dello split. Ha lo stesso storico visibile della rete nelle prove di cold start. LFU128 è riportato a parte come controllo storico a finestra fissa. Ogni grafico comparativo include la curva o la linea del classico. La legenda riporta architettura, taglia, parametri, blocco o modalità diretta, numero di esempi Q8, epoca migliore ed epoche svolte, batch, LR massimo, scheduler, dropout e seed. Le prove Optuna riportano anche ID, decadimento e clipping.

- `screen/grafici`, `search` e `final/grafici/epoche` includono curve di Recall@8/16/32 e Recall@32/64/90 per epoca, fascia +20…30, fascia +81…120 e confronti per parametri, durata ed epoca del best. Massimo quattro reti per pagina. I CSV comprendono anche loss di training e learning rate.
- `final/grafici/val` e `final/grafici/test` includono tutti i turni, origini comuni con +120, strati, domini, cold start, finestre, fasce, guadagno in punti percentuali e K fino a 120. Le sonde sulla validazione isolano profondità, storico, cicli precedenti e disponibilità del genitore.
- La latenza confronta il calcolo offline dei punteggi e Top 32, 64 e 90 a batch 1, con input sul dispositivo. La latenza del classico include la ricostruzione del punteggio a doppio decadimento e la selezione degli esperti. Il profilo di training è già in memoria. Non sono misure di token/s, trasferimenti o tempi del motore completo.
- Le tavole con suffisso `-top32-64-90.png` affiancano i tre budget per epoca, sulle valutazioni complete e nelle sonde. I CSV riportano anche Recall@64 e @90 di rete e classico. I due nuovi indicatori sono diagnostici e non entrano nella selezione. I tempi p50 e p95 vengono misurati separatamente per ciascun K.
- [Archivio Q8 a 40 turni](grafici/routing120/archivio/recall.png) su 351.817 origini di validazione. Questi risultati sono separati dal protocollo a 120 turni.

## Loss per tutte le reti

Dopo ogni epoca, ogni esecuzione aggiorna `grafici/loss.png`, `loss.csv` e `metrics.json` nella propria cartella. Vale per tutte le configurazioni iniziali, le promozioni, ogni prova Optuna anche interrotta, le conferme dei seed e le tre reti finali. Le promozioni proseguono la stessa curva. I confronti a gruppi di quattro si trovano in `loss-*.png` accanto ai grafici di Recall. Nei due notebook la sezione **Loss per rete** mostra le curve più recenti di ogni fase e permette di sfogliarle tutte.

- `loss` misura l'entropia incrociata di training sui quattro orizzonti campionati per origine, con curriculum, mascheramento e dropout attivi.
- `loss_val` usa il modello in valutazione sullo stesso pannello fisso della Recall. Ogni coppia origine-orizzonte valida contribuisce con 40 strati e otto esperti di peso uniforme. Gli orizzonti indisponibili sono esclusi da numeratore e denominatore. Le diverse condizioni di campionamento possono far scendere la validazione sotto il training.
- `classic_loss_val` usa gli stessi target e le stesse maschere di validazione. I punteggi positivi del doppio decadimento con prior vengono divisi per la somma sui 256 esperti dello strato. È un riferimento probabilistico ricavato dalla graduatoria del classico. Non viene allenato né calibrato sul pannello.
- L'unità è il nat. Valori più bassi sono migliori. Il minimo di `loss_val` viene evidenziato separatamente dal checkpoint scelto per Recall. Il test resta chiuso durante tutte le epoche. Le curve storiche senza loss di validazione rimangono invariate.

## Verifiche

```bash
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s test -v
```

Il test di integrazione usa dati sintetici con tutte le fasi ridotte e una directory temporanea. La verifica di ripresa esatta è a thread singolo. Il benchmark hardware del nuovo protocollo sarà disponibile dopo l'estrazione. Per misurare hit in tempo utile e token/s nel motore serviranno un replay con budget di memoria e una prova online dedicata.


## Estensione del 15 dicembre 2026

Il coordinatore avvia `grid` per screening e ricerca A. Solo dopo il suo completamento, `full` esegue B, confronta le conferme e allena i tre finalisti. I risultati A restano in `search`, quelli B in `search_b`. Il manifest `dual.json` collega la seconda ricerca all'esperimento originario, con gli hash bloccati in [search_b.lock.json](routing120/search_b.lock.json).

Il [piano B](routing120/search_b.json) parte da quattro confronti a parità di calendario, seed e regolarizzazione. Combina LR 0,0003 e 0,00003 con batch 1.024 e 2.048. Altre quattro prove coprono i LR rimanenti e includono batch 512. Optuna può scegliere liberamente le ultime quattro. Lo spazio comprende dropout 0,1 / 0,2 / 0,3 e weight decay 0,001 / 0,01 / 0,02 / 0,05. Le conferme B riutilizzano la prova migliore e ripetono lo stesso batch sul secondo seed.

Per ogni coppia architettura e taglia si sceglie la media più alta tra A e B sui seed 35 e 137. Un pareggio conserva A. Tra le taglie prevale la media più alta, poi il minor numero di parametri e infine il nome. Si promuovono tre famiglie distinte. `comparison/comparison.csv` include anche le medie dei migliori punteggi nelle prime 20 epoche, i delta in punti percentuali e il classico. `comparison/grafici` affianca loss, loss_val e Recall. Nelle legende le prove B hanno prefisso `B-`. `comparison/selected.json` fissa la scelta prima della fase 3.
