# Addestramento offline della verifica MTP con Mamba SSD-L

[Checklist M4.2](mamba-ssd-checklist.md) · Base `6699db838b14fe2b6923f89c9ae696d8fe7a0576` · [Misure M4.1](mamba-ssd-mtp-prefix.md)

## Audit prima di modificare la decisione

In M4.1 il controllore prudente stima 598 MB contro 270 MB per ciclo dei tool e osserva una previsione con feature MTP solo 30 volte su 128. Il suo k=0 conserva il costo del prossimo NextN. La scelta costa 0,74 ms mediani. Fissare separatamente il costo di Qwen ordinario A, della verifica con Mamba e della catena ricorsiva. Nessun braccio con il solo MTP. Il drafter incorporato è quello [già confrontato per tensore](mamba-ssd-live-qualification.md#riesame-del-drafter-ufficiale) con la revisione Qwen `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.

Ho ricontrollato questi snapshot locali per l’aggiunta della confidenza e la distinzione tra verifica e avanzamento.

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:718–720,2550`. La softmax del router in float e la testa linguistica sono due operazioni diverse. Lasciare intatti selezione degli esperti, maschere, arrotondamenti e logits target. Il forward del trunk non dà una probabilità di accettazione del NextN.
- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/src/core/mtp.cpp:631,856–867,2001`, `engine/src/core/verify.cpp:5893`. Argmax e probabilità del draft sono segnali distinti. Il commit del verificatore dipende dal prefisso accettato. Il percorso probabilistico opzionale e i pack IQ di Strata non sono equivalenti al drafter locale.
- llama.cpp/ggml `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `src/models/qwen4exp.cpp:590,652`, `common/speculative.cpp:420–423`, `ggml/src/ggml-cuda/{ggml-cuda.cu:2608,2803,argmax.cu:8–26}`, `tests/test-backend-ops.cpp:3158,6891`. Riutilizzare la fiducia del drafter come ingresso. Mantenere il tie-break dell’argmax Q8 locale, la mappa degli ID e il backend MMQ. La soglia p_min non considera i trasferimenti.
- antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4.c:78135–78184,78315`, finestra di accettazione della prima proposta. Utile come feature causale. Il costo della lettura e quello di verifica restano separati. [Ricerca locale pregressa](checkpoint-cuda-20261210.md).
- ExMekh `ds4.c:qwen4_graph_mtp_steps_inner, qwen4_restore_device_frontier, ds4_session_qwen4_spec_cycle_inner` e `ds4_qwen4_cuda.cuh:argmax`. Il ripristino della frontiera azzera i buffer transitori. Non basta per riprodurre le copie e le cache fisiche degli esperti. Per confronti indipendenti avviare processi distinti e allineare le osservazioni per documento, turno, posizione e prefisso di token già confermati. Nessuna deduzione di identità delle cache fisiche. Non addestrare sulle decisioni del test.

## Protocollo

La riduzione aggiuntiva legge soltanto i logits del primo draft dopo il suo argmax. Restituisce la probabilità softmax del vincitore e il margine dal secondo, con lo stesso trasferimento del token. Verificare su input identici con pareggi e più blocchi. Nessuna feature del secondo draft deve richiedere di lanciarlo prima della decisione. L’addestramento usa la verifica completa con Mamba e un controllo a una proposta con Mamba. La seconda etichetta è osservabile solo dopo l’accettazione della prima. Misurare i tempi di A direttamente con strumenti e testo senza draft. Limite 30 minuti per confronto. Separare raccolta, calibrazione, test HTTP e prove numeriche. Non scegliere in base ai soli token al secondo del codice.

## Esecuzione del 28 dicembre 2026

RTX 3090, driver 617.42, PCIe Gen4 ×2 osservato sotto carico, WSL Ubuntu 24.04, NVCC 12.4.131, NumPy 1.26.4. Contesto allocato di 8192, chunk di 256, modello Q8_0, argmax GPU su vocabolario completo, memoria degli esperti fissata a 10.390 MiB per replicare il caso breve M4.1 (3259 esperti completi equivalenti), RAM automatica. È una quota del banco di prova. Il dimensionamento del prodotto resta invariato. Contesto lungo e altri backend `NOT_VERIFIED_ON_HARDWARE` per questo profilo. Nessun aggiornamento ai pesi di Qwen o Mamba. Il worker resta caldo tra i processi, anche durante il controllo A in cui non riceve richieste. Ogni avvio rinnova il server e verifica la residenza delle pagine Linux dei due shard. La cache Windows, il dispositivo SSD e l'avvio del worker non sono inclusi nella definizione di freddo.

### Come viene presa la decisione

Il percorso è sperimentale, greedy, Linux CUDA. Con `DS4_QWEN4_MTP_DEPTH=0`, `DS4_QWEN4_STAGE_DEDUP=1`, Mamba GPU attiva e `DS4_QWEN4_MTP_FIT_PATH` valido, `DS4_QWEN4_MTP_PREFIX=fit` sceglie k a ogni decisione disponibile. Con `tail`, al primo k=0 passa al solo forward del target per il resto della risposta, saltando anche NextN e l'osservatore Mamba. Si riparte dopo la sincronizzazione del nuovo prompt. Le due strategie condividono gli stessi pesi e la stessa soglia. Con `fit`, k=0 mantiene NextN per poter riprovare al passo seguente. Il primo ciclo e i cicli senza previsione o confidenza valida conservano il percorso a una proposta quando possibile. Un profilo illeggibile disattiva il controllore con un avviso. Il vincolo del campionatore tool limita k a uno. Gli altri percorsi restano invariati.

- `collect0` misura un token target con aggiornamento NextN e Mamba. `collect1` verifica una proposta. `collect2` ne verifica due ove possibile. Il cronometro include decisione, ricorsione eventuale, verifica, rollback e nuovo draft. Il confronto A misura il forward ordinario con `--no-mtp` senza consultare Mamba. La latenza end-to-end del test comprende anche il lavoro esterno al ciclo.
- Il worker usa passo 8 e riceve una nuova richiesta appena è disponibile il primo stato NextN. Mantiene l'orizzonte di ritenzione SSD-L. Per la verifica si leggono le distribuzioni delle tre righe possibili e lo stato effettivo della cache. Per ogni esperto e proiezione si sommano i byte mancanti in VRAM pesati per la probabilità d'uso e per la probabilità di non averli già caricati nelle righe precedenti. Si separano i byte mancanti anche in RAM. La probabilità congiunta è approssimata da un prodotto. Una lettura richiesta al file può colpire la page cache.
- Due regressioni logistiche L2 (penalità 4, Newton fino a 40 iterazioni) stimano q₁ e q₂ condizionata alla prima accettazione. Ingressi disponibili prima della decisione sono confidenza softmax e distacco dai secondi logits del primo draft, vincolo tool, età della previsione, sovrapposizione con la rotta precedente, byte marginali H2D e file e media mobile delle accettazioni alla profondità corrispondente. Non si calcola il secondo draft per ottenere gli ingressi. I rifiuti alla prima proposta non forniscono etichette per la seconda. La traccia a larghezza uno ha precedenza quando lo stesso primo passo è osservato più volte.
- Quattro regressioni ridge (penalità 16) stimano i tempi totali in millisecondi di k=0, 1, 2 e A. Ingressi per ciascuna larghezza sono vincolo, byte cumulativi H2D e file, sovrapposizione della riga, età e confidenza. Per A si usano le feature della riga obbligatoria allineate tramite richiesta, posizione e ID di token. La durata del trasferimento non si somma una seconda volta. Tutti gli ingressi sono standardizzati solo sul training e i coefficienti esportati nelle unità del runtime. Intercette libere. Le penalità sono fissate prima del test.
- Con margine m, costi T e riferimento R = min(T_A, T₀), la prima proposta passa se q₁ > (1+m) T₁/R − 1. La seconda passa se q₂ > ((1+m) T₂/T₁ − 1)(1+q₁)/q₁. Un pareggio ferma la ricerca. Il guadagno richiesto è sul costo atteso per token confermato. Le durate previste possono sbagliare e il costo già pagato per arrivare al bivio rimane. Il passaggio `tail` sacrifica anche opportunità successive.

### Riproduzione

Scratch locale `.test-tmp/mtp-fit-20261228/`. I file `build-cuda.json`, `build-host.json`, `gate.json`, `train/setup.json` e `test-cmd.json` conservano gli argomenti esatti. Il launcher iniziale `live.py` avvia il worker GPU e produce i dati di raccolta. [Il client parametrico](../../../tools/bench_qwen4_mtp_fit.py) riproduce le richieste e il formato delle tracce con worker già in ascolto. Usare lo stesso binario per tutte le misure e la stessa configurazione comune `common.json`. Le due richieste riservate sono SQL e trasporti, indici 4 e 5. Il training comprende Python, deposito, Rust, laboratorio e inventario con chiamate di strumenti. Il test indipendente usa un merge ordinato, una mostra e la modifica verificata di un file di configurazione. Il limite è 80 token per documento della raccolta, 96 per i due documenti finali e 128 per turno dell'agente.

```bash
make test-qwen4-mtp-prefix test-qwen4-reuse-gap test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget
python3 -B tests/test_qwen4_mtp_fit.py
python3 -B tests/test_qwen4_35b_live.py --ds4 "$CLI" --model "$SHARD1" --sparse
args=(--server "$SERVER" --shard "$SHARD1" --shard "$SHARD2" --env "$ENV_JSON" --socket "$SOCKET" --pack "$PACK")
python3 -B tools/bench_qwen4_mtp_fit.py "${args[@]}" --output train
python3 -B tools/fit_qwen4_mtp_prefix.py train --calibration 4 5 --output model.fit > fit.json
python3 -B tools/bench_qwen4_mtp_fit.py "${args[@]}" --fit model.fit --output test
python3 -B tools/bench_qwen4_mtp_fit.py "${args[@]}" --fit model.fit --output reverse --reverse
```

SHA-256 del server `75700091c8bd79ab6a8b668490c99c652501feb1a83d9733b5d67b77b282d978`, CLI `71195743693cf48c739c906dd6861c947b94d5589a1a5563b1281a2b9f00d4fb`. Worktree con la precedente modifica locale di invalidazione prefill in `ds4_qwen4_mamba_observe.inc` (file compilato `f0e0ab8669345c3580f2dd1b1e6156141e384175673cdbbd702b5a4a6f556f3d`). Riferimenti archiviati dei due shard `6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04` e `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`. SSD-L congelato `0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542`, pack `d6aa9c7b8bf18dde86244e39fa03e39c7e168cdacd16230c8d3413eee0f6cb4f`, ramo di addestramento `b21009b43dcf52a0a16acd2d094d5d559b67ce68`.

### Controlli

- Il test CUDA isolato ricompila argmax e riduzione dagli stessi sorgenti, con e senza pareggio per 1, 35, 4096, 4097 e 248320 elementi. Tutti gli ID e i distacchi coincidono. Errore massimo assoluto della probabilità 1,17 × 10⁻⁷ contro il riferimento CPU double, limite 10⁻⁶.
- Sono passati i test CPU indicati, il controllo CLI sul Q8_0 indipendente con tokenizzazione, greedy prefill/decode, parità storage e il token congelato su 2856 token in modalità sparse.

### Addestramento e calibrazione

Il controllo ha misurato 584 passi. Le serie k=0, 1, 2 contengono 569, 317 e 264 decisioni con previsione valida. Tutte le 1150 corrispondono alla richiesta, posizione e ID di un passo di A. La firma dell'intera generazione (testo, conteggi, motivo di arresto, nomi e argomenti degli strumenti) coincide nelle quattro serie `d2f92301a13d39787293671651bf79c6aebecbdfd041c22a4e78aeb01d7a6444`. Il percorso k=2 ha verificato due proposte in 208 cicli, di cui 54 rifiuti alla prima, 49 alla seconda e 105 accettazioni di entrambe. I 56 cicli rimanenti avevano limite uno. Le 54 seconde proposte censurate sono escluse.

| Stima | Training | Validazione | Errore del modello | Errore con media del training |
| --- | ---: | ---: | ---: | ---: |
| Prima accettazione, Brier | 264 | 108 | 0,1242 | 0,1993 |
| Seconda condizionata, Brier | 105 | 49 | 0,2253 | 0,2127 |
| k=0 con NextN, MAE ms | 413 | 156 | 24,23 | 27,38 |
| k=1, MAE ms | 226 | 91 | 36,31 | 44,93 |
| k=2, MAE ms | 137 | 71 | 49,18 | 64,89 |
| A, MAE ms | 413 | 156 | 23,67 | 25,88 |

Ridurre offline gli ingressi della logistica a confidenza, distacco, vincolo e frequenza recente sulle stesse tracce Mamba dà Brier 0,1234 e 0,1984. Meno è meglio. In questo campione le feature sugli esperti non aggiungono evidenza utile all'accettazione. Servono a valutare il movimento dei pesi. La correlazione Pearson tra MB previsti e osservati è 0,545, 0,649 e 0,783 rispettivamente per k=0,1,2. Le medie previste sono 242,26, 468,26 e 626,53 MB contro 183,47, 334,80 e 414,28 osservati. Rimane una sovrastima sistematica. Il secondo classificatore ha poche osservazioni e non supera la frequenza media. Non promuoverlo sulla sola base della calibrazione.

L'intersezione di 56 decisioni nei due documenti riservati richiede stesso primo draft, stessi token di partenza e tutte e tre le larghezze disponibili. A parità di minimo si prende il margine maggiore. Il replay sceglie 1% con 32 salti, 20 singole e 4 doppie a 97,84 ms per token, identico a 0%. Al 2% impiega 98,36, al 5% 103,79 e dal 10% 111,93 ms. Questi tempi sono campioni isolati, con una politica diversa per ciascuna traiettoria delle cache. Non sono un risultato di velocità del server. I coefficienti sono stati congelati prima di aprire il test. Il lettore C ha respinto un profilo non finito. Il confronto C/Python sulle 1150 righe ha dato decisioni identiche e scarto massimo sugli scalari confrontati 1,14 × 10⁻¹³.

[Coefficienti Q4FIT1](mamba-ssd-mtp-model.fit) · [Griglia e metriche](mamba-ssd-mtp-fit.json) · [Configurazione comune](mamba-ssd-mtp-common.json). SHA-256 del profilo `81506cbdbaf05a2e1f6663bc540d995be126bc13558c02410d4c1231369d1f3b`. Il caricamento richiede opt-in.

### Controllo dei costi sullo stesso tratto di testo

Per ogni scelta nella calibrazione, sommare i tempi di A sulle esatte posizioni dei token confermati. Dei 32 salti, 27 perdono tempo per un saldo di −144,72 ms. Le 20 singole guadagnano complessivamente 521,84 ms ma quattro rallentano pur accettando il token. Le quattro doppie guadagnano 215,19 ms. Tempi cumulati 8023,11 contro 8615,42 ms su un insieme selezionato di tratti, alcuni sovrapposti. Il replay non riproduce la dinamica della richiesta, né la residenza fisica iniziale.

Esempio SQL, posizione 55. La logistica assegna 94,92% alla proposta corretta. Il costo previsto per una verifica è 177,40 ms contro 177,37 effettivi. Per A la regressione prevede 94,84 ms per un token. I due forward reali richiedono 61,31 e 74,22 ms, in totale 135,52 ms. Il sovracosto è 41,85 ms pur con l'accettazione corretta. Non basta correggere la probabilità del draft.

Come controllo aggiuntivo dopo il congelamento ho modellato direttamente la differenza tra A sulle posizioni confermate e il tempo di k=1 con una ridge su 226 esempi. Sui 91 passi di validazione a una proposta il primo filtro già congelato ne seleziona 43, con 37 vittorie e 6 perdite. La regressione diretta ne seleziona 41 con 33 vittorie e 8 perdite. Il saldo ipotizzando un ritorno gratuito ad A è +1041,13 ms per il filtro, +877,96 per la regressione diretta e −547,90 accettando ogni verifica. Scartata la sostituzione. Questa analisi non introduce una nuova prova GPU né modifica i pesi usati nel test.

## Prove HTTP indipendenti

Ordine diretto A, C, fit, tail e ordine inverso tail, fit, C, A. C è MTP con Mamba a una proposta fissa. Tutti gli otto avvii hanno shard freddi secondo Linux e la stessa firma di generazione `9f00109d95953686b78695d4d249c4b7aab7c2fbeec584bda05385ac5a993fad`. Ciascuno elabora 608 token di prompt e 303 di decode, inclusi 110 in tre richieste che generano chiamate di strumenti. Tutti hanno modificato correttamente il file di configurazione. Il costo di caricamento del worker separato è escluso da ogni gruppo.

Codice e prosa sono token/s del client dopo il primo token. I tool sono token di decode divisi per i secondi di decode del server nei soli turni che emettono chiamate. Il tempo del task include tutti i turni e le operazioni. Il totale somma avvio server, richieste testuali e task. Il TTFT è quello della prima richiesta dopo che il server è pronto. Gli H2D di decode includono la fase MTP. Nessun byte residuo fra totale del processo, fasi e richieste. [CSV di tutte le misurazioni](mamba-ssd-mtp-measurements.csv).

| Ordine e profilo | Avvio s | TTFT s | Codice t/s | Prosa t/s | Tool t/s | Task s | Prefill s | Decode s | Totale s | H2D decode GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 A | 2,32 | 5,97 | 6,83 | 11,00 | 12,24 | 25,98 | 27,00 | 31,92 | 61,27 | 41,73 |
| 1 C | 2,21 | 6,02 | 7,05 | 10,78 | 12,66 | 25,77 | 27,09 | 31,32 | 60,64 | 45,08 |
| 1 fit | 2,11 | 6,11 | 7,64 | 11,23 | 12,90 | 25,64 | 27,30 | 29,72 | 59,16 | 42,86 |
| 1 tail | 2,21 | 6,05 | 7,16 | 11,25 | 12,63 | 25,54 | 27,09 | 30,76 | 60,09 | 42,95 |
| 2 tail | 2,12 | 6,00 | 7,23 | 11,13 | 12,75 | 25,58 | 27,29 | 30,62 | 60,06 | 42,96 |
| 2 fit | 2,21 | 6,29 | 7,72 | 11,18 | 13,03 | 25,58 | 27,55 | 29,57 | 59,35 | 42,86 |
| 2 C | 2,31 | 6,20 | 7,21 | 10,41 | 12,58 | 25,79 | 27,35 | 31,37 | 61,06 | 45,08 |
| 2 A | 2,21 | 6,00 | 7,16 | 11,39 | 12,44 | 25,80 | 27,16 | 30,78 | 60,18 | 41,73 |
| Media A | 2,27 | 5,98 | 6,99 | 11,19 | 12,34 | 25,89 | 27,08 | 31,35 | 60,72 | 41,73 |
| Media C | 2,26 | 6,11 | 7,13 | 10,60 | 12,62 | 25,78 | 27,22 | 31,34 | 60,85 | 45,08 |
| Media fit | 2,16 | 6,20 | 7,68 | 11,21 | 12,96 | 25,61 | 27,42 | 29,64 | 59,25 | 42,86 |
| Media tail | 2,17 | 6,02 | 7,19 | 11,19 | 12,69 | 25,56 | 27,19 | 30,69 | 60,07 | 42,96 |

### Decisione

Tenere `fit` come candidato esplicito, senza cambiare il default. Nei due giri riduce il tempo di decode sia rispetto ad A sia rispetto a C. Sulla media delle durate, 303 token divisi per 29,645 secondi danno 10,22 t/s contro 9,67 di A (+5,75% in throughput, −5,43% in tempo). Il totale scende del 2,42%. I due documenti e l'unico task non sono sufficienti a stabilire un vantaggio generale. Il guadagno medio sul codice è +9,85%, sugli strumenti +5,05%. La prosa è pressoché invariata (+0,12% e segno discordante fra i giri). La latenza del task scende dell'1,07%. Il prefill impiega l'1,26% in più e il TTFT sale del 3,65%. Il costo di avvio del worker resta da includere per stimare un avvio completamente freddo.

Il traffico H2D di decode scende del 4,93% rispetto a C ma rimane sopra A del 2,71%. La differenza fra risparmio di tempo e risparmio di byte è verificabile sui contatori. A parità di token confermati, C trasferisce 45,08 GB, fit 42,86 GB e A 41,73 GB. Non c'è evidenza di una riduzione dei byte rispetto ad A. Anche la modifica alla cadenza degli invii e il diverso formato del worker con le distribuzioni per riga contribuiscono al confronto fra il profilo completo e C.

| Ingresso | k=0 | k=1 | k=2 | Soglia mediana q₁ | Soglia mediana q₂ quando valutata | MAE ciclo ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Codice | 18 | 40 | 32 | 0,752 | 0,836 | 82,91 |
| Prosa | 90 | 52 | 2 | 0,839 | 0,815 | 22,87 |
| Tool | 28 | 94 | 0 | 0,933 | non applicabile | 41,59 |
| Complessivo | 136 | 186 | 34 | 0,860 | 0,828 | 44,46 |

Le soglie sono dinamiche. Il margine di calibrazione dell'1% è distinto dal valore di probabilità necessario. Mediana del tempo di scelta 0,781 ms. Il tempo mediano del worker nei due giri è circa 5,55 ms per predizione, in parte sovrapposto alla GPU. Non va aggiunto per intero a ogni scelta. Nei due giri `tail` smette di produrre decisioni al primo k=0 in ciascuna delle cinque risposte con proposte e riparte al prompt successivo. Lo stop anticipato evita lavoro ma perde occasioni di verifica redditizia. Il tempo medio di decode resta di 30,69 s.

Prima di promuovere il profilo servono più sessioni indipendenti e contesti diversi. La priorità è ridurre l'errore del tempo controfattuale sui token confermati e della seconda proposta. Per la prossima iterazione conviene distinguere costo di A per la prima riga, costo della riga successiva se accettata e costo di riattivare NextN. Per confrontare la sola politica di arresto servirà inoltre una profondità fissa con la stessa strumentazione del profilo appreso. Non estrapolare a 128K, 256K o PCIe ×16.

### Evidenza conservata

`tests/qwen4_mtp_confidence_gpu.py --nvcc /usr/local/cuda/bin/nvcc` eseguito con Python ha riprodotto il log isolato. I cinque test del fit includono un confronto C/Python su altre 256 decisioni riproducibili. Anche i cinque test del parser M4.1 sono passati. Nello scratch si conservano log, firme, CSV, profili, sorgenti di verifica e confronti `paired-spans.json`, `direct.json`, `choices.json`, `parity.json` e `aggregate.json`. Rimossi e verificati i binari di prova e gli oggetti intermedi (182.2 MiB). Lo scratch residuo di 1.3 MiB conserva le evidenze. SHA-256 del CSV b82a085a6ccf873fcba18205886443a7b43f70223b89f002c91d818f0bbd18d6.
