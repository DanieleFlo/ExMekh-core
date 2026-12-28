# Qwen4 MTP e Mamba con budget e tempi misurati a runtime

Base `42fa9cc863bb36fe21964cf64cb9841ff8a24e5a`. [Misure precedenti](mamba-ssd-mtp-fit.md) · [Checklist](mamba-ssd-checklist.md).

## Audit prima di modificare il dispatch

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:683–720`. Il router seleziona gli esperti per ogni riga con softmax FP32 e top-k. La previsione può governare il trasferimento e la profondità di verifica. Il dispatch degli esperti della riga effettiva non cambia.
- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/src/core/expert_cache.cpp:678,781–793` e `engine/src/core/mtp.cpp:893–897,2022`. La residenza è una proprietà dei dati collocati. La contabilità per esperto e la conferma di uno stato causale sono applicabili. La politica sealed e la verifica probabilistica di Strata hanno vincoli diversi dagli slot CUDA ExMekh e dal test greedy.
- llama.cpp/ggml `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `src/llama-model.cpp:1364–1425` e `common/speculative.cpp:396–444`. Il backend e la collocazione dei pesi distinguono accesso GPU e buffer host. Il taglio per confidenza del draft precede la verifica. La frazione di layer offloaded e una soglia p_min costante non rappresentano le singole proiezioni degli esperti nel nostro streaming.
- antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4.c:2904–2942,78135–78184`. La residenza delle matrici e lo streaming degli n-gram sono distinti. La frequenza di accettazione è un riepilogo causale. Né il peso del file né il nome del dispositivo certificano la residenza completa.
- ExMekh `ds4.c:qwen4_prepare_cuda_weights,ds4_session_sync,ds4_session_qwen4_spec_cycle_inner`, `ds4_qwen4_profile.cuh:ds4_gpu_qwen4_runtime_prepare`, `ds4_qwen4_cuda.cuh:tiered_cache,expert_layer_tracker,ds4_gpu_qwen4_prefix_cost`. Il controllo della mappa attiva e dei suoi offset usa lo stesso indice della ricerca di uno slot. `g_model_cache_full` indica anche un'allocazione fallita e non equivale a residenza completa. Una GPU con memoria unificata può eseguire sia un modello residente sia un modello in streaming.

Nel profilo precedente il costo di due passi ordinari era stimato come due volte quello della prima riga. Le distribuzioni di accesso delle due righe differiscono. I dati riservati mostrano Brier 0,2253 per la seconda accettazione contro 0,1984 con soli segnali del drafter. I byte previsti erano superiori ai byte copiati in media, con rapporto variabile per larghezza. Si prova un profilo compatibile con il precedente, addestrato sulle righe effettivamente confermate, con una correzione locale basata sulle osservazioni del runtime. Controllare le decisioni in C e Python su ingressi identici e ripetere il gate indipendente Q8_0.

## Implementazione e verifiche

L’apertura dell’osservatore ora richiede la mappa CUDA tierizzata del modello attivo e almeno una proiezione degli esperti fuori dagli slot del device. Il controllo usa il catalogo effettivo di gate, up e down degli strati attivi e l’indice delle proiezioni residenti. Il confronto del numero degli slot evita la scansione degli offset quando il modello è chiaramente parziale. Il runtime rivaluta la residenza al sync e a prefill concluso. Il reclaim può riabilitare l’ammissione al sync successivo. Il worker esterno viene invocato solo se l’osservatore è attivo. I percorsi Metal e ROCm rimangono fuori dal dispatch CUDA. Il test CPU sul codice di riconoscimento copre mappa non tierizzata, catalogo totalmente residente, rimozione di una proiezione con numero di slot invariato e mappa errata. La prova full-model su memoria unificata è `NOT_VERIFIED_ON_HARDWARE`.

Il nuovo profilo `Q4FIT2` usa le stesse tracce allineate del primo. Le logistiche usano probabilità, margine, vincolo del campionatore e storico di accettazione. I punteggi degli esperti entrano nella stima dei tempi. I costi target A₁ e A₂ sono addestrati sui passi ordinari effettivamente corrispondenti alle proposte accettate. Tra gli ingressi ci sono le proiezioni mancanti incrementali, con unione stimata fra righe. Per estendere il prefisso il guadagno previsto per la riga successiva è il prodotto della probabilità di accettare il prefisso e del tempo ordinario evitabile proprio in quella riga. Si arresta al primo passo sfavorevole. Il margine di calibrazione è 0% in questo campione. Sulle 56 decisioni riservate sono stimate 37/5/14 scelte a larghezza 0/1/2 e osservati 722,80 ms di risparmio cumulato sui tratti abbinati. È un replay su tratti anche sovrapposti, con 33 decisioni localmente più lente.

Per i cicli completati, si aggiornano a media esponenziale separata per larghezza e tipo di richiesta il rapporto fra byte previsti e copiati, il rapporto per le letture di file e il residuo in millisecondi. L’influenza aumenta con il numero delle osservazioni. I rapporti di riferimento sono appresi sulla raccolta, mentre i rapporti attivi dipendono dalla sessione e dai miss reali. I concorrenti GPU, il link, la disponibilità in RAM e la cache del file entrano indirettamente attraverso il residuo misurato e i byte osservati. Non vengono sommate durate di copie che possono sovrapporsi. Il profilo precedente Q4FIT1 viene ancora letto. L’opzione `fit` con il profilo nuovo misura e aggiorna, mentre `tail` resta utilizzabile per il passaggio a Qwen per il resto di una risposta.

| Stima in validazione | Q4FIT1 | Q4FIT2 |
| --- | ---: | ---: |
| Brier prima accettazione, 108 esempi | 0,1242 | 0,1234 |
| Brier seconda accettazione, 49 esempi | 0,2253 | 0,1984 |
| MAE riga ordinaria obbligatoria | 23,67 ms | 23,67 ms |
| MAE prima riga aggiuntiva, 80 esempi | — | 21,89 ms |
| MAE seconda riga aggiuntiva, 34 esempi | — | 23,34 ms |

Tutti i 1.150 casi danno la stessa decisione iniziale in C e Python. Controlli CPU del kernel decisionale, contratti della memoria, reclaim e budget Qwen Image passati. Gate indipendente Q8_0 CLI con tokenizzazione, greedy, storage e prefill sparse passato. La verifica `spec run` si ferma durante la raccolta generale per pacchetti mancanti nell’interprete configurato. La riprova che rendeva disponibili i pacchetti dell’agente ha mostrato che quell’ambiente usa Python 3.13 mentre GroundControl usa Python 3.12. I log separano questa verifica dai test del componente.

## Prove HTTP a contesto breve

RTX 3090 PCIe Gen4 ×2, cache esperti stable e quota di prova 10.390 o 6.927 MiB, RAM automatica. A usa Qwen ordinario. Q4FIT1 e Q4FIT2 usano entrambi Mamba SSD-L su GPU e passo 8. Ordine diretto alla quota maggiore e inverso alla minore. È una prova di sensibilità alla capacità, su un solo dispositivo. Ogni esecuzione elabora 608 token di prompt e 303 di decode. Tutte le sei firme coincidono, compresa la modifica reale del file di configurazione. Il worker rimane avviato tra i profili. Le pagine dei GGUF vengono controllate prima dell’avvio del server. Il totale somma avvio server, richieste testuali e task, senza includere la preparazione del worker. T/s di codice e prosa dal client dopo il primo token. I tool sono misurati nei turni che emettono chiamate.

| VRAM esperti MiB | Profilo | TTFT s | Codice t/s | Prosa t/s | Tool t/s | Task s | Prefill s | Decode s | Totale s | H2D decode GB | MAE stimato ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10.390 | A | 5,98 | 7,19 | 11,36 | 13,27 | 25,14 | 26,83 | 30,19 | 59,16 | 41,73 | — |
| 10.390 | Q4FIT1 | 5,99 | 8,10 | 11,45 | 13,11 | 25,48 | 27,11 | 28,73 | 57,98 | 42,87 | 41,90 |
| 10.390 | Q4FIT2 | 5,88 | 8,36 | 11,29 | 12,72 | 25,66 | 26,86 | 28,71 | 57,71 | 43,46 | 27,98 |
| 6.927 | A | 5,81 | 6,16 | 8,15 | 8,71 | 31,41 | 28,67 | 40,11 | 71,01 | 72,60 | — |
| 6.927 | Q4FIT1 | 6,02 | 6,70 | 8,09 | 9,04 | 31,14 | 28,88 | 38,62 | 69,64 | 72,62 | 37,61 |
| 6.927 | Q4FIT2 | 5,76 | 6,94 | 8,52 | 8,54 | 31,79 | 28,68 | 38,15 | 68,88 | 73,79 | 28,26 |

Q4FIT2 chiude il decode 1,48 e 1,96 s prima di A, rispettivamente −4,90% e −4,89%. I miglioramenti rispetto a Q4FIT1 sono 0,02 e 0,47 s. Nelle chiamate agli strumenti Q4FIT2 è più lento di A e Q4FIT1 in entrambe le configurazioni. Il task di modifica nel suo insieme impiega 0,52 e 0,38 s in più di A. Il profilo resta sperimentale. Le percentuali globali non giustificano un passaggio automatico per ogni richiesta.

## Contesti lunghi e pagine fredde

Stesso binario del confronto breve, RTX 3090, quota esperti 10.390 MiB, Mamba SSD-L a passo 8 e chunk 4.096. Inventario su file reali con append di un lungo risultato di tool e richiesta di prosa separata. I due shard hanno zero pagine Linux residenti all’avvio. Le firme del task e del seguito coincidono con i riferimenti storici corrispondenti. L’allocazione effettiva comprende 133.120 o 264.192 celle. Il limite di 27 minuti per cella, dopo l’avvio del worker, è stato rispettato. La larghezza di verifica cambia solo dopo il prefill. Per stimare il contributo di chunk, altre differenze di configurazione o stato delle cache serve un controllo contemporaneo separato.

| Contesto | Token del prefill lungo | Task s | Prefill lungo s | Decode del tool lungo t/s | H2D totale GB | H2D decode GB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 131.072 | 307,15 | 276,81 | 7,36 | 602,45 | 49,62 |
| 256K | 262.072 | 1.385,32 | 1.354,74 | 7,30 | 1.051,34 | 45,14 |

I riferimenti d'archivio a pari contesto e quota sono conservati nel rapporto precedente. Il campionamento di residency e recall a due quote viene da quelle prove sui chunk finali. I valori sono per esperti completi sui 40 layer. RAM indica la cache esplicita, mentre la page cache è separata dai dati ancora da leggere. Questi campioni non si attribuiscono al nuovo profilo.

| Contesto | Quota | Recall@32 | Recall@64 | Recall@90 | VRAM | RAM | Page cache | File |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K | 10.390 MiB | 58,97% | 79,66% | 88,69% | 3.202 | 6.302 | 16 | 720 |
| 128K | auto | 58,97% | 79,66% | 88,69% | 4.391 | 1.649 | 3.861 | 339 |
| 256K | 10.390 MiB | 37,97% | 58,78% | 72,08% | 3.202 | 6.339 | 9 | 690 |
| 256K | auto | 37,97% | 58,78% | 72,08% | 4.038 | 1.672 | 4.051 | 479 |

[Diagnostica storica con le quote effettive](mamba-ssd-plan-experiments-20261227.md#recall-e-residenza-a-entrambe-le-quote-nelle-frontiere-http).

## Adattamento della cadenza

Il test fisso misura il passo 8 come migliore nel tempo totale e in decode su questo carico. Il passo 2 manda 144 richieste al worker contro 48 con passo 8 e usa 2,28 GB H2D in meno, ma rallenta il decode. Il costo di una predizione non è automaticamente nascosto da Qwen. Il passo 16 rallenta sia il codice sia la prosa rispetto a 8. Provo il passo 8 con riduzione a 4 solo quando cala la sovrapposizione delle route consecutive. Il controllo usa esclusivamente route confermate. La finestra corta richiede almeno quattro osservazioni e un calo di 8 punti percentuali rispetto alla media mobile, con attenuazione 1/8 e memoria del cambio per quattro token. La soglia è esplorativa.

Riesame del dispatch per questo intervento sulle stesse revisioni upstream indicate sopra. Transformers `modeling_qwen4_moe.py:718–720` calcola il top-k sulla riga. Strata `engine/src/core/mtp.cpp:2022` limita lo stato valido ai token accettati. llama.cpp `common/speculative.cpp:416–431` controlla il draft a ogni passo e antirez/ds4 usa lo storico locale di accettazione in `ds4.c:78135–78184`. La loro cadenza del drafter non è la cadenza dell’osservatore degli esperti. Nel runtime locale `qwen4_mamba_commit` dispone già delle route confermate, mentre `qwen4_mamba_decode_begin` invia solo quando la posizione avanza. Scelgo questi confini per mantenere il contrassegno della posizione delle route e l'invio asincrono. [Ablation offline precedente](mamba-ssd-plan-experiments-20261227.md#ablation-delle-fasce-e-cadenza).

## Trasferimenti e prossimo uso

La prova CUDA isolata misura il tempo fra il primo evento e il completamento della copia richiesta dal modello. Ogni tripletta pesa 3.342.336 byte. Queste durate includono la coda creata dal benchmark, con memoria pinned e due stream per le varianti con trasferimenti precedenti. Il servizio misurato a regime in un modello completo può avere sovrapposizione.

| Proiezioni già in coda | 0 | 1 | 2 | 3 | 6 | 9 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mediana ms | 1,035 | 1,382 | 1,729 | 2,076 | 3,118 | 4,160 | 5,201 |
| p95 ms | 1,063 | 1,444 | 1,787 | 2,133 | 3,182 | 4,212 | 5,273 |

Per la stessa quantità di pesi, lettura Linux a freddo 1,947 ms di mediana su 30 campioni verificati, page cache 0,301 ms su 48 campioni e copia RAM 0,121 ms su 48. Il massimo osservato a freddo è 7,692 ms. Una copia predittiva utile deve arrivare prima della domanda con margine sufficiente anche per questa variabilità. Quattro triplette già accodate aggiungono 4,166 ms alla domanda. Aumentare la priorità dello stream non rimuove quel lavoro. I contatori di runtime non forniscono ancora l’attesa controfattuale di una singola proiezione.

Ho riusato la distribuzione di primo uso sui 120 passi e tutti i 256 esperti per layer, senza tagliare il ranking a 90. Con una somma pesata secondo il tempo di servizio, il candidato costa meno in replay del punteggio corrente. Scelta dell’emivita e del margine su quattro documenti, confronto sui quattro successivi, due quote. Il caso seriale somma H2D e tempo host, quello sovrapposto ne prende il massimo. Sono due modelli del costo, con RAM e page cache effettive approssimate dai budget del simulatore.

| Costo | Slot/layer | Emivita in token | Margine | Costo sul test vs politica corrente |
| --- | ---: | ---: | ---: | ---: |
| Seriale | 53 | 64 | 0,02 | −1,16% |
| Seriale | 82 | 64 | 0,05 | −1,02% |
| Sovrapposto | 53 | 64 | 0,02 | −0,85% |
| Sovrapposto | 82 | 120 | 0,02 | −0,76% |

Mantengo la politica di sostituzione corrente per questa consegna. L’effetto di replay è piccolo e il precedente audit mostra che l’ammissione aggressiva può aggiungere copie esposte. Per chiarire il passaggio a un nuovo planner, SeqMoE combina costo e scadenza con ritenzione probabilistica e Bevy v2 rileva che i pesi rimasti fuori dalla cache possono essere proprio quelli su cui la previsione è peggiore. I risultati di Bevy riguardano richieste concorrenti. DISCO è un riferimento per la lunghezza variabile del draft, senza usare i nostri costi per tier. [SeqMoE v1](https://arxiv.org/abs/2609.12978v1) · [Bevy v2](https://arxiv.org/abs/2611.04794v2) · [DISCO](https://proceedings.mlr.press/v262/mamou24a.html).

### Persistenza oltre +120

Sulle 24 frontiere dei documenti riservati ho paragonato taglio a +120 e ritorno allo storico, decadimento con emivita di 64 o 192 token, persistenza e testa +1024. La metrica misura la quota degli accessi mancanti coperta dal massimo di quattro nuovi candidati per layer. Uno slot già residente è escluso dai candidati.

| Finestra | Quote slot/layer | Storico da +120 | Decadimento 64 | Decadimento 192 | Persistenza | Testa +1024 |
| --- | --- | --- | --- | --- | --- | --- |
| 120–256 | 53 / 82 | 7,44 / 6,87% | 7,95 / 7,70% | 7,71 / 7,65% | 7,72 / 8,40% | 9,22 / 9,92% |
| 256–512 | 53 / 82 | 6,84 / 6,10% | 6,96 / 6,27% | 7,54 / 6,94% | 8,25 / 9,06% | 9,61 / 10,04% |
| 512–768 | 53 / 82 | 6,65 / 5,48% | 6,67 / 5,48% | 6,84 / 5,69% | 7,87 / 8,46% | 9,22 / 9,55% |
| 768–1024 | 53 / 82 | 6,70 / 5,98% | 6,70 / 5,99% | 6,76 / 6,04% | 7,84 / 8,51% | 9,12 / 9,61% |

Nell’ultima fascia la testa +1024 seleziona in media 24,12 o 42,96 candidati inutilizzati su 160, contro 37,29 o 54,42 con persistenza. Sono candidati offline. I byte effettivi dipendono da quanti candidati risultano già in RAM o ancora in volo e dalla scadenza di ogni lettura. Le prove precedenti sulle teste mostrano ancora che aumentare l’orizzonte può peggiorare il prefill. [Misure precedenti](mamba-ssd-plan-experiments-20261227.md#primo-prefill-con-e-senza-staging-delle-teste).

### Ripristino della frontiera

L’estratto da 4.695 token SHA-256 `482959f2ca445261e898a806fc6fc3e6dc0be97662bcfb91c9f57dd23961c5e3` è stato elaborato dalla stessa API due volte con A e due con Q4FIT2 attiva, contando la ripresa dalla frontiera. Nel ramo adattivo la sonda ha richiesto il reclaim di 1.361.723.392 byte e ne ha liberati 1.610.612.736. Tutti i 48 token sono uguali fra i percorsi e in ognuna delle riprese. Hash dei logits immediatamente dopo il ripristino uguale al prefill iniziale e hash dei logits finali uguale fra i due bracci e i replay. Le sequenze hanno esercitato 72 decisioni k=0 e nove k=1. k=2 è verificato nei test HTTP, senza il ripristino della frontiera della sonda. Il test copre una frontiera in memoria, mentre persistente e molteplicità di sessioni hanno coperture precedenti distinte.

### Misure a passo fisso

Il caricamento del checkpoint del worker fino al socket pronto è durato 3,41 s nel rilancio. Il server impiega circa 2 s, in parte per costi comuni. L’avvio di Python, l’inizializzazione CUDA e il warmup del predittore entrano nel tempo del worker. Questa misura va aggiunta quando si parte con il worker freddo. Il campionamento GPU ha osservato un picco di almeno 21.130 MiB a 128K, con i primi minuti fuori dal campione, e 22.742 MiB a 256K con campioni da un secondo.

| Passo | Predizioni | Mediana worker ms | Codice t/s | Prosa t/s | Tool t/s | Decode s | Totale s | H2D decode GB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 144 | 5,61 | 7,40 | 11,35 | 13,06 | 29,98 | 60,16 | 41,18 |
| 4 | 80 | 5,52 | 7,47 | 11,32 | 12,86 | 30,02 | 60,11 | 42,09 |
| 8 | 48 | 5,36 | 8,36 | 11,29 | 12,72 | 28,71 | 57,71 | 43,46 |
| 16 | 30 | 5,60 | 7,12 | 10,27 | 12,10 | 32,00 | 61,66 | 44,33 |
| 32 | 20 | 5,63 | 8,16 | 10,26 | 11,58 | 30,91 | 60,73 | 44,51 |

Un giro per cadenza. La scelta dinamica della verifica e le cache possono seguire traiettorie diverse quando cambia la cadenza. Tutte le firme sono identiche. Il primo tentativo di questa scansione ha esaurito il tempo aspettando il lock occupato dalla matrice lunga. Il rilancio ha terminato tutti e quattro i profili aggiuntivi.

### Passo automatico e parità

Con lo stesso binario e a parità di budget, lo stride fisso 8 ha impiegato 31,24 s in decode e 60,96 s complessivi, con 43,16 GB H2D di decode. La cadenza automatica ha impiegato 30,11 e 59,60 s rispettivamente, con 42,15 GB. Ha prodotto 69 previsioni contro 48, con 44 intervalli di invio fra quattro e sette token. Il tempo della modifica tramite strumenti è salito da 26,09 a 26,27 s. Impronte identiche e gate completo Q8_0 ripetuto. Singolo confronto a freddo in successione. L’opzione `DS4_QWEN4_MAMBA_DECODE_STRIDE=auto` resta sperimentale.

### Controllo senza tracciamento per ciclo

Ripetizione inversa a 10.390 MiB. Tutti gli output e le firme del task coincidono. Le pagine dei due shard sono fredde secondo Linux.

| Profilo | TTFT s | Codice t/s | Prosa t/s | Tool t/s | Task s | Prefill s | Decode s | Totale s | H2D decode GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 6,01 | 6,71 | 11,28 | 13,06 | 25,41 | 27,15 | 31,32 | 60,71 | 41,73 |
| Q4FIT1 | 6,27 | 7,49 | 11,34 | 13,24 | 25,41 | 27,46 | 29,67 | 59,46 | 42,86 |
| Q4FIT2 | 6,49 | 7,43 | 10,66 | 12,04 | 26,37 | 27,72 | 31,23 | 61,24 | 43,50 |

Q4FIT2 conserva il guadagno sul codice rispetto ad A, circa +10,7%, e rallenta i tool, circa −7,8%. Il tempo totale aumenta dello 0,87% rispetto ad A e del 2,99% rispetto a Q4FIT1. Il numero di invii Mamba resta 48 per Q4FIT2 e 47 per Q4FIT1, come nel giro tracciato. Il traffico è quasi invariato fra le due esecuzioni per profilo. La prova inverte anche l'ordine dei bracci. Il delta di tempo non si può attribuire al solo logging. I dati senza tracing decidono contro la promozione generale di Q4FIT2.

## Riproducibilità e chiusura

Il codice e i dati selezionati sono versionati con questo rapporto. Lo scratch locale `.test-tmp/mtp-hw-20261229` conserva i file di build, i due comandi del gate, configurazioni, log completi, fixture per parità e replay, trace delle prove HTTP e output dei test a 128K e 256K. Il binario usato per il test breve e i contesti lunghi ha SHA-256 `c784d183a99400a02a285500b85c098c421411fea534eaa99b878328af063eb9`. Quello del confronto della cadenza ha SHA-256 `9d0ba2b51413039d83b806f15b2ef9e45d4724ce8c0b9a545bb2e8200c91ca15`. Entrambi sono stati costruiti con il precedente hunk locale che evita il lancio delle teste prive di consumatore, conservato separatamente dal commit. Il modello Q8_0, il worker SSD-L e gli shard sono quelli congelati nella fase precedente. GroundControl coverage e audit passano. I sei test del fit includono la parità C/Python per Q4FIT1 e Q4FIT2. La suite del parser MTP passa tutti e cinque i casi.

Per riaddestrare si usa `python3 -B tools/fit_qwen4_mtp_hardware.py TRAIN --calibration 4 5 --output model.fit` sul formato raccolto in M4.2. Con worker attivo, `tools/bench_qwen4_mtp_fit.py` accetta `--fit model.fit --reference-fit previous.fit` per confrontare A e i due profili Mamba. `--no-prefix-trace` disabilita le righe per ciclo. Passare i due shard e il JSON della configurazione comune nei comandi conservati. Il profilo `Q4FIT2` va indicato con `DS4_QWEN4_MTP_FIT_PATH` e `DS4_QWEN4_MTP_PREFIX=fit`. Il lettore riconosce Q4FIT1. I coefficienti Q4FIT2 hanno SHA-256 `01fc97c945b0732b45d6f14fba23e13bea8fc0bd400b4a49ddfe15bf6c7c70b4`.

[Profilo Q4FIT2](mamba-ssd-hardware-model.fit) · [Calibrazione](mamba-ssd-hardware-fit.json) · [Dati HTTP](mamba-ssd-hardware-http.csv).

La qualifica resta circoscritta a CUDA su RTX 3090 e ai budget misurati. Q4FIT2 riduce l’errore sul tempo dei cicli osservati. Il risparmio di decode nei giri tracciati si riduce a 0,09 s contro A nel giro senza trace, dove il totale peggiora. L’effetto di ritenzione al costo misurato è stato osservato nel replay. Per verificare completamente il prossimo uso e l’ammissione a deadline serve una misura accoppiata dell’attesa esposta per ogni trasferimento nel motore. La prova di ripristino attesta lo stato in memoria alla profondità osservata. Speculazione oltre due proposte, memoria unificata e hardware diverso restano da qualificare.

Il [lavoro upstream su checkpoint MTP in memoria device](https://github.com/ggml-org/llama.cpp/pull/28104) documenta il costo dei ripristini ricorrenti sulla CPU e delinea una verifica utile per altre piattaforme. Quel test riguarda Vulkan su AMD Strix Halo e una variante Qwen3.8 con sidecar differente. La misura di ripristino ExMekh usa invece la frontiera CUDA e il drafter incorporato.

Rimossi e verificati i binari e gli oggetti temporanei (401.2 MiB). Lo scratch residuo conserva 5.0 MiB di evidenze. SHA-256 del CSV 08aff16280f187bf5bb5a46f14a8f391fa4f55d379d693a878c9fa104edb7d1d.
