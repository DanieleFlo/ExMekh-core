# Qualifica di Q4FIT1 come profilo predefinito per Mamba SSD-L

Base `e0631fc7c70b5610c2f364a931e1451970f2098c`. [Checklist](mamba-ssd-checklist.md) · [Rapporto dei profili](mamba-ssd-hardware-adaptive.md). Il riferimento di candidatura è Q4FIT1 con Mamba SSD-L su GPU e verifica adattiva. Ha terminato il precedente giro senza trace in 59,46 s. I suoi coefficienti sono quelli di M4.2, SHA-256 `81506cbdbaf05a2e1f6663bc540d995be126bc13558c02410d4c1231369d1f3b`. La prova del riferimento più veloce della risposta è stata interrotta su richiesta e le sue modifiche sono state rimosse prima di costruire il binario di qualifica.

## Prove previste

- Prompt inediti per codice e prosa. Ticket su un worker di scheduling con modifica del timeout da 45 a 30 s, letture da file e controllo indipendente del file finale. Eseguire i bracci Qwen ordinario, MTP con Mamba a una proposta e Q4FIT1, in ordine diretto e inverso con quota automatica. Aggiungere una coppia A/Q4FIT1 con 6.927 MiB per controllare la sensibilità a una cache più stretta. In ogni processo verificare le pagine Linux dei GGUF e conservare la firma del testo e delle chiamate degli strumenti.
- Eseguire a 128K lo stesso inventario lungo e la stessa richiesta di prosa per A e Q4FIT1, chunk 4.096 e 10.390 MiB di cache esperti. Conservare tempi del prefill e delle chiamate agli strumenti, byte, cold start e parità. Scadenza di 27 minuti per la coppia lunga, separata dalla prova breve. Il 256K con Q4FIT2 e i conteggi di recall e residenza a due quote sono già archiviati come evidenza distinta.
- Ripetere il gate indipendente Q8_0. Una promozione generale richiede gli stessi risultati, un vantaggio ripetuto e la verifica delle fasi che si muovono in direzioni diverse. Registrare anche la durata di apertura del worker quando parte da zero, dato che un servizio già pronto ha una latenza di avvio diversa. Le due quote sulla stessa GPU non qualificano una piattaforma a memoria unificata.

## Perimetro aggiornato

La prova end-to-end con tutti i pesi residenti è fuori dalla qualifica corrente, su indicazione dell’utente. Il test di controllo del catalogo CUDA continua a coprire residenza completa, proiezione mancante dopo reclaim e mappa errata. La candidatura a default viene decisa sulle prove in streaming.

## Ultima feature NextN a parità di route

Il replay usa 40 frontiere da due coorti locali `trace-00002.m5` e `trace-00011.m5`, cinque documenti per coorte. Confronta soltanto route, le stesse route con le feature precedenti e l’aggiunta dell’ultima feature confermata. Carica lo stesso pack SSD-L e calcola le distribuzioni sugli stessi input. Il valore assoluto dell’errore è la differenza tra accessi mancanti attesi e osservati per token sul catalogo simulato, con 53 oppure 82 esperti residenti per layer. La recall@64 è sui riferimenti effettivi. Le frontiere sono consecutive nei documenti, quindi il confronto è appaiato e descrittivo. La provenienza è quella delle tracce archiviate. Questo replay isola il segnale, mentre il test HTTP misura il tempo.

| Passi | Slot per layer | Errore, sole route | Errore, feature precedenti | Errore, ultima feature inclusa | Recall@64, prima → dopo |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 53 | 14,36 | 13,95 | 13,92 | 91,96 → 92,58% |
| 1 | 82 | 10,25 | 9,75 | 10,02 | 91,96 → 92,58% |
| 8 | 53 | 19,06 | 18,67 | 18,10 | 89,33 → 89,97% |
| 8 | 82 | 13,60 | 13,33 | 12,94 | 89,33 → 89,97% |

L’ultima feature aiuta il ranking e in tre condizioni su quattro riduce l’errore sui miss. Il vantaggio sugli otto ingressi non giustifica aggiungere un’attesa alla verifica. L’invio rimane asincrono. [Invii e tempi CUDA già misurati](mamba-ssd-hardware-adaptive.md#misure-a-passo-fisso).

## Decisioni sui rami di ricerca

- **Esecuzione congiunta di due chunk nel layer.** Il replay disponibile delimita il beneficio della sola ritenzione al confine. Al massimo 45 ricariche evitate al tetto quattro e quota 82 in un documento, zero in entrambe le quote dell’altro. Il chunk nativo da 4.096 risparmia il 29,2% di H2D sullo sweep breve e conserva i logits. È il candidato reale scelto per l’inventario. Resta distinto dall’ordinamento sperimentale tra due grafi di chunk. [Replay e sweep compatibile](mamba-ssd-plan-experiments-20261227.md#chunk-nativi-e-capacità-del-ring).
- **Precaricamento per tier e scadenza.** La prova isolata recente quantifica 1,035 ms senza coda e 5,201 ms con quattro triplette davanti alla domanda. Sul replay tarato con i costi per tier il beneficio della ritenzione pesata è tra 0,76% e 1,16%. Tengo quest’ultimo candidato nel ramo di ricerca. Per attribuire un guadagno end-to-end serve identificare byte nuovi, ricariche delle vittime e millisecondi di attesa esposta per copia. Il massimo di un replay e il delta di servizio isolato non attribuiscono quella latenza nel motore. [Dati e limiti](mamba-ssd-hardware-adaptive.md#trasferimenti-e-prossimo-uso).
- **Coda +512 e +1024.** Le teste sono addestrate con embedding Qwen congelato e proiezioni apprese. La recall sui miss delle finestre oltre +120 migliora rispetto al tail, mentre i profili dal vivo precedenti non mostrano un vantaggio ripetuto in prefill. Mantengo separate le condizioni di ricerca sul prossimo uso e la decisione sulla verifica MTP. [Risultati offline e live](mamba-ssd-hardware-adaptive.md#persistenza-oltre-120) · [Confronti live delle teste](mamba-ssd-live-qualification.md#prime-prove-cuda-delle-due-teste).
- **Espansione della catena.** Il callback degli strumenti ammette al massimo una proposta e il profilo verificato al massimo due. Le proposte più profonde restano ricerca separata, con il vincolo degli snapshot causali e della parità del rollback.

## Risultato breve con quota automatica

Sulla RTX 3090 PCIe Gen4 ×2, con 8.192 celle e prefill a 256, il ticket inedito ha prodotto le stesse chiamate, gli stessi argomenti e lo stesso file finale. I due ordini senza log per ciclo hanno la stessa firma `f2b85740c3259ba22d864ff6ac173d1652800bdd1de451bb01049cc76b5a7b9a`. In ogni esecuzione la cache Linux di entrambi gli shard risulta fredda. Il worker esiste anche durante la misura di A, per mantenere confrontabile la pressione di memoria. La colonna con worker aggiunge il tempo di avvio del worker misurato una volta per ordine ai totali dei due profili Mamba. La loro latenza con worker già disponibile è nella colonna Totale.

| Profilo, media di due ordini | Codice t/s | Prosa t/s | Tool t/s | Task s | Prefill s | Decode s | Totale s | Con avvio worker s | H2D decode GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen ordinario | 14,24 | 13,98 | 20,45 | 19,56 | 25,25 | 19,33 | 46,93 | 46,93 | 15,37 |
| MTP con Mamba, una proposta fissa | 13,62 | 13,07 | 20,27 | 20,33 | 26,00 | 20,19 | 48,53 | 50,93 | 18,52 |
| Q4FIT1 con Mamba | 13,39 | 13,24 | 19,56 | 20,42 | 26,12 | 20,46 | 49,01 | 51,42 | 18,39 |

Q4FIT1 costa il 4,44% in più di tempo totale, il 5,81% in più di tempo di decode e circa il 19,7% in più di H2D di decode rispetto ad A. Anche il task completo rallenta in entrambi gli ordini. La differenza fra Q4FIT1 e MTP fisso è di 0,49 secondi sulla media dei totali, con segno diverso nei due ordini. Il budget automatico osservato tiene circa 18,02 GB di esperti in VRAM in A e circa 17,70 GB in Q4FIT1. I profili MTP hanno 41 layer nella contabilità di placement, inclusa NextN, contro 40 in A. Le due differenze contribuiscono al confronto dell’intero percorso. I log senza tracing non consentono di attribuire ogni byte alla decisione sulla profondità.



## Quota ridotta

A 6.927 MiB il test mette più pressione sul trasferimento degli esperti. Stesso binario e stesso output. La durata del worker ammonta a circa due secondi e viene aggiunta separatamente se parte insieme al servizio.

| Ordine e profilo | Codice t/s | Prosa t/s | Tool t/s | Task s | Prefill s | Decode s | Totale s | Con worker s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 A | 5,77 | 8,91 | 8,62 | 32,03 | 28,74 | 40,66 | 71,55 | 71,55 |
| 1 fit | 6,10 | 9,37 | 8,83 | 32,24 | 29,20 | 38,94 | 70,50 | 72,70 |
| 2 A | 5,94 | 9,01 | 8,89 | 31,43 | 28,59 | 39,61 | 70,53 | 70,53 |
| 2 fit | 5,99 | 9,19 | 8,73 | 31,85 | 28,78 | 39,55 | 71,28 | 73,69 |
| Media A | 5,86 | 8,96 | 8,75 | 31,73 | 28,66 | 40,14 | 71,04 | 71,04 |
| Media fit | 6,04 | 9,28 | 8,78 | 32,04 | 28,99 | 39,25 | 70,89 | 73,19 |


## Inventario freddo a 128K

L’inventario elabora 131.072 nuovi token nel turno più lungo, con chunk da 4.096 e 10.390 MiB di budget esperti. Entrambi i bracci salvano il JSON di inventario atteso e restituiscono la prosa finale con la stessa firma. Il tempo del task include il prefill del risultato reale dei tool. H2D di decode comprende la verifica MTP. I contatori per fase e richiesta coincidono con il totale del processo. È un singolo ordine; il confronto non stima la variabilità a 128K.

| Profilo | Avvio server s | Primo output incluso avvio s | Inventario s | Prefill lungo s | Tool lungo t/s | Prosa t/s | H2D totale GB | H2D decode GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 2,43 | 22,30 | 320,54 | 287,78 | 6,79 | 8,96 | 616,83 | 49,21 |
| fit | 2,81 | 23,74 | 315,64 | 282,18 | 7,04 | 9,38 | 604,58 | 50,28 |

Le dieci esecuzioni brevi, inclusi i due ordini a quota ridotta, hanno la stessa firma. A 6.927 MiB il decode di Q4FIT1 è in media più breve di 0,89 s, ma il totale cambia solo di −0,15 s con worker già in esecuzione. Il task con gli strumenti impiega in media 0,31 s in più. Nel secondo giro la differenza di decode è 0,06 s. A quota automatica Q4FIT1 accetta 78 dei primi draft in 81 cicli in ciascun giro. Nel profilo fisso sono 132 in 165 cicli. La selezione migliora il tasso di accettazione pur lasciando più H2D di decode di Qwen ordinario.

A 128K Q4FIT1 riduce il tempo dell’inventario dell’1,53% e il prefill lungo dell’1,95%. Il throughput del turno con tool aumenta del 3,63%. I byte totali calano dell’1,99%, mentre quelli di decode crescono del 2,19%. L’avvio misurato del worker è stato di 3,00 s. La coppia conclude in 682,12 s. La firma identica è `76ea42c7740aa69eb4b15da14e228113c6de8d769af2795d71ab0d4f60dc6596`.

### Ripristino e mismatch del padre

Il confronto sulla frontiera da 4.695 token forza un ID diverso da quello atteso al decimo passo, con spazio per verificare proposte. Il motore adattivo conferma solo quel token e i due bracci proseguono con le stesse scelte. La sonda richiede 2.241.454.080 byte al reclaim e ne libera 2.415.919.104. I logits del prefill, del restore e dell’ultima frontiera sono bit per bit uguali, così come i 48 token prima e dopo il ripristino. Le righe di diagnostica di Q4FIT1 registrano 58 decisioni a zero proposte, sei a una e undici a due. Il gate indipendente CLI passa per tokenizzazione, prefill, decode, storage e sparse.

[Misure HTTP](mamba-ssd-fit1-http.csv) · [Dati 128K](mamba-ssd-fit1-long.json).

## Fallback dopo più decisioni sfavorevoli

Audit prima della modifica. In Q4FIT1 `qwen4_prefix_prepare` può scegliere zero proposte e `ds4_session_qwen4_spec_cycle_inner` continua a far avanzare NextN. Il costo è necessario per rientrare nella verifica nello stesso turno, perché il suo stato ha una cache causale propria. Quando la soglia per provare la prima proposta raggiunge 1, anche con accettazione certa il profilo non prevede un vantaggio. Tre decisioni consecutive con quella proprietà motivano un test che termina NextN fino al prossimo prompt. Una decisione utile, un salto per sola incertezza della probabilità o una decisione indisponibile interrompono la serie. Non si introduce il riferimento al passo più veloce.

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:718–720`, conferma che il trunk sceglie le proprie route per ogni riga. L'intervento riguarda il drafter.
- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/src/core/mtp.cpp:2022`, mantiene solo la parte confermata dello stato. Riutilizzo il percorso locale `target_tail` che evita di ripartire attraverso un buco nella cache NextN.
- llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `common/speculative.cpp:416–431`, usa una soglia di uscita prima di avanzare il drafter. I costi di trasferimento nella nostra soglia sono diversi. antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4.c:63482,63669`, usa lo storico recente per ridurre la profondità. La nostra finestra considera il costo anche a confidenza massima.
- ExMekh `e0631fc7`, `ds4.c:qwen4_prefix_prepare,ds4_session_qwen4_spec_cycle_inner,ds4_session_sync`. Il percorso `tail` era più lento del profilo adattivo sul precedente carico quando interveniva al primo salto, 30,69 contro 29,65 s. La nuova ipotesi limita lo stop ai casi in cui il profilo valuta ripetutamente sfavorevole perfino un draft che passerebbe la verifica. Il contatore non cambia i costi appresi. Validare il contatore isolato, i reset, il gate Q8_0 e la parità del task.

### Esito del fallback economico
Nei due ordini con quota automatica la variante termina il drafter due volte per processo. I byte medi di decode scendono da 18,38 a 18,21 GB, il decode sale da 22,57 a 23,53 s e il totale da 52,04 a 53,60 s. A quota ridotta il contatore è zero e i byte differiscono di una sola proiezione da 1.114.112 byte. La differenza a parete in quella coppia è quindi un controllo della variabilità, senza intervento attivo. Le otto generazioni coincidono con Qwen. Il fallback economico è scartato e il codice sperimentale è rimosso. [Dati e contatori](mamba-ssd-fit1-fallback.csv).

## Ultimo token consentito dalla richiesta

Audit prima della correzione nel server, con base `e0631fc7`. In `ds4_server.c` il ramo Qwen4 batch richiede già almeno due token residui. Nella gestione seriale, per testo e callback JSON, un solo token residuo può ancora entrare nel ciclo MTP. `ds4_session_eval_speculative_argmax_impl` e la variante vincolata limitano l'output, ma il ciclo a una riga rigenera poi NextN per il token successivo. Quel token non può essere emesso nella richiesta. La correzione si applica al punto in cui il server conosce il limite effettivo della risposta e conserva il ramo ordinario per lo stesso token già campionato.

Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `modeling_qwen4_moe.py:718–720`, descrive il routing indipendente dalla scelta di preparare un draft. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/src/core/mtp.cpp:2022`, mantiene lo stato fino al prefisso confermato. llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `common/speculative.cpp:416–431`, separa profondità e verifica. antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12` separa la capacità di output del ciclo dal numero di draft. Mantengo l’ABI delle funzioni di sessione e verifico il confine HTTP su risposte a 1, 2, 3 e 8 token e sulle richieste con strumenti. I tempi delle fasi MTP sono solo diagnostici.

### Verifica della correzione

Le nove richieste HTTP hanno la stessa firma per testo, argomenti degli strumenti, uso dei token e motivo di arresto. Anche il ragionamento eventualmente presente coincide. I casi includono limiti di 1, 2, 3 e 8 token e una continuazione al turno successivo. Il test usa JSON senza streaming perché una chiamata troncata può non emettere argomenti completi in SSE. Il conteggio elimina un ciclo MTP per risposta nella sonda.

| Caso | Cicli MTP prima | Cicli MTP dopo | Tempo draft prima | Tempo draft dopo |
| --- | ---: | ---: | ---: | ---: |
| plain-1 | 1 | 0 | 12,71 ms | 0,00 ms |
| tools-1 | 1 | 0 | 7,92 ms | 0,00 ms |
| Totale dei nove casi | 32 | 23 | 240,99 ms | 194,72 ms |

I millisecondi delle fasi dipendono dallo stato della cache. Il conteggio è la verifica della correzione. Il gate indipendente CLI Q8_0 finale passa su tokenizzazione, greedy prefill/decode, storage e prefill sparse. [Dati delle sonde](mamba-ssd-fit1-last-token.json).

## Decisione di qualifica

Q4FIT1 rimane selezionabile esplicitamente. Sul nuovo task con quota automatica la regressione è ripetibile, a quota ridotta il vantaggio totale è vicino alla variabilità e il singolo inventario lungo migliora. La prova end-to-end con tutti i pesi residenti è esclusa su richiesta. Il fallback economico viene scartato dai risultati. L'intervento mantenuto evita la generazione di un draft privo di consumatore al limite HTTP.

Le prove già concluse e le ipotesi scartate sono registrate nella checklist. Restano aperte le attività di ricerca sul costo esposto per singola copia, sulle sessioni concorrenti e sulla portabilità dei risultati delle politiche di ammissione. Si conservano i risultati offline distinti dai tempi del motore.

## Riproduzione

Revisione base `e0631fc7c70b5610c2f364a931e1451970f2098c`. Lo scratch `.test-tmp/mtp-qualify-fit1-20261228/` conserva build, comandi, dati grezzi, firme e codice delle sonde. Il binario comune della qualifica ha SHA-256 `623cc40d9b15fdecdd5cbc454b39c63b3700d693834316f0731114e757925743`. Il server corretto ha SHA-256 `9d45aa4f3c1bf786c356ae44bc2472ba2933551faff89415da02b00c6e6774c8`. Entrambi sono stati costruiti con la precedente modifica locale di invalidazione prefill conservata separatamente dal commit. Coefficienti, shard e worker SSD-L sono quelli congelati in M4.2. Audit e coverage GroundControl passano. La suite generale `spec run` si ferma durante la raccolta per pacchetti Python mancanti nell’interprete configurato.

Rimossi i binari e gli oggetti temporanei del confronto (476.0 MiB). Lo scratch conserva 2.3 MiB di evidenze, senza file superiori a 10 MiB.

Impronte SHA-256 dei riepiloghi

- [mamba-ssd-fit1-fallback.csv](mamba-ssd-fit1-fallback.csv) `2458bed3adc5784c04798ae904a44d48862e0e740d6f9b2b6d3d6cd75e3060d7`
- [mamba-ssd-fit1-http.csv](mamba-ssd-fit1-http.csv) `c261fa1ad16129843313da24997b580956a09dfbfc1752cdd7147bdd5bf0b69a`
- [mamba-ssd-fit1-last-token.json](mamba-ssd-fit1-last-token.json) `0d0d010f5dd5b03a8cfc87505c8e8b964f44fe8492b9de0c98d58f8a0e543d72`
- [mamba-ssd-fit1-long.json](mamba-ssd-fit1-long.json) `c05ae7527566dad0641045d2470ed1990a4eaff703416bd7df212a65bbbb8c03`

Anche i test interattivi del server, la matrice statica di sampling, i test MTP e la sonda della frontiera del server passano. La fixture predefinita della sonda è assente nel worktree. Il rerun con il Qwen4 Q8_0 locale verifica ripristino bit per bit, rollback del nome di un tool su tutti i 248.320 logits e scarto di un nome incompleto preservando KV e logits. Comando e log sono archiviati nello scratch.
