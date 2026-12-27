# Verifica dei rallentamenti di Qwen4-35B Q8_0 su CUDA

26 dicembre 2026 · Verifica finale del 27 dicembre · [Piano](mamba-ssd-checklist.md) · [Misure per processo](../../../.test-tmp/q4-perf-audit-6t1kgab0/results.csv) · [Controlli sui log](../../../.test-tmp/q4-perf-audit-6t1kgab0/verified.csv)

**Il costo maggiore riproducibile nel task breve è il prefill che riparte da zero dopo la scrittura del file.** Succede anche su `main`. Il recupero del prefisso toglie in media 20,01 secondi all’inventario. Durante la generazione con MTP due righe di verifica possono inoltre copiare la stessa proiezione. Separare i due effetti è importante per giudicare Mamba.

| Domanda | Risultato sul task breve |
| --- | --- |
| Il ramo è più lento quando MTP e Mamba sono spenti? | Con le statistiche aggiuntive, +0,93% in due coppie. Senza statistiche, una prova a +0,21% rispetto alla media di `main`. Possibile scarto piccolo, causa incerta. |
| Mamba causa l’aumento del traffico di generazione? | A parità di recupero del prefisso, A → B passa da 77,81 a 83,29 GB. B → C scende a 82,21 GB. Il costo aggiuntivo compare già con il solo MTP. |
| Cosa fa guadagnare tempo? | Il recupero del prefisso riduce il task del 28,4% in media. Con il prefisso già recuperato il tempo medio passa da 50,38 s in B a 50,34 s in C. Il vantaggio di Mamba sul task resta incerto. |
| Cosa impedisce di trasferire velocemente i pesi? | PCIe 4.0 ×2 osservato sotto carico. Le copie da memoria host bloccata misurano 3,31–3,34 GB/s mediani. Non è stato misurato un collegamento più largo. |

## Risultati delle 18 esecuzioni

RTX 3090 da 24 GiB, driver 617.42, CUDA 12.4, WSL. Server nuovo e singolo client locale per ogni prova. Il worker GPU è già pronto e rimane inattivo nei controlli senza Mamba. `mincore` rileva zero pagine dei due shard Linux prima di ciascun avvio. Rimangono fuori dalla definizione di freddo il caricamento del worker e le cache Windows, del disco e del firmware.

Contesto allocato di 8.192 token, prompt fino a 1.191 e chunk da 256 confermato dal server. Profilo di laboratorio fisso di 6.927 MiB per gli esperti, RAM automatica, politica stable. La VRAM riservata agli esperti è di 7.262.896.128 byte. Il collocamento iniziale comprende 2.160 esperti completi su 40 layer in A, 2.173 su 41 in C. I risultati a 128K e 256K con quote diverse restano [separati](mamba-ssd-traffic-review.md). In quelle prove il recupero del prefisso era già attivo.

Ogni inventario comprende due letture, una scrittura e la conferma DONE. Poi il client chiede una nota in prosa. In tutte le esecuzioni coincidono testo, chiamate e argomenti JSON, motivi di arresto, conteggi per risposta e contenuto del file, con ALDER 50, BIRCH 42 e totale 92. L’inventario emette 48 + 55 + 1 token, la prosa 128 prima del limite. Le firme escludono gli ID transitori delle chiamate. È una verifica funzionale su un task, senza un nuovo confronto bit per bit dei logits.

A usa Qwen senza MTP. R aggiunge Mamba sulle sole route. B usa MTP a profondità 2. C usa MTP e Mamba SSD-L su GPU, con aggiornamento ogni 32 token di decode. `keep` abilita il recupero del prefisso, `dedup` aggiunge il riuso dei puntatori temporanei degli esperti. `clean` indica A sul ramo senza le statistiche delle ricariche. Le prove sono in ordine di esecuzione. La compilazione di `main` a bassa priorità ha parzialmente coinciso con il primo gruppo. Il secondo gruppo ripete C in ordine inverso a compilazione conclusa.

**Tempi in secondi, velocità in token/s, GB decimali.** Avvio misura la disponibilità HTTP. Primo output parte dall’avvio e include il tempo fino al primo contenuto o agli argomenti visibili del tool. L’inventario esclude sia avvio sia prosa. Tool misura i 55 token della scrittura sul tempo server dopo il prefill. La prosa usa i 127 token dopo il primo contenuto visibile al client. Totale somma avvio, task e richiesta di prosa. H2D riguarda i pesi degli esperti di tutto il processo. Gen include decode e MTP, comprese le proposte scartate. Il trattino indica un contatore assente.

| Prova | Avvio | Primo output | Inventario | Tool | Prosa | Totale | Gen GB | H2D GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 2,12 | 25,32 | 70,22 | 6,26 | 6,53 | 95,61 | 82,43 | 245,00 |
| C keep | 2,11 | 26,29 | 51,29 | 6,23 | 6,61 | 76,60 | 82,21 | 183,49 |
| C keep dedup | 2,21 | 25,60 | 50,25 | 6,45 | 6,91 | 74,82 | 78,34 | 179,61 |
| A keep | 2,22 | 25,73 | 50,38 | 6,42 | 6,68 | 75,48 | 77,81 | 179,15 |
| R keep | 2,21 | 25,30 | 49,73 | 6,41 | 6,85 | 74,36 | 77,04 | 177,82 |
| B keep | 2,31 | 25,38 | 50,49 | 6,07 | 6,67 | 75,82 | 83,29 | 185,08 |
| C keep dedup | 2,12 | 25,52 | 49,87 | 6,65 | 6,94 | 74,20 | 78,34 | 179,61 |
| C keep | 2,01 | 24,41 | 49,38 | 6,28 | 6,65 | 74,37 | 82,21 | 183,49 |
| C | 2,11 | 25,73 | 70,47 | 6,26 | 6,69 | 95,35 | 82,43 | 245,00 |
| A main | 2,02 | 25,92 | 69,87 | 6,69 | 7,00 | 93,83 | — | 239,44 |
| A branch | 2,31 | 26,62 | 70,65 | 6,56 | 6,84 | 95,34 | 77,74 | 239,44 |
| A branch | 2,01 | 26,63 | 71,12 | 6,40 | 6,82 | 95,60 | 77,74 | 239,44 |
| A main | 2,01 | 26,38 | 70,59 | 6,51 | 6,85 | 94,96 | — | 239,44 |
| B keep dedup | 2,42 | 27,88 | 52,24 | 6,56 | 6,90 | 77,02 | 79,20 | 180,99 |
| B keep | 2,21 | 24,90 | 50,27 | 6,08 | 6,51 | 76,02 | 83,29 | 185,08 |
| R keep | 2,12 | 27,05 | 51,57 | 6,38 | 6,82 | 76,17 | 77,04 | 177,83 |
| A keep | 2,01 | 24,85 | 49,52 | 6,55 | 6,84 | 74,02 | 77,81 | 179,15 |
| A clean | 2,12 | 26,52 | 70,38 | 6,55 | 7,04 | 94,33 | — | 239,44 |

## Cause e limiti della diagnosi

### Prefisso dopo una chiamata

Il log della terza richiesta riporta `live=1111 prompt=1128 common=1095 reason=token-mismatch`. Il riuso diretto fino a 1.111 sarebbe errato. Nel ramo ordinario il prefill riparte da zero. Con `DS4_QWEN4_TOOL_FRONTIER=1` il server [salva lo stato prima di generare](../../../ds4_server.c#L22059), [verifica il prefisso](../../../ds4_server.c#L21072) e [ripristina lo stato corrispondente](../../../ds4_server.c#L21626). Sono disponibili 1.056 dei 1.095 token comuni. I restanti 72 token vanno processati.

| Giro C | Terzo prefill senza → con recupero | Inventario senza → con recupero | H2D totale risparmiato |
| --- | --- | --- | ---: |
| Diretto | 23,180 → 3,281 s | 70,218 → 51,290 s | 61,51 GB |
| Inverso | 23,119 → 3,285 s | 70,471 → 49,383 s | 61,51 GB |

I due ripristini impiegano 1,296 e 0,619 ms. La cattura usa 63,09 MiB nel caso breve. Il tempo complessivo include anche le catture inutilizzate. [La guardia](../../../ds4_server.c#L19800) è specifica di OpenAI Chat con Qwen4-35B. Immagini, interazioni e modalità agentic del server hanno percorsi diversi. Prima di proporlo come default va verificato il costo della memoria con più sessioni, cancellazioni e forte pressione sulle cache.

### Copie duplicate durante la verifica MTP

In [stage_experts_tiered](../../../ds4_qwen4_cuda.cuh#L2844) un peso assente dalla cache stabile può finire in uno slot temporaneo per ogni riga. Una seconda richiesta dello stesso esperto può quindi produrre una seconda copia nella stessa chiamata. `DS4_QWEN4_STAGE_DEDUP=1` mantiene gli indici dei consumatori e condivide il puntatore durante la vita del buffer. Nessuna modifica al router.

In C con recupero del prefisso, i byte di generazione passano da 82.214.780.928 a 78.337.671.168 nel primo giro e da 82.213.666.816 a 78.337.671.168 nel secondo. Il primo risparmio equivale a 3.480 proiezioni Q8_0 da 1.114.112 byte. Le letture di pesi dal file restano a 55.335.714.816 byte nei quattro processi. La velocità di scrittura sale da 6,23 a 6,45 e da 6,28 a 6,65 token/s. La prosa passa da 6,61 a 6,91 e da 6,65 a 6,94. Il task strumenti guadagna 1,04 s nel primo giro e perde 0,49 s nel secondo. Il prefill a freddo copre parte del miglioramento del decode.

Il controllo B senza Mamba riproduce il risparmio. Con la deduplicazione il traffico di generazione scende da 83.292.127.232 a 79.203.336.192 byte, con prefill invariato a 101.790.842.880 byte. Nella coppia finale il decode dei 55 token scende da 9,052 a 8,382 s e la prosa sale da 6,51 a 6,90 token/s. Il primo prefill costa però 17,238 contro 14,864 s e il task nel complesso risulta più lento.

La verifica sequenziale del solo nucleo di attenzione in [ds4.c](../../../ds4.c#L81061) tutela l’ordine delle riduzioni. Al passaggio da 775 a 776 chiavi il vecchio percorso coincideva con il target in 6 frontiere su 48. Il percorso corrente coincide in 48 su 48 nel [replay di riferimento](mamba-ssd-runtime-qualification.md). Mantenerlo finché un’alternativa non supera lo stesso controllo.

### Costo del ramo e della predizione

A sulla versione di riferimento e sul ramo trasferisce sempre 239.441.608.704 byte senza recupero del prefisso, con 56.415.289.344 byte letti dal file e 9.720 letture delle route. L’inventario del ramo è più lento di 0,77 e 0,53 s, circa +0,93% in media. Lo scarto è dello stesso ordine della differenza tra le due prove di `main`. Il profilo iniziale attiva `DS4_QWEN4_MAMBA_REUSE_STATS=1`, che solo il ramo riconosce. [Il tracciamento](../../../ds4_qwen4_cuda.cuh#L2420) aggiorna una tabella degli offset a ogni trasferimento. Disattivandolo si osservano 70,38 s, dentro l’intervallo 69,87–70,59 di `main`. Una sola prova senza statistiche lascia aperta la causa del piccolo scarto.

A recupero attivo, senza MTP, R riduce i byte di generazione rispetto ad A da 77,81 a 77,04 GB in entrambi i giri. La durata del task migliora di 0,66 s nel primo e peggiora di 2,05 s nel secondo. Con MTP, C riduce i byte di generazione di circa l’1,29% rispetto a B. La prosa media passa da 6,59 a 6,63 token/s. Il vantaggio sui tempi è troppo piccolo per preferire automaticamente C. La politica di riuso cambia insieme ai punteggi. Per isolare la rete resta da confrontare lo storico K sullo stesso percorso.

Nel profilo di riuso [il worker opera in asincrono](../../../ds4_qwen4_mamba_observe.inc#L627) e [il thread di inferenza verifica se ha terminato](../../../ds4_qwen4_mamba_observe.inc#L541). Le pubblicazioni avvengono entro il layer di indice 2. Nessun avviso di worker occupato o indisponibile, nessun ricorso al secondo percorso di copia delle route. L’audit duplicato delle route era spento. In C con recupero si osservano 5.200 riusi su 5.323 letture delle route, lo stesso numero di letture complessive di B. Il dato `predict_ms`, con mediane per processo tra 3,44 e 4,12 ms, non equivale al tempo aggiunto alla risposta. Rimane da isolare la [lettura sincrona di 8.192 byte dello stato MTP](../../../ds4_qwen4_mamba_observe.inc#L307) dopo il calcolo del token. Non ci sono elementi per attribuirle un rallentamento misurabile in questa prova.

### Collegamento tra host e GPU

Il 26 dicembre alle 19:57:22, 19:58:04 e 20:04:02 Windows e il driver hanno permesso di verificare la configurazione della scheda. Nei tre campioni di `nvidia-smi` la GPU era al 91%, 97% e 91% rispettivamente e il link risultava sempre Gen4 ×2, con massimo dichiarato Gen4 ×16. Le proprietà Windows `DEVPKEY_PciDevice_CurrentLinkWidth` e `MaxLinkWidth` hanno confermato 2 e 16 in una verifica separata. Il dato è coerente con le [osservazioni precedenti sotto carico](../../../.test-tmp/M-long-sgz5tp6z/pcie-link-under-load.csv). I [400 campioni di nvidia-smi dmon](../../../.test-tmp/q4-perf-audit-6t1kgab0/pci.log) coprono parte del confronto e riguardano il dispositivo intero. Non vanno sommati ai contatori del motore. [Documentazione NVIDIA del monitor](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

A server arrestato, il [test isolato](../../../.test-tmp/q4-perf-audit-6t1kgab0/h2d.py) usa `cudaMallocHost`, uno stream e `cudaMemcpyAsync` su almeno 256 MiB per misura dopo riscaldamento. Ordine alternato, sette ripetizioni per dimensione. [Misure con eventi CUDA e orologio host](../../../.test-tmp/q4-perf-audit-6t1kgab0/h2d.csv) · [Guida NVIDIA sulla memoria host bloccata](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#pinned-memory).

| Copia | Byte | Mediana a parete GB/s |
| --- | ---: | ---: |
| Proiezione | 1.114.112 | 3,315 |
| Tre proiezioni contigue | 3.342.336 | 3,336 |
| Blocco da 64 MiB | 67.108.864 | 3,341 |

A 3,315 GB/s, 61,51 GB equivalgono a circa 18,6 s di copie isolate e 3,88 GB a circa 1,17 s. Nel modello reale copie, accessi al file e calcolo si sovrappongono. Queste equivalenze danno una scala al costo dei byte. Per attribuire un’accelerazione a una diversa larghezza di link servirebbe la stessa prova con il link effettivamente cambiato. L’audit non identifica la causa della negoziazione a ×2.

### Due difetti della telemetria

1. Il totale delle richieste non include la fase MTP. In tutte le sette celle storiche B/C a contesto lungo lo scarto è esattamente il traffico MTP. La differenza ricompare nei processi brevi. Non sommare MTP al totale di processo.
2. Il [percorso anticipato con graduatoria](../../../ds4_qwen4_ring.cuh#L283) passa da `expert_transfer` per i pesi nella cache RAM. Per le pagine del file esegue `transfer_upload` e aggiorna il totale globale e quello del layer, saltando la registrazione per fase e per offset. La somma delle fasi risulta inferiore al totale in [19 log su 30](../../../.test-tmp/q4-perf-audit-6t1kgab0/phase-check.csv), precisamente quelli con byte anticipati da questa modalità. Nella variante HTTP `stage` mancano 1.667.825.664 degli 8.369.209.344 byte anticipati. Aggiungere tutto l’anticipo sovrastimerebbe il totale. Dei byte anticipati 564.854.784 non servono alla scelta effettiva del router. Per l’anticipo ordinato usare `Mamba tiers H2D − used`. Il contatore generico `ahead_bytes` riguarda i gruppi ordinari. Questo percorso opzionale era spento nei nuovi confronti e nelle nove celle lunghe.

Il [benchmark](../../../tools/bench_qwen4_mamba_live.py) ora registra l’origine del prefill e i due scarti con segno in `server_observations.expert_h2d`. Avverte se un turno dopo gli strumenti riparte da zero. Il controllo è successivo all’arresto del server. I dati mancanti o ambigui rimangono nulli nei confronti. Nessun addebito inventato alle singole richieste. Questi due difetti alterano l’interpretazione dei numeri. La loro correzione nel motore resta separata dall’ottimizzazione del tempo.

## Diagnosi prima dell’intervento sul misuratore

Base `main` e punto di diramazione `6f34a9257653c72442738d297c3fe343f7d28501`. Ramo `codex/qwen4-mamba-ssd-inference` a `cc0803d60208918f49c4360e586cfc680685bfac`. Il ramo base rifiuta MTP sul 35B in `ds4.c:76553`. Il confronto fra rami riguarda dunque A, con le opzioni sperimentali spente. Le prove con MTP confrontano lo stesso eseguibile del ramo di inferenza.

Nel [rapporto sulla frontiera](mamba-ssd-followup.md#prima-prova-m3-e-correzione-della-guardia) la tokenizzazione cambia al confine tra due pezzi della chiamata. In questa replica si osservano i conteggi della divergenza. [Il server](../../../ds4_server.c#L21626) può ripristinare una frontiera precedente solo se i token coincidono e lo stato è valido. Il [percorso di staging](../../../ds4_qwen4_cuda.cuh#L2844) prevede già la deduplicazione facoltativa. Il [primo audit dei contatori](mamba-ssd-traffic-review.md#correzione-del-conteggio) spiega perché i totali per richiesta perdono le chiamate speculative.

Ho riesaminato gli snapshot locali. [Percorsi, hash ed estratti](../../../.test-tmp/q4-perf-audit-6t1kgab0/upstream.json). Il confronto seguente è statico.

| Sorgente | Implicazione per la prova |
| --- | --- |
| Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, `Qwen4MoeTextGatedDeltaNet`, `Qwen4MoeTextTopKRouter`, `Qwen4MoeTextExperts` | Stato ricorrente e attenzione devono essere alla stessa posizione. Due righe possono condividere pesi immutabili conservando indici, coefficienti, conversioni e riduzioni per token. |
| Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/include/strata/core/prompt_checkpoint_grid.hpp`, `engine/include/strata/prefill/routed_stream.hpp`, `engine/src/core/expert_cache.cpp` | Sono trasferibili l’allineamento dei checkpoint e la durata dei buffer fino all’evento del consumatore. Le dimensioni della griglia e la politica di sostituzione dipendono dal runtime. |
| llama.cpp/ggml `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `src/models/qwen4exp.cpp`, `src/llama-context.cpp`, `tools/server/server-context.cpp`, `ggml/src/ggml-cuda/{ggml-cuda.cu,mmq.cuh}`, `tests/test-backend-ops.cpp` | Separare il ripristino dello stato dal replay della coda. Gli indici di destinazione della moltiplicazione MoE restano distinti. I test di `mul_mat_id` da soli non certificano la durata del buffer temporaneo in ExMekh. |
| antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_server.c`, `ds4_cuda.cu:cuda_model_stage_read_from` | Trasferibili i controlli del prefisso e la separazione fra lettura e copia. Non è un riferimento per la verifica NextN di Qwen4. |

**Scelta.** Verificare le opzioni già esistenti senza modificare il motore. Nel benchmark seriale conservare la posizione iniziale del prefill e confrontare il totale H2D di processo con i due riepiloghi per fase e per richiesta. Gli scarti sono diagnostici. Nessuna correzione per proporzione e nessuna sincronizzazione durante l’inferenza.

## Riproduzione e controlli

Il [profilo](../../../.test-tmp/q4-perf-audit-6t1kgab0/ref/profile.json), i comandi completi `*-cmd.json`, le opzioni dei processi, gli script, i log e le firme sono nella [cartella locale dell’audit](../../../.test-tmp/q4-perf-audit-6t1kgab0/). Il server di confronto è stato compilato da un archivio pulito di `main`, usando i sorgenti di primo livello e le dipendenze CUDA. [Log di compilazione](../../../.test-tmp/q4-perf-audit-6t1kgab0/build-main.log).

```sh
# Nel checkout pulito di main usato per il controllo
nice -n 15 make -j2 CUDA_ARCH=native ds4-server

# Nel worktree del ramo di inferenza
make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget test-qwen4-reuse-gap
./ds4_server_test
python3 -B tests/test_bench_qwen4_mamba_live.py -v

# Comando del client per ciascun gruppo, con il worker già pronto
python3 -B tools/bench_qwen4_mamba_live.py --engines "$engines" --output "$output" \
    --single-pass --runs "$runs" --seed 35 --request-timeout 240 --text-followup \
    --archive-lines-per-report 12 --cold-shard "$part1" --cold-shard "$part2"
nvidia-smi --query-gpu=timestamp,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,utilization.gpu --format=csv
nvidia-smi dmon -s t -c 400 -o DT
```

Gli script [iniziale](../../../.test-tmp/q4-perf-audit-6t1kgab0/probe.py), [inverso](../../../.test-tmp/q4-perf-audit-6t1kgab0/repeat.py) e [senza tracciamento](../../../.test-tmp/q4-perf-audit-6t1kgab0/clean-control.py) esplicitano i profili, il checkpoint, il socket privato e i percorsi dei due GGUF. Usare nuove destinazioni. Due giri soltanto per A fra i rami, uno per ciascun altro gruppo. Coda serializzata con `flock`, limite operativo al minuto 27 per le ultime prove. Dal primo avvio del confronto all’ultimo arresto del server sono trascorsi 25 min 59,7 s. Il primo tentativo di inizializzare il worker era stato respinto per permessi della cartella. Tutte le prove valide usano una cartella privata.

| Artefatto | SHA-256 |
| --- | --- |
| Server base | `822fa394750f6657aa6d8732c2613f6594c4e2c7115e72e9e07000225ef93668` |
| Server del ramo | `fdb88dfe6d2920c4677177787f5dd6c742b2fd36b146a3e472596f4dc05357e4` |
| Worker Mamba | `c32c943a3a9b38bdabf49d1f564c11c6ea936c36fe573433c9ee762913e8526b` |
| Benchmark iniziale | `257336a3df24ad7d1efa10c3dac515793689584056f3fd6b7e5dc45f0290e19c` |
| Benchmark con contatori | `5e53bec5d601b4692bdd991a8e4f916db8bcd475f8b73347fe1fc58a09142ad9` |
| Benchmark con entrambi gli avvisi | `c4e5b870870be872e5a8b11efdb11a3cb7feb83377a8b165f9d004923570a5bc` |
| Risposte del task normalizzate | `1ba213d3a1366054d0cbf12815822f0044e3c6ef8f8cea4045f8c9d42bb20d37` |
| Prosa normalizzata | `a86154d74561993f0c544ec0ee6897dae4bbf3270e41cd8272c1aa854aeffa90` |

I [sei test CPU del misuratore](../../../tests/test_bench_qwen4_mamba_live.py), i quattro contratti di memoria, il test del riuso attraverso intervalli e le [asserzioni del server](../../../ds4_server.c#L36279) passano. Il test server usa il binario CPU già disponibile e verificato per la presenza delle asserzioni di frontiera. I primi nove resoconti, letti di nuovo con il nuovo analizzatore, mantengono identici tutti i campi preesistenti. Il [controllo sui log](../../../.test-tmp/q4-perf-audit-6t1kgab0/validate.py) verifica anche gli altri nove. [Risultati CPU](../../../.test-tmp/q4-perf-audit-6t1kgab0/cpu.log) · [Test server](../../../.test-tmp/q4-perf-audit-6t1kgab0/server-test.log).

Nessun cambio a kernel, server o default. Gli hash della CLI e del server coincidono con quelli della [qualifica precedente](../../../.test-tmp/M-long-sgz5tp6z/combined-heads/binaries.sha256). Il [gate CLI indipendente](../../../.test-tmp/M-long-sgz5tp6z/combined-heads/full-model.log) su tokenizzazione, greedy, storage e QSA appartiene a quella qualifica. In questo audit le nuove misure hardware riguardano il flusso HTTP del 35B Q8_0 sulla RTX 3090. Altri backend e modelli restano `NOT_VERIFIED_ON_HARDWARE`.

Eliminati l’archivio estratto con la compilazione di `main` (164 MiB) e la cartella dell’avvio fallito. Non sono stati duplicati checkpoint o GGUF. Restano circa 1,4 MiB di log, input, risposte e dati per verificare le misure.
