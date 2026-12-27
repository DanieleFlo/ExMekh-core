# Qualifica CUDA di Qwen4-35B Q8_0 dopo l’audit

27 dicembre 2026 · [Audit precedente](mamba-ssd-inference-audit.md) · [Checklist](mamba-ssd-checklist.md)

## Correzione dei contatori prima della prova

Il ramo parte da `7a0dce3cc901acd80a6d897b28ef5592d6e94b1a`. Il riferimento `main` è `6f34a9257653c72442738d297c3fe343f7d28501`. Il ramo di addestramento termina con `b21009b4`, che include il caricatore delle teste di prefill di `2fc2bd1b`.

L’[audit dei contatori](mamba-ssd-inference-audit.md#due-difetti-della-telemetria) individua due mancanze. In `ds4_server.c:generate_job_inner` le chiamate speculative seriali aggirano la misura usata da `server_eval_tokens`. La statistica per richiesta perde l’intero intervallo MTP. In `ds4_qwen4_ring.cuh:ds4_gpu_qwen4_moe_prefill_ranked` il caricamento da pagine del file aggiorna il totale ma salta fase e registro degli offset. In 19 log con graduatoria attiva la differenza di fase è positiva anche dopo aver escluso gli offset gestiti da `expert_transfer`. L’allineamento dei contatori consente di misurare lo scheduler senza attribuire al modello un cambio di traffico dovuto al metodo di misura.

Ho ricontrollato il [confronto dei sorgenti e i relativi hash](../../../.test-tmp/q4-perf-audit-6t1kgab0/upstream.json). Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, tiene distinti stato ricorrente e dispatch delle route. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/include/strata/prefill/routed_stream.hpp`, lega la disponibilità dei pesi a un evento. GGML `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `ggml/src/ggml-cuda/{ggml-cuda.cu,mmq.cuh}`, conserva l’indice di ciascun consumatore. antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_cuda.cu:cuda_model_stage_read_from`, separa lettura e copia. Questi percorsi non espongono lo stesso schema di statistiche. Le verifiche si limitano quindi ai contatori di ExMekh e alle sue operazioni CUDA esistenti. [API CUDA](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html).

Le chiamate seriali con statistiche attive usano il confine di misura e il mutex ricorsivo già presenti. Il ramo batch continua a contabilizzare il lavoro condiviso. Lo staging dalla page cache usa la stessa funzione di contabilizzazione delle copie ordinarie dopo la sottomissione riuscita. In entrambi i punti si preservano il percorso delle copie, gli eventi e l’ordine delle operazioni del modello. La verifica live richiede la riconciliazione al byte fra fase, richiesta e processo, con risposte e file identici per lo stesso input. Per controllare le copie dirette almeno un processo deve osservare H2D dalla graduatoria già prima della correzione.

## Collegamento PCIe

Windows identifica una MSI MAG Z790 TOMAHAWK MAX WIFI MS-7E25, BIOS A.B0 e Intel Core i9-14900K. La RTX 3090 è sul bus 1 sotto il root port Intel A70D, funzione `00:01.0`. La catena `PCIROOT(0)#PCI(0100)#PCI(0000)` identifica la porta CPU. Il controller NVMe si trova sotto la funzione adiacente `00:01.1`, con percorso `PCIROOT(0)#PCI(0101)#PCI(0000)`. Questa topologia è coerente con la condivisione di `PCI_E1` e `M2_1`. Il manuale MSI prevede ×8 con l’SSD in `M2_1`. La larghezza ×2 osservata sulla GPU rimane sotto quel valore. [Topologia Windows](../../../.test-tmp/q4-qualification-ey9499iz/pcie-topology.json) · [Datasheet Intel](https://cdrdv2-public.intel.com/743844/743844-015.pdf#page=223) · [Manuale MSI](https://download.msi.com/archive/mnu_exe/mb/MAGZ790TOMAHAWKMAXWIFI_EN.pdf#page=29).

Il campione NVIDIA nella prova del 27 dicembre mostra Gen4 ×2 al 96% di utilizzo. I 3,315 GB/s per proiezione appartengono alla prova isolata del giorno precedente, sempre a Gen4 ×2. Il log WHEA interrogato non ha restituito eventi nei sette giorni precedenti. Questo controllo non permette di localizzare un problema di contatto, riser, porta o firmware. La verifica discriminante richiede accesso fisico. A macchina spenta verificare la connessione diretta in `PCI_E1` senza riser, se presente. Con lo stesso NVMe ci si aspetta fino a ×8. Controllare larghezza sotto carico e ripetere la copia isolata prima di ripetere Qwen. L’eventuale revisione del posizionamento dell’SSD viene dopo aver verificato il comportamento a ×8. [Misura della banda](mamba-ssd-inference-audit.md#collegamento-tra-host-e-gpu).

## Quanto riuso rimane fra blocchi di prefill

Sulle quattro tracce effettive di prefill tenute fuori dal training, 1.664 righe ciascuna, ho preso 128 token di storia per fissare i residenti di ciascun layer e due blocchi contigui per volta. Il replay conta le triplette Q8_0 richieste in entrambi i blocchi e assenti dalla quota iniziale. È il massimo ottenibile nel replay con condivisione perfetta e cache stabile. Le tracce sono acquisite con chunk 128. [Script](../../../.test-tmp/q4-qualification-ey9499iz/prefill-overlap.py) · [Hash e risultati](../../../.test-tmp/q4-qualification-ey9499iz/prefill-overlap.csv).

| Token per blocco | Esperti distinti medi per layer nel secondo blocco | Copie evitabili con 53 posti | Copie evitabili con 82 posti |
| ---: | ---: | ---: | ---: |
| 128 | 98,95 | 32,87% | 30,27% |
| 256 | 125,32 | 36,12% | 33,83% |
| 512 | 152,32 | 39,54% | 37,87% |
| 768 | 165,99 | 40,94% | 39,45% |

Con blocchi da 768, l’intersezione vale in media 12,37 GB per documento a quota 53 e 9,34 GB a quota 82. Nel layer più esigente andrebbero conservate 158 o 129 triplette fra i due blocchi, circa 504 o 411 MiB. Questo costo precede attivazioni, maschere, KV e stato ricorrente. Questa prima raccolta arriva a 768 token per blocco. La prova seguente estende il replay. Le tracce teacher-forced dell’altro ramo contengono al massimo 1.064 righe per sequenza e non sostituiscono le route del prefill lungo.

### Due blocchi da 2.048 token

Ho esteso l’acquisizione a 4.224 route contigue su due dei documenti di test già verificati. La cattura CUDA usa chunk 128 per rispettare il limite del buffer diagnostico. Il replay raggruppa le route in finestre più grandi. È una misura del potenziale sui pesi a route osservate, senza eseguire un kernel per due blocchi da 2.048. [Comandi e hash dei prompt](../../../.test-tmp/q4-qualification-ey9499iz/long-prefill-commands.json) · [Risultati e hash delle tracce](../../../.test-tmp/q4-qualification-ey9499iz/prefill-overlap-long.csv).

| Token per blocco | Esperti distinti medi per layer nel secondo blocco | Copie evitabili con 53 posti | Copie evitabili con 82 posti |
| ---: | ---: | ---: | ---: |
| 1.024 | 164,69 | 41,69% | 40,36% |
| 1.536 | 179,19 | 43,28% | 42,20% |
| 2.048 | 186,24 | 43,51% | 42,47% |

A 2.048, il risparmio teorico medio è 15,42 GB con 53 posti e 12,13 GB con 82. Nel layer con più sovrapposizione servirebbero fino a 171 o 143 triplette, circa 545 o 456 MiB, oltre ai pesi residenti iniziali. Resta da sottrarre il costo di attivazioni, KV e staging nel percorso reale. Il primo prototipo può tenere contemporaneamente in memoria solo il layer corrente dei due blocchi. La previsione può scegliere quali pesi proteggere se il margine è insufficiente. L’insieme delle route del blocco precedente permette già di valutare quanta copertura si ottiene con una regola storica. Un nuovo orizzonte va valutato sul saldo rispetto a quel controllo.

Il primo tentativo di avvio della cattura mancava dell’inizializzazione del percorso di lavoro. Rilanciato lo script autonomo, entrambi i prompt hanno completato l’acquisizione.

## Configurazione e confronto fra rami

La RTX 3090 e il link sono gli stessi dell’audit. Il controllo fra rami usa contesto allocato di 8.192, chunk 256 e quota esperti di laboratorio di 6.927 MiB. Entrambi i server partono con MTP, Mamba, recupero del prefisso e statistiche delle ricariche disattivati. Restano attive le metriche ordinarie della cache. Confronto in ordine `main` → ramo e ramo → `main`. Il benchmark chiude il processo e verifica con `mincore` che i due shard siano freddi in Linux fra le prove. Questa verifica riguarda la page cache del guest. Il worker è pronto prima della misurazione.

| Ordine | Tempo di main | Tempo del ramo | Differenza ramo − main |
| --- | ---: | ---: | ---: |
| main, ramo | 73,08 s | 76,26 s | +3,18 s |
| ramo, main | 76,22 s | 76,18 s | −0,04 s |

Le quattro prove hanno lo stesso output, gli stessi 239.441.608.704 byte di H2D esperti, 56.415.289.344 byte letti dal file e 9.720 letture delle route. Il primo prefill da 360 token spiega 2,65 s dello scarto nel primo giro. Nel secondo giro lo stesso prefill sul ramo impiega 0,48 s in meno. Lo scarto del primo giro non si ripete invertendo l’ordine.

## Secondo task e quota automatica

La seconda prova legge ticket e configurazione, cambia i retry da 2 a 5, mantiene nome e timeout, verifica il risultato e risponde DONE. Ogni processo usa la quota determinata dal runtime. Le sei esecuzioni riservano fra 18.104.320.000 e 18.112.118.784 byte per gli esperti, circa 16,86–16,87 GiB. La firma delle risposte e l’hash di `settings.toml` coincidono.

| Configurazione | Task diretto | Task inverso | Decode tool aggregato diretto / inverso |
| --- | ---: | ---: | ---: |
| C | 31,00 s | 31,29 s | 15,24 / 15,23 t/s |
| C con recupero | 31,10 s | 31,37 s | 15,19 / 15,19 t/s |
| C con recupero e deduplicazione | 31,11 s | 30,61 s | 15,14 / 15,71 t/s |

Tutti riprendono il prefisso live e processano 382, 72, 18 e 23 token nei quattro turni. La frontiera salvata non viene ripristinata. I byte di generazione restano circa 6,29 GB e la riserva è quasi tripla rispetto al laboratorio. Il caso con ampio margine di VRAM non riproduce il risparmio delle copie duplicate misurato nell’audit a quota più stretta. Il caso inventario dell’audit rimane quello in cui il recupero del prefisso ha ridotto il prefill.

## Mamba contro lo storico con la stessa politica di residenza

C e K usano lo stesso modello con MTP, recupero del prefisso, deduplicazione, selezione di un candidato per layer e aggiornamento ogni 32 token di generazione. K costruisce i punteggi usando lo storico. C li calcola con Mamba SSD-L su GPU e usa anche lo stato MTP. L’anticipo dei pesi da graduatoria è spento. È un confronto del percorso completo dei due criteri con quota automatica. La riserva varia di meno di 10 MiB fra i quattro processi. [Risultati e quote esatte](../../../.test-tmp/q4-qualification-ey9499iz/results.csv).

| Ordine | C / K, task strumenti | C / K, prefill complessivo | C / K, prosa | C / K, byte generazione |
| --- | ---: | ---: | ---: | ---: |
| C, K | 37,91 / 36,24 s | 32,15 / 30,88 s | 18,05 / 17,79 t/s | 15,60 / 15,70 GB |
| K, C | 36,46 / 35,71 s | 31,38 / 30,33 s | 18,49 / 17,31 t/s | 15,55 / 15,72 GB |

I tempi di prefill in tabella includono il breve prefisso della richiesta in prosa. In tutte le prove il server recupera la frontiera da 1.056 token dopo la scrittura. C risparmia in media lo 0,87% dei byte di generazione e lo 0,26% dei byte complessivi. Il decode aggregato delle due risposte con chiamate a strumenti cambia segno fra gli ordini. La prosa è più rapida in entrambi i giri. Il tempo fino alla fine della prosa, incluso avvio e inventario, è maggiore con C in entrambi i giri.

La previsione Mamba viene pubblicata entro il layer di indice 3, lo storico entro quello di indice 1. Le mediane calcolate sulle chiamate al predittore sono 3,8–4,0 ms e 0,43–0,46 ms rispettivamente. Le latenze del predittore non misurano il suo costo sul percorso critico. Il prossimo esperimento pertinente usa lo storico per il prefill e valuta Mamba dopo il prefill della prosa, misurando anche se l’estrazione dello stato MTP è ancora utile con quel punto di attivazione. Prima isolare la stessa riserva di cache e le attese GPU a pari quote. Il test attuale non giustifica l’attivazione automatica della previsione su tutto il task.

## Criterio di adozione

Il recupero del prefisso è pertinente quando un cambio di tokenizzazione invalida un prefisso lungo e lo stato salvato corrisponde esattamente all’inizio della richiesta. Il [caso più costoso dell’audit](mamba-ssd-inference-audit.md#1-il-server-perde-un-prefisso-valido-dopo-una-chiamata) risparmia circa 20 s. Il secondo task conserva già il prefisso. Il costo della cattura rimane rilevante quando aumentano le sessioni. La deduplicazione ha valore soprattutto quando lo stesso gruppo richiede pesi assenti da VRAM. A quota automatica ampia il task di modifica non conferma un guadagno ripetibile. Entrambe restano opzioni del profilo finché manca una misura sotto pressione di più sessioni.

Lee et al. v2 misurano come l’aumento delle righe per gruppo faccia rapidamente crescere gli esperti visitati da Qwen3-30B-A3B. Il riuso dopo un blocco lungo dipende dalla presenza degli esperti nel blocco seguente e dal costo di mantenerli. La copertura e i guadagni del paper hanno condizioni di serving e hardware diverse. Sul 35B con KV in streaming restano da misurare insieme il riuso e il costo di mantenere attivazioni, GDN e PLE allineati. [Layered prefill, sezione 3.1](https://arxiv.org/html/2510.08055v2#S3.SS1).

## Verifica della correzione CUDA

Il controllo usa l’inventario da 35 righe per file, MTP e Mamba con testa +512 su GPU, quattro posizioni di staging, recupero del prefisso e quote fissate dal profilo di laboratorio. Il worker carica la testa con l’embedding GGUF già verificato sul ramo di addestramento. [Comandi e dati grezzi](../../../.test-tmp/q4-qualification-ey9499iz/telemetry/) · [Verifica delle somme e delle risposte](../../../.test-tmp/q4-qualification-ey9499iz/verify-h2d.py).

| Contatore | Prima della correzione | Dopo la correzione |
| --- | ---: | ---: |
| H2D esperti di processo | 235.958.894.592 | 235.958.894.592 |
| Somma delle fasi | 235.151.163.392 | 235.958.894.592 |
| Somma delle richieste | 157.214.572.544 | 235.958.894.592 |
| H2D anticipato dalla graduatoria | 4.746.117.120 | 4.732.747.776 |

I due binari producono gli stessi token, argomenti, prosa e file finale. Le copie anticipate possono cambiare con la disponibilità delle pagine e il momento di pubblicazione, anche se il totale osservato qui coincide. La prima esecuzione parte con zero pagine dei due shard e la seconda con 2.736 pagine del primo shard già residenti. Il confronto verifica la riconciliazione di ciascun processo e la parità funzionale. I suoi tempi non vengono usati per attribuire un’accelerazione.

La build CUDA, il test CPU del server, i quattro contratti memoria, il test della residenza attraverso intervalli e i sei test CPU del benchmark passano. Il gate indipendente CLI sul candidato verifica tokenizzazione, greedy, storage e QSA sul modello Q8_0. [Build e test CPU](../../../.test-tmp/q4-qualification-ey9499iz/candidate-build.log) · [Gate completo](../../../.test-tmp/q4-qualification-ey9499iz/candidate-full-model.log).

### Generazione senza schemi di strumenti

Il client HTTP invia una richiesta normale in italiano con temperatura zero e limite di 128 token. Il controllo abilita MTP e raccoglie le statistiche, con entrambi gli shard freddi in Linux. I due binari producono gli stessi 128 token e lo stesso testo. Conservano 45.781.090.304 byte nel totale e l’attribuzione per fase. Il vecchio server attribuisce 14.248.378.368 byte alla richiesta. Il nuovo ne attribuisce 45.781.090.304, recuperando esattamente i 31.532.711.936 byte di MTP. Primo token a 6,10 e 5,97 s dal momento della richiesta. Decode dopo il primo contenuto a 5,49 e 6,03 t/s nel profilo a quota stretta. Questa singola coppia verifica il percorso di generazione e i suoi contatori. [Richiesta, risposte e log](../../../.test-tmp/q4-qualification-ey9499iz/plain2/).

## Riproduzione

Il confronto principale comprende 14 avvii del server in 13 min 13 s, dal primo avvio al termine della seconda coppia C/K. I test della correzione sono registrati separatamente. Dalla scrittura del comando alla disponibilità del worker passano circa 3,10 s per il controllo e 3,36 s per la serie a quota automatica. Con la testa +512 sono 3,46 s. Sono stime dai timestamp dei file locali. I tempi di avvio HTTP non includono il worker. [Profili, launcher, JSON e log](../../../.test-tmp/q4-qualification-ey9499iz/) · [Confronto principale](../../../.test-tmp/q4-qualification-ey9499iz/qualification.log) · [Build di main](../../../.test-tmp/q4-qualification-ey9499iz/build-main.log).

```sh
make -j2 CUDA_ARCH=native ds4-server ds4 ds4_server_test
make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget test-qwen4-reuse-gap
./ds4_server_test
python3 -B tests/test_bench_qwen4_mamba_live.py -v
python3 -B tests/test_qwen4_35b_live.py --ds4 ./ds4 --model "$shard_1" --sparse
```

| Eseguibile | SHA-256 |
| --- | --- |
| Server main ricompilato | `ff1331950d300c64b02fad5b561458aaa52ed46f7a5b742358555c591cad9312` |
| Server del ramo prima della telemetria | `fdb88dfe6d2920c4677177787f5dd6c742b2fd36b146a3e472596f4dc05357e4` |
| Server con la correzione | `9a5d1e71c900f49aeebff239e8db2f34d8810a5fb250facf1b1c4ff225f06f93` |
| CLI con la correzione | `e6c6548695003a3453db44ee004f13aaf596a9b51a2ef295412cd16e30977ee9` |

La [tabella per processo](../../../.test-tmp/q4-qualification-ey9499iz/results.csv) riporta avvio del server, primo output visibile, decode tool, prosa, VRAM e RAM massime osservate fra le richieste, letture in byte dal percorso file, traffico per fase e firme. Le letture file possono essere servite dalla page cache. Le prove usano un processo server per volta. Le nuove misure di latenza sono a 8K allocati. Le celle a contesto effettivo 128K e 256K restano quelle della [qualifica precedente](mamba-ssd-live-qualification.md). Gli altri backend e modelli restano `NOT_VERIFIED_ON_HARDWARE` per questa correzione.

Due errori nei comandi di avvio dei test sono stati corretti e rilanciati. Il primo tentativo CPU indicava un nome di target errato. Il primo tentativo di test testuale precreava una cartella che il misuratore si aspetta assente. I tentativi non contribuiscono alle misure.

Eliminati la build temporanea di main, la copia del binario precedente e la fixture duplicata del primo tentativo testuale. Sono stati liberati circa 234 MiB. Restano le route, i dati e i log, senza copie dei GGUF o dei checkpoint. [Manifest SHA-256](../../../.test-tmp/q4-qualification-ey9499iz/evidence.sha256).
