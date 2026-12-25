# Qwen4 Q8_0 · Scheduling predittivo e contesti lunghi

Base sperimentale `2e1ebb7e`. [Qualifica precedente](mamba-ssd-runtime-qualification.md). Manteniamo il checkpoint SSD-L congelato e il router target. L'esperimento precedente riduce quattro query a un argmax per strato e chiama `WILLNEED`. Nel test da 9.306 token, il secondo turno di C dura 51,227 s contro 51,045 s di B. Il margine di C sul task cold precede la prima possibile previsione. Mancano disponibilità VRAM, recall alle soglie maggiori e una misura dei trasferimenti effettivi.

## Ricognizione prima dell'implementazione

| Fonte | Idea applicabile e limite |
| --- | --- |
| [SeqMoE](https://arxiv.org/html/2609.12978), sezioni 3, 5–7 | La coda di attivazioni Mamba2 alimenta sia le copie ravvicinate sia una stima scontata del riuso. Il matroide è valido con lavori a durata uniforme ed una capacità cumulativa per scadenza. SSD e PCIe sono due stazioni con origini e servizi diversi. Conservare scadenze locali e dichiarare l'approssimazione. |
| [ProMoE](https://arxiv.org/html/2410.22134), Coordination of Prefetching and Inference | Sovrapporre copie quantizzate e calcolo, limitare le copie in volo perché il DMA attivo non è preemptibile. Conservare la priorità e l'ordine del lavoro target. |
| [FineMoE](https://arxiv.org/html/2502.05370), sezioni 3–4 e [MoE-Infinity](https://arxiv.org/abs/2401.14361) | Modellare il riuso con probabilità e posizione, deduplicare e misurare distintamente l'hit e l'attesa. Le misure pubblicate su cluster e altri formati hanno basi diverse dal Q8_0 su una GPU. |
| [SpecPrefetch](https://arxiv.org/html/2607.24787) e [ExpertFlow](https://arxiv.org/abs/2510.26730) | Separare previsione e route di esecuzione, vincolare compatibilità di capacità, I/O e lead time. Le varianti che cambiano routing o quantizzazione non entrano nel gate bit-esatto. |
| [Informed Prefetching and Caching](https://www.cs.columbia.edu/~nieh/teaching/e6118_s00/papers/p79-patterson.pdf) | Misurare il servizio nascosto e il costo delle copie inutili, oltre alla recall. |
| [Mamba-2 SSD](https://arxiv.org/abs/2405.21060), [decomposizione a blocchi](https://goombalab.github.io/blog/2024/mamba2-part3-algorithm/) e [fusione Triton](https://pytorch.org/blog/accelerating-mamba2-with-kernel-fusion/) | Separare proiezione, SSD causale e head. Il vantaggio Triton A100/H100 riguarda scan più grandi. Qui sono 26 patch e la proiezione degli input di routing ripete un GEMV da 2.560×512 fino a 201 volte. Provare prima la contrazione delle proiezioni per patch. |
| [Marlin](https://spcl.inf.ethz.ch/Publications/.pdf/2025_marlin.pdf) e [guida CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) | Le copie da memoria globale a shared tramite cp.async e quelle RAM→VRAM su stream DMA sono livelli diversi. Marlin ripacchetta INT4 FP16 e non fornisce un kernel GGUF Q8_0 direttamente applicabile. Separare il test di staging dalla modifica di una riduzione GEMM. |

Audit locale e upstream. Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter` applica softmax in FP32 e top-8. llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:ggml/src/ggml-cuda/mmq.cuh` supporta Q8_0 con tiling e dtype propri. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp` e la snapshot locale `strata-prefill.cpp` delegano il lavoro per gruppi e separano trasferimento e consumo con eventi. Antirez ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12` documenta lo streaming e la verifica NextN con PLE. Le copie delle fonti sono in `/home/daniele/ds4/.test-tmp/qwen4-strata/upstream`. Quel runtime usa layout e quantizzazioni con altro contratto. La [scheda Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) conferma contesto nativo 1M. La comparazione usa il NextN embedded già congelato. [Cronologia dei pesi e del drafter](https://huggingface.co/Qwen/Qwen4-35B-A3B/commits/main).

Nel repository `ds4_qwen4_cuda.cuh:matrix_dispatch` esegue già le proiezioni MoE quantizzate. `pack_q8_half_components` e il percorso matriciale a tile servono geometrie distinte. `ds4_qwen4_ring.cuh` usa due aree di staging, raggruppa i miss e conserva la riduzione per slot. L'ahead storico ordina per ID e frammenta anche gruppi già residenti. Il ledger T03.4 e la qualifica precedente motivano conservare il raggruppamento ordinario. La citazione del confronto su Qwen3.8 riguarda Q4_K e un buffer FP16 per geometrie differenti. Qui l'intervento isolato sposta pesi Q8_0 intatti. Una nuova fusione o un nuovo ordine di somma richiederebbero un gate numerico separato.

## Candidato e metrica

Le query della rete campionano tutti i 15 blocchi ricorrenti fino a +120. Con softmax per strato e passo, il ranking somma massa di attivazione con peso maggiore al futuro vicino e mantiene una componente di coda. I blocchi hanno peso proporzionale alla loro durata. Su chunk più lunghi di 120 si può riusare l'ultima parte della classifica, senza fingere nuove predizioni apprese. Al deadline comune della singola layer si scelgono in ordine di score i lavori di uguale dimensione che entrano nel buffer e sono già disponibili in RAM. La selezione è ottima per quel sottoproblema con capacità di slot e valori additivi. Non è un ottimo globale per DMA, RAM e SSD concorrenti.

Staging temporaneo nel ring prima della lettura della route, mediante stream ed eventi CUDA. Gli esperti già completi in VRAM restano nei loro slot. I migliori candidati con tutte le proiezioni disponibili fra RAM e VRAM occupano slot compatti nel margine di staging. Le copie mancanti seguono il percorso confermato. I candidati su SSD possono avanzare verso slot RAM liberi o verso la cache Linux nel profilo buffered. Nessun hint cambia frequenza di routing né l'insieme stable. Misurare copie utili, inutili o in volo, bytes e tempo.

Recall@32, @64 e @90 significa frazione delle attivazioni effettive nei primi 120 token del nuovo chunk che appartiene ai primi K per strato. Separare la copertura sull'intero chunk. Per la residenza completa contare tutte e tre le proiezioni gate/up/down. VRAM significa tutte pronte sul device, RAM significa tutte recuperabili da VRAM o cache RAM esplicita, SSD significa almeno una proiezione da file o page cache Linux. Una copia in volo non è pronta. Separare conteggi sul catalogo dai conteggi top-K.

Per l'ottimizzazione CPU, una proiezione affine dei vettori già normalizzati può essere applicata dopo il pooling lineare delle righe di una patch. Scalare il bias per il numero di righe visibili. Il vettore singleton preserva il proprio peso. Il checkpoint, i normalizzatori e la scansione SSD restano identici. Ci si aspetta una piccola differenza di arrotondamento da qualificare contro PyTorch e i gate top-K congelati prima di usare il candidato nel runtime.

### Verifica della sorgente RAM

Il backend distingue il proprio cache host da Linux page cache. Un hint da file non prova una lettura SSD né una promozione già avvenuta. Su Linux il candidato usa `mincore` per intervalli completi dei pesi e il pool DMA pinned già usato da `transfer_upload`. Questa è la tratta RAM→VRAM anche quando la RAM è la page cache. La fotografia diagnostica rivaluta la presenza alla route. Una proiezione può attraversare più pagine e vale come RAM solo se tutte sono presenti. Il conteggio SSD indica necessità di accesso file per cui almeno una pagina manca al momento dell'osservazione. I contatori di lettura fisica rimangono separati.

Fonti per questa estensione. Il file batching di Strata `3f72fa28:engine/include/strata/prefill/routed_stream.hpp` usa uno staging esplicito, la [guida CUDA 13.4](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation) richiede memoria pinned per la sovrapposizione garantita del DMA, e il percorso esistente `2e1ebb7e:ds4_qwen4_transfer.cuh:transfer_upload` copia prima nella propria pool. L'accesso speculativo avviene solo per pagine osservate residenti e con I/O buffered. La memoria accelerator rimane nel pool a due buffer esistente. `mincore` non blocca le pagine contro l'evizione, quindi il test deve rilevare anche il costo di CPU e dei fault.

## Verifica isolata del predittore e della classifica

Checkpoint epoca 48 e shard DS4BULK1 di validazione `trace-00001.m5`, SHA-256 `dc313515716266bcf47aa7e6f5439edc1e7ee8b543ca0abd385852bb3b54348b`. Il controllo indipendente PyTorch su nove origini, 11 orizzonti e 40 strati conserva tutti i 126.720 ID top-32. Errore massimo 4,769 × 10⁻⁶. Una seconda verifica usa 15 query e storico di 201 righe, alternando le due librerie native nello stesso processo. Errore massimo vecchio→nuovo 1,907 × 10⁻⁶ e insiemi top-32, top-64 e top-90 identici per i tre ingressi. I tempi includono l'interfaccia nativa e 12 esecuzioni per cella.

| Profondità MTP massima | Vecchio, ms | Pooling prima della proiezione, ms | Variazione della mediana |
| ---: | ---: | ---: | ---: |
| 0 | 44,04 | 28,71 | −34,8% |
| 1 | 48,96 | 31,21 | −36,2% |
| 4 | 61,13 | 42,37 | −30,7% |

Il candidato porta da 201 a 26 il numero massimo di GEMV di proiezione routing. Le parti causali SSD e lo stato GRU restano uguali. Campioni e insiemi verificati in `.test-tmp/qwen4-mamba/L1-kernel.80Tur6/{oracle,paired}.log`. I tempi precedenti con 11 query e altra macchina in carico non sono il denominatore.

Replay separato di 16 risposte di validazione con almeno 201 righe di storia e 512 future. Stesso input, stesse route effettive e al massimo un vettore MTP per ciclo. Le celle sono Recall@32/@64/@90 per attivazione. Scelta diagnostica del ranking a finestra 512 per bilanciare domanda vicina e coda. La coda migliora rispetto al classico. A questo sottoinsieme il vecchio ranking di quattro query tardive conserva un piccolo vantaggio nella sola fascia lontana.

| Ranking con finestra 512 | +1…120 | +121…512 |
| --- | ---: | ---: |
| Prior + recency | 66,73 / 82,69 / 89,00% | 57,54 / 73,69 / 81,31% |
| Quattro query tra +81 e +120 | 68,24 / 84,77 / 91,52% | 60,99 / 77,05 / 84,54% |
| Massa su 15 blocchi | 68,43 / 84,90 / 91,59% | 60,92 / 77,02 / 84,48% |
| Quindici blocchi con sconto vicino e massa di coda | 68,66 / 85,03 / 91,68% | 60,84 / 76,83 / 84,36% |

Il replay misura attivazioni, non esperti pronti in VRAM. Nessuna evidenza che una graduatoria domini in ogni fascia. Il vantaggio deve sopravvivere ai costi di trasferimento reali. Dati e comando in `.test-tmp/qwen4-mamba/L1-kernel.80Tur6/ranking.log` e `ranking.py`.

Per la promozione esplicita SSD→RAM, il read-ahead di domanda in `2e1ebb7e:ds4_qwen4_cuda.cuh:expert_reads_pump,expert_read_publish,expert_cache_next_epoch` possiede già worker, buffer e invalidazione di slot. Lo usiamo con un limite speculativo e soli slot RAM nuovi. Le richieste restano protette durante il cambio di epoch e la route può usare una lettura in volo. La domanda normale conserva il diritto di rimpiazzare quando lo slot è pubblicato. Il cancel/fault della speculazione lascia il percorso di domanda disponibile. Strata usa `batch_read.hpp` e ProMoE separa il lavoro ipotetico dalla domanda indicata dal router. Il limite corrente rimane una finestra di copie a per-layer, con costo da misurare separatamente dall'advice OS.

## Protocollo 128K e 256K sulla RTX 3090

Il confronto usa il testo reale di `speed-bench/promessi_sposi.txt`, tokenizzato dal modello originale. La prima frontiera elabora 131.072 token e la seconda ne aggiunge altri 131.072 nella stessa sessione. Allocazione 262.208 token, chunk 2.048, KV streaming con 32.768 righe residenti, I/O buffered, politica stable, una ripetizione per processo. I due valori di throughput del CSV si riferiscono a due intervalli di 131.072 token. La valutazione è sul prefill. MTP è disponibile come drafter ma l'input interamente fornito non produce hidden dai cicli di decode. La prova della rete con input MTP è separata nell'oracle e nei task multi-step. Pagine iniziali non controllate per questo sweep.

Prima misurazione di riferimento B a 131.072 token: 187,54 token/s dal CSV, 697,231 s al completamento del callback di progress. I dati sono in `.test-tmp/qwen4-mamba/L0-long.XDeM7P`. La quota politica stable iniziale del riferimento è 4.346 esperti completi su 41 layer, incluse le risorse NextN presenti nel piano.

Un esperto intero occupa 3.342.336 byte in questo GGUF. Riservare ogni candidato top-32, top-64 o top-90 nei 40 layer richiederebbe rispettivamente 4.080, 8.160 o 11.475 MiB. Questo è il costo di un singolo insieme di candidati. Cambi da finestra a finestra implicano nuove copie. Il secondo limite sperimentale di VRAM esperti è il 75% della quota bound misurata nel riferimento, a parità di KV e memoria non evincibile. Il quarto stato diagnostico separa la page cache Linux dalla RAM gestita dal runtime. Per l'aggregazione vicino alle due frontiere usare `tools/qwen4_mamba_tiers.py`.
