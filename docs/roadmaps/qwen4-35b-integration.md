# **ExMekh-core — Roadmap di integrazione Qwen4-35B-A3B**

Questa roadmap conserva l'integrazione e la qualifica storica di `UD-Q6_K_XL`. Il profilo di prodotto attuale usa Unsloth `Q8_0`. La [roadmap Q8](qwen4-35b-q8-integration-20261209.md) collega l'implementazione, le prove di migrazione e i risultati CUDA.

**Target hardware:** NVIDIA RTX 3090, 24 GiB VRAM, RAM di sistema e SSD NVMe.

**Obiettivo:** integrare Qwen4 come modello nativo di prima classe in ExMekh-core, mantenendo la filosofia DS4, privilegiando la qualità della quantizzazione, l'efficienza dell'inferenza e il completamento di workflow agentici multimodali.

Non si tratta semplicemente di rendere caricabile un nuovo GGUF. L'obiettivo è ottenere un sistema in cui Qwen4 possa diventare il modello centrale dell'agente, orchestrando anche gli altri modelli specializzati già presenti nel progetto.

Le priorità che assegnerei sono:

| Priorità | Obiettivo                                                      |
| -------- | -------------------------------------------------------------- |
| P0       | Inferenza testuale corretta e accelerata CUDA                  |
| P0 | Supporto esclusivo al GGUF Unsloth `UD-Q6_K_XL` |
| P1       | Streaming selettivo dei pesi SSD/RAM/VRAM                      |
| P1       | Ottimizzazione CUDA, cache degli esperti e MTP                 |
| P1       | Reasoning, tool calling e checkpoint agentici                  |
| P2       | Visione nativa, immagini, documenti e video in input           |
| P2       | Generazione ed editing delle immagini tramite modello dedicato |
| P2       | Gestione dinamica della memoria di tutti i modelli             |
| P3       | Ottimizzazioni avanzate e qualificazione a lungo contesto      |

# **Parte I — Analisi tecnica e implementazioni di riferimento**

## **1. Struttura ufficiale di Qwen4**

Qwen4-35B-A3B appartiene alla stessa famiglia architetturale introdotta con Qwen3.8-Flash-Next. Questo è un vantaggio fondamentale per ExMekh: buona parte della logica matematica dovrebbe essere riutilizzabile, purché non sia vincolata alle dimensioni specifiche di Flash.

La documentazione NVIDIA NeMo conferma esplicitamente che Qwen4 può essere caricato attraverso la propria implementazione di Qwen3.8-Flash-Next, ricavando le dimensioni dalla configurazione del checkpoint. È un precedente importante da seguire.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.nvidia.com\&sz=32)

NVIDIA NeMo AutoModel+1



### **Specifiche del modello**

| Proprietà                     | Qwen4-35B-A3B                      |
| ----------------------------- | ---------------------------------- |
| Architettura Hugging Face     | `Qwen4MoeForConditionalGeneration` |
| Model type                    | `qwen4_moe`                        |
| Parametri backbone            | 35B                                |
| Parametri attivi dichiarati   | Circa 3B                           |
| N-gram embedding              | Circa 20,5B                        |
| Modulo MTP                    | Circa 2B                           |
| Layer                         | 40                                 |
| Hidden size                   | 2048                               |
| Esperti routed per layer      | 256                                |
| Esperti routed attivi         | 8                                  |
| Esperti condivisi             | 1                                  |
| Layer Gated DeltaNet          | 30                                 |
| Layer QSA                     | 10                                 |
| QSA indexer budget            | 2048                               |
| QSA indexer compression ratio | 4                                  |
| HyperConnection streams       | 4                                  |
| HyperConnection low rank      | 256                                |
| Context window                | 1.048.576 token                    |
| Modalità native               | Testo, immagini e video in input   |
| Licenza                       | Apache 2.0                         |

Fonti primarie: [model card ufficiale](https://huggingface.co/Qwen/Qwen4-35B-A3B?utm_source=chatgpt.com), [config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json?utm_source=chatgpt.com), [documentazione NVIDIA](https://docs.nvidia.com/nemo/automodel/nightly/model-coverage/vision-language-models/qwen/Qwen4-35B-A3B?utm_source=chatgpt.com).&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Qwen/Qwen4-35B-A3B at main+2



Schema funzionale semplificato: l'ordine esatto delle operazioni, le connessioni e le iniezioni N-gram devono seguire il grafo upstream.

### **Implicazioni per ExMekh-core**

Le componenti da gestire separatamente sono il backbone, gli esperti routed, l'Engram, lo stato ricorrente GDN, la cache QSA, il modulo MTP e il vision encoder.

Ognuna presenta caratteristiche di accesso alla memoria differenti. Applicare una sola politica di offloading all'intero modello sarebbe inefficiente.

In particolare, l'Engram può rimanere su SSD perché richiede lookup selettivi, mentre gli esperti MoE devono essere gestiti attraverso una cache ad alta velocità che minimizzi le letture sul percorso critico del decode.

## **2. Parametri interni da utilizzare nel porting**

Questi valori, estratti dal `config.json` ufficiale, sono particolarmente importanti per dimensionare correttamente i kernel CUDA, le allocazioni e gli stati persistenti.

| Parametro                         | Valore       |
| --------------------------------- | ------------ |
| `linear_conv_kernel_dim`          | 4            |
| `linear_key_head_dim`             | 128          |
| `linear_num_key_heads`            | 16           |
| `linear_num_value_heads`          | 32           |
| `linear_value_head_dim`           | 128          |
| `moe_intermediate_size`           | 512          |
| `shared_expert_intermediate_size` | 512          |
| `num_attention_heads`             | 16           |
| `num_key_value_heads`             | 2            |
| `head_dim`                        | 256          |
| `ngram_size`                      | 3            |
| `heads_per_ngram`                 | 8            |
| `ngram_vocab_size_base`           | 10.000.000   |
| `split_ngram_parts`               | 128          |
| `ple_layer_ids`                   | [2]          |
| `ple_embed_dim`                   | 2048         |
| `ple_conv_kernel_size`            | 4            |
| `indexer_head_dim`                | 128          |
| `indexer_n_heads`                 | 4            |
| `indexer_kv_heads`                | 1            |
| `partial_rotary_factor`           | 0,25         |
| `rope_theta`                      | 10.000.000   |
| `mrope_section`                   | [11, 11, 10] |
| `vocab_size`                      | 248320       |
| `mtp_num_hidden_layers`           | 1            |
| `mtp_use_dedicated_embeddings`    | false        |

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Qwen/Qwen4-35B-A3B at main+2

La tabella PLE è associata al layer 2: non bisogna implementare un generico lookup N-gram applicato indistintamente a tutti i layer.

## **3. Repository esterni da utilizzare come riferimento**

Ho individuato un ulteriore progetto particolarmente pertinente: **InferSSD**, che dichiara già il supporto per Qwen4-35B-A3B con streaming degli esperti da SSD.

| Repository   | Stato Qwen4              | Utilizzo in ExMekh          |
| ------------ | ------------------------ | --------------------------- |
| QwenLM/Qwen4 | Ufficiale                | Contratto del modello       |
| Transformers | Supporto al lancio       | Oracle numerico             |
| llama.cpp    | Supporto testo e visione | GGUF, kernel, MTP           |
| Unsloth      | Supporto al lancio       | Quantizzazione, Engram      |
| vLLM         | Recipe ufficiale         | QSA, PLE, MTP, tool parser  |
| InferSSD     | Q4 dichiarato testato    | Streaming SSD degli esperti |
| NVIDIA NeMo  | Supporto documentato     | Riutilizzo del grafo Flash  |
| Strata       | Qwen4 35B non confermato | Ottimizzazioni MoE e PCIe   |
| DS4 upstream | Flash-Next supportato    | Compatibilità nativa        |

### **R01 — Qwen ufficiale**

[QwenLM/Qwen4](https://github.com/QwenLM/Qwen4?utm_source=chatgpt.com)

[Checkpoint BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B?utm_source=chatgpt.com) · [Checkpoint FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8?utm_source=chatgpt.com)

Da acquisire: configurazione, tokenizer, template conversazionale, processor multimodale, ordine delle operazioni, modalità reasoning e formato delle tool call.

Questa deve essere la fonte primaria per risolvere eventuali discrepanze tra implementazioni.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### **R02 — llama.cpp**

[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp?utm_source=chatgpt.com)

[Converter della famiglia Qwen4Exp](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen4exp.py?utm_source=chatgpt.com) · [GGUF ufficiali ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF?utm_source=chatgpt.com)

Riferimento prioritario per:

- Metadata GGUF e mapping dei tensori.
- Kernel Q6_K, Q8_0 e quantizzazioni miste.
- Gated DeltaNet e sparse attention.
- MTP, tokenizer, vision encoder e projector.
- Gestione degli shard e sostituzione della tabella PLE.

Il supporto per Qwen4, incluso quello visivo, è documentato dal team Qwen.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2



### **R03 — Unsloth**

[Repository Unsloth](https://github.com/unslothai/unsloth?utm_source=chatgpt.com) · [Guida Qwen4](https://unsloth.ai/docs/models/qwen4?utm_source=chatgpt.com) · [GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF?utm_source=chatgpt.com) · [Engram intercambiabili](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram?utm_source=chatgpt.com)

Studiare come Unsloth organizza backbone, testa MTP incorporata ed Engram nel profilo UD-Q6_K_XL. Il runtime deve poter collocare l’Engram Q8_0 in RAM o su SSD secondo il budget disponibile.

### **R04 — vLLM**

[vllm-project/vllm](https://github.com/vllm-project/vllm?utm_source=chatgpt.com) · [Recipe Qwen4](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?utm_source=chatgpt.com) · [Implementazione Engram offloading](https://github.com/vllm-project/vllm/blob/main/docs/features/engram.md?utm_source=chatgpt.com)

Particolarmente interessante il percorso di disk offloading, che legge le righe necessarie tramite `preadv` e le trasferisce in buffer GPU con indirizzi stabili, compatibili con CUDA Graphs.

Da studiare anche:

- Prefetch deterministico PLE.
- QSA indexer in FP8.
- Condivisione degli indici durante le iterazioni MTP.
- Prefix caching.
- Parser `qwen4` per reasoning e tool calling.

Non bisogna però importare indiscriminatamente kernel ottimizzati per Hopper o Blackwell: la RTX 3090 è Ampere `sm_86`.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### **R05 — InferSSD**

[**wici-ai/inferssd**](https://github.com/wici-ai/inferssd?utm_source=chatgpt.com)

Apache 2.0 · llama.cpp fork · MoE SSD streaming

Qwen4 dichiarato testato

Il progetto dichiara il funzionamento di Qwen4 con `UD-Q4_K_M`, entrambi gli shard GGUF e il projector F16 per gli input visivi.

È una fonte da analizzare prioritariamente per implementare:

- Streaming degli esperti da SSD.
- Cache selettiva in RAM e VRAM.
- Staging asincrono.
- Gestione del working set.
- Adattamento di llama.cpp alle limitazioni della memoria.

La compatibilità di InferSSD con `UD-Q6_K_XL` su RTX 3090 va verificata.

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### **R06 — Strata**

[Niko1221/Strata](https://github.com/Niko1221/Strata?utm_source=chatgpt.com)

Strata è già una fonte tecnica utilizzata nelle ottimizzazioni Flash di ExMekh-core. Tuttavia, al 4 dicembre 2026, non ho trovato nel repository principale una conferma del supporto specifico al nuovo Qwen4-35B.

Rimane comunque estremamente utile per studiare la gestione degli esperti, il prefill raggruppato, il ring buffer, il trasferimento PCIe, i kernel di decode e lo scheduling MTP.

Riferimenti già presenti nel nostro repository:

[Prima integrazione delle idee Strata](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/performance/qwen-flash-strata-20261006.md?utm_source=chatgpt.com)

[Audit dei kernel](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/performance/qwen-flash-strata-audit-20261007.md?utm_source=chatgpt.com)

[Ottimizzazioni prefill e MTP](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/performance/qwen-flash-prefill-strata-20261008.md?utm_source=chatgpt.com)

### **R07 — DS4 upstream**

[antirez/ds4](https://github.com/antirez/ds4?utm_source=chatgpt.com) · [SSD Streaming](https://github.com/antirez/ds4/blob/main/docs/SSD_STREAMING.md?utm_source=chatgpt.com)

Da controllare periodicamente durante lo sviluppo per evitare di duplicare eventuali implementazioni native del nuovo modello. Al momento della ricerca ho trovato supporto documentato per Flash-Next, ma non una qualifica esplicita di Qwen4-35B.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



## **4. Unica quantizzazione supportata**

**`UD-Q6_K_XL` di Unsloth è l’unica variante GGUF di Qwen4-35B-A3B prevista per ExMekh-core.** Il vincolo vale per loader, test, benchmark, downloader, catalogo, launcher e release. Le altre varianti citate nelle fonti upstream servono come riferimenti tecnici o oracle esterni.

Il GGUF occupa circa 52,2 GB. Il primo shard contiene circa 30,5 GB di pesi a precisione mista e la testa MTP incorporata. Il secondo contiene l’Engram Q8_0. Il projector vision `mmproj-F16.gguf` è un file separato. [Guida Unsloth](https://unsloth.ai/docs/models/qwen4) · [Shard UD-Q6_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q6_K_XL)

unsloth.ai



# **Parte II — TODO list implementativa**

La seguente roadmap è organizzata per milestone. Ogni task ha un identificativo permanente, così da poter essere assegnato singolarmente a un coding agent, trasformato in una GitHub Issue oppure utilizzato come riferimento nei commit.

## **M0 — Preparazione, audit e baseline**

Priorità P0 · Prerequisito per tutto lo sviluppo

### **T00 — Congelamento dell'ambiente e delle sorgenti**

- Creare un branch dedicato `feature/qwen4-35b`.
- Registrare il commit iniziale di ExMekh-core.
- Fissare commit e versioni delle implementazioni R01–R07.
- Registrare revisioni Hugging Face, SHA-256, dimensioni e licenze degli artefatti.
- Salvare driver NVIDIA, versione CUDA, sistema operativo, RAM disponibile, modello SSD e larghezza effettiva del collegamento PCIe.
- Creare un documento di provenienza del codice importato o adattato.
- Separare implementazioni originali, codice derivato e semplici riferimenti tecnici.

**Deliverable proposto:** `docs/architecture/qwen4-35b-compatibility.md`.

**Gate:** ambiente riproducibile, artefatti identificati univocamente, nessuna dipendenza da revisioni upstream mobili.

### **T01 — Audit completo del codice Flash già implementato**

- Identificare tutte le costanti hardcoded specifiche di Flash-Next.
- Individuare i kernel che assumono 48 layer, 512 esperti, hidden size 2560 e top-10.
- Analizzare le strutture dati GGUF, GDN, QSA, HyperConnections, Engram e MTP.
- Analizzare le allocazioni, il calcolo degli stride e il padding dei tensori quantizzati.
- Separare le ottimizzazioni generiche da quelle specifiche di Flash Q2.
- Individuare i percorsi sperimentali, disabilitati o precedentemente bocciati.
- Documentare le componenti di Qwen3.8-27B riutilizzabili per le funzionalità agentiche.

Un punto di partenza fondamentale è la [documentazione Flash Next interna](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/upstream/QWEN38_FLASH_NEXT.md?utm_source=chatgpt.com).

**Gate:** matrice completa `componente → riutilizzabile / da generalizzare / da implementare`.

### **T02 — Costruzione degli oracle esterni**

- Eseguire Qwen4 attraverso Transformers come riferimento matematico, su hardware adeguato.
- Eseguire gli stessi GGUF attraverso llama.cpp.
- Verificare se InferSSD può eseguire gli stessi shard `UD-Q6_K_XL`.
- Preparare test di confronto con vLLM FP8 su hardware compatibile.
- Esportare token ID, logits intermedi, output del router, stati GDN, indici QSA e output MTP dove accessibili.
- Preparare prompt di test in italiano, inglese, codice, matematica e tool calling.
- Includere prompt testuali e multimodali.

Per partire sulla RTX 3090, usare `UD-Q6_K_XL` con contesto ridotto, streaming dei pesi e MTP inizialmente disabilitato.

**Gate:** disporre di fixture numeriche per verificare ExMekh senza dipendere soltanto dalla qualità apparente delle risposte.

### **T03 — Baseline dei modelli attuali**

Prima di qualsiasi modifica, acquisire nuove misure omogenee per Qwen3.8-27B e Flash-Next.

- Prefill e decode a 512, 4K, 16K, 32K, 64K e 128K, dove supportati.
- TTFT freddo e caldo.
- Velocità MTP e acceptance rate.
- Peak VRAM, RAM, traffico PCIe e letture SSD.
- Checkpoint, apertura skill, ritorno al parent.
- Tempo di parking e ripristino dopo generazione immagini.
- Tempo di elaborazione degli input visivi.

**Gate:** baseline utilizzabile per rilevare regressioni introdotte dal nuovo modello.

## **M1 — Loader GGUF e inferenza nativa**

Priorità P0 · Obiettivo: prima generazione testuale accelerata

### **T04 — Generalizzazione della famiglia architetturale Qwen4**

Non duplicare integralmente il motore Flash.

Introdurre una descrizione parametrica della famiglia, con profili distinti per Flash-Next e Qwen4-35B.

```
/* Struttura proposta, da adattare al codice esistente. */
typedef struct {
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;

    uint32_t n_experts;
    uint32_t experts_per_token;
    uint32_t expert_hidden_size;
    uint32_t shared_expert_hidden_size;

    uint32_t hc_streams;
    uint32_t hc_lowrank;

    uint32_t qsa_budget;
    uint32_t qsa_compress_ratio;

    uint32_t gdn_key_heads;
    uint32_t gdn_value_heads;
    uint32_t gdn_key_dim;
    uint32_t gdn_value_dim;

    uint32_t mtp_layers;
    uint32_t max_context;

    bool has_engram;
    bool has_vision;
} qwen4_arch_config;
```

- Derivare le dimensioni dai metadata validati del modello.
- Mantenere profili specializzati per i kernel ottimizzati.
- Validare shape, stride, dtype e numero dei tensori.
- Rifiutare configurazioni non supportate prima dell'allocazione GPU.
- Conservare la compatibilità con il percorso Flash-Next originale.

**Gate:** Flash continua a funzionare senza regressioni numeriche; Qwen4 viene riconosciuto come profilo distinto.

### **T05 — Loader GGUF multishard Unsloth**

- Supportare i due shard del modello.
- Identificare automaticamente lo shard Engram.
- Supportare una tabella PLE esterna sostitutiva.
- Validare corrispondenza fra metadata, dimensioni e modello.
- Gestire offset a 64 bit e allineamento dei tensori.
- Supportare file superiori a 4 GB senza allocazioni monolitiche.
- Implementare caricamento lazy dei pesi.
- Gestire esplicitamente MTP incorporato.
- Verificare che gli shard mancanti producano un errore chiaro.

**Fonte:** converter llama.cpp, GGUF Unsloth, gestione file di InferSSD.

**Gate:** inventario completo dei tensori coincidente con llama.cpp, nessuna duplicazione accidentale dei pesi.

### **T06 — Tipi di tensore presenti in UD-Q6_K_XL**

Non assumere che un GGUF Q6 contenga esclusivamente tensori Q6_K.

- Inventariare i dtype effettivi nei due shard `UD-Q6_K_XL`.
- Riutilizzare i kernel GGML/MMQ disponibili.
- Implementare i percorsi mancanti per gate, up e down degli esperti.
- Verificare Q6_K con dimensione intermedia 512.
- Supportare Q8_0, BF16, F32 e gli eventuali tipi misti presenti.
- Verificare dequantizzazione, allineamento, padding e accumulazione.
- Evitare conversioni complete dei pesi in FP16 sulla GPU.
- Validare separatamente i dtype dell'Engram e dell'MTP.

**Aree del repository:** `cuda/mmq/`, `gguf-tools/`, loader e dispatch CUDA esistenti.

**Gate:** confronto per singolo tensore e singolo esperto con la stessa quantizzazione in llama.cpp.

### **T07 — Gated DeltaNet**

- Adattare le proiezioni Q/K/V/Z alla nuova geometria.
- Validare il rapporto fra key heads e value heads.
- Riutilizzare i kernel della convoluzione causale.
- Verificare precisione dello stato ricorrente.
- Implementare decode single-token e prefill chunked.
- Conservare compatibilità con checkpoint, rollback e speculative decoding.
- Ottimizzare le proiezioni fused per `sm_86`.

**Gate:** confronto con oracle dello stato ricorrente dopo prefill, decode e continuazione.

### **T08 — Qwen Sparse Attention**

- Adattare il percorso QSA ai 16 query heads e 2 KV heads.
- Implementare correttamente l'indexer con quattro heads.
- Verificare compressione degli indici con ratio 4.
- Verificare selezione dei 2048 elementi previsti dal budget.
- Implementare causal masking.
- Gestire prompt inferiori e superiori alla soglia sparse.
- Validare RoPE e mRoPE.
- Riutilizzare i percorsi Flash KV streaming dove compatibili.
- Confrontare BF16, FP16 e formati cache quantizzati supportati da Ampere.

La cache NVFP4 nativa descritta da vLLM va studiata, ma sulla RTX 3090 non si può presupporre la disponibilità delle accelerazioni hardware Blackwell.

**Gate:** indici QSA, attention output e logits coerenti con il riferimento, anche oltre 16K token.

### **T09 — HyperConnections**

- Generalizzare i quattro stream residui.
- Validare le proiezioni low-rank.
- Implementare l'esatto ordine di gating, normalizzazione e combinazione.
- Minimizzare i buffer intermedi.
- Studiare fusioni CUDA compatibili con il percorso Flash.
- Verificare la stabilità numerica a lungo contesto.

**Gate:** equivalenza delle attivazioni per layer con l'oracle.

### **T10 — MoE router ed expert execution**

- Supportare 256 esperti per layer, top-8 e shared expert.
- Verificare normalizzazione dei pesi di routing.
- Mantenere identità degli esperti durante lo spostamento dei pesi.
- Adattare le liste di dispatch e gli offset.
- Riutilizzare grouped GEMM/MMQ nel prefill.
- Implementare decode con soli esperti selezionati.
- Evitare sincronizzazioni CPU/GPU non necessarie.
- Separare completamente le decisioni del router dalla politica della cache.

**Gate:** cambiare la residenza fisica degli esperti non deve alterare il routing o perdere contributi.

### **T11 — Prima inferenza completa**

- Collegare embedding, GDN, QSA, PLE, HyperConnections, MoE e LM head.
- Avviare `UD-Q6_K_XL` a contesto 4096.
- Eseguire generazione greedy senza MTP.
- Confrontare logits full-vocabulary e sequenze teacher-forced.
- Verificare EOS, caratteri Unicode e terminazione.
- Ripetere il test nelle modalità di memoria applicabili a `UD-Q6_K_XL`.
- Aggiungere un target di test dedicato, ad esempio `make test-qwen4`.

**Gate M1:** inferenza testuale nativa corretta, con percorso CUDA effettivo e senza dipendenze runtime da Python, llama.cpp o vLLM.

# **M2 — Motore di memoria SSD/RAM/VRAM**

Priorità P1 · Milestone strategica per la RTX 3090

Questa è probabilmente la parte di maggiore valore per ExMekh. L'obiettivo è ottenere un gestore della memoria comune ai diversi modelli, senza perdere le ottimizzazioni specializzate dei singoli backend.

## **Architettura target**

### **T12 — Inventario e classificazione delle risorse**

- Classificare ogni tensore per modello, funzione, dtype, dimensione e frequenza d'accesso.
- Distinguere pesi immutabili da stati di sessione modificabili.
- Rendere indipendente la collocazione degli esperti.
- Introdurre riferimenti stabili alle risorse, indipendenti dall'indirizzo GPU.
- Consentire eviction e reload senza invalidare riferimenti logici.
- Integrare il nuovo inventario con il memory planner della suite nativa.

Interfaccia concettuale proposta:

```
typedef enum {
    MEM_SSD,
    MEM_RAM,
    MEM_RAM_PINNED,
    MEM_VRAM
} memory_tier;

typedef enum {
    RESOURCE_DENSE,
    RESOURCE_EXPERT,
    RESOURCE_ENGRAM,
    RESOURCE_KV,
    RESOURCE_RECURRENT,
    RESOURCE_MTP,
    RESOURCE_VISION,
    RESOURCE_IMAGE_MODEL,
    RESOURCE_EMBEDDING_MODEL
} resource_kind;
```

**Gate:** ogni allocazione è attribuibile a una risorsa e a un proprietario.

### **T13 — Engram storage engine**

Riutilizzare il più possibile `ds4_engram.c` e `ds4_engram.h`.

- Supportare l’Engram Q8_0 del secondo shard `UD-Q6_K_XL`.
- Implementare lookup diretto per le righe richieste.
- Verificare hashing N-gram, offset e boundary token.
- Supportare `pread`/`preadv` e mmap lazy.
- Valutare I/O asincrono con `io_uring` su Linux.
- Raggruppare e deduplicare le letture.
- Introdurre cache delle righe più utilizzate.
- Prefetch delle righe necessarie prima del layer PLE.
- Utilizzare staging pinned e copia asincrona CUDA.
- Evitare il caricamento integrale della tabella.

Le letture Engram sono prevedibili conoscendo i token, diversamente dal routing degli esperti. Bisogna sfruttare questa differenza.

**Fonti:** vLLM Engram offloading, Unsloth, DS4 Flash.

**Gate:** stessa precisione numerica indipendentemente dalla collocazione SSD/RAM/VRAM della tabella.

### **T14 — Expert storage engine**

- Costruire un indice degli offset di gate/up/down per ciascun esperto.
- Implementare letture selettive dagli shard GGUF.
- Riutilizzare il ring buffer degli esperti Flash.
- Dimensionare gli slot in byte e non con quantità fisse di esperti.
- Conservare i pesi nel formato quantizzato originale durante i trasferimenti.
- Implementare fallback su I/O sincrono.
- Confrontare mmap, buffered I/O, `preadv` e `O_DIRECT` dove applicabile.
- Gestire richieste simultanee dello stesso esperto.
- Impedire eviction di pesi ancora utilizzati dai kernel.

**Fonte prioritaria:** InferSSD, oltre al percorso SSD streaming Metal già presente in ExMekh.

**Gate:** `UD-Q6_K_XL` eseguibile senza precaricare l’intero backbone nella RAM di sistema.

### **T15 — Cache GPU adattiva**

- Mantenere statistiche per singolo esperto e layer.
- Confrontare LRU, LFU e ranking con decadimento temporale.
- Misurare località degli esperti per dominio: codice, testo, matematica, tool.
- Riservare spazio agli esperti più ricorrenti.
- Implementare un budget dinamico quando cambia il contesto.
- Evitare cache thrashing in caso di variazione del workload.
- Consentire strategie differenti fra prefill e decode.
- Ripristinare gli esperti caldi dopo il parking del modello, quando conveniente.

Metriche obbligatorie: hit rate per layer, byte trasferiti, eviction, costo dei miss e tempo di decode.

**Gate:** miglioramento misurato rispetto a placement statico, senza alterazione delle risposte.

### **T16 — Pipeline asincrona SSD → RAM → GPU**

- Implementare una coda bounded delle letture SSD.
- Utilizzare buffer pinned riutilizzabili.
- Sovrapporre I/O, trasferimenti PCIe e compute.
- Separare copy stream e compute stream CUDA.
- Utilizzare eventi per proteggere il ciclo di vita dei buffer.
- Implementare double/triple buffering dove vantaggioso.
- Gestire backpressure e cancellazione.
- Misurare separatamente latenza del disco e trasferimento GPU.
- Ridurre le letture speculative che non vengono utilizzate.

Pipeline ideale con sovrapposizione delle operazioni. Il routing MoE impone dipendenze che limitano il prefetch anticipato effettivo.

**Gate:** riduzione misurata del tempo trascorso dalla GPU in attesa di pesi.

### **T17 — Placement planner e profili hardware**

- Implementare un budget VRAM dinamico.
- Sottrarre memoria occupata da CUDA context, KV, GDN, MTP e workspace.
- Consentire un budget RAM configurabile.
- Contabilizzare separatamente memoria pinned e page cache.
- Selezionare automaticamente la quantità di esperti residenti.
- Stimare la memoria necessaria prima di accettare una nuova sessione.
- Prevedere modalità full-resident, hybrid e SSD-streamed.
- Prevenire OOM mediante admission control.

Valutare le modalità full-resident, hybrid e SSD-streamed con lo stesso `UD-Q6_K_XL`, nei limiti del budget hardware.

### **Simulatore del budget VRAM**

RAM installata

**32 GiB**

KV, stati e workspace GPU

**3 GiB**

Riserva visione / suite

**1 GiB**

Margine GPU

**1 GiB**

Mantenere Engram in RAM se disponibile

Collocazione teorica dei pesi routed MoE

VRAM

# **16.5 GB**

62% degli esperti per byte

RAM

# **10.1 GB**

Cache intermedia

Solo SSD

# **0.0 GB**

Cold experts

Stima semplificata basata sulle dimensioni Unsloth. Riserva 8 GB di RAM per sistema e runtime. La percentuale residente non equivale all'hit rate effettivo.

**Gate M2:** inferenza `UD-Q6_K_XL` entro budget hardware espliciti, senza OOM e con telemetria completa.

# **M3 — Ottimizzazione dell'inferenza CUDA**

Priorità P1 · Massimizzare le prestazioni reali su sm_86

### **T18 — Ottimizzazione del decode**

- Profilare i kernel con Nsight Systems e Nsight Compute.
- Misurare overhead di lancio, occupazione SM e banda VRAM.
- Riutilizzare i kernel fused già qualificati per Flash.
- Specializzare Q6_K e Q8_0 per hidden size 2048.
- Ridurre conversioni intermedie e copie ridondanti.
- Ottimizzare il routing GPU-resident.
- Ridurre il readback del router quando possibile.
- Implementare CUDA Graphs con buffer ad indirizzo stabile.
- Verificare invalidazione del grafo durante eviction e ripristino.

**Gate:** ogni ottimizzazione deve essere accompagnata da misure A/B e controlli numerici.

### **T19 — Ottimizzazione del prefill**

- Implementare grouped expert execution.
- Raggruppare token per esperto mantenendo il combine corretto.
- Riutilizzare gli expert ring già sviluppati.
- Valutare chunk da 128, 256, 512, 1024, 2048 e 4096.
- Selezionare dinamicamente il chunk in funzione della memoria.
- Prefetch basato sul working set osservato nel chunk precedente.
- Evitare il trasferimento anticipato indiscriminato degli esperti.
- Ottimizzare piccoli append di 1–64 token, frequenti nelle operazioni agentiche.

Il repository ExMekh ha già sperimentato strategie di prefetch ispirate a Strata, riscontrando anche regressioni sul primo prefill dovute ai trasferimenti inutilizzati. Questi risultati devono essere conservati, non ignorati durante il porting.

**Fonte:** [audit del prefill Flash](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/performance/qwen-flash-prefill-strata-20261008.md?utm_source=chatgpt.com).

### **T20 — Multi-Token Prediction**

Usare la testa MTP incorporata in `UD-Q6_K_XL`. Il draft Q8_0 pubblicato separatamente è disponibile per verifiche. [Guida Unsloth alla decodifica MTP](https://unsloth.ai/docs/models/qwen4#mtp-speculative-decoding)

- Implementare il caricamento dell'MTP incorporato.
- Verificare condivisione degli embedding.
- Riutilizzare il verifier Flash dopo generalizzazione della geometria.
- Implementare commit e rollback dei draft token.
- Verificare corretta gestione dello stato GDN.
- Studiare la condivisione degli indici QSA come in vLLM.
- Integrare MTP con la cache degli esperti.
- Confrontare draft depth 1, 2, 3 e 4.
- Introdurre depth adattiva secondo acceptance rate e costo dei trasferimenti.
- Mantenere la possibilità di disabilitare MTP per singola richiesta.

Unsloth riporta acceptance rate decrescenti aumentando il numero di draft token. Per questo motivo non conviene fissare arbitrariamente una profondità elevata.

**Gate:** MTP deve produrre un incremento netto dei token utili al secondo, conservando il contratto di sampling dichiarato.

### **T21 — Compressione e streaming della cache QSA**

- Misurare il costo reale per token del KV e dell'indexer.
- Valutare compressione FP8, INT8 e altre rappresentazioni compatibili.
- Separare cache QSA, stato GDN e stato MTP.
- Riutilizzare il KV streaming Flash.
- Gestire prefix caching e rewind.
- Aggiungere profili fino a 128K e 256K.
- Abilitare 1M soltanto dopo test di correttezza e verifica delle risorse.

**Gate M3:** scegliere automaticamente il profilo di inferenza più efficiente tra quelli qualificati, senza deteriorare il comportamento numerico.

### Progressi M3 · 4 dicembre 2026

- **T19**. L'oracle congelato rileva una discrepanza T=40 nel
  prefill routed Q6_K con operandi FP16. Dual-TF32 diventa il
  default per Q5_K/Q6_K e supera l'oracle. Il candidato GEMV per
  append da 9–31 righe accelera il prefill ma cambia il greedy a
  31 token. È stato ritirato dopo il tracciamento del router.
  [Audit e A/B](../performance/qwen4-35b/cuda-optimization.md)
- **T18**. Il riarmo router al replay riporta i readback da
  10.317 a 5.280 e la prova con eviction conserva i 40 step di
  logprob. I grafi restano opt-in per la regressione a 512 token.
  Il nuovo dot Q6_K guadagna il 13,4–14,6% a 512/1024 con
  full-logits bit-identici nell'A/B. Riuso e ripristino server
  esercitati con grafi attivi. Fusione HC Q8_0 verificata con
  logits identici, senza vantaggio stabile nel throughput. Restano
  aperti la specializzazione routed Q8_0 e il bypass per layer residenti. [Audit, profilo e A/B](../performance/qwen4-35b/cuda-optimization.md)
- **T20**. RMS della testa NextN per stream HC qualificato
  nell'oracle CUDA. Un binario pilota con una o due proposte
  riproduce tutti gli ID greedy su due prompt, con vantaggio a
  freddo sulla sequenza numerica e perdita sulla prosa. Guard di produzione
  ancora attivo. [Audit e risultati del pilota](../performance/qwen4-35b/mtp.md)
- **T21**. KV paginato FP16 identico al residente al prefill e dopo
  24 forward decode, su profilo con page miss reali. Completati 131.072
  token effettivi, ripristino server e primo oracle INT8/FP8. Il
  profilo 256K raggiunge 262.112 token di prompt più 16 decode.
  A 1M è verificata l'ammissione con prompt breve. Il gate a
  contesto pieno e la compressione restano aperti.
  [Profilo e confronto numerico](../performance/qwen4-35b/cuda-optimization.md)
- **Bundle contro 268628d**. Prefill caldo +63,2% a 512 e +60,9%
  sugli append da 512 a frontier 1024. Decode caldo +20,0% e +20,1%.
  Gate M3 ancora aperto per profondità MTP maggiori e contesto 1M
  effettivo. Report e modifiche rimangono locali.

# **M4 — Integrazione delle funzionalità agentiche**

Priorità P1 · Riutilizzare il contratto Qwen3.8-27B già verificato

Questa milestone è essenziale per evitare che Qwen4 diventi soltanto un buon modello conversazionale.

ExMekh-core dispone già di un'architettura agentica che separa l'engine di inferenza da ExMekh-Lib, utilizza registry statici delle capability e consente di ripristinare il parent dopo l'esecuzione di una skill.

Riferimenti interni:

- [Contratto Agentic API](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/agentic/agent-api.md?utm_source=chatgpt.com).
- [Compatibilità Qwen3.8-27B](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/architecture/qwen38-compatibility.md?utm_source=chatgpt.com).
- [Architettura ExMekh](https://github.com/DanieleFlo/ExMekh-core/blob/main/README.md?utm_source=chatgpt.com).

### **T22 — Tokenizer e chat template**

- Importare il tokenizer Qwen4 ufficiale.
- Verificare tokenizzazione identica al riferimento, non soltanto il testo renderizzato.
- Identificare tutti i control token.
- Implementare system, user, assistant e tool messages.
- Supportare reasoning `off`, `low`, `high`, `xhigh`.
- Implementare preserve-thinking secondo il contratto ufficiale.
- Gestire prompt caching e prefix invariance.
- Evitare che testo ordinario possa essere interpretato come control token.

**Gate:** equivalenza dei token ID per tutti i template e i casi speciali previsti.

### **T23 — Tool calling nativo Qwen4**

- Analizzare il parser Qwen4 di vLLM.
- Confrontare il protocollo con quello Flash-Next.
- Valutare compatibilità con il percorso DSML di Qwen27.
- Implementare un adapter verso gli oggetti API esistenti.
- Supportare tool singoli, multipli e paralleli.
- Validare argomenti contro JSON Schema.
- Integrare constrained decoding dei nomi consentiti.
- Preservare il comportamento fail-closed.
- Gestire tool call incomplete, interrotte o malformate.

La scelta fra protocollo nativo Qwen4 e adattamento DSML deve essere basata su equivalenza e successo agentico, non sulla sola comodità implementativa.

**Gate:** nessuna emissione eseguibile di tool non autorizzati; corretta ricostruzione delle chiamate e degli argomenti.

### **T24 — Responses API e modalità streaming**

- Integrare Qwen4 nell'API OpenAI-compatible.
- Supportare le Responses API già utilizzate da ExMekh-Lib.
- Separare eventi di reasoning, testo, tool call e risultati.
- Implementare cancellazione e backpressure.
- Conservare `agent_context_id`.
- Integrare `allowed_tools` e `allowed_skills`.
- Esporre le capability realmente supportate dal modello.
- Gestire ripresa dopo errori o disconnessione.

**Gate:** l'agente esistente può utilizzare Qwen4 senza modificare la propria semantica operativa.

### **T25 — Checkpoint completo dello stato Qwen4**

Il checkpoint non deve contenere soltanto il KV.

Deve preservare tutti gli stati necessari alla ripresa esatta o numericamente equivalente del modello.

| Componente            | Necessità                            |
| --------------------- | ------------------------------------ |
| KV cache QSA          | Obbligatorio                         |
| Stato indexer QSA     | Obbligatorio                         |
| Stato ricorrente GDN  | Obbligatorio                         |
| Convoluzione causale  | Obbligatorio                         |
| Contesto N-gram e PLE | Obbligatorio                         |
| Posizioni RoPE/mRoPE  | Obbligatorio                         |
| Stato MTP             | Se abilitato                         |
| Sampler/RNG           | Secondo contratto di riproducibilità |
| Identità immagini     | Se presenti                          |
| Stato grammatica/tool | Se applicabile                       |
| Ranking esperti       | Opzionale, prestazionale             |

- Versionare il formato dei checkpoint.
- Includere fingerprint del modello e della quantizzazione.
- Rifiutare restore incompatibili.
- Implementare checkpoint RAM e SSD.
- Verificare restore su buffer GPU con indirizzi differenti.
- Gestire checkpoint atomici e cancellazione.

**Gate:** stessa continuazione logica prima e dopo parking, restore, rewind e ritorno da una skill.

### **T26 — Skill gerarchiche e nested execution**

- Salvare lo stato parent prima di aprire una skill.
- Implementare la modifica incrementale delle capability.
- Supportare skill annidate.
- Conservare il registry statico.
- Ripristinare il parent senza full prefill quando possibile.
- Aggiungere soltanto il risultato della skill al contesto parent.
- Gestire errori, timeout, cancellazione e compaction.
- Verificare che nessuna history privata del child venga accidentalmente reinserita.

**Gate M4:** superamento degli stessi workflow agentici già qualificati su Qwen3.8-27B.

### Registro M4 · 2026-12-07

- **T22**. Template Python ufficiale riprodotto per il testo negli endpoint
  Chat Completions e Responses. Dodici casi live coincidono token per token.
- **T23**. XML nativo con delimitatori riconosciuti per ID campionato,
  validazione JSON Schema e allowlist. Superati i casi singoli, multipli,
  letterali, non autorizzati e interrotti.
- **T24**. Responses e SSE verificati con flussi separati, ripresa dopo
  disconnessione e riuso del prefisso pubblico dopo riavvio. Le capability
  dichiarano MTP disabilitato e la durata dei binding privati nel processo.
- **T25**. Checkpoint completo con identità GGUF e PLE. Restore RAM e SSD
  cross-session con una continuazione bit-exact su tutti i 248.320 logit.
- **T26**. Delega, skill annidate, variazioni dell'allowlist, ritorno e
  compaction verificati su CUDA. Quattro workflow live ExMekh-Lib superati.

[Protocollo, riferimenti e verifiche](../diagnostics/qwen4-35b-agentic.md).

# **M5 — Visione nativa e comprensione multimodale**

Priorità P2 · Qwen4 Vision-Language

## **5. Struttura del vision encoder**

| Parametro                | Valore |
| ------------------------ | ------ |
| Vision transformer depth | 27     |
| Vision hidden size       | 1152   |
| Intermediate size        | 4304   |
| Attention heads          | 16     |
| Patch size               | 16     |
| Temporal patch size      | 2      |
| Spatial merge size       | 2      |
| Output projection        | 2048   |
| Image token ID           | 248056 |
| Video token ID           | 248057 |

Fonte: [config.json ufficiale](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json?utm_source=chatgpt.com).&#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Qwen/Qwen4-35B-A3B at main



### **T27 — Loader del vision encoder**

- Aggiungere il projector F16 specifico di Qwen4.
- Validare il fingerprint del projector.
- Adattare il backend visivo Qwen27/Flash esistente.
- Generalizzare la dimensione di output a 2048.
- Verificare tutte le shape del vision transformer.
- Impedire l'utilizzo accidentale del projector Flash o Qwen27.
- Implementare caricamento lazy del vision encoder.

**Gate:** embeddings visivi confrontabili con quelli di llama.cpp e del processor ufficiale.

### **T28 — Image preprocessing e integrazione nel grafo**

- Implementare resize e normalizzazione ufficiali.
- Verificare patch extraction e spatial merge.
- Supportare aspect ratio differenti.
- Integrare image token e visual embeddings.
- Gestire correttamente mRoPE interleaved.
- Supportare più immagini nella stessa richiesta.
- Gestire immagini inserite dopo tool response.
- Introdurre cache degli embeddings per immagini identiche.

**Gate:** confronto numerico e funzionale su immagini, screenshot, grafici e documenti.

### **T29 — PDF, documenti e video**

- Riutilizzare il percorso PDF già presente nell'agente.
- Combinare estrazione testuale e rendering visivo delle pagine.
- Definire limiti di risoluzione e visual token.
- Supportare selezione delle pagine.
- Implementare campionamento dei frame video.
- Gestire temporal grid e posizione temporale.
- Supportare cancellazione di elaborazioni lunghe.
- Misurare memoria e latenza per numero di immagini/frame.

**Gate:** analisi affidabile degli input multimodali, con risorse limitate e senza perdita dello stato agentico.

### **T30 — Parking e ripristino per la visione**

- Stimare la memoria necessaria prima di caricare l'encoder.
- Liberare temporaneamente cache esperti fredda.
- Ridurre la cache residente solo se necessario.
- Conservare gli stati di inferenza indispensabili.
- Eseguire l'encoder.
- Liberare i buffer visivi temporanei.
- Ripristinare il working set Qwen4.
- Evitare il reload completo del modello quando basta trasferire pochi esperti.

**Gate M5:** lettura delle immagini nativa e operativa dall'agente, non soltanto dalla CLI.

### Registro M5 · 2026-12-07

- **T27**. Projector F16 congelato dal manifest T00, validato tramite
  SHA-256 e caricato su CUDA alla prima immagine. Embedding da 2.048
  valori confrontati con Transformers e llama.cpp a pesi GGUF identici.
- **T28**. Riutilizzati preprocessing Qwen3-VL, posizioni mRoPE e cache
  embedding. Il test live copre immagini singole, due aspect ratio e un
  risultato tool con immagine. Il replay completo e la continuazione
  live ora conservano lo stesso numero di token inclusi i delimitatori
  visivi. I risultati tool con immagini seguono l'ordine delle
  chiamate anche quando arrivano in ordine inverso.
- **T30**. Preflight CUDA dello spazio per projector e workspace.
  Con la suite attiva prova prima la cache degli esperti e usa il parking
  del grafo come fallback. In un test isolato sotto pressione libera
  1,50 GiB di esperti, conserva la sessione e preserva tutti i 248.320
  logit di un prefisso da 7.000 token.
- **T29**. Verificato dall’agente un PDF di due pagine renderizzate
  e inviate in ordine via Responses. Restano aperti estrazione
  testuale, selezione pagine e video nativo.
- **T31**. L'ammissione della suite riceve stime separate per cache
  ricaricabile e sessione con checkpoint. [Primi test e misure](../performance/qwen4-35b/native-suite.md).

[Fonti, numerica e test live](../diagnostics/qwen4-35b-vision.md).

# **M6 — Generazione immagini e suite multimodale**

Priorità P2 · Gestione unificata di modelli specializzati

Qwen4 comprende immagini e video, ma **non è un generatore nativo di immagini**.

ExMekh deve mantenere la propria architettura multimodello, utilizzando Qwen4 come orchestratore e Qwen-Image-2.1-Turbo come generatore/editor.

Ho verificato la [documentazione della suite nativa](https://github.com/DanieleFlo/ExMekh-core/blob/main/docs/architecture/native-suite-release.md?utm_source=chatgpt.com): sono già presenti percorsi C/CUDA per Qwen-Image-2.1-Turbo ed EmbeddingGemma-2, oltre a meccanismi di pianificazione delle risorse. I gate estesi di qualità visiva e rilascio sono ancora aperti.

Non bisogna quindi reimplementare questi modelli, ma estendere la loro integrazione al nuovo LLM.

### **T31 — Integrazione Qwen4 con il memory planner della suite**

- Estendere il planner esistente per il profilo Qwen4.
- Conoscere la dimensione effettiva di ogni risorsa residente.
- Introdurre costi di trasferimento stimati e misurati.
- Distinguere risorse eliminabili da stati che richiedono checkpoint.
- Valutare il costo dell'intera operazione, incluso il ritorno al LLM.
- Evitare eviction globale quando basta liberare cache parziale.
- Garantire ownership esclusiva dei buffer.
- Gestire admission control per più richieste concorrenti.

### **T32 — Generazione e editing tramite Qwen-Image-2.1-Turbo**

- Rendere disponibile il tool di generazione immagini a Qwen4.
- Supportare prompt, dimensioni, seed e parametri ammessi.
- Supportare editing da immagine sorgente.
- Integrare immagini di riferimento.
- Salvare lo stato agentico prima dell'operazione.
- Liberare la quantità minima di VRAM necessaria.
- Eseguire il percorso nativo della suite.
- Ripristinare Qwen4.
- Restituire immagini e metadati come risultato tipizzato del tool.
- Consentire a Qwen4 di analizzare visivamente l'immagine generata.

**Gate:** workflow completo generazione → analisi → eventuale correzione → risposta finale.

### **T33 — Streaming dei pesi Qwen-Image**

- Riutilizzare i profili DiT residenti e streamed esistenti.
- Confrontare streaming per blocco e per gruppo di blocchi.
- Separare memoria text encoder, DiT e VAE.
- Conservare gli embedding testuali quando riutilizzabili.
- Implementare prefetch del blocco successivo.
- Limitare i buffer pinned.
- Verificare formati storage Q8 con compute BF16, ove qualificati.
- Non promuovere quantizzazioni alternative senza verifica visiva.

La priorità non è ottenere il massimo numero di iterazioni al secondo sacrificando qualità, ma ridurre il costo complessivo del workflow multimodale.

### **T34 — EmbeddingGemma-2**

- Rendere accessibile la suite embedding a Qwen4.
- Supportare testo, immagini, video e audio nei formati già implementati.
- Riutilizzare i pesi residenti nelle richieste ravvicinate.
- Implementare caricamento selettivo dei rami necessari.
- Consentire eviction parziale degli esperti LLM.
- Conservare le dimensioni embedding supportate.
- Integrare retrieval e ricerca semantica nella pipeline agentica.

**Gate:** ricerca multimodale funzionante senza necessità di riavviare il server LLM.

### **T35 — Scheduler unificato multimodello**

Introdurre un contratto comune di esecuzione per tutte le operazioni native.

```
/* API concettuale proposta. */
int resource_plan_operation(
    const operation_request *request,
    memory_plan *plan
);

int resource_acquire(
    const memory_plan *plan,
    resource_lease *lease
);

int model_suspend(model_session *session);
int model_resume(model_session *session);

int resource_release(resource_lease *lease);
```

- Supportare un modello principale e più servizi ausiliari.
- Pianificare load, eviction, parking e restore.
- Impedire deadlock e doppie allocazioni.
- Garantire cleanup dopo cancellazione o errore.
- Conservare cache calde quando economicamente conveniente.
- Gestire code di operazioni e priorità.
- Esportare telemetria al frontend.
- Consentire un fallback conservativo in caso di previsione errata.

### **T36 — Ottimizzazione delle transizioni fra modelli**

Esempio di workflow su una singola RTX 3090

Qwen4 reasoning

Parking selettivo

Qwen-Image generation

Visione / verifica

Ripristino Qwen4

Pesi LLM

Stati

Modelli ausiliari

Distribuzione illustrativa, non misurata. La memoria effettiva è determinata dal planner.

- Misurare tempo di parking completo e parziale.
- Misurare il costo del reload degli esperti.
- Preservare statistiche del working set.
- Anticipare il ripristino dei pesi LLM quando termina il modello ausiliario.
- Studiare mantenimento di un sottoinsieme hot del LLM durante le operazioni della suite.
- Confrontare checkpoint RAM e SSD.
- Eliminare reload e ricompilazioni CUDA Graphs evitabili.
- Misurare transizioni ripetute e frammentazione della memoria.

**Gate M6:** workflow multimodello ripetibili senza OOM, memory leak, perdita del contesto o riavvio del processo.

### Registro M6 · 2026-12-07

- **T31**. Il planner CUDA confronta il costo di ricaricare fino a quattro
  gruppi freddi di esperti (512 MiB / 1 GiB / 2 GiB / 4 GiB, entro metà
  della capacità eleggibile) con quello dei profili nativi, evitando la
  frammentazione delle arene di coda (`eligible_arenas` stabile tra 57 e 91).
  Nel giro live Image raggiunge la variante 4 liberando 5,37 GB per generare
  e 5,97 GB per editare (7,52 GB sotto limite 20 GiB) senza parcheggiare la
  sessione.
- **T32**. Tool call per generazione ed editing verificate con Qwen4,
  seed 17 e riferimento PNG tramite file ID. La generazione scende da
  54,60 s (120,26 GB H2D) a 36,22 s (80,57 GB H2D, PNG identico) e l'edit
  a 38,15 s (78,83 GB H2D). La ripresa dopo generazione riusa 2.793 token
  e la ripresa dopo edit riusa 2.976 token in full replay.
- **T33**. La variante DiT 4 riduce il trasferimento H2D del 33,0% rispetto
  alla baseline a PNG identico. Restano aperti come ottimizzazioni ulteriori
  del backend immagine il prefetch CUDA dei blocchi, il riuso dei conditioning
  tra richieste e la qualifica di storage alternativo a BF16.
- **T34**. Suite `tests.test_suite_embedding_tools_e2e` superata **8/8 OK**
  sia a budget standard (27,85 s) sia con limite esplicito a 20 GiB
  (29,70 s, zero HTTP 503). `test_07` riusa tutti i 530 token KV nel replay
  completo grazie a `qwen4_35b_raw_calls` (da `tool_memory`) e a
  `REUSE_RESPONSES_VISIBLE` sul confine di controllo `<|im_end|>\n`.
- **T35–T36**. Qualificata la coda a priorità interattiva (chat/embedding/file
  prima delle immagini in coda, con tetto anti-starvation di 3 sorpassi) sia
  in unit test sia live su RTX 3090 (`embed` e `chat` completano 15–19 s prima
  di una seconda generazione accodata). Qualificate transizioni ripetute
  `LLM → Image → Vision → Embedding → LLM` a contesto 4K (3 cicli) e 16K
  (2 cicli) senza OOM, leak, parking o frammentazione arene, con misure di
  reload H2D (5,98–7,48 GB sul turno successivo) e PNG bit-exact.

[Audit, configurazione e verifiche](../performance/qwen4-35b/native-suite.md).

# **M7 — Integrazione nel prodotto ExMekh**

Priorità P2 · Rendere utilizzabili le nuove capacità

### **T37 — Downloader e catalogo modelli**

- Estendere `download_model.sh`.
- Registrare `UD-Q6_K_XL` come unica variante Qwen4 nel catalogo.
- Gestire download multishard e resume.
- Verificare checksum e spazio libero.
- Scaricare entrambi gli shard del modello, incluso quello dell’Engram Q8_0.
- Consentire download opzionale vision encoder.
- Evitare copie duplicate fra profili.
- Integrare il catalogo con il managed server.

Profili CLI proposti, da implementare:

```
./download_model.sh qwen4-q6
./download_model.sh qwen4-vision
```

### **T38 — Configurazione e launcher**

- Estendere `start-ds4-server.sh`.
- Supportare la selezione del modello e usare `UD-Q6_K_XL` per Qwen4.
- Configurare budget VRAM e RAM.
- Configurare modalità SSD streaming.
- Configurare context size e prefill chunk.
- Consentire override MTP e vision.
- Implementare rilevamento hardware.
- Ripristinare l'ultimo profilo funzionante.

Esempio del contratto configurabile desiderato, non ancora implementato:

```
{
  "model_profile": "qwen4-35b",
  "quantization": "UD-Q6_K_XL",
  "context_size": 32768,
  "memory": {
    "policy": "tiered",
    "vram_budget_gib": 22,
    "ram_budget_gib": 24,
    "ssd_streaming": true,
    "expert_cache": "adaptive",
    "engram_storage": "auto",
    "engram_quant": "Q8_0"
  },
  "mtp": {
    "enabled": true,
    "draft_depth": "auto"
  },
  "vision": {
    "enabled": true,
    "lazy_load": true
  },
  "native_suite": {
    "enabled": true,
    "parking": "adaptive"
  }
}
```

### **T39 — Frontend Agent**

- Aggiungere Qwen4 alla selezione dei modelli.
- Mostrare i requisiti stimati del profilo `UD-Q6_K_XL`.
- Mostrare contesto massimo stimato per profilo.
- Visualizzare reasoning effort.
- Visualizzare stato SSD/RAM/VRAM.
- Mostrare avanzamento download e caricamento.
- Esporre metriche di prefill e decode.
- Mostrare stato del parking e del ripristino.
- Integrare gli output visivi nella conversazione.
- Gestire segnalazione delle feature non disponibili.

### **T40 — Compatibilità ExMekh-Lib**

- Verificare il contratto Responses API.
- Verificare tool e skill registry.
- Verificare nested execution.
- Verificare gli eventi multimodali.
- Verificare cancellazione e retry.
- Aggiornare la wheel soltanto se necessario.
- Mantenere compatibilità con Qwen27 e Flash.

**Nota:** il repository distribuisce ExMekh-Lib come wheel sotto `agent/wheels/`, ma non contiene il suo intero sorgente di sviluppo. Le eventuali modifiche alla libreria richiedono il repository corrispondente.

### Registro M7 · 2026-12-07

Integrazione di `Qwen4-35B-A3B` (`UD-Q6_K_XL` come unica variante GGUF) nel prodotto ExMekh completata (T37–T40):

- **T37 (Downloader e catalogo gestito)**. Esteso `download_model.sh` con i target pinnati `qwen4-q6` (alias `qwen4-35b`, entrambi gli shard `00001-of-00002` + `00002-of-00002` Engram Q8_0 da `unsloth/Qwen4-35B-A3B-GGUF` rev `85a51187d937d87d799be9a10fa30732ee31432c`) e `qwen4-vision` (alias `qwen4-35b-vision`, `mmproj-F16.gguf` salvato come `mmproj-Qwen4-35B-A3B-F16.gguf`), con verifica di spazio libero, dimensione e SHA-256 senza duplicazioni. Estesi `tools/managed_catalog.py`, `tools/managed_memory.py`, `tools/managed_worker.py` e `tools/managed_server.py` per modelli multi-shard (download/import/apply/remove atomici, geometria `qwen4_35b_graph_bytes` fino a 262.144 token, MTP disattivato in produzione con motivazione esplicita, supporto `vision`, `images` e `embeddings` in modalità `tiered`). Verificato con `tests/test_model_download.py` e `tests/test_managed_core.py` (45/45 OK).
- **T38 (Configurazione e launcher)**. Aggiunto `config/qwen4-35b-cuda-standard.env` e il profilo `DS4_MODEL_PROFILE=qwen4-35b` (alias `qwen4`) in `start-ds4-server.sh` con default `--no-mtp`, `--ctx 65536`, scaling automatico di `--prefill-chunk` (`2048`/`1024`/`512`), budget VRAM/RAM/memory-mode (`DS4_MEMORY_MODE`, `DS4_VRAM_BUDGET`, `DS4_RAM_BUDGET`, `DS4_SSD_STREAMING`), override `DS4_MTP`/`DS4_VISION_MODEL`, verifica fail-fast dello shard 2 prima del build e ripristino profilo gestito. Verificato con `tests/test_flash_launcher.py` (21/21 OK).
- **T39 (Frontend Agent)**. Aggiornati `agent/src/exmekh_agent/ui/settings/setup_pages.py`, `core_views.py`, `config/texts/system_settings.json`, `config/execution.py` e `exmekh_bridge/providers/provider_context.py` per mostrare il motivo della disattivazione MTP di Qwen4-35B nel wizard, il conteggio file e la conferma di rimozione per modelli multi-shard, e l'alias `reasoning_effort=off` allineato a `none` (insieme a `low`, `medium`, `high`, `xhigh`). Verificato con `agent/tests/test_core_setup_e2e.py` (22/22 Playwright E2E OK) e l'intera suite unitaria CPU `agent/tests/` (1.286 passed, 0 failed).
- **T40 (Compatibilità ExMekh-Lib)**. Verificata live su RTX 3090 contro `ds4-server-suite` avviato da `start-ds4-server.sh --manual` (`DS4_MODEL_PROFILE=qwen4-35b`, `ctx=65536`, suite nativa attiva): `tests/test_qwen4_35b_exmekh_live.py` (4/4 OK in 33,6 s: contratto `/v1/models`, Responses API `none`/`low`, tool + multi-step roundtrip, vision + embedding nativi, cancellazione mid-stream e retry) e `tests/test_suite_exmekh_live.py` (2/2 OK in 107,6 s: tool registrato `DeepTools` `generate-image` con continuazione in cache e preview scaling). Nessuna modifica richiesta alla wheel `ExMekh-Lib`; invariata la compatibilità con `qwen27` e `flash`.

# **M8 — Benchmark, qualificazione e release**

Priorità P0 per i gate di correttezza · P3 per le ottimizzazioni avanzate

### **T41 — Benchmark della gerarchia di memoria**

A parità di prompt e contesto, misurare `UD-Q6_K_XL` con Engram su SSD e RAM, cache degli esperti fredda e calda e streaming da RAM e SSD. Misurare l’effetto dell’MTP e qualificare visione e suite agentica.

Per ciascun test registrare:

- Prefill, decode, TTFT e inter-token latency p50/p95.
- Hit rate per layer.
- Byte SSD/token e PCIe/token.
- Tempo di attesa I/O.
- Peak VRAM e RAM effettiva.
- Acceptance rate MTP.
- Consumo energetico.
- Output e correttezza numerica.

### Registro M8 (T41) · 2026-12-07

- **T41 (Benchmark della gerarchia di memoria)**. Eseguita su RTX 3090 la matrice completa su `UD-Q6_K_XL` (`ctx=2048`, `chunk=512`, `gen=64`, cold/warm): Engram `pread` (`54,21 t/s` warm, ITL p50/p95 `18,32/19,27 ms`), `cached` (`54,63 t/s`, cold `+7,6%`), `mmap` (`55,28 t/s`, p50 `17,83 ms`), RAM streaming `4G/8G` (`22,0–22,5 t/s`, `3,46 MiB/tok` SSD, **15× meno traffico SSD** rispetto a `ssd-streamed`, peak VRAM `9.017 MiB`) e SSD streaming `4G/0` (`22,0 t/s`, `141 MiB` RAM pinned, `51,92 MiB/tok` SSD/PCIe). Parità numerica bit-exact (`max_abs_diff = 0.0e+00` su 248.320 logit) in tutte e 5 le configurazioni. Report completo in [memory-hierarchy.md](../performance/qwen4-35b/memory-hierarchy.md).

### **T42 — Qualificazione delle prestazioni RTX 3090**

Come obiettivi esplorativi iniziali, non come prestazioni già raggiunte:

Target ingegneristici di decode a contesto moderato, senza MTP

**Q6 RAM/VRAM**

35–65 t/s

**Q6 SSD streaming**

15–40 t/s

Questi intervalli riprendono le stime preliminari della precedente analisi, ma non devono essere utilizzati come criterio rigido di release prima di conoscere il working set reale di Qwen4.

- Confrontare ExMekh con llama.cpp sulla stessa macchina. Includere InferSSD se supporta gli stessi shard UD-Q6_K_XL.
- Utilizzare la stessa quantizzazione.
- Separare risultati cold e warm.
- Alternare almeno cinque coppie A/B per le ottimizzazioni.
- Registrare frequenze, temperature e power limit.
- Evitare confronti con benchmark B200 o H200 spacciandoli per risultati Ampere.
- Promuovere soltanto ottimizzazioni con vantaggio riproducibile.

### **T43 — Benchmark agentici**

- Eseguire benchmark BFCL per il tool calling.
- Preparare un corpus interno di task di coding.
- Misurare workflow multi-step.
- Misurare skill annidate.
- Misurare recupero dopo errori.
- Misurare uso corretto delle capability.
- Confrontare Qwen27, Flash e Qwen4 `UD-Q6_K_XL`.
- Confrontare agenti con history piatta e gerarchica.
- Misurare task completati, token prodotti, tempo totale e retry.

La metrica principale dovrebbe diventare il **tempo necessario per completare correttamente un task**, non soltanto i token al secondo.

### **T44 — Benchmark multimodali**

- OCR e lettura screenshot.
- Comprensione di grafici e tabelle.
- Analisi PDF multipagina.
- Analisi di più immagini.
- Generazione immagini.
- Editing con preservation.
- Analisi dell'immagine generata.
- Retrieval multimodale.
- Transizioni ripetute fra LLM e suite.
- Verifica dei gate di qualità visiva ancora aperti nel progetto.

### **T45 — Stress test e regressioni**

- Eseguire sessioni prolungate.
- Eseguire almeno 100 cicli consecutivi di suspend/resume.
- Eseguire ripetute alternanze fra chat e generazione immagini.
- Simulare RAM e VRAM insufficienti.
- Simulare errori I/O e shard mancanti.
- Verificare cancellazione durante lettura SSD.
- Verificare checkpoint corrotti.
- Verificare assenza di memory leak.
- Eseguire regressioni Qwen27, Flash e native suite.
- Documentare backend non verificati, inclusi Metal e ROCm se non testati.

### **T46 — Release e documentazione**

- Aggiornare README e catalogo modelli.
- Pubblicare benchmark riproducibili.
- Documentare profili consigliati.
- Documentare parametri avanzati.
- Pubblicare il registro delle ottimizzazioni mantenute e rifiutate.
- Aggiornare attribution e licenze.
- Separare feature implementate, testate e qualificate.
- Registrare tutte le limitazioni ancora aperte.

# **Parte III — Ordine di esecuzione**

## **6. Dipendenze fra milestone**

I test numerici e di regressione accompagnano tutte le milestone; M8 raccoglie la qualificazione finale.

## **7. Tracker operativo**

| Milestone | Evidenze disponibili |
| --- | --- |
| M0 — Audit e baseline | [Compatibilità](../architecture/qwen4-35b-compatibility.md), [oracle](../diagnostics/qwen4-35b-oracles.md), [baseline](../performance/qwen4-35b/baseline.md) |
| M1 — Inferenza nativa | [Loader](../diagnostics/qwen4-35b-loader.md), [runtime testuale](../diagnostics/qwen4-35b-text-runtime.md) |
| M2 — Memory engine | [Architettura della memoria](../architecture/qwen4-memory-engine.md) |
| M3 — CUDA e MTP | [CUDA](../performance/qwen4-35b/cuda-optimization.md), [MTP sperimentale](../performance/qwen4-35b/mtp.md) |
| M4 — Funzionalità agentiche | [Diagnostica agentica](../diagnostics/qwen4-35b-agentic.md) e registro M4 |
| M5 — Visione multimodale | [Diagnostica vision](../diagnostics/qwen4-35b-vision.md) e registro M5 |
| M6 — Native suite | [Qualificazione delle transizioni](../performance/qwen4-35b/native-suite.md) e registro M6 |
| M7 — Integrazione prodotto | Registro M7 per T37–T40 |
| M8 — Benchmark e release | [Matrice memoria T41](../performance/qwen4-35b/memory-hierarchy.md), [qualificazione RTX 3090](../performance/qwen4-35b/m8-qualification.md) e registro dei gate residui. |

### Registro T42–T46 · 2026-12-07

| Task | Evidenze e gate residui |
| --- | --- |
| T42 | Completate cinque coppie con llama.cpp e cinque con InferSSD sulla RTX 3090 usando gli stessi shard Q6. Nel primo confronto, ExMekh e llama.cpp impiegano 14,83 s e 9,82 s a processo nuovo, 8,15 s e 9,75 s a pesi caldi. Nel secondo, ExMekh e InferSSD impiegano 14,60 s e 4,07 s a processo nuovo, 8,27 s e 3,70 s a pesi caldi. Le continuazioni differiscono. [Configurazioni e misure](../performance/qwen4-35b/m8-qualification.md#confronti-esterni-t42) |
| T43 | Il nuovo giro funzionale passa Quick Chat, Deep Agent con tool, lettura PDF e compattazione, con timeout residui nei workflow file. L'audit complessivo segnala quattro prefill a freddo e scritture KV lente. Restano BFCL, corpus comparativo sui tre modelli e confronto fra history piatta e gerarchica. [Giro agent live](../performance/qwen4-35b/m8-qualification.md#agent-live) |
| T44 | Il [registro M6](../performance/qwen4-35b/native-suite.md) copre generazione, editing, vision, retrieval e transizioni ripetute. Il giro RTX 3090 a 131.072 passa OCR e lettura grafico, ordine di due immagini, PDF, retrieval multimodale e recupero dei 16 fatti oltre 31K token. La suite HTTP nativa passa 7/7. Restano tre gate Playwright per routing e generazione nell'Agent, il corpus esteso e la qualificazione della qualità visiva. [Evidenze](../performance/qwen4-35b/m8-qualification.md#contesto-lungo-e-multimodalità-t44) |
| T45 | Su `sm_86` passati 100 cicli consecutivi di park/resume con fronte bit-exact e capacità stabili. Verificati errore `EIO`, cancellazione durante lettura Engram, retry greedy e rifiuto del budget VRAM insufficiente. Passano il gate QSA e tre regressioni live Qwen27. Restano la regressione Flash Next Q2, la gestione dei frame delle skill dopo timeout, e le qualificazioni Metal e ROCm. [Riproduzione e misure](../performance/qwen4-35b/m8-qualification.md#stress-test-e-regressioni-t45) |
| T46 | Il [README](../../README.md#qwen4-35b-a3b-on-cuda) documenta il profilo CUDA, i download, i parametri, i report riproducibili e l'attribuzione. La [qualificazione](../performance/qwen4-35b/m8-qualification.md) registra risultati e gate residui. La release resta aperta. |

Il gate T45 verifica l'uguaglianza bit per bit del fronte di inferenza e la
capacità registrata della sessione dopo ogni ripristino. Riporta a parte il
tempo cumulativo di parking e ripristino.

```bash
make CUDA_ARCH=sm_86 tests/test_agentic_checkpoint
DS4_TEST_MODEL=gguf/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  DS4_AGENTIC_FAST=1 DS4_QWEN4_PARK_CYCLES=100 ./tests/test_agentic_checkpoint
```

## **8. Priorità delle fonti da analizzare durante lo sviluppo**

| Componente           | Fonte primaria      | Fonte secondaria  |
| -------------------- | ------------------- | ----------------- |
| Grafo matematico     | Transformers        | NeMo              |
| Loader GGUF          | llama.cpp           | Unsloth           |
| Tipi di tensore UD-Q6_K_XL | llama.cpp | GGML/MMQ |
| Engram SSD           | vLLM                | DS4               |
| Expert SSD streaming | InferSSD            | DS4               |
| Cache GPU esperti    | ExMekh Flash        | Strata            |
| Prefill              | ExMekh Flash        | Strata            |
| Decode               | ExMekh CUDA         | llama.cpp         |
| MTP                  | llama.cpp / vLLM    | ExMekh Flash      |
| QSA                  | vLLM                | Transformers      |
| Tool calling         | Qwen ufficiale      | vLLM              |
| Checkpoint agentici  | ExMekh Qwen27       | ExMekh Flash      |
| Visione              | llama.cpp           | ExMekh Qwen27     |
| Image generation     | ExMekh native suite | Modello ufficiale |
| Memory planner       | ExMekh native suite | InferSSD          |

## **9. Documentazione interna da produrre**

Suggerisco questa organizzazione dei nuovi documenti, mantenendo le convenzioni già presenti nel repository:

```
docs/
├── architecture/
│   ├── qwen4-35b-compatibility.md
│   ├── qwen4-memory-engine.md
│   ├── qwen4-native-suite.md
│   └── qwen4-upstream-provenance.md
├── agentic/
│   └── qwen4-agentic-contract.md
├── performance/
│   └── qwen4-35b/
│       ├── README.md
│       ├── baseline.md
│       ├── q6-streaming.md
│       ├── expert-cache.md
│       ├── cuda-optimization.md
│       ├── mtp.md
│       └── multimodal-workflows.md
└── roadmap/
    └── qwen4-35b-integration.md
```

# **Considerazioni progettuali finali**

Le tre innovazioni che prioritizzerei nello sviluppo di ExMekh sono:

**1. Qwen4 UD-Q6_K_XL come unico profilo supportato.** Qualificare lo streaming selettivo e la cache adattiva su RTX 3090.

**2. Memory planner realmente unificato.** La gestione SSD/RAM/VRAM non dovrebbe rimanere una caratteristica esclusiva di Flash, ma diventare una componente trasversale a Qwen4, Qwen27, Qwen-Image, vision encoder ed EmbeddingGemma, preservando i kernel specializzati per ciascuna architettura.

**3. Ottimizzazione dell'intero ciclo agentico multimodale.** L'obiettivo finale non è soltanto generare a 50 token/s, ma poter ragionare, leggere immagini, eseguire tool, delegare skill, generare immagini, valutarle e riprendere il ragionamento sulla stessa RTX 3090, senza full reload e full prefill inutili.

La roadmap contiene **47 task distribuiti in 9 milestone**. Il registro operativo riporta le implementazioni e i gate aperti. Le misure T41 su RTX 3090 restano il riferimento del ramo. Il confronto con Strata richiede la verifica della sua copertura Qwen4.
