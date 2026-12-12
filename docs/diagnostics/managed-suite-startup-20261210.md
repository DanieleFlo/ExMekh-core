# Avvio gestito Qwen4-35B con la suite nativa

## Profilo prima dell'intervento

Baseline DS4 `a3545906b4a6d0afb3e9aa6a1145ea213e59f0f3`, WSL2, RTX
3090, Qwen4-35B-A3B Q8_0, profilo CUDA tiered, MTP disabilitato. I sette
avvii gestiti recenti del profilo salvato (contesto 131.072, immagini,
embedding e vision) riportano 92,46–102,22 s nel worker, mediana 95,42 s.
Il worker segnala la fine dell'apertura del modello dopo 2,33–2,68 s.

Con il binario baseline e contesto 4.096, due avvii nuovi, con e senza
suite, hanno raggiunto `ready` in 93,41 s e 1,89 s rispettivamente. La
configurazione con suite ha letto 33.986.177.293 byte aggiuntivi via
`read/pread` tra `initializing_runtime` e l'impostazione della quota
CUDA. Sono le riletture SHA-256 dei file dei bundle, seguite da
`mmap` privato. I manifest BF16 dichiarano 32.451.607.098 byte per Qwen
Image e 1.525.786.076 byte per EmbeddingGemma. I file alimentano la page
cache del sistema operativo.
I due campioni hanno condizioni diverse di page cache.

Il caricamento dei tensori fissi in CUDA e la preparazione
dell'allocatore degli esperti seguono quel passaggio. Il log di
placement conta capacità e triplette assegnabili. Il profilo standard
Qwen4-35B non abilita `HYBRID_MOE` né fornisce `EXPERT_PROFILE`, necessari
per il caricamento eager del complemento CPU in
`ds4_qwen4_profile.cuh:profile_preload`. Il percorso CPU/RAM degli
esperti e il projector vision restano a richiesta.

## Audit e scelta prima dell'implementazione

| Sorgente | Percorsi e confronto |
|---|---|
| Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` | `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, classi `Qwen4MoeTextSparseMoeBlock`, `Qwen4MoeTextExperts` e `Qwen4MoeVisionModel`. Routing top-k, riduzione e tower sono distinti dalla collocazione dei dati. Il codice non definisce ammissione RAM o verifica dei bundle DS4. |
| Diffusers `aea7b70be0f594bcdc15a6f2677ee2ca85e49e8e` | Sotto `src/diffusers`, `pipelines/qwenimage21/pipeline_qwenimage21.py`, `models/transformers/transformer_qwenimage21.py`, `models/autoencoders/autoencoder_kl_qwenimage21.py`, `hooks/group_offloading.py`. Il pipeline separa encoder, DiT e VAE e consente offload per gruppi. Gli hook PyTorch operano su moduli già costruiti. Il controllo dei file safetensors originali e l'ammissione DS4 restano responsabilità del runtime nativo. |
| Strata `6674a0065fb96bacde33e3eb10f91a1df86f95f2` | `src/core/expert_cache.cpp`, `include/strata/core/expert_cache.hpp`. `shrink`/`grow` e `device_free_bytes` separano la capacità dagli esperti effettivamente caricati. Le arene VMM di Strata e la sua copertura MoE non modellano gli adapter della suite DS4. |
| llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` e `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec` | `src/llama-model-loader.cpp` separa metadata, mappatura, prefetch e mlock. `src/llama-moe-cache.cpp` gestisce gli esperti GGUF e `tools/mtmd/mtmd-subcontext.cpp` tratta il tower come sottocontesto. `tests/test-backend-ops.cpp` copre le operazioni ggml, non la verifica dei bundle multimodali DS4. |
| DS4 baseline | `ds4_bundle.c`, `ds4_server_suite.inc`, `ds4_server_suite_operations.inc`, `ds4_qwen4_profile.cuh`, `tools/managed_assets.py`, `tools/managed_suite.py`, [orchestrazione adattiva](../architecture/adaptive-memory-orchestration.md), [suite Qwen4](../performance/qwen4-35b/native-suite.md), [avvio gestito](managed-mtp-context-startup-20261201.md). Il supervisore ha già verificato i file e conserva SHA-256, device, inode, dimensione e timestamp mtime/ctime in nanosecondi. La verifica nativa usa lo stesso indice e gli stessi file. |

Registrare gli indici e validare le risorse leggere all'avvio. Verificare
e mappare i pesi sul primo accesso di una richiesta valida, per i soli
componenti richiesti. Per gli asset gestiti, confrontare ogni ricevuta
con il digest dell'indice e con l'identità del descrittore aperto.
In assenza di una corrispondenza, calcolare lo SHA-256 prima di esporre
i dati. Rilasciare le mappe all'uscita dall'operazione e riusare l'esito
della verifica finché il descrittore conserva la stessa identità.
Il contenuto dei tensori, il planner, la politica esperti e i kernel
rimangono quelli della baseline. La sola parallelizzazione degli hash
lascerebbe l'I/O integrale e la popolazione della page cache all'avvio.
La sola verifica differita sposterebbe la rilettura sul primo uso
anche quando Core dispone già di una ricevuta valida.

## Confronto dopo l'intervento

RTX 3090 su WSL2, stesso profilo gestito Qwen4-35B Q8_0 con contesto
131.072, senza MTP e con Qwen Image, EmbeddingGemma e vision.
I tempi partono dal lancio del worker. La coppia seguente usa la page
cache calda, senza perturbarla intenzionalmente tra i campioni.

| Misura | Baseline | Caricamento a richiesta |
|---|---:|---:|
| Worker pronto | 87,116 s | 4,087 s |
| Byte logici letti dal worker fino a `ready` (`/proc/PID/io rchar`) | 36.593.997.392 | 2.616.612.189 |
| Byte letti dallo storage fino a `ready` (`read_bytes`) | 2.607.747.136 | 2.608.554.048 |
| Prefill chat, 29 token | 3,630 s | 3,648 s |
| Decode chat, 8 token | 0,705 s | 0,711 s |
| Richiesta chat | 4,335 s | 4,360 s |
| Primo embedding testuale, 128 dimensioni | 0,283 s | 0,296 s |
| Prima generazione Qwen Image, 256×256, seed 17 | 19,920 s | 20,544 s |

Il tempo del worker scende del 95,3% nella coppia misurata. Un altro
avvio candidato raggiunge `ready` in 4,115 s. Le due registrazioni
della suite richiedono insieme 67 ms nel campione a 4,087 s.
Il campione baseline precedente ha raggiunto `ready` in 94,002 s
con 37.882.671.168 byte letti dallo storage e serve solo da riscontro
in condizioni di page cache diverse. I tempi delle singole richieste
sono campioni singoli e non quantificano un effetto sull'inferenza.

La risposta chat e il vettore base64 coincidono tra le due prove.
Il PNG coincide byte per byte, SHA-256
`01460ea70360cb29840b60a6699ccc3b8a455c2932d7db8cb5d45dc3eb58ceff`.
Il gate indipendente `tests/test_qwen4_35b_live.py --sparse` passa
tokenizzazione, greedy prefill/decode, parità esatta dei logit tra
le modalità di storage e il greedy sparse congelato.

Il ripristino end-to-end con supervisore, file di stato isolati e
profilo a 131.072 token ha raggiunto `chat_ready` in 4,366 s. Lo
storico del job registra entrambe le fasi della suite. Passano quattro
verifiche HTTP sulla RTX 3090, inclusi embedding per testo, immagine,
video e audio in batch, audio del video e replay idempotente di una
generazione in streaming.

I test CPU separati includono i quattro contratti memoria richiesti,
`test-bundle`, `test-bundle-group-hint`, `test-suite-http` e i 36 test
del supervisore. La prova Playwright controlla voci e stati della
checklist Activity. Metal e ROCm rimangono
`NOT_VERIFIED_ON_HARDWARE` per questo intervento.

## Riesame delle responsabilità

Il riesame parte da `a3545906b4a6d0afb3e9aa6a1145ea213e59f0f3` e dal
caricamento a richiesta documentato sopra. Il confine operativo è
`ds4_gemma_visual.c`: `gemma_input_visual_validate` verifica già la
corrispondenza tra media preparati e placeholder. Il server HTTP
duplicava questa conoscenza, contando tre ID di token e interpretando
i prefissi dei componenti per decidere quali file mappare. I componenti
vincolati sono gli stessi di `ds4_embedding_gemma2.c`,
`ds4_gemma_vision.c` e `ds4_gemma_audio.c`. L'adapter passa al loader
i componenti della richiesta e restituisce al server i conteggi.

Per questo confine valgono il confronto delle revisioni Transformers,
Diffusers, Strata e llama.cpp già indicato sopra e il confronto con
`ds4_gemma_visual.c:collect_cost` e
`ds4_qwen_image_pipeline.c:ds4_qwen_image_pipeline_open`. La scelta
dei file resta indipendente da routing e calcolo. L'uso di una maschera
per indici sarebbe rimasto legato al limite di 64 componenti. La
selezione per nome è interna al loader e risolve i file condivisi una
sola volta per batch. Le ricevute continuano a confrontare lo stesso
SHA-256 e la stessa identità, ora prodotta dal bundle su entrambi i
sistemi operativi. I gate numerici e il confronto di avvio vanno
ripetuti sulle stesse richieste.

Il riesame rende esclusiva la mappatura del batch. Un secondo
caricamento restituisce `BUSY` e conserva le mappe già in uso.
Il worker pubblica `ready` dopo aver letto il catalogo. Il supervisore
registra allora il 100% e cancella la stima residua. Il parser ignora
gli eventi duplicati o fuori sequenza e accetta ancora i worker con
meno fasi.

Sul profilo CUDA sopra, il worker riesaminato ha raggiunto `ready`
in 4,820 s e letto 2.616.612.337 byte logici. Un ripristino indipendente
tramite Core ha raggiunto `chat_ready` in 4,801 s con checklist al 100%.
I campioni sono stati raccolti con page cache variabile, durante
l'esecuzione di altri test CPU. La chat, il vettore e il PNG coincidono
con la stessa baseline. Passano nuovamente il gate indipendente Qwen4,
i tre test di embedding multimodale e il test di streaming e replay
immagini. La differenza tra i tempi misurati dopo i due interventi
non è una misura appaiata del refactoring.

Passano anche `make test` con Qwen3.8-27B su CUDA e
`test-suite-http`. La suite completa dell'Agent chiude con 1.636 test
passati e 59 saltati. Ruff passa sui file Python modificati. I test del bundle
coprono id di componente sconosciuto, verifica differita, annullamento,
esclusione di una seconda mappatura e rilascio seguito da riapertura.
