# Qwen4-35B-A3B · preparazione e compatibilità

Il profilo Unsloth Q8_0 attivo usa una coppia di shard alla revisione fissata
nel manifest di migrazione. [Manifest Q8](../diagnostics/qwen4-35b-q8-manifest.json) ·
[Qualifica CUDA](../performance/qwen4-35b/q8-cuda-20261209.md)

Le rilevazioni iniziali qui sotto documentano l'integrazione del profilo
UD-Q6_K_XL. Le prove QSA, HyperConnections, MoE e storage sono nel
[rapporto T08–T14](../diagnostics/qwen4-35b-text-runtime.md).

## T00 · Ambiente e revisioni

Rilevazione del 4 dicembre 2026 su `feature/qwen4-35b`, creato dal commit
`344ae43c40f80c07b630c47a9ecd4a283de71e7a` di ExMekh-core.

| Voce | Valore rilevato |
| --- | --- |
| Host e ambiente | Windows build 26300, Ubuntu 24.04.4 LTS in WSL2, kernel 6.18.58.1-microsoft-standard-WSL2, x86-64 |
| CPU | Intel Core i9-14900K, 16 processori logici visibili a WSL |
| RAM WSL | 49.332.052 KiB totali, 43.159.792 KiB disponibili nel campione, 12 GiB di swap |
| GPU | GeForce RTX 3090, SM 8.6, 24.576 MiB di VRAM, 1.688–1.735 MiB liberi nei campioni |
| Driver e CUDA | Driver NVIDIA 617.42, UMD CUDA 13.4, toolkit locale CUDA 12.4.131 |
| Archiviazione | Samsung SSD 990 PRO 1 TB NVMe per il volume C: e il VHDX WSL, Samsung SSD 850 EVO 250 GB SATA come seconda unità host |
| PCIe | Gen 4 ×2 osservato, Gen 4 ×16 massimo dichiarato da NVIDIA. La misura registra il link negoziato, senza un benchmark di banda |

[Inventario bloccato](qwen4-35b-sources.json) con commit Git, revisioni Hub,
licenza Apache-2.0, percorsi, dimensioni esatte e SHA-256 per checkpoint BF16 e
FP8, tokenizer/processor, GGUF, projector ed Engram. Gli hash LFS sono quelli
pubblicati dal distributore del modello. Gli hash dei piccoli file Git sono
stati calcolati sui byte scaricati dalla relativa revisione. Il verificatore
T02 controlla separatamente dimensione e hash dei file locali.

| Rif. | Revisione e percorso di interesse |
| --- | --- |
| R01 | QwenLM/Qwen4 `a2d8b7b6ebc9500b13725877f2cefacae5e72e25`, [README](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md). Checkpoint ufficiale BF16 `849378c8db0d4537b7c6731738147378729d8920`, [configurazione](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/config.json). |
| R01 · Transformers | `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` (`5.27.0.dev0`), [modeling_qwen4_moe.py](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py), [test_modeling_qwen4_moe.py](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/tests/models/qwen4_moe/test_modeling_qwen4_moe.py). |
| R02 | llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` (`1.1.1-dev`), [converter Qwen4Exp](https://github.com/ggml-org/llama.cpp/blob/a4e5552dbbb8128d5a3335b7dafba40a45a24eac/conversion/qwen4exp.py), [grafo e loader](https://github.com/ggml-org/llama.cpp/blob/a4e5552dbbb8128d5a3335b7dafba40a45a24eac/src/models/qwen4exp.cpp). |
| R03 | Unsloth `24d18c7936c1c1b9bd4fc3af37d996cdf1b23010`, [sorgente](https://github.com/unslothai/unsloth/tree/24d18c7936c1c1b9bd4fc3af37d996cdf1b23010). GGUF `85a51187d937d87d799be9a10fa30732ee31432c`, [Engram](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/engram). |
| R04 | vLLM `2dab11399a5f302f93101fc696284640974564d0`, [ricetta di lancio](https://github.com/vllm-project/vllm/blob/2dab11399a5f302f93101fc696284640974564d0/recipes/models/Qwen/Qwen4-35B-A3B.yaml), [Qwen4 Exp NVIDIA](https://github.com/vllm-project/vllm/tree/2dab11399a5f302f93101fc696284640974564d0/vllm/models/qwen4_exp/nvidia), [Engram](https://github.com/vllm-project/vllm/blob/2dab11399a5f302f93101fc696284640974564d0/docs/features/engram.md). |
| R05 | InferSSD `0123896e7871373323c1a541b2f34443c1dbb036`, [profili dei modelli e shard](https://github.com/wici-ai/inferssd/blob/0123896e7871373323c1a541b2f34443c1dbb036/README.md), [gather di righe QSA e test CPU](https://github.com/wici-ai/inferssd/commit/0123896e7871373323c1a541b2f34443c1dbb036). |
| R06 | Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`, [geometria Flash](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/include/strata/core/geometries/flash_next.hpp), [intake GGUF](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/terminal/tools/qwen4_intake.py), [documentazione di copertura](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/README.md). |
| R07 | DS4 upstream `b3f50180ec2c7324892be1f50bc83555ccb8d5e7`, [streaming SSD](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/docs/SSD_STREAMING.md), [allineamento righe Q2 su Metal](https://github.com/antirez/ds4/commit/b3f50180ec2c7324892be1f50bc83555ccb8d5e7). |
| NeMo | AutoModel `6797b5e9579a04218ed0cddbd425d9cad8a00e1c`, [copertura Qwen4-35B](https://github.com/NVIDIA-NeMo/Automodel/blob/6797b5e9579a04218ed0cddbd425d9cad8a00e1c/docs/model-coverage/vlm/qwen/qwen4-35b-a3b.mdx), [famiglia Flash Next](https://github.com/NVIDIA-NeMo/Automodel/tree/6797b5e9579a04218ed0cddbd425d9cad8a00e1c/nemo_automodel/components/models/qwen3_8_flash_next). |

Il codice e i prompt aggiunti per T02 sono originali. Il codice di produzione
preesistente e la relativa attribuzione si trovano nel
[registro di provenienza](qwen4-upstream-provenance.md).

## T01 · Audit del codice Flash Next

Al commit iniziale, il punto di ingresso `config_validate_qwen4_model` in [ds4.c](../../ds4.c) selezionava
`DS4_SHAPE_QWEN4_EXP` per embedding 2560 o `DS4_SHAPE_QWEN4_MINI` per 64.
Con il checkpoint ufficiale, embedding 2048, il primo controllo di compatibilità
falliva prima del binding dei tensori. I campi `DS4_N_*` leggono già un profilo
`ds4_shape`. Le costanti dei profili hanno una dipendenza diversa dai limiti
massimi del backend o dalle specializzazioni condizionali.

| Dimensione | Flash Next locale | Qwen4-35B BF16 ufficiale |
| --- | ---: | ---: |
| Trunk + MTP | 48 + 1 | 40 + 1 |
| Hidden / vocab | 2560 / 248320 | 2048 / 248320 |
| Teste Q / KV / dimensione / RoPE | 24 / 2 / 256 / 64 | 16 / 2 / 256 / 64 |
| Teste GDN K / V / dimensione | 16 / 48 / 128 | 16 / 32 / 128 |
| Larghezze GDN QKV / output | 10240 / 6144 | 8192 / 4096 |
| Esperti routed / attivi / condivisi | 512 / 10 / 1 | 256 / 8 / 1 |
| FFN routed / condivisa | 640 / 640 | 512 / 512 |
| HC stream / low rank / larghezza | 4 / 320 / 10240 | 4 / 256 / 8192 |
| QSA / GDN, trunk | 12 / 36 | 10 / 30 |
| QSA budget / pool / teste indice | 2048 / 4 / 4 | 2048 / 4 / 4 |
| PLE layer nel grafo, indice zero-based | 1 | 1, perché Transformers interpreta `ple_layer_ids: [2]` come one-based |
| Larghezza PLE / per testa hash | 2560 / 160 | 2048 / 128 |
| Contesto nativo del profilo | 262144 | 1048576 |

| Componente e siti nel checkout | Esito | Vincolo da verificare |
| --- | --- | --- |
| Identità modello, `ds4_shape`, `model_descriptor_for_kind`, `config_validate_qwen4_model` | Generalizzare | Profilo 40+1, 2048, 256/top-8. Validare l'intera geometria e gli array GGUF. Propagare l'identità in CLI, server e manifest. |
| Header GGUF, `model_open`, `ds4_file_reader.h`, `tensor_expect_qwen4_expert_layout` | Riutilizzare e generalizzare | Conservare parser e controlli aritmetici. La vista del modello deve indirizzare ogni tensore al suo shard, incluso PLE. Controllare numerazione, offset e stride prima di mmap o streaming. |
| Stride e quantizzazione in `ds4.c`, `ds4_qwen4_cpu.c`, `ds4_qwen4_cpu_internal.h`, `ds4_qwen4_cuda.cuh`, `ds4_metal.m` | Generalizzare e qualificare | Il down Flash Q2_K con 640 input logici usa tre blocchi fisici da 256. Qwen4 con 512 input usa due blocchi per i tipi K. Controllare separatamente l'ammissione in ciascun kernel routed e il readback di Q6_K/Q8_0/IQ4_XS/IQ4_NL. |
| Converter `qwen4_exp_convert.py`, `qwen4_pack_to_qwen4exp.py`, `qwen4_iq2.py` | Generalizzare | Gli helper comuni per GGUF e mapping sono riutilizzabili. Template e assert con 2560/640/512, V-head 48, padding 768 e layer count del pack Flash restano specifici del formato per cui sono scritti. Qwen4 Unsloth usa GGUF nativo. |
| GDN, `qwen4_ref_*`, `qwen4_graph_alloc`, scan/conv CUDA e Metal | Riutilizzare e qualificare | Filtro causale 4, L2 di Q/K, sigmoid di gate, stato GDN F32. La permutazione V-head del GGUF usa il rapporto 32:16 invece di 48:16. Verificare stride e stato prefill, decode e rollback. I percorsi hardcoded `qwen35` per 10240/12288 sono del 27B. |
| QSA, `qwen4_graph_alloc`, `ds4_qwen4_kv.cuh`, `ds4_qwen4_metal_stream.inc`, `ds4_metal.m`, `metal/qwen4.metal` | Riutilizzare e qualificare | Rapporto 4 e budget 2048 comuni. Confrontare pooling, norm prima del RoPE di inizio blocco, scelta della coda incompleta, maschera causale e indici espansi. La ripartizione Metal di massimo 12 teste Q per gruppo copre 8 e 12, con prove sulle due geometrie. |
| HyperConnections, `qwen4_graph_hc_mix`, `qwen4_ref_hc_mix`, `ds4_qwen4_cuda.cuh`, `ds4_metal.m` | Riutilizzare e qualificare | Quattro stream, rank 256 anziché 320. Separare le routine dimensionali dalle condizioni Metal `2560/320` e verificare il folding del divisore degli stream nel converter. |
| Router, `qwen4_graph_router`, kernel CUDA/Metal, `ds4_qwen4_ranks.cuh` | Riutilizzare e qualificare | Softmax F32, top-k, rinormalizzazione e shared expert sigmoid. 512 nei buffer router e cache è un limite superiore, 10 è il top-k Flash. Le prove Qwen4 devono usare 256/top-8 con tie e ordine riproducibili. |
| MoE scheduling e tiers, `ds4_qwen4_runtime.h`, `ds4_qwen4_hybrid.cuh`, `ds4_qwen4_ring.cuh`, `ds4_qwen4_residency.cuh`, `ds4_qwen4_expert_cache.h` | Riutilizzare e qualificare | Layout di esperti e contatori già parametrici. Misurare il nuovo working set e il costo delle righe più grandi prima di trasferire soglie, cache policy o tile derivati dalla Q2. Distinguere le capability Q2/IQ2 da quelle generiche. |
| PLE/Engram, `g_ds4_qwen4_ple`, `qwen4_ple_step`, `qwen4_ngram_row`, `qwen4_ple_prefetch`, `ds4_engram.c` | Riutilizzare e implementare | PLE zero-based 1 condiviso, stato del prefisso, hash e prefetch riutilizzabili secondo i metadata. Recuperare le righe nello shard 2, validarne il tipo, consentire l'Engram alternativo nello stesso contratto di forma. |
| MTP, `qwen4_graph_mtp_steps`, `qwen4_ref_mtp`, `qwen4_batch_mtp_drafts`, trace e checkpoint | Riutilizzare e qualificare | Un blocco QSA in coda, hidden HC e embedding condivisi. Confrontare proiezione `eh_proj`, stato e rollback con MTP attivo e disattivo. La calibrazione e i cut-off Flash non sono evidenza Qwen4. |
| Allocazioni, KV e checkpoint, `qwen4_graph_alloc`, `qwen4_payload_*`, `ds4_checkpoint.c` | Generalizzare | Dimensionare con il trunk effettivo, numero di teste e celle visibili. Usare aritmetica sui byte, distinguere payload live, SSD e MTP, abbinare fingerprint e revisione al modello. |
| RoPE, vision e chat, `qwen4_rope_configure`, `qwen4_vision_weights_bind`, `qwen4_mrope_pos`, `ds4_qwen4_vision.h`, `ds4_server.c` | Generalizzare e qualificare | La configurazione BF16 ha 27 blocchi visivi, dimensione 1152, patch 16, output 2048. Verificare il projector GGUF reale, sezioni M-RoPE 11/11/10, stato dei token visivi, tokenizer/template e parser Qwen4. |
| Funzionalità agentiche del 27B | Riutilizzare e qualificare | Struttura delle API, schema JSON, protezione dei delimitatori, streaming, checkpoint di skill e servizio parked. KV/GDN/MTP e hidden visivi restano dipendenti dal modello. |
| Riferimenti, mini e suite di qualità | Riutilizzare e implementare | Il mini verifica contratti sintetici. Aggiungere fixture reali Qwen4 per boundary PLE/GDN/QSA, vision e Q4/Q6/Q8 prima di scegliere un'ottimizzazione. |

Le parti numeriche da verificare sullo stesso input sono distintive anche
quando il grafo si riusa. Transformers calcola le probabilità del router in
F32 e ritorna pesi nel dtype dei logits, usa la media F32 dei pool QSA prima
di tornare al dtype delle chiavi e normalizza Q/K nel GDN. In llama.cpp,
`conversion/qwen4exp.py` e `src/models/qwen4exp.cpp` rendono espliciti il
mapping V-head, il formato PLE, la maschera QSA e il blocco MTP. Le
specializzazioni FP8 di vLLM per QSA e i percorsi Strata per Flash Next
servono come riferimenti per il confronto, con qualificazione separata per Ampere.

### Riscontro degli header IQ4_XS

Il lettore ggml del commit R02 ha aperto gli header dei due shard Unsloth
IQ4_XS. Nel primo header `qwen4exp.block_count=41`,
`embedding_length=2048`, `expert_count=256`, `expert_used_count=8` e
`ple.layers=[1]` confermano la geometria. Il gate routed del layer 0 è
IQ4_XS di forma `[2048, 512, 256]` e il down è Q4_K di forma
`[512, 2048, 256]`, in ordine GGUF. Lo shard 2 contiene solo
`per_layer_token_embd.weight`, IQ4_NL di forma `[128, 160003584]`.
Nel backbone sono presenti anche tensori Q5_K, Q6_K e Q8_0.

`qwen4_graph_dense_ok` ammette Q8_0, Q4_0, F16, BF16 e F32.
`qwen4_graph_expert_ok` ha in più MXFP4 e i tipi Q4_K, Q2_K e IQ2_XXS
con righe multiple di 256. `qwen4_ngram_row` legge BF16 e usa un buffer
di 320 byte per la larghezza massima Flash di 160 valori. Il grafo
controlla esplicitamente PLE BF16. Il profilo Unsloth osservato richiede
quindi interventi sul binding e sui tipi oltre all'aggiunta del profilo.
Queste osservazioni vengono dagli header parziali, prima della verifica
SHA-256 dei payload completi.

### Percorsi sperimentali già esaminati

| Percorso | Stato e implicazione |
| --- | --- |
| `DS4_CUDA_QWEN4_COMPACT_LISTS` e `DS4_CUDA_QWEN4_PREFILL_AHEAD` | Opt-in con default off in `ds4_qwen4_hybrid.cuh` e `ds4_qwen4_ring.cuh`. Gli hint del ring hanno risultati dipendenti dal contesto, perciò le soglie Flash richiedono un profilo Qwen4. |
| Residenza aggiuntiva degli esperti MTP | L'esperimento v69 ricava la riserva dalla quota esistente. Rivalutare al variare delle dimensioni delle righe, del working set e dell'acceptance. |
| Auto-NextN universale | Il default v68 è stato rimosso dopo la regressione ripetibile su prosa documentata in v70. Le prove Qwen4 partono a MTP disattivato. |
| Cache Flash adattiva su 3090 | Il report del 3 ottobre ha mantenuto la cache diagnostica fuori dai launcher dopo il gate globale. Le misure separate GPU/CPU/PCIe e la telemetria del working set sono riutilizzabili. |

La ricerca locale sui percorsi sperimentali è fissata in
[Flash Next upstream](../upstream/QWEN38_FLASH_NEXT.md),
[residenza CUDA 3090](../performance/qwen38-flash-3090-residency-20261003.md),
[audit Strata](../performance/qwen-flash-strata-audit-20261007.md),
[prefill e MTP](../performance/qwen-flash-prefill-strata-20261008.md) e
[ledger Metal](../roadmaps/metal-inference-performance-20261102.md).
Le politiche di prefetch e scheduling qualificate per una fase o un contesto sono
ipotesi da rimisurare. Il 27B documenta i contratti di
[compatibilità](qwen38-compatibility.md),
[vision e checkpoint](qwen27-vision-checkpoint-20261001.md) e
[skill/checkpoint](../agentic/agent-api.md).

## T02 · Oracle esterni

Procedura, corpus, campi esportati e stato dei gate nel
[rapporto degli oracle](../diagnostics/qwen4-35b-oracles.md).
