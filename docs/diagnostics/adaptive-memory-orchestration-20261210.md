# Orchestrazione adattiva della memoria, risoluzioni Qwen-Image e ciclo di vita multimodello

Data: 2026-12-10 · Base DS4: `53565b9`

## 1. Problema osservato

Alcune dimensioni di immagine formalmente supportate dal contratto (`32..2048` multipli di 32, in particolare i formati 2K raccomandati dal tool `generate-image`: `2048×2048`, `2048×1536`, `1536×2048`, `2048×1152`, e su profili stretti già da `1024×1024`–`1536×1024`) falliscono con HTTP `503 insufficient_resources` sia con `Qwen4-35B` sia con `Flash Next` e altri modelli.

L'audit del codice ha evidenziato cause concorrenti in tutta la gestione della gerarchia di memoria (`VRAM/Unified → RAM → SSD`):

1. **VAE decode sempre untiled (`ds4_qwen_image_pipeline.c:433-440, 848`)**: `plan_decode` passa sempre `UINT64_MAX` a `ds4_qwen_image_vae_plan_decode`, disattivando di fatto il tiling già implementato in `ds4_qwen_image_vae.c:651-668`. A `2048×2048` la fase `DECODE` richiede **15,24 GiB** (`va_decode_bytes` + pesi decoder 494 MiB + latente) contro **5,27 GiB** del DiT streamed (e **3,33 GiB** con VAE `core=16`). Anche `admitted_blocks` e `ds4_qwen_image_job_admission_hint` pianificano solo untiled.
2. **VAE encode untiled su `/v1/images/edits` (`ds4_qwen_image_vae.c:504-588`)**: un riferimento `2048×2048` stima **12,27 GiB** contigui senza percorso tiled.
3. **Conflitto `EXPERT_POLICY=stable` vs reclaim esperti (`ds4_qwen4_reclaim.cuh:131`)**: `config/qwen4-35b-cuda-standard.env` (dal commit `6881cd4`) e `config/flash-cuda-standard.env` impostano `DS4_CUDA_QWEN4_EXPERT_POLICY=stable` insieme a `DS4_CUDA_QWEN4_SUITE_EXPERT_RECLAIM=1`. Tuttavia `ds4_gpu_qwen4_expert_reclaim::build` esce subito con zero gruppi quando `stable_requested()` è vero, bloccando 13–17 GiB di esperti su RTX 3090 sia per `Qwen-Image` sia per il preflight vision.
4. **Reclaim senza demotion in RAM e bucket fissi (`ds4_qwen4_reclaim.cuh:76-118, 149-158`)**: `reclaim_group::release` esegue `cudaFree` senza demotare gli esperti caldi in RAM (`expert_demote`) — causando ricariche fredde da SSD quando `DIRECT_VRAM_FILL=1` — e limita il reclaim a `min(eligible_bytes / 2, 7.5 GiB)` con target fissi `{512M, 1G, 2G, 4G}`.
5. **Visione non demand-driven e preflight asimmetrico (`ds4.c:76263-76279, 77794-77801, 78570-78637`)**: `engine_vision_uses_transient_projector()` copre solo `QWEN35` e `qwen4_35b`; su `Flash Next`, `GLM-5.3` e `DeepSeek V4/V4.1` il projector viene mappato all'avvio e trattenuto in VRAM; su Metal/ROCm non viene rilasciato dopo l'encode; `engine_vision_prepare_vram` stima la VRAM solo per `qwen4_35b` e sugli altri modelli imposta sempre `suspend_sessions = true` (parking inutile).
6. **Handoff chat asimmetrico (`ds4_server_suite.inc:492-502`)**: `suite_prepare_chat` rilascia sempre `gemma` (anche con VRAM abbondante) ma non rilascia mai i pesi trattenuti da `Qwen-Image` (`.keep = component_bit(VAE)` o varianti residenti).
7. **Matrice lifecycle hardcoded (`ds4_lifecycle.inc:11-41`) e gap di test**: mancano test di contratto CPU-only che incrocino `config/*.env` con il reclaim, testino le formule reali `va_decode_bytes`/`qi_dit_memory` su profili hardware simulati (12–80 GiB CUDA, 24–128 GiB Metal) e verifichino le policy vision/handoff per tutte le famiglie della repository.

## 2. Audit upstream e ricerca locale (pre-implementazione)

| Sorgente | Revisione esatta | Percorsi ispezionati | Elementi trasferibili | Assunzioni non trasferibili |
|---|---|---|---|---|
| **Diffusers** | `aea7b70be0f594bcdc15a6f2677ee2ca85e49e8e` | `src/diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py` (`enable_tiling`, `tiled_encode`, `tiled_decode`, `blend_v`, `blend_h`), `src/diffusers/hooks/group_offloading.py` (`GroupOffloadingConfig`, `_offload_to_memory`, `LazyPrefetchGroupOffloadingHook`) | Separazione per fasi encoder/DiT/VAE; tiling spaziale con sovrapposizione/blending per ridurre il picco di attivazioni ad alte risoluzioni; gerarchia GPU → host RAM → disco per pesi temporanei. | Diffusers esegue `mid_block` attention separatamente per ciascun tile (introducendo differenze globali); in DS4 il latente `128×128` entra facilmente in VRAM, quindi eseguire `va_mid` sul latente completo e applicare il tiling ai soli blocchi convolutivi con `halo=14` preserva l'attenzione globale esatta. |
| **Transformers** | `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` | `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` (`Qwen4MoeVisionModel`, `Qwen4MoeSparseMoeBlock`), `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` (`d4fcbccd0966ace9505b9cbd3041d28ad822d8a7`) | L'encoder vision è una fase separata prima dell'inserimento degli embedding nel trunk LLM; il routing MoE è indipendente dalla collocazione fisica dei pesi (VRAM/RAM/SSD). | Nessuna gestione nativa di budget multi-modello, eviction o demote asincrono CUDA/Metal. |
| **Strata** | `781d7d55abe30e99eb9394a8601f68536cf99f6c` | `engine/include/strata/core/expert_cache.hpp` (`ExpertCache::shrink`, `grow`, `device_free_bytes`), `engine/src/core/expert_cache.cpp` | Riduzione elastica della cache esperti per unità fisiche in byte e ricrescita controllata senza alterare l'identità degli esperti ammessi; controllo della memoria fisica reale (inclusa distinzione discrete/UMA). | Strata usa allocazione VMM virtuale (`cuMem*`) senza demote verso una cache RAM gestita dal runtime DS4; in DS4 le arene CUDA sono `cudaMalloc` indipendenti con tabella RAM cache e `stable_offsets` conservabile attraverso rilascio e ricarica. |
| **llama.cpp / ggml** | `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` e `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec` | `tools/mtmd/mtmd-subcontext.cpp` (`mtmd_backends`, `get_mem_compute`), `tools/mtmd/models/qwen3vl.cpp`, `src/llama-moe-cache.cpp` | Separazione completa tra memoria di compute/pesi del subcontext multimodale e KV/stato ricorrente del trunk; separazione tra statistiche/ranking degli esperti e residenza fisica temporanea. | ggml non gestisce coesistenza transazionale multi-modello (`ds4_executor`) né il ciclo di parking/restore o lo streaming per gruppi safetensors di Qwen-Image/Gemma. |
| **Ricerca locale DS4** | `52481db` | `docs/diagnostics/image-resolution-admission-20261113.md`, `docs/diagnostics/flash-native-suite-20261113.md`, `docs/performance/qwen4-35b/native-suite.md`, `docs/architecture/qwen4-memory-engine.md`, `docs/architecture/native-suite-runtime-lifecycle.md`, `ds4_qwen_image_pipeline.c`, `ds4_qwen_image_vae.c`, `ds4_qwen4_reclaim.cuh`, `ds4_gemma_visual.c`, `ds4_lifecycle.inc`, `ds4_server_suite.inc` | Riuso di `ds4_executor`, `ds4_resources`, `ds4_weight_cache`, `ds4_qwen_image_vae_plan_decode`, `expert_demote` asincrono e `ds4_qwen4_plan.h`. | I report precedenti avevano testato la suite a `256×256` o con `EXPERT_POLICY=recent128`; la regressione introdotta da `6881cd4` (`stable`) e l'assenza del tiling VAE nel planner non erano coperte dai gate. |

## 3. Approccio implementato

1. **WP5 — Contract test CPU-only (eseguiti prima dei fix per confermare il rosso di baseline e dopo i fix)**:
   - `tests/test_memory_policy_matrix.py`: 7 test statici/contrattuali (inizialmente 7/7 FAIL con 9 subtest rossi sulla baseline `52481db`; 7/7 PASS dopo i fix) che incrociano `config/*.env` × launcher × `ds4_qwen4_reclaim.cuh`, `ds4_qwen_image_pipeline.c`, `ds4_qwen_image_vae.c`, policy vision lazy su tutti i backend, `suite_prepare_chat` simmetrico e `ds4_lifecycle_caps.h`.
   - `tests/test_memory_policy_contracts.c`: compilato con `-Werror=switch` su `ds4_lifecycle_caps.h` per forzare copertura esaustiva di ogni `ds4_model_family` presente e futuro, oltre a `ds4_suite_chat_should_release_adapter`.
   - `tests/test_qwen4_reclaim_plan.cpp`: test host C++17 del planner geometrico puro `ds4_qwen4_reclaim_plan.h` su profili simulati 12 / 24 / 48 / 80 GiB, esclusione arene permanenti e shortfall fine.
   - `tests/test_qwen_image_cache_budget.c`: esteso con matrice reale (pesi Qwen-Image-2.1-Turbo e formule effettive `va_decode_bytes`/`qi_dit_memory`) su GPU discrete `12 / 16 / 24 / 48 GiB` e unificate `24 / 36 / 64 GiB` per `1024×1024`, `2048×1152`, `2048×1536`, `2048×2048` ed edit 2K.
2. **WP1 — VAE decode tiled adattivo + espansione cache DiT (`ds4_qwen_image_vae.c`, `ds4_qwen_image_components.h`, `ds4_qwen_image_pipeline.c`)**:
   - Estratto `qi_vae_decode_plan_estimate` e introdotto `va_tile_max_span(dim, core, halo, overlap)` in `va_decode_bytes`/`va_decode_host`, eliminando la sovrastima del +39–45% sulle griglie 2×2 con solo bordo e preservando un margine di sicurezza di 0,39–1,22 GiB rispetto ai picchi CUDA misurati.
   - Sostituito `UINT64_MAX` con tier adattivi `core = {0, 65, 33, 17, 9, 5, 3}` (`step = core - 1` potenza di 2, eliminando gli sliver tile di bordo) potati al pavimento `max(min_denoise, min_enc)` e ordinati con costo proporzionale ai latenti extra di overlap (`256 KiB/latente`) così che `core=0` vinca sempre quando entra in VRAM, mentre il tiling batte session parking / `NOMEM` e lascia spazio all'espansione cache DiT (`expand_stream_cache`).
   - Allineati anche `admitted_blocks` (su heap per evitare crescita stack) e `ds4_qwen_image_job_admission_hint`.
3. **WP2 — Reclaim esperti sotto `EXPERT_POLICY=stable` + bucket geometrici adattivi + demotion `VRAM → RAM` (`ds4_qwen4_reclaim_plan.h`, `ds4_qwen4_reclaim.cuh`, `config/flash-cuda-standard.env`, `ds4.c`, `ds4_server.c`)**:
   - Rimosso il blocco `|| stable_requested()` in `ds4_qwen4_reclaim.cuh`: le arene non permanenti vengono offerte al reclaim mantenendo intatti gli `stable_offsets` per il resume.
   - Sostituiti i bucket fissi con `ds4_qwen4_reclaim_plan.h` (fino all'85% delle arene eleggibili, ordinate coldest-first, ≤6 bucket geometrici per `ds4_executor` e granularità per-arena nei `reclaim_idle` diretti).
   - Aggiunta la demotion asincrona `VRAM → RAM` (`demote_reclaimed_arenas` + `reclaim_ram_can_accept` read-only senza mutare `ram_victim_heaps`) su `expert_copy_stream` prima del `cudaFree`.
   - Aggiunto `DS4_CUDA_QWEN4_SUITE_EXPERT_RECLAIM=1` a `config/flash-cuda-standard.env`, rimosso il vincolo `ds4_model_is_qwen4_35b()` in `ds4.c` per abilitare il reclaim anche su Flash Next/Qwen4-Mini, e attivato `qwen4_reclaimable_experts` in `ds4_server.c` sia con `--suite-config` sia con `--vision`.
4. **WP3 — Vision on-demand, preflight stimato e rilascio su tutti i modelli e backend (`ds4_image.h/.c`, `ds4.h/.c`, `ds4_metal.m`, `rocm/ds4_rocm_runtime.cuh`, `ds4_server.c`)**:
   - Rimossa la whitelist `engine_vision_uses_transient_projector()` e il mapping eager all'avvio in `ds4_engine_open_internal`: nessun modello mappa più il projector prima di ricevere una richiesta con immagine.
   - Aggiunti i planner zero-alloc `ds4_image_glm53_plan` e `ds4_image_deepseek4_plan`, la stima unificata `engine_vision_required_bytes` (`QWEN4`, `GLM53`, `DEEPSEEK4`) e la lettura memoria unificata `engine_vision_free_memory` (CUDA `cudaMemGetInfo`, ROCm `hipMemGetInfo`, Metal `ds4_gpu_metal_resources_reconcile` + `ds4_resources_available`).
   - Implementato `ds4_gpu_release_aux_model_map` su Metal (`madvise(MADV_DONTNEED)`) e ROCm; introdotti `ds4_engine_vision_batch_begin`/`end` attorno al ciclo multi-immagine in `ds4_server.c` per mappare 1 sola volta per turno multi-immagine e rilasciare immediatamente al termine.
   - `engine_vision_prepare_vram` applicato a tutte le famiglie: tenta prima reclaim esperti / trim stream, e imposta `suspend_sessions = true` solo se `required > free_available`.
5. **WP4 — Lifecycle unificato, `suite_prepare_chat` simmetrico e VAE encode tiled (`ds4_lifecycle_caps.h`, `ds4_lifecycle.inc`, `ds4_server_suite.inc`, `ds4_qwen_image_vae.h/.c`, `ds4_qwen_image_pipeline.c`)**:
   - Introdotto `ds4_lifecycle_caps.h` (`switch (family)` esaustivo senza `default:` + `ds4_suite_chat_should_release_adapter`) collegato a `ds4_lifecycle.inc`.
   - Resi simmetrici `suite_prepare_chat` e `suite_collect_victims` in `ds4_server_suite.inc` su tutti i `SUITE_MODELS` (incluso `Qwen-Image`).
   - Implementato `ds4_qwen_image_vae_plan_encode_tiled` / `ds4_qwen_image_vae_encode_planned`: esegue tiling su `conv_in + down_blocks[0..4]` con `halo=14` (> campo recettivo `8.75`), ricompone in host staging (~24 MiB) ed esegue `va_mid` globale esatto + `va_head` + `quant_conv`, integrato nei variant del planner (`variant_encode_core[]`).

## 4. Risultati di verifica (statici/CPU, isolati GPU e full-model live)

### 4.1 Test CPU-only e contratti (senza GPU, eseguiti dopo i fix)

| Target | Copertura | Esito |
|---|---|---|
| `make test-memory-policy-matrix` | 7/7 contratti cross-repo (`config/*.env`, reclaim, VAE decode/encode, vision lazy, handoff simmetrico, lifecycle) | **PASS** (baseline: 7/7 FAIL) |
| `make test-memory-policy-contracts` | `-Werror=switch` su `ds4_lifecycle_caps.h` (tutte le famiglie) + headroom handoff | **PASS** |
| `make test-qwen4-reclaim-plan` | Profili `12G→1.5G`, `24G→6.0G`, `48G→20.0G`, `80G→42.5G`, permanenti, shortfall fine | **PASS** |
| `make test-qwen-image-cache-budget` | Matrice discrete `12/16/24/48 GiB` + unified `24/36/64 GiB` su 1K/2K gen ed edit 2K | **PASS** |
| `make test-executor test-resources test-suite-http test-managed-core test-suite-contracts` | Executor, risorse, HTTP suite, launcher (56/56), contratti suite (16/16) | **PASS** |
| `make ds4-server-suite ds4_server_test test-qwen4-plan test-qwen4-cuda` | Build CUDA+suite completa senza warning e regressioni Qwen4 CUDA | **PASS** |

### 4.2 Gate isolati su hardware reale (NVIDIA RTX 3090 24 GiB CUDA)

#### VAE Decode Tiled Parity (`Qwen-Image-2.1-Turbo` reale, input latente deterministico identico)

| Risoluzione | `core` | Piano VRAM | Picco CUDA reale | Tempo decode | RMSE vs `core=0` | PSNR vs `core=0` |
|---|---:|---:|---:|---:|---:|---:|
| `1024×1024` | `0` (untiled) | 3,78 GiB | 4,02 GiB | 2,467 s | ref | ref |
| `1024×1024` | `33` | 2,79 GiB | 2,40 GiB | 4,370 s | 0,007694 | 42,28 dB |
| `1024×1024` | `17` | 2,63 GiB | 2,24 GiB | 11,591 s | 0,007861 | 42,09 dB |
| `2048×2048` | `0` (untiled) | 14,75 GiB | 14,60 GiB | 7,979 s | ref | ref |
| `2048×2048` | `65` | 7,05 GiB | **5,89 GiB** (−8,71 GiB) | 11,546 s | 0,007970 | 41,97 dB |
| `2048×2048` | `33` | 4,76 GiB | **3,73 GiB** (−10,87 GiB) | 21,983 s | 0,008132 | 41,80 dB |

#### VAE Encode Tiled Parity (`Qwen-Image-2.1-Turbo` reale, input RGB deterministico identico)

| Risoluzione | `core` | Piano VRAM | Picco CUDA reale | Tempo encode | `max_abs` | RMSE | `rel_l2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1024×1024` | `0` (untiled) | 3,12 GiB | 1,33 GiB | 1,093 s | ref | ref | ref |
| `1024×1024` | `32` | 1,87 GiB | 0,76 GiB | 1,341 s | 0,046875 | 0,003129 | 0,002352 |
| `2048×2048` | `0` (untiled) | 12,12 GiB | 4,85 GiB | 2,253 s | ref | ref | ref |
| `2048×2048` | `64` | 5,35 GiB | **1,90 GiB** (−2,95 GiB) | 3,382 s | 0,046875 | 0,003745 | 0,002804 |
| `2048×2048` | `32` | 3,54 GiB | **1,19 GiB** (−3,66 GiB) | 6,583 s | 0,046875 | 0,003636 | 0,002722 |

#### Gate isolati Reclaim `stable` + Demotion RAM & Lifecycle Vision

- **`Qwen4-35B-A3B-Q8_0` (`config/qwen4-35b-cuda-standard.env`, `EXPERT_POLICY=stable`) — `tests/test_server_agentic_payload --reclaim-experts` (`DS4_TEST_PREFIX_TOKENS=512`)**:
  - `eligible_bytes = 14,50 GiB`, `offered_bytes = 12,25 GiB` (prima: `0 B`).
  - Liberate solo 2 arene minime (`512 MiB`), demotati **`534,8 / 536,9 MiB` (99,6%)** da `VRAM → RAM`, **`parked_sessions = 0`**, tutti i **248.320 logit BIT-EXACT** (incluso skill restore e nesting 3 livelli).
- **`Qwen3.8-27B-UD-Q4_K_S` + MTP + Vision — `tests/test_lifecycle_cuda`**:
  - Projector mappato on-demand (`0,86 GiB`), **`parked_sessions = 0`** (prima: parking incondizionato), `free_before = 3,52 GiB → free_restored = 3,50 GiB`, modalità 0/1/2 tutte `bit_exact: true`.

### 4.3 Gate full-model end-to-end live su RTX 3090 (`ds4-server-suite` HTTP)

#### Suite A — `Qwen4-35B-A3B-Q8_0` (`EXPERT_POLICY=stable`, `--ctx 65536`, `--vision`, `--suite-config`)

Avvio senza mapping vision (`vram_used = 6984 MiB`, `vram_free = 17343 MiB`). Zero session parking sull'intera sequenza:

| Fase | Richiesta | Esito | Latenza totale | Dettaglio fasi / velocità | Memoria / Reclaim / Cache |
|---|---|---|---:|---|---|
| **T1a** | Chat cold (`300→64` tok) | HTTP 200 | 16,15 s | Prefill `37,02 t/s` (`8,11 s`) · Decode `10,67 t/s` (`6,00 s`) | `expert_VRAM = 15,70 GiB` |
| **T1b** | Chat warm (`326→47` tok) | HTTP 200 | 7,66 s | Prefill `119,20 t/s` (`2,74 s`) · Decode `15,29 t/s` (`3,07 s`) | `vram_used = 22904 MiB`, `free = 1423 MiB` |
| **T2a** | Gen `1024×1024` | HTTP 200 | 64,77 s | Enc `0,25 s` · DiT `43,42 s` · VAE `3,38 s` (`variant=1`) | Reclaim `13,52 GiB` (`9,34 GiB` → RAM), H2D `29,07 GB` (DiT 1×) |
| **T2b** | Gen `2048×1152` | HTTP 200 | 132,69 s | Enc `0,08 s` · DiT `112,01 s` · VAE `8,92 s` (`variant=1`) | Reclaim `1,35 GiB` (`525 MiB` → RAM), H2D `29,41 GB` (DiT 1×) |
| **T2c** | Gen `2048×1536` | HTTP 200 | 276,99 s | Enc `0,11 s` · DiT `253,76 s` · VAE `11,16 s` (`variant=1`) | Reclaim `805 MiB` (`470 MiB` → RAM), H2D `29,61 GB` (DiT 1×) |
| **T2d** | Gen `2048×2048` | HTTP 200 | 302,49 s | Enc `7,06 s` · DiT `282,61 s` · VAE tiled `core=65` `12,59 s` (`variant=4`) | Reclaim `0 B`, H2D `41,94 GB`, `vram_free = 17026 MiB` |
| **T3** | Edit `2048×2048 → 2048×2048` | HTTP 200 | 404,67 s | VAE enc tiled `2,26 s` · Enc `11,13 s` · DiT `382,84 s` · VAE dec `7,64 s` (`variant=12`) | Reclaim `537 MiB` (`306 MiB` → RAM), PNG `16,78 MB` esatto |
| **T4** | Embed `embeddinggemma-2` | HTTP 200 | 0,28 s | `dim = 768` | `vram_used = 7310 MiB` |
| **T5** | Vision 2 img (`165→48` tok) | HTTP 200 | 14,92 s | Prefill `20,87 t/s` (`7,91 s`) · Decode `16,15 t/s` (`2,97 s`) | 1 solo map `0,84 GiB`, `parked_sessions = 0`, rilascio a fine batch |
| **T6** | Chat resume (`328→48` tok) | HTTP 200 | 9,44 s | Prefill `90,65 t/s` (`3,62 s`) · Decode **`18,01 t/s`** (`2,67 s`) | 91,9% esperti da RAM (`20.455` demotion, `42.893` RAM hit, `0` RAM eviction, `decode_hit = 93,3%`) |

- **Verifica aggiuntiva Vision 2× `1024×1024` a cache esperti piena (`vram_free = 2,42 GiB`, `2085→48` tok)**:
  - HTTP 200 in `21,93 s` (`prefill 262,11 t/s` / `7,96 s`, `decode 13,26 t/s` / `3,62 s`), **1 solo map `0,84 GiB`** per entrambe le immagini 1K, `parked_sessions = 0`, rilascio a fine batch.

#### Suite B — `Qwen3.8-27B-UD-Q4_K_S` (`--ctx 16384`, `--vision`, `--suite-config`)

Avvio senza mapping vision (`vram_used = 19264 MiB`, `vram_free = 5063 MiB`):

| Fase | Richiesta | Esito | Latenza totale | Dettaglio fasi / velocità | Memoria / Ciclo di vita |
|---|---|---|---:|---|---|
| **B1** | Chat baseline (`156→64` tok) | HTTP 200 | 2,72 s | Prefill `268,94 t/s` (`0,58 s`) · Decode `29,87 t/s` (`2,14 s`) | `vram_used = 19606 MiB`, `free = 4721 MiB` |
| **B2** | Vision 2× `1024×1024` (`2074→34` tok) | HTTP 200 | 8,37 s | Prefill `659,67 t/s` (`3,14 s`) · Decode `25,42 t/s` (`1,34 s`) | 1 solo map `0,86 GiB`, **`parked_sessions = 0`**, VRAM post `19602 MiB` (0 leak) |
| **B3** | Gen `2048×2048` | HTTP 200 | 201,51 s | Enc `0,20 s` · DiT `176,82 s` · VAE `7,58 s` (`variant=1`) | Park controllato `15,36 GiB` + restore automatico (`19436 MiB`), H2D `29,89 GB` (DiT 1×) |
| **B4** | Embed `embeddinggemma-2` | HTTP 200 | 0,17 s | `dim = 768` | `vram_used = 19746 MiB` (`+310 MiB`) |
| **B5** | Chat resume (`178→4` tok) | HTTP 200 | 0,59 s | Prefill `398,63 t/s` (`0,45 s`) · Decode **`30,13 t/s`** (`0,13 s`) | `suite_prepare_chat` rilascia adapter (`19746 → 19436 MiB`), resume pulito |

### 4.4 Copertura hardware vs `NOT_VERIFIED_ON_HARDWARE`

- **Verificato su hardware reale (RTX 3090 24 GiB CUDA)**: `Qwen4-35B-A3B-Q8_0` (`EXPERT_POLICY=stable`, `--ctx 65536`), `Qwen3.8-27B-UD-Q4_K_S` (`--ctx 16384`), `Qwen-Image-2.1-Turbo` (gen `1024×1024`, `2048×1152`, `2048×1536`, `2048×2048` + edit `2048×2048`), `google/embeddinggemma-2`, vision multi-immagine CUDA.
- **`NOT_VERIFIED_ON_HARDWARE` (coperti esclusivamente da test statici/contrattuali CPU-only e compilazione/simulazione su questa macchina)**:
  - **Apple Silicon / Metal** (`ds4_metal.m`, profili unified `24/36/64 GiB`, `madvise(MADV_DONTNEED)` su `ds4_gpu_release_aux_model_map`, `engine_vision_free_memory` via `ds4_gpu_metal_resources_reconcile`).
  - **AMD ROCm / HIP** (`rocm/ds4_rocm_runtime.cuh`, `hipMemGetInfo`, `ds4_gpu_release_aux_model_map`).
  - **Modelli non presenti localmente su questo host**: `Flash Next Q2`, `GLM-5.3`, `DeepSeek V4 / V4.1` (coperti dai contratti `test_memory_policy_contracts`, `test_memory_policy_matrix`, `ds4_image_glm53_plan`, `ds4_image_deepseek4_plan` e `config/flash-cuda-standard.env`).
