# Qwen4-35B-A3B · Motore di memoria SSD/RAM/VRAM (M2: T15–T17)

Questo documento registra il confronto con le sorgenti upstream, il profiling
baseline sulla RTX 3090 e le scelte progettuali per il completamento della
milestone M2 (**T15 Cache GPU adattiva**, **T16 Pipeline asincrona
SSD → RAM → GPU**, **T17 Placement planner e profili hardware**) sull'unico
profilo supportato `UD-Q6_K_XL`.

## 1. Confronto con sorgenti upstream e ricerca locale (pre-implementazione)

| Fonte | Revisione esatta | Percorsi ispezionati | Elementi trasferibili | Assunzioni non trasferibili |
| --- | --- | --- | --- | --- |
| Transformers | `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` | `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` | Router top-8 su 256 esperti e softmax/rinormalizzazione F32 indipendenti dalla collocazione fisica dei pesi. | Nessun offloading tiering CUDA o caching a slot. |
| llama.cpp | `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` | `src/models/qwen4exp.cpp`, `src/llama-context.cpp` | Contratto GGUF a 40 layer trunk + 1 MTP e separazione dei tensori fissi dagli esperti routed. | Non implementa cache dinamica a 3 livelli SSD/RAM/VRAM per esperti su singola GPU. |
| InferSSD | `0123896e7871373323c1a541b2f34443c1dbb036` | `src/engine/ggml/src/ggml-ssd/gpu/vram-slot-table.h`, `host/expert-cache.h`, `host/cache-stats.h`, `host/budget-linux.h`, `io/pool-ring.h`, `place/runtime-policy.h` | Ranking con decadimento temporale (`count_decay` / `half_life`), separazione tra statistiche I/O (`io_us`, `wait_io_us`) e trasferimento (`copy_us`), separazione tra fase prefill e decode, separazione tra RAM anonima/pinned e page cache Linux. | Architettura costruita attorno al CPU sink e al provider ggml proprietario, non compatibile direttamente con i kernel CUDA e l'arena `ds4_qwen4_cuda.cuh`. |
| Strata | `781d7d55abe30e99eb9394a8601f68536cf99f6c` | `engine/include/strata/plan/plan.hpp`, `engine/src/plan/plan_main.cpp`, `engine/include/strata/core/expert_cache.hpp`, `engine/src/core/expert_cache.cpp` | Planner pre-allocazione deterministico (`make_plan` / `DoesNotClose`) che deriva dalla geometria tutti i costi fissi non evictabili (incluso lo stato ricorrente GDN e la storia conv) prima di stimare la quota esperti; controllo di ammissione anti-OOM. | Layout pack nativo e geometria di default Flash Next (48 layer, 48 teste V, 512 esperti) e allocazione VMM/elastic opt-in non necessaria per l'arena bounded DS4. |
| vLLM | `2dab11399a5f302f93101fc696284640974564d0` | `docs/features/engram.md` | Staging pinned asincrono con fence esplicite per i trasferimenti H2D. | Staging FP8/MXFP4 per Hopper/Blackwell; RTX 3090 `sm_86` usa `UD-Q6_K_XL` (Q6_K/Q8_0). |
| ExMekh locale | `323ef944bf54ae5b128a2aecacd26cce3b41143c` | `ds4_qwen4_cuda.cuh`, `ds4_qwen4_expert_cache.h`, `ds4_qwen4_ranks.cuh`, `ds4_qwen4_residency.cuh`, `ds4_qwen4_transfer.cuh`, `ds4_qwen4_profile.cuh`, `ds4_linux_memory.h`, `ds4_resources.h`, `ds4.c`, [residenza Flash 3090](../performance/qwen38-flash-3090-residency-20261003.md), [prefill Flash](../performance/qwen-flash-prefill-strata-20261008.md) | Arena bounded, cache a 3 livelli, segment tree `decode_rank_*`, `ds4_read_queue`, pool DMA pinned `transfer_host[2]`, persistenza checkpoint `expert_state_export/import`. | `decode_rank_active` bloccato da `DS4_CUDA_QWEN4_HYBRID_MOE` (inattivo su Q6); `expert_reads_pump` disattiva l'I/O asincrono quando RAM=0; `stage_experts` in decode legge due volte `selected` con 4 sync per layer e legge i miss SSD in modo sincrono; `expert_demote` sincronizza lo stream ad ogni eviction; il planner stampa ancora `resident model 28.35 GiB` senza controllo di ammissione tiering. |

## 2. Evidenze di profiling baseline (RTX 3090 `sm_86`, 22,4 GiB VRAM liberi, 42,5 GiB RAM disponibili, PCIe Gen4 ×2)

Misure acquisite sul commit `323ef94` con `ds4-bench --cuda` su
`Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` (MTP disattivato, teacher-forced decode).

### Località per dominio (512 prefill + 64 decode per dominio, 40 layer × 256 esperti)

| Dominio | Unici medi (all / decode) | Esperti per 50% / 80% / 95% (all) | Esperti per 80% decode | Decode baseline (auto 18 GiB VRAM) |
| --- | ---: | --- | ---: | ---: |
| Italiano (`promessi_sposi`) | 125,0 / 57,2 | 7,8 / 25,8 / 56,4 | 18,6 / 256 | 37,25 t/s |
| Codice C/header | 187,2 / 85,7 | 15,7 / 49,0 / 105,2 | 28,6 / 256 | 27,20 t/s |
| Matematica | 162,0 / 98,5 | 16,9 / 46,1 / 91,2 | 41,0 / 256 | 34,79 t/s |
| Tool calling JSON | 177,4 / 114,1 | 21,1 / 56,0 / 104,9 | 49,0 / 256 | 33,00 t/s |

Sovrapposizione Jaccard media dei top-64 esperti tra domini (40 layer):
- Italiano vs Codice: **0,108** · Italiano vs Tool: **0,114** · Italiano vs Matematica: **0,123**
- Codice vs Matematica: **0,175** · Codice vs Tool: **0,240** · Matematica vs Tool: **0,294**

I domini usano sottoinsiemi di esperti quasi disgiunti: un placement statico
sul primo chunk decade drasticamente al cambio di dominio.

### Confronto trace multi-dominio (2048 prefill + 128 decode, 4 domini in sequenza)

Simulazione su trace reale `multidomain.trace.csv` (esperti interi 3×860 KiB = 2,46 MiB):

| Budget VRAM / RAM | Policy | Decode hit | All hit | Decode H2D | All H2D | Disk | Eviction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 GiB / 8 GiB | `static` | 6,36% | 14,43% | 94.387 MiB | 170.789 MiB | 66.837 MiB | 0 |
| 4 GiB / 8 GiB | `lru` | 81,40% | 41,11% | 18.752 MiB | 117.539 MiB | 86.714 MiB | 46.098 |
| 4 GiB / 8 GiB | `lfu128` | 82,95% | 54,26% | 17.187 MiB | 91.286 MiB | 53.882 MiB | 13.151 |
| 4 GiB / 8 GiB | `adaptive` | 84,59% | 54,82% | 15.529 MiB | 90.181 MiB | 56.749 MiB | 16.283 |
| 4 GiB / 8 GiB | `decay (hl=64)` | 83,79% | 54,67% | 16.338 MiB | 90.481 MiB | 49.859 MiB | 9.984 |
| 4 GiB / 8 GiB | `decay (hl=32)` | **84,93%** | **55,60%** | **15.189 MiB** | **88.626 MiB** | 52.165 MiB | 12.317 |
| 8 GiB / 16 GiB | `static` | 13,35% | 27,05% | 87.344 MiB | 145.604 MiB | 22.906 MiB | 0 |
| 8 GiB / 16 GiB | `lru` | 91,47% | 46,19% | 8.601 MiB | 107.388 MiB | 44.474 MiB | 40.309 |
| 8 GiB / 16 GiB | `lfu128` | 93,49% | 69,45% | 6.561 MiB | 60.967 MiB | 35.361 MiB | 18.253 |
| 8 GiB / 16 GiB | `decay (hl=32)` | **93,91%** | **71,03%** | **6.143 MiB** | **57.830 MiB** | 35.007 MiB | 15.300 |
| 12 GiB / 16 GiB | `lfu128` | 96,73% | 78,72% | 3.298 MiB | 42.473 MiB | 31.921 MiB | 12.116 |
| 12 GiB / 16 GiB | `decay (hl=64)` | **97,10%** | **80,11%** | **2.926 MiB** | **39.707 MiB** | 32.137 MiB | **10.218** |

### Misure live baseline sotto pressione (1024 ctx + 64 decode, 2 rep, 4 GiB VRAM esperti)

| Configurazione baseline (`323ef94`) | Prefill rep1/rep2 | Decode rep1/rep2 | `victim_select_ms` (64 dec) | `async_reads` | `expert_read_ms` | Evictions / Demotions |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `stable` (4G VRAM / 8G RAM) | 72,4 / 94,7 t/s | 13,29 / 14,12 t/s | 553,8 / 519,4 ms | 27.023 | 15.987 ms | 6.344 / 6.140 |
| `lru` (4G VRAM / 8G RAM) | 33,9 / 32,6 t/s | 8,71 / 8,57 t/s | 751,8 / 772,2 ms | 27.603 | 14.430 ms | 107.702 / 102.939 |
| `recent128` (4G VRAM / 8G RAM) | 60,0 / 68,9 t/s | 14,45 / 14,30 t/s | 487,7 / 487,6 ms | 27.056 | 14.917 ms | 30.061 / 26.334 |
| `adaptive` (4G VRAM / 8G RAM) | 57,2 / 64,6 t/s | 12,33 / 12,12 t/s | 660,3 / 671,5 ms | 27.098 | 14.894 ms | 38.086 / 33.901 |
| `ssd_only` (4G VRAM / 0 RAM) | 38,8 / 44,8 t/s | 10,89 / 11,24 t/s | 161,6 / 157,2 ms | **0** | **27.763 ms** | 30.061 / 0 |

Colli di bottiglia identificati direttamente dai numeri:
1. **`victim_select_ms`**: fino a 772 ms su soli 64 token di decode (12 ms/token) perché `decode_rank_active` è disabilitato senza `HYBRID_MOE`.
2. **`expert_demote` sincrono**: 26.334–102.939 chiamate a `cudaStreamSynchronize` durante eviction da VRAM verso RAM pinned.
3. **Decode `stage_experts` sincrono**: legge due volte `selected` D2H per layer (4 barriere `cudaStreamSynchronize` per layer) e legge i miss SSD uno alla volta in modo sincrono senza prefetch delle proiezioni `down` durante `mid`.
4. **Modalità `ssd-streamed` (`RAM=0`) senza I/O asincrono**: `expert_reads_pump` salta tutti i job (`async reads = 0`) se `expert_ram_slot` ritorna `SIZE_MAX`, degradando a letture sincrone single-thread (27,8 s).
5. **Nessun placement planner pre-allocazione**: mancano calcolo deterministico dei costi fissi (dense + GDN + QSA KV/indexer + workspace), separazione esplicita pinned/pageable/page cache e admission control anti-OOM per i profili `full-resident`, `hybrid` e `ssd-streamed`.

## 3. Approccio scelto per T15–T17

Nessuna modifica alla matematica del router, alla quantizzazione o ai kernel aritmetici: tutti i logit devono rimanere **bit-identici** tra policy e modalità di memoria.

1. **T15 — Cache GPU adattiva**:
   - Aggiungere il ranking a decadimento temporale esponenziale (`DS4_CUDA_QWEN4_EXPERT_POLICY=decay`, half-life configurabile `DS4_CUDA_QWEN4_DECAY_HALFLIFE`, default 64,0) con normalizzazione sulla somma dei pesi temporali così da mantenere probabilità comparabili tra i 40 layer.
   - Abilitare il segment tree `decode_rank_active` (`O(log N)`) per ogni `tiered_cache` in decode (`T <= 8`, default attivo, disattivabile con `DS4_CUDA_QWEN4_DECODE_RANKS=0`), azzerando il rebuild `O(N)` per layer.
   - Separare la strategia di ammissione prefill/decode (`DS4_CUDA_QWEN4_PREFILL_ADMIT=always|fill|never`).
   - Aggiungere telemetria per-layer (`ds4_gpu_qwen4_layer_cache_stats`: hit/miss totali e decode, eviction, byte H2D, byte SSD) e API di restore caldo dopo parking/checkpoint (`ds4_gpu_qwen4_expert_preload_warm`).
2. **T16 — Pipeline asincrona SSD → RAM → GPU**:
   - Aggiungere un pool pinned bounded dedicato ai read worker (`DS4_READ_QUEUE_DEPTH` slot allineati `O_DIRECT`) per mantenere letture SSD multi-worker asincrone anche con `RAM=0` (`ssd-streamed`) o sotto pressione RAM.
   - Ristrutturare `stage_experts` in decode: readback singolo di `selected` per layer (riutilizzato da `down`), invio immediato dei miss `gate`/`up`/`down` sulla coda asincrona `expert_reads` (prefetch deterministico di `down` durante il calcolo `mid`, zero speculazione sprecata), trasferimento H2D su `expert_copy_stream` con sincronizzazione event-only su `compute_stream`, pointer table in buffer pinned double-buffered.
   - Rendere asincrona `expert_demote` su `expert_copy_stream` eliminando il `cudaStreamSynchronize` sincrono per singola eviction, sincronizzando via evento solo prima del riuso host di uno slot demotato.
   - Misurare separatamente latenza disco (`expert_read_ms`, `host_wait_ms`), latenza trasferimento H2D GPU (`expert_h2d_ms`) e tempo di attesa pesi (`gpu_wait_ms`).
3. **T17 — Placement planner e profili hardware**:
   - Introdurre `ds4_qwen4_plan.h` (puro C99, testabile senza GPU) con calcolo deterministico di: dense fissi, esperti routed, Engram SSD, QSA KV + indexer, stato ricorrente GDN + conv + PLE, workspace/margine, memoria host pinned vs pageable vs OS page cache.
   - Supportare le modalità `auto`, `full-resident`, `hybrid`, `ssd-streamed` (`--memory-mode`, `DS4_QWEN4_MEMORY_MODE`), budget configurabili (`--vram-budget`, `--ram-budget`) e admission control pre-allocazione anti-OOM per nuove sessioni e cambi di contesto.
   - Integrare la stampa del piano e il controllo di ammissione nel runtime CLI/server/bench di Qwen4-35B.

## 4. Implementazione finale e raffinamento post-profiling

### Moduli aggiunti e aggiornati
- [ds4_qwen4_expert_cache.h](../../ds4_qwen4_expert_cache.h): aggiunte `ds4_qwen4_expert_decay_observe()` e `ds4_qwen4_expert_decay_frequency()` (EWMA normalizzata sulla somma dei pesi temporali, comparabile fra tutti i 40 layer).
- [ds4_qwen4_ranks.cuh](../../ds4_qwen4_ranks.cuh): abilitato `decode_rank_active` (`O(log N)` segment tree) su tutto il decode tierizzato (`T <= 8`, default attivo `DS4_CUDA_QWEN4_DECODE_RANKS=1`), rimuovendo il blocco `DS4_CUDA_QWEN4_HYBRID_MOE`.
- [ds4_qwen4_runtime.h](../../ds4_qwen4_runtime.h) e [ds4_gpu.h](../../ds4_gpu.h): aggiunta `ds4_gpu_qwen4_layer_cache_stats`, estesa `ds4_gpu_qwen4_tier_stats` (latenze disco/H2D/attesa GPU, contatori decode, separazione `host_pinned_bytes` / `host_pageable_bytes`) ed esposte `ds4_gpu_qwen4_layer_stats_get`, `ds4_gpu_qwen4_expert_preload_warm`, `ds4_gpu_device_memory_info`, `ds4_gpu_qwen4_set_memory_plan`.
- [ds4_qwen4_cuda.cuh](../../ds4_qwen4_cuda.cuh), [ds4_qwen4_profile.cuh](../../ds4_qwen4_profile.cuh), [ds4_qwen4_residency.cuh](../../ds4_qwen4_residency.cuh), [ds4_cuda.cu](../../ds4_cuda.cu):
  - **T15**: policy `decay` con aggiornamento **lazy-stride** in decode (`T == 1` sincronizza subito i soli `NS = 8` esperti selezionati e aggiorna gli altri ogni `max(1, min(16, half_life / 8))` token, mantenendo esatto lo stato EWMA e il segment tree contro `CHECK_VICTIMS=1` e riducendo `victim_select_ms` di `4×` a zero eviction), controllo fase `DS4_CUDA_QWEN4_PREFILL_ADMIT=always|fill|never`, toggle `DS4_CUDA_QWEN4_RAM_PAGEABLE=0|1`, telemetria per-layer (`DS4_CUDA_QWEN4_LAYER_STATS=1`), restore caldo `ds4_gpu_qwen4_expert_preload_warm` (collegato in `ds4.c` con `DS4_CUDA_QWEN4_WARM_RESTORE=1`).
  - **T16**: ring pinned bounded da `DS4_READ_QUEUE_DEPTH = 16` slot allineati `O_DIRECT` in `expert_reads` per I/O SSD asincrono anche con `RAM = 0` (`ssd-streamed`); `expert_demote` e sorgenti RAM protette da eventi (`ram_demote_gen`, `ram_read_gen`) senza `cudaStreamSynchronize` per eviction; pipeline decode asincrona in `stage_experts` con readback singolo di `selected` (`mid -> down`), prefetch SSD immediato di `gate + up + down` su `mid`, staging double-buffered su device (`decode_stage_dev[2]`) e pointer table pinned (`decode_ptrs_host[2]`), trasferimento H2D su `expert_copy_stream` con handoff GPU-only via `cudaStreamWaitEvent`.
- [ds4_linux_memory.h](../../ds4_linux_memory.h), [ds4_qwen4_plan.h](../../ds4_qwen4_plan.h), [ds4_ssd.h](../../ds4_ssd.h), [ds4_ssd.c](../../ds4_ssd.c), [ds4.h](../../ds4.h), [ds4.c](../../ds4.c), [ds4_cli.c](../../ds4_cli.c), [ds4_bench.c](../../ds4_bench.c), [ds4_server.c](../../ds4_server.c), [ds4_help.c](../../ds4_help.c):
  - **T17**: snapshot Linux `/proc/meminfo` che separa `nonmovable_avail` da `page_cache` (`Buffers + Cached + SReclaimable`), planner deterministico `ds4_qwen4_plan_build` con controllo di ammissione pre-allocazione e delta incrementale multi-sessione (`ds4_qwen4_plan_session_delta_vram`), flag `--memory-mode`, `--vram-budget`, `--ram-budget` su `ds4`, `ds4-bench` e `ds4-server`.

## 5. Verifica dei gate M2 (RTX 3090 `sm_86`, `UD-Q6_K_XL`)

- **Test unitari e kernel**:
  - `tests/test_qwen4_plan` (profili 24 GiB hybrid, 48 GiB full-resident, SSD-streamed, multi-sessione, parser budget e `/proc/meminfo`): **PASS**.
  - `tests/test_qwen4_expert_cache` (policy hot/LRU/recent + decadimento esponenziale normalizzato): **PASS**.
  - `tests/test_qwen4_ranks` (4096 epoche, oracle GPU/RAM): **PASS**.
  - `tests/test_read_queue`, `tests/test_qwen4_cpu`, `tests/test_qwen4_ngrams`: **PASS**.
  - `DS4_CUDA_QWEN4_TIERED_CACHE=1 DS4_CUDA_QWEN4_CHECK_VICTIMS=1 ./tests/test_qwen4_cuda` (`recent`, `decay`, `RAM=0`, `PREFILL_ADMIT=fill`, incluso warm preload e telemetria tier/layer): **PASS** (0 divergenze dal linear oracle).
- **Parità numerica live (248.320 logit + 16 token greedy)**:
  - `auto/hybrid`, `decay (hl=64)`, `PREFILL_ADMIT=fill`, `PREFILL_ADMIT=never`, `RAM_PAGEABLE=1`, `ssd-streamed`: tutti **`max_abs_diff = 0.0e+00`** (bit-exact) e testo generato identico.
  - `python3 tests/test_qwen4_35b_live.py --model ... --sparse`: **PASS**.
- **Admission control live anti-OOM**:
  - `--memory-mode full-resident` su RTX 3090 (24 GiB): rifiutato preventivamente (`requires 24.61 GiB VRAM for routed experts, only 17.69 GiB available`).
  - `--vram-budget 2GB`: rifiutato preventivamente (`VRAM budget 2.00 GiB < required non-evictable 5.08 GiB`).
  - `--memory-mode hybrid --ram-budget 0`: rifiutato preventivamente con suggerimento `ssd-streamed`.
- **Report prestazioni**:
  - [Cache esperti adattiva (T15)](../performance/qwen4-35b/expert-cache.md)
  - [Pipeline SSD→RAM→GPU e profili hardware (T16–T17)](../performance/qwen4-35b/q6-streaming.md)

## 6. Estensione 2026-12-10: reclaim cooperativo sotto `EXPERT_POLICY=stable` e demotion `VRAM → RAM`

L'evoluzione del reclaim multi-modello (suite nativa e vision) è specificata in
[Orchestrazione adattiva della memoria](adaptive-memory-orchestration.md) e
verificata su RTX 3090 con `Qwen4-35B-A3B-Q8_0` in
[adaptive-memory-orchestration-20261210.md](../diagnostics/adaptive-memory-orchestration-20261210.md):

- [ds4_qwen4_reclaim_plan.h](../../ds4_qwen4_reclaim_plan.h) (puro C++17,
  coperto senza GPU da `make test-qwen4-reclaim-plan`) calcola bucket
  geometrici adattivi fino all'85% delle arene non permanenti (≤6 gruppi per
  `ds4_executor`, granularità per-arena per gli shortfall diretti di vision).
- [ds4_qwen4_reclaim.cuh](../../ds4_qwen4_reclaim.cuh) consente il reclaim
  anche con `DS4_CUDA_QWEN4_EXPERT_POLICY=stable` (conservando gli
  `stable_offsets`) ed esegue la demotion asincrona `VRAM → RAM` degli slot
  caldi su `expert_copy_stream` prima di `cudaFree`, evitando ricariche fredde
  da SSD al rientro in chat.
- Il reclaim è abilitato su tutte le taglie MoE tierizzate (`Qwen4-35B`,
  `Flash Next`, `Qwen4-Mini`), sia con `--suite-config` sia con `--vision`.
