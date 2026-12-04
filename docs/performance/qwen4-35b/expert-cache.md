# Qwen4-35B-A3B · Cache GPU adattiva per esperti (T15)

## 1. Condizioni di misura e provenienza

- **Hardware**: NVIDIA GeForce RTX 3090 (`sm_86`, 24.576 MiB VRAM, ~22,75 GiB liberi, PCIe Gen4 ×2), Intel i9-14900K (16 CPU logiche in WSL2 Ubuntu 24.04), 47,05 GiB RAM (~42,5 GiB disponibili), CUDA 12.4.131.
- **Modello (unico profilo supportato)**: `gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` (28,36 GiB, 40 layer trunk × 256 esperti routed + 1 layer MTP) + `00002-of-00002.gguf` (20,27 GiB Engram Q8_0 via `pread`), MTP disattivato.
- **Baseline congelata**: commit `323ef944bf54ae5b128a2aecacd26cce3b41143c`.
- **Audit sorgenti pre-implementazione**: registrato in [qwen4-memory-engine.md](../../architecture/qwen4-memory-engine.md) (Transformers `a190db5d`, llama.cpp `a4e5552d`, InferSSD `0123896e`, Strata `781d7d55`, vLLM `2dab1139`).

## 2. Località multi-dominio su trace reali (40 layer × 256 esperti)

Trace catturate via `DS4_CUDA_QWEN4_EXPERT_TRACE` su 4 domini distinti (`512 ctx + 64 decode` ciascuno):

| Dominio | Unici medi / layer (all / decode) | Esperti per 50% / 80% / 95% | Esperti per 80% decode |
| --- | ---: | --- | ---: |
| Italiano (`promessi_sposi`) | 125,0 / 57,2 | 7,8 / 25,8 / 56,4 | 18,6 / 256 |
| Codice C/header | 187,2 / 85,7 | 15,7 / 49,0 / 105,2 | 28,6 / 256 |
| Matematica | 162,0 / 98,5 | 16,9 / 46,1 / 91,2 | 41,0 / 256 |
| Tool calling JSON | 177,4 / 114,1 | 21,1 / 56,0 / 104,9 | 49,0 / 256 |

Sovrapposizione Jaccard media dei top-64 esperti tra domini: **0,108** (Italiano vs Codice) fino a **0,294** (Matematica vs Tool). Un placement statico decade fino al **6,36%–13,35%** di decode hit rate sui cambi di dominio (simulazione trace `2048 prefill + 128 decode`), mentre il decadimento temporale esponenziale (`decay`) raggiunge **84,93%** (`4G/8G`), **93,91%** (`8G/16G`) e **97,10%** (`12G/16G`).

## 3. Confronto live sotto pressione (`4 GiB VRAM esperti / 8 GiB RAM`, `1024 ctx + 64 decode`, 2 rep)

Workload multi-dominio (`italian + code + math + tool`, `chunk=256`, teacher-forced decode).

| Policy | Baseline `323ef94` Prefill (rep1 / rep2) | Post-M2 Prefill (rep1 / rep2) | Baseline `323ef94` Decode (rep1 / rep2) | Post-M2 Decode (rep1 / rep2) | `victim_select_ms` (64 dec) | Evictions | Decode hit% (40 layer min–max) |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| `stable` (statico) | 72,4 / 94,7 t/s | 70,8 / 95,2 t/s | 13,29 / 14,12 t/s | **16,45 / 17,50 t/s** (+23,9%) | 553,8 → **45,1 / 38,4 ms** | 6.341 | 90,8% (82,7%–96,5%) |
| `lru` | 33,9 / 32,6 t/s | 35,3 / 34,9 t/s | 8,71 / 8,57 t/s | **10,45 / 10,44 t/s** (+21,8%) | 772,2 → **32,9 / 36,7 ms** | 107.662 | 87,2% (76,8%–95,9%) |
| `adaptive` | 57,2 / 64,6 t/s | 59,8 / 67,4 t/s | 12,33 / 12,12 t/s | **14,49 / 14,12 t/s** (+17,5%) | 671,5 → **52,7 / 50,9 ms** | 38.083 | 91,0% (83,6%–95,7%) |
| `recent128` (default) | 60,0 / 68,9 t/s | 61,4 / 72,3 t/s | 14,45 / 14,30 t/s | **17,16 / 17,74 t/s** (+24,1%) | 487,7 → **39,7 ms** | 30.061 | 90,7% (83,0%–96,1%) |
| `decay (hl=64)` + lazy-stride | — | **66,7 / 81,5 t/s** (+18,3% vs base) | — | **18,73 / 18,98 t/s** (+32,7% vs base) | **321,5 ms tot** (vs 494,1 pre-fix) | **21.306** (-29,1%) | **91,0%** (84,0%–95,5%) |
| `decay (hl=64)` + `PREFILL_ADMIT=fill` | — | **71,9 / 98,8 t/s** (+43,4% warm!) | — | 12,73 / **18,28 t/s** | 137,1 / 128,4 ms | **6.720** | 88,9% / **92,2%** (warm) |

### A/B interleavato (3 coppie): `recent128` vs `decay (hl=64)` con lazy-stride

1. **Sotto pressione `4G/8G` (`1024 ctx + 64 decode`, 2 rep)** — `decay64` vince **3/3 coppie** su ogni metrica:
   - Wall time mediano: `40,77 s` → **`37,50 s` (-8,0%)**
   - Prefill mediano: `61,37 / 72,33 t/s` → **`66,70 / 81,49 t/s` (+8,7% / +12,7%)**
   - Decode mediano: `17,16 / 17,74 t/s` → **`18,73 / 18,98 t/s` (+9,1% / +7,0%)** (picco `19,22 t/s`, **+8,5%** sopra `stable` post-M2)
   - Evictions: `30.061` → **`21.306` (-29,1%)** · Misses: `77.716` → **`75.564`**
2. **Su RTX 3090 piena 24 GiB (`1024 ctx + 64 decode`, 0 eviction)** — pareggio sostanziale:
   - `recent128`: wall `19,59 s`, prefill `95,72 / 357,98 t/s`, decode `44,17 / 50,90 t/s`, `victim_select_ms = 10,9 ms`.
   - `decay64`: wall `19,52 s`, prefill `98,58 / 356,90 t/s`, decode `43,86 / 50,12 t/s`, `victim_select_ms = 17,3 ms` (sceso da `67,9 ms` prima del lazy-stride).

**Scelta operativa**: `recent128` resta il default a zero-regressione (compatibile con Flash Next e ottimale quando il working set entra in VRAM con 0 eviction), mentre `DS4_CUDA_QWEN4_EXPERT_POLICY=decay` (`DS4_CUDA_QWEN4_DECAY_HALFLIFE=64`) è la policy consigliata sotto pressione VRAM e in sessioni multi-dominio lunghe. `DS4_CUDA_QWEN4_PREFILL_ADMIT=fill` accelera ulteriormente il prefill warm (`+43%`) proteggendo gli esperti caldi dal churn di prefill.

## 4. Parità numerica e warm restore

- **Bit-exactness (248.320 logit + 16 token greedy)**: `recent128`, `decay (hl=64)`, `PREFILL_ADMIT=fill`, `PREFILL_ADMIT=never`, `RAM_PAGEABLE=1` e `ssd-streamed` hanno tutti **`max_abs_diff = 0.0e+00`** e output identico.
- **Linear oracle check**: `DS4_CUDA_QWEN4_TIERED_CACHE=1 DS4_CUDA_QWEN4_CHECK_VICTIMS=1 ./tests/test_qwen4_cuda` **PASS** per `recent`, `decay`, `RAM=0`, `PREFILL_ADMIT=fill`.
- **Warm restore**: `ds4_gpu_qwen4_expert_preload_warm` testato dopo `ds4_gpu_qwen4_expert_state_import` in `tests/test_qwen4_cuda` (opt-in in `ds4.c` via `DS4_CUDA_QWEN4_WARM_RESTORE=1`).

## 5. Riproduzione

```bash
make -j4 CUDA_ARCH=sm_86 ds4 ds4-bench tests/test_qwen4_expert_cache tests/test_qwen4_ranks tests/test_qwen4_cuda
./tests/test_qwen4_expert_cache && ./tests/test_qwen4_ranks
DS4_CUDA_QWEN4_TIERED_CACHE=1 DS4_CUDA_QWEN4_EXPERT_POLICY=decay DS4_CUDA_QWEN4_CHECK_VICTIMS=1 ./tests/test_qwen4_cuda
DS4_CUDA_QWEN4_EXPERT_CACHE_MB=4096 DS4_CUDA_QWEN4_RAM_CACHE_MB=8192 \
  DS4_CUDA_QWEN4_EXPERT_POLICY=decay DS4_CUDA_QWEN4_DECAY_HALFLIFE=64 \
  DS4_CUDA_QWEN4_CACHE_STATS=1 DS4_CUDA_QWEN4_LAYER_STATS=1 DS4_BENCH_TIER_DECODE=1 \
  ./ds4-bench --cuda -m gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-start 1024 --ctx-max 1024 --ctx-alloc 1152 \
  --prefill-chunk 256 --gen-tokens 64 --teacher-forced-decode --repetitions 2
```
