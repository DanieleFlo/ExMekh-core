# Qwen4-35B-A3B · Benchmark della gerarchia di memoria (M8 T41)

## 1. Condizioni di misura e provenienza

- **Data e revisione base**: 2026-12-07, branch `feature/qwen4-35b` su commit base `1a3a8d9` (+ integrazione M7 T37–T40 locale).
- **Hardware**: NVIDIA GeForce RTX 3090 (`sm_86`, 24.576 MiB VRAM, ~22,75 GiB liberi), Intel i9-14900K (16 CPU logiche in WSL2 Ubuntu 24.04), ~47 GiB RAM host, NVMe locale, CUDA 12.4.131.
- **Modello (unico profilo supportato)**: `gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` (28,36 GiB, 40 layer × 256 esperti routed + 1 layer MTP disattivato) + `00002-of-00002.gguf` (20,27 GiB Engram Q8_0).
- **Workload identico**: `ds4-bench --cuda --prompt-file speed-bench/promessi_sposi.txt --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 --prefill-chunk 512 --gen-tokens 64 --repetitions 2` (`rep1 = cold`, `rep2 = warm`), telemetria `DS4_BENCH_TIER_DECODE=1 DS4_BENCH_DECODE_TIMES=1 DS4_CUDA_QWEN4_CACHE_STATS=1`, campionamento GPU `nvidia-smi` ogni `250 ms`, dump logit completo al frontier `--dump-frontier-logits-dir`.
- **Audit sorgenti**: continuità con l'audit registrato in [qwen4-memory-engine.md](../../architecture/qwen4-memory-engine.md) e [expert-cache.md](expert-cache.md) (nessuna modifica a kernel o dispatch in T41; misura pura della gerarchia esistente).

## 2. Matrice gerarchia di memoria (`ctx = 2048`, `gen = 64`, `rep1 cold` / `rep2 warm`)

### A. Prestazioni, latenza e potenza GPU

| Profilo | Engram | Prefill cold / warm (t/s) | TTFT cold / warm (ms) | Decode cold / warm (t/s, steady warm) | ITL p50 / p95 warm (ms) | Peak VRAM (MiB) | Host pinned / pageable (MiB) | Power avg / peak (W) · Temp · Clock | Max logit diff vs ref |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Hybrid 24G** (`recent128`, 71,7% VRAM exp) | `pread` (SSD) | 201,94 / 613,58 | 10.166 / 3.356 | 48,04 / **54,21** (54,56) | **18,32 / 19,27** | 20.678 | 141,3 / 0,1 | 249,7 / 369,5 W · 68 °C · 1.988 MHz | `0.0e+00` (ref) |
| **Hybrid 24G** (`recent128`, 71,7% VRAM exp) | `cached` (row cache) | 209,24 / **626,00** | 9.810 / 3.290 | **51,70** / **54,63** (54,99) | **18,25 / 19,18** | 20.660 | 141,3 / 0,1 | 265,5 / 362,8 W · 68 °C · 1.980 MHz | `0.0e+00` |
| **Hybrid 24G** (`recent128`, 71,7% VRAM exp) | `mmap` (RAM) | 207,38 / 623,38 | 9.899 / 3.303 | 51,44 / **55,28** (55,64) | **17,83 / 19,03** | 20.653 | 141,3 / 0,1 | 267,3 / 359,1 W · 68 °C · 1.980 MHz | `0.0e+00` |
| **RAM Streaming** (`4G VRAM / 8G RAM`, `decay64`, 16,2% VRAM exp) | `pread` (SSD) | 109,97 / 133,70 | 18.707 / 15.401 | 22,46 / **21,99** (22,35) | **40,98 / 71,06** | **9.017** | 8.333,4 / 0,9 | 217,7 / 286,9 W · 65 °C · 1.995 MHz | `0.0e+00` |
| **SSD Streaming** (`4G VRAM / 0 RAM`, `--memory-mode ssd-streamed`, `decay64`) | `pread` (SSD) | 127,07 / 144,63 | 16.187 / 14.231 | 22,00 / **22,01** (22,26) | **42,29 / 68,99** | **9.273** | **141,3** / 0,4 | 219,7 / 244,8 W · 60 °C · 1.995 MHz | `0.0e+00` |

*Nota TTFT*: calcolato come `prefill_tokens / prefill_tps * 1000 + first_tok_ms` sulla stessa frontiera di 2.048 token.

### B. Traffico SSD/PCIe, hit rate e tempi di attesa I/O (64 token di decode)

| Profilo | Fase | Decode hit% (40 layer) | Evict / Demote | Async SSD reads | SSD MiB/tok | PCIe H2D MiB/tok | `ssd_read_ms` | `ssd_wait_ms` | `h2d_ms` | `gpu_wait_ms` | `victim_select_ms` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hybrid 24G** (`pread`) | cold / warm | 99,8% / **100,0%** | 0 / 0 | 108 / 0 | 1,38 / **0,00** | 1,38 / **0,00** | 56,7 / 0,0 | 21,2 / **0,0** | 1,6 / 0,0 | 886,2 / 832,0 | 2,8 / 2,8 |
| **Hybrid 24G** (`cached`) | cold / warm | 99,8% / **100,0%** | 0 / 0 | 108 / 0 | 1,38 / **0,00** | 1,38 / **0,00** | 65,3 / 0,0 | 24,4 / **0,0** | 1,6 / 0,0 | 879,3 / 828,6 | 2,7 / 2,8 |
| **Hybrid 24G** (`mmap`) | cold / warm | 99,8% / **100,0%** | 0 / 0 | 108 / 0 | 1,38 / **0,00** | 1,38 / **0,00** | 61,1 / 0,0 | 22,7 / **0,0** | 1,7 / 0,0 | 892,9 / 817,8 | 2,8 / 2,9 |
| **RAM Streaming (`4G/8G`)** | cold / warm | **93,4%** / **93,4%** | 1.319 / 1.313 | 270 / 270 | **3,46** / **3,46** | 51,92 / 51,92 | 160,1 / 171,5 | **56,1 / 62,3** | 23,2 / 25,4 | 2.404 / 2.484 | 42,1 / 42,2 |
| **SSD Streaming (`4G/0`)** | cold / warm | **93,4%** / **93,4%** | 1.319 / 0 | 4.051 / 4.051 | 51,92 / 51,92 | 51,92 / 51,92 | 2.229,9 / 2.195,3 | 753,9 / 723,0 | 60,4 / 62,2 | 2.496 / 2.466 | 28,3 / 29,0 |

*Distribuzione per-layer sotto pressione (`4G/8G`, `decay64`)*: il range sui 40 layer trunk misurato con `DS4_CUDA_QWEN4_LAYER_STATS=1` in [expert-cache.md](expert-cache.md) è `84,0%–95,5%` (su RTX 3090 24 GiB a caldo tutti i 40 layer raggiungono `100,0%` senza eviction).

## 3. Osservazioni chiave

1. **Engram SSD (`pread`) vs `cached` vs RAM (`mmap`)**:
   - A caldo su RTX 3090 24 GiB, `pread` raggiunge **54,21 t/s** (`p50 = 18,32 ms`), `cached` **54,63 t/s** (`+0,8%`) e `mmap` **55,28 t/s** (`+2,0%`, `p50 = 17,83 ms`).
   - A freddo (`rep1`), `cached` (`51,70 t/s`, `+7,6%`) e `mmap` (`51,44 t/s`, `+7,1%`) riducono l'overhead delle prime lookup Engram senza aumentare la VRAM. Mantenere `pread` come default risparmia ~20,3 GiB di pressione su page-cache/RSS restando entro il 2% del picco warm, mentre `DS4_QWEN4_ENGRAM_MODE=cached` offre un compromesso bounded per sistemi con molta RAM.
2. **RAM streaming (`4G/8G`) vs SSD streaming (`4G/0`, `--memory-mode ssd-streamed`)**:
   - Con soli **4 GiB** di cache esperti in VRAM (`peak VRAM ~9,0–9,3 GiB`, compatibile con GPU da 12 GiB), il decode rimane a **`22,0–22,5 t/s`** (p50 `41–42 ms`) su entrambe le modalità.
   - Il tier intermedio RAM da 8 GiB riduce il traffico SSD di **15,0×** (`3,46` vs `51,92 MiB/tok`) e l'attesa host SSD di **11,6×** (`62,3` vs `723,0 ms` su 64 token), al costo di `8,14 GiB` di RAM host pinned.
   - La modalità `ssd-streamed` azzera lo slab RAM (`141,3 MiB` pinned, **59× meno RAM**) e migliora il prefill cold (`127,1` vs `110,0 t/s`) grazie al ring asincrono a 4 worker SSD; il decode resta comunque limitato dal trasferimento PCIe H2D (`51,92 MiB/tok`, `gpu_wait ~2,47 s` su 64 token).
3. **Correttezza numerica**: tutte e 5 le configurazioni producono **248.320 logit bit-identici** (`max_abs_diff = 0.0e+00`).
4. **MTP, Vision e Native Suite**:
   - **MTP**: resta disattivato di default in produzione (`--no-mtp`, bloccato anche dal catalogo gestito Core). I risultati di qualificazione del drafter NextN (prosa `25/38` accettazioni a profondità 1, sequenza numerica `31/31`, parità greedy confermata) sono documentati in [mtp.md](mtp.md).
   - **Vision e Native Suite**: qualificati su RTX 3090 sia in [native-suite.md](native-suite.md) (transizioni `LLM → Image → Vision → Embedding → LLM` a 4K/16K, PNG bit-exact, zero OOM) sia nella suite live ExMekh-Lib M7 T40 (`test_qwen4_35b_exmekh_live.py` 4/4 OK in `33,6 s`; `test_suite_exmekh_live.py` 2/2 OK in `107,6 s` su `ctx = 65536` avviato via `start-ds4-server.sh --manual`).

## 4. Riproduzione

```bash
# Baseline hybrid 24G + Engram pread / cached / mmap
for mode in pread cached mmap; do
  DS4_CUDA_QWEN4_TIERED_CACHE=1 DS4_QWEN4_ENGRAM_MODE="$mode" \
    DS4_CUDA_QWEN4_EXPERT_POLICY=recent128 DS4_BENCH_TIER_DECODE=1 DS4_BENCH_DECODE_TIMES=1 \
    ./ds4-bench --cuda -m gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
    --prompt-file speed-bench/promessi_sposi.txt --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 \
    --prefill-chunk 512 --gen-tokens 64 --repetitions 2
done

# Confronto RAM streaming (4G/8G) vs SSD streaming (4G/0)
DS4_CUDA_QWEN4_TIERED_CACHE=1 DS4_CUDA_QWEN4_EXPERT_CACHE_MB=4096 DS4_CUDA_QWEN4_RAM_CACHE_MB=8192 \
  DS4_CUDA_QWEN4_EXPERT_POLICY=decay DS4_CUDA_QWEN4_DECAY_HALFLIFE=64 \
  DS4_BENCH_TIER_DECODE=1 DS4_BENCH_DECODE_TIMES=1 \
  ./ds4-bench --cuda -m gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 \
  --prefill-chunk 512 --gen-tokens 64 --repetitions 2

DS4_CUDA_QWEN4_TIERED_CACHE=1 DS4_CUDA_QWEN4_EXPERT_CACHE_MB=4096 \
  DS4_CUDA_QWEN4_EXPERT_POLICY=decay DS4_CUDA_QWEN4_DECAY_HALFLIFE=64 \
  DS4_BENCH_TIER_DECODE=1 DS4_BENCH_DECODE_TIMES=1 \
  ./ds4-bench --cuda --memory-mode ssd-streamed \
  -m gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --prompt-file speed-bench/promessi_sposi.txt --ctx-start 2048 --ctx-max 2048 --ctx-alloc 2304 \
  --prefill-chunk 512 --gen-tokens 64 --repetitions 2
```
