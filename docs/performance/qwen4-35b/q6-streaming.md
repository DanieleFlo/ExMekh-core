# Qwen4-35B-A3B · Pipeline asincrona SSD→RAM→GPU e profili hardware (T16–T17)

## 1. Condizioni di misura e provenienza

- **Hardware**: NVIDIA GeForce RTX 3090 (`sm_86`, 24.576 MiB VRAM, ~22,75 GiB liberi, PCIe Gen4 ×2), Intel i9-14900K (16 CPU logiche in WSL2 Ubuntu 24.04), 47,05 GiB RAM (~42,5 GiB disponibili), CUDA 12.4.131.
- **Modello (unico profilo supportato)**: `gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` (28,36 GiB) + `00002-of-00002.gguf` (20,27 GiB Engram Q8_0 via `pread`), MTP disattivato.
- **Baseline congelata**: commit `323ef944bf54ae5b128a2aecacd26cce3b41143c`.
- **Audit sorgenti pre-implementazione**: [qwen4-memory-engine.md](../../architecture/qwen4-memory-engine.md).

## 2. Impatto della pipeline asincrona SSD → RAM → GPU (T16)

### A. Modalità `ssd-streamed` (`RAM = 0`, 4 GiB VRAM esperti, `1024 ctx + 64 decode`, 2 rep)

Eliminare il blocco di `expert_reads_pump` quando `RAM = 0` tramite il ring pinned bounded da 16 slot `O_DIRECT` + pipeline decode asincrona (`mid -> down` prefetch, double-buffered staging, `expert_copy_stream` event-only):

| Metrica | Baseline `323ef94` (`RAM=0`) | Post-M2 (`--memory-mode ssd-streamed`) | Delta |
| --- | ---: | ---: | ---: |
| Prefill cold / warm | 38,8 / 44,8 t/s | **78,21 / 90,39 t/s** | **2,02×** |
| Decode rep1 / rep2 | 10,89 / 11,24 t/s | **17,86 / 18,04 t/s** | **+64,0% / +60,5%** |
| Letture SSD asincrone (4 worker) | **0** | **75.466** | da sincrono a 100% async |
| `host_wait_ms` (attesa main thread SSD) | 27.763 ms (sync) | **2.409 ms** (4 worker overlap) | **11,5×** meno attesa host |
| `victim_select_ms` (64 dec) | 161,6 / 157,2 ms | **54,6 / 54,7 ms** | **2,9×** riduzione |
| RAM host pinned / pageable | 0 (slab) | **141,3 MiB** / 0,38 MiB | bounded |

### B. RTX 3090 24 GiB (`512 ctx` e `1024 ctx`, `chunk=256`, `64 decode`, 2 rep)

| Configurazione RTX 3090 | Prefill cold / warm | Decode cold / warm | Wall time | `host_pinned` | `host_wait_ms` | `victim_select_ms` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Baseline `323ef94` (`512 ctx`, auto) | — / 361 t/s | 34,7 / 43,0 t/s | — | ~15 GiB | — | — |
| Post-M2 `hybrid` (`512 ctx`, `recent128`) | 66,70 / **368,30 t/s** | **42,66 / 49,74 t/s** (+22,9% / +15,7%) | 15,06 s | ~13 GiB | — | — |
| Post-M2 `hybrid` (`512 ctx`, `decay64`) | 63,36 / 359,66 t/s | **42,13 / 49,50 t/s** (+21,4% / +15,1%) | 15,50 s | ~13 GiB | — | — |
| Post-M2 `ssd-streamed` (`512 ctx`, `decay64`) | **77,69 / 365,06 t/s** | **44,99 / 51,58 t/s** (+29,7% / +20,0%) | **12,80 s** | **141 MiB** | — | — |
| Post-M2 `hybrid` (`1024 ctx`, `recent128`, med. 3 coppie) | 95,72 / 357,98 t/s | **44,17 / 50,90 t/s** | 19,59 s | 14,69 GiB | 1.850 ms | **10,9 ms** |
| Post-M2 `hybrid` (`1024 ctx`, `decay64`, med. 3 coppie) | **98,58** / 356,90 t/s | **43,86 / 50,12 t/s** | 19,52 s | 14,69 GiB | 1.870 ms | **17,3 ms** |
| Post-M2 `ssd-streamed` (`1024 ctx`, `decay64`) | **123,95** / 344,13 t/s | **42,97 / 49,71 t/s** | **16,11 s** | **141 MiB** | **412 ms** | 38,3 ms |

Osservazione importante sul tradeoff `hybrid` vs `ssd-streamed` su RTX 3090 24 GiB:
- Su prompt in cui il working set attivo resta sotto la quota VRAM esperti (`~17,79 GiB` = 7.403/10.240 esperti = 72,3%), `ssd-streamed` evita l'allocazione `cudaMallocHost` di ~15 GiB di slab RAM a freddo, riducendo il wall time da `19,59 s` a **`16,11 s`** (`+29%` prefill cold) con soli **141 MiB** di RAM pinned.
- Sotto pressione VRAM (`4 GiB` esperti) o su sessioni lunghe che sforano i 17,8 GiB di VRAM, il tier intermedio RAM in `hybrid` taglia il traffico SSD di **14×** (`340 MB` vs `4.748 MB` su 64 token di decode) e aumenta il throughput decode fino a **`18,98 t/s`** (`decay64`) rispetto a `18,04 t/s` (`ssd-streamed`).
- L'opzione `DS4_CUDA_QWEN4_RAM_PAGEABLE=1` riduce la RAM host pinned da `8,13 GiB` a **`128 MiB`** (`-98,5%`) mantenendo `16,51 t/s` sotto pressione `4G/8G` (tradeoff: `h2d_ms` sale da `31 ms` a `340 ms` per la copia tramite staging DMA).

### C. Scomposizione latenze T16 (telemetria `DS4_BENCH_TIER_DECODE=1`)

Ogni run riporta ora separatamente su `stderr`:
- `ssd_read_ms`: tempo cumulato nei thread worker SSD (`pread`/`O_DIRECT`);
- `ssd_wait_ms` / `host_wait_ms`: attesa effettiva sul main thread per completamento I/O SSD;
- `h2d_ms`: tempo CPU di sottomissione/staging H2D;
- `gpu_wait_ms`: attesa GPU su stream/eventi pesi;
- `victim_select_ms`: selezione vittime e manutenzione `O(log N)` segment tree;
- `host_pinned` vs `host_pageable`: separazione esplicita dalla OS page cache Linux.

## 3. Placement planner e profili hardware (T17)

Implementato in [ds4_qwen4_plan.h](../../../ds4_qwen4_plan.h) + [ds4_linux_memory.h](../../../ds4_linux_memory.h), integrato in `ds4`, `ds4-bench` e `ds4-server`:

| Profilo (`--memory-mode`) | Target hardware | VRAM esperti | RAM middle tier | SSD cold + Engram | Comportamento verifica RTX 3090 (24 GiB) |
| --- | --- | --- | --- | --- | --- |
| `full-resident` | GPU ≥ 48 GiB (es. A6000/L40S/A100 80G) | 100% (10.240/10.240, 24,61 GiB) | 0 GiB | 0 GiB cold + 20,27 GiB Engram | **Rifiutato preventivamente** senza OOM (`requires 24.61 GiB, only 17.69 GiB available`) |
| `hybrid` (default `auto` su 24 GiB) | GPU 24 GiB + RAM ≥ 32 GiB | Adattiva (~17,79 GiB = 72,3% su 3090) | Pinned o pageable (separata da OS page cache) | Cold overflow + 20,27 GiB Engram | **Ammesso**, bit-exact (`max_abs_diff = 0.0`) |
| `ssd-streamed` | VRAM/RAM limitate | Adattiva nel budget VRAM | **0 GiB** (solo 16 slot DMA pinned) | Cold esperti via 4 worker async + 20,27 GiB Engram | **Ammesso**, bit-exact (`max_abs_diff = 0.0`), `75.466` async reads |

Controlli di ammissione verificati live (exit code != 0, **zero CUDA OOM**):
- `./ds4 -m ... --cuda --memory-mode full-resident -c 512` → `ds4: Qwen4 placement rejected: full-resident requires 24.61 GiB VRAM for routed experts, only 17.69 GiB available after fixed/KV/GDN/workspace; use hybrid or ssd-streamed`
- `./ds4 -m ... --cuda --vram-budget 2GB -c 512` → `ds4: Qwen4 placement rejected: VRAM budget 2.00 GiB < required non-evictable 5.08 GiB (dense 2.44 + KV 0.01 + GDN 0.06 + workspace/margin 2.55) for ctx=512 sessions=1`
- `./ds4 -m ... --cuda --memory-mode hybrid --ram-budget 0 -c 512` → `ds4: Qwen4 placement rejected: hybrid mode requires at least 0.02 GiB RAM expert cache budget, only 0.00 GiB available; use ssd-streamed`

## 4. Riproduzione

```bash
make -j4 CUDA_ARCH=sm_86 ds4 ds4-bench ds4-server test-qwen4-plan
# Profilo hybrid con budget espliciti
./ds4 -m gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --cuda --memory-mode hybrid --vram-budget 10GB --ram-budget 8GB -c 1024 -p "Hello" -n 32 --temp 0
# Profilo ssd-streamed (zero RAM expert cache, 4 worker SSD async)
./ds4 -m gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --cuda --memory-mode ssd-streamed --vram-budget 10GB -c 1024 -p "Hello" -n 32 --temp 0
# Verifica rifiuto preventivo anti-OOM
./ds4 -m gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --cuda --memory-mode full-resident -c 512 -p "Hello" -n 1 --temp 0
```
