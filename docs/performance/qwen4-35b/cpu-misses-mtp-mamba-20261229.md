# Qwen4-35B UD-Q8_K_XL: CPU expert misses, MTP and Mamba (2026-12-29)

RTX 3090 on PCIe Gen4 x2 (about 3.5 GB/s), i9-14900K, 48 GB WSL RAM, 65,536-token context, temperature 0.

**Default since 2026-12-30.** `config/qwen4-35b-cuda-standard.env` enables the RAM copy and CPU misses. MTP and Mamba stay off. To return to the previous behaviour, start with `DS4_CUDA_QWEN4_DIRECT_VRAM_FILL=1 DS4_CUDA_QWEN4_HYBRID_MOE=0`.

## What changed

- **CPU misses.** `DS4_CUDA_QWEN4_HYBRID_MOE=1` now accepts Q8_0 experts for batches of at most eight rows. An expert which is not in VRAM is evaluated on the CPU instead of crossing PCIe (3.2 MiB per triplet). The AVX2 code follows the lane order of the CUDA row kernel, and the activation stays on the GPU. The kernel test compares both placements bit for bit at 1, 2, 3, 4 and 8 rows.
- **MTP.** The BF16 drafter of UD-Q8_K_XL is accepted. Its experts run on the CPU (`DS4_QWEN4_MTP_CPU_EXPERTS`, on unless set to 0), which uses 1.5 GiB of RAM and returns their VRAM to the target. The target verifies every proposal.
- **Mamba.** The C predictor also runs with MTP. Behind the CPU path its promotions are background jobs (`ds4_qwen4_promote.cuh`): a worker stages the RAM triplet, the copy stream exchanges it with the victim, and a worker stores the victim in the same RAM slots. A missing pack no longer fails the request.

Options used: `DS4_CUDA_QWEN4_DIRECT_VRAM_FILL=0` (RAM copy, 8-10 GB more RAM), `DS4_CUDA_QWEN4_HYBRID_MOE=1`, `DS4_CUDA_QWEN4_PCIE_FRAC=0`, `DS4_CUDA_QWEN4_HYBRID_PREFILL=0`, `DS4_CUDA_QWEN4_CPU_WORKERS=8`. MTP used depth 2.

## Results

Seconds per request. Every arm of a workload returned the same text and tool calls.

| Workload | RAM copy | + CPU misses | + CPU, Mamba | + CPU, MTP | + CPU, MTP, Mamba |
|---|---|---|---|---|---|
| Tools, task (2 runs) | 23.4 / 22.9 | 21.2 / 21.0 | 21.4 / 21.4 | 21.2 / 21.5 | 21.3 / 21.3 |
| Tools, text follow-up (2 runs) | 8.7 / 8.7 | 6.6 / 6.7 | 7.1 / 7.0 | 6.8 / 6.8 | 6.9 / 6.9 |
| Italian prose, first request (2 runs) | 15.5 / 13.8 | 16.0 / 13.6 | 14.4 / 13.5 | 15.2 / 14.9 | 14.9 / 15.1 |
| Italian prose, second request (2 runs) | 12.0 / 10.2 | 9.5 / 8.8 | 9.1 / 9.1 | 10.6 / 10.5 | 10.5 / 10.7 |

Code, 256 tokens, second request, from separate sessions: RAM copy 15.3; CPU misses 10.4 and 11.0; CPU with MTP 10.7, 10.6 and 10.4; CPU with MTP and Mamba 10.8 and 11.0. The tools task took 33.0 and 32.8 s with the standard profile earlier the same day.

## Reading

- The CPU path is the gain. It was faster in every pair of runs on tools and on second requests. First requests of prose, dominated by cold reads, did not change.
- Mamba removes 50-64% of the CPU misses, but a miss is now cheap and overlaps the resident GPU work. Request time stays within noise on prose and is 1-2% worse on the tools task. Loading the pack adds about 0.3 s to the first token of a session.
- MTP helps the first code request by about 1 s. It loses 1-2 s on second prose requests, where 47.5% of the proposals are accepted, against about 80% on code.

## Verification

- `tests/test_qwen4_cuda` passed in its plain, tiered and hybrid modes.
- `tests/test_qwen4_35b_live.py --sparse` passed with the default options and with the CPU path enabled. It compares tokens with independent llama.cpp captures and starts MTP with the BF16 drafter.
- 77 Python tests, `test-qwen4-cpu` and `test-qwen4-mamba-reuse` passed.

- After the default change: the normal launcher answered text and an image at 65,536 tokens, and 85 Python tests passed. On the tools task the previous profile took 30.9 and 32.6 s and the new one 21.7 and 22.1 s; the follow-up went from 9.7 and 11.1 s to 7.1 and 7.1 s. Text and tool calls were identical (`inv5`).

## Refactoring on 2026-12-30

- `ds4_qwen4_promote.cuh` now owns the whole exchange: job states, transfers, demotion and stream ordering. The cache calls `promotion_wait`, `promotion_upload` and `promotion_demote` without knowing the job layout.
- `ds4_qwen4_host_experts.inc` holds the CPU placement of the drafter, which was inside `ds4.c`.
- `hybrid_supports` and `hybrid_serves` replace two copies of the option checks in the prefill ring. The copies assumed `DS4_CUDA_QWEN4_HYBRID_PREFILL=1` when unset, while the scheduler and its documentation use 0. Only the experimental ahead and ranked prefill paths are affected.
- `DS4_QWEN4_MAMBA_CPU_REUSE=1` selects the C predictor with and without MTP. Before, plain decode also needed `DS4_QWEN4_MAMBA_ROUTE_ONLY=1` and otherwise ignored the option silently.
- Session save, restore and resume passed on UD-Q8_K_XL (`ds4_test --session-snapshot --qwen4-prefill-checkpoints --session-rewind`) with the standard profile. The first two needed test fixes: one cancelled before saving, the other compared a prefill chunk which follows free VRAM.
- After the refactoring the tools task gave the same signature `cdffc05f` for the standard profile, Mamba, and Mamba with MTP (two runs each, `ref1`).

## Limits

- With sampling and a fixed seed, plain arms agree with each other and MTP arms agree with each other. MTP on and off give different text, because they consume random numbers differently.
- The Q6 backbone was removed, so `--retired-model` in `tests/test_qwen4_35b_live.py` cannot run. It checks that the Q8 loader rejects a Q6 file, and was not repeated after these changes.
- The Mamba pack is still in `.test-tmp` with a link to `D:`.
- Raw data: `.test-tmp/q4-mtp-mamba-20261229` (`w3`-`w8`, `inv3`, `inv4`, `s5`).
