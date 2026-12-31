#!/usr/bin/env bash
# Run from the repository root with a dedicated scratch directory.
set -euo pipefail
d=$1
pack=$2
shift 2
set -a
source <(tr -d '\r' <config/qwen4-35b-cuda-standard.env)
set +a
export BENCH_PREFIX="$d/seed" DS4_BENCH_TIER_DECODE=1
export DS4_CUDA_QWEN4_CACHE_STATS=1 DS4_QWEN4_MAMBA_REUSE_STATS=1
model=gguf/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
for tag in "$@"; do (
    mode=$(echo "$tag" | cut -d- -f1)
    args=(--cuda -m "$model" --prompt-file "$d/ledger.txt" --ctx-start 130944 --ctx-max 130944
          --ctx-alloc 131072 --prefill-chunk 2048 --gen-tokens 96)
    if [[ $tag == *-cap* ]]; then export DS4_CUDA_QWEN4_EXPERT_CACHE_MB=11252; fi
    if [[ $tag == *-mtp* ]]; then
        args+=(--qwen4-35b-mtp-experimental)
    elif [[ $tag != *-greedy* ]]; then
        args+=(--teacher-forced-decode)
    fi
    if [[ $tag != *-time* && $tag != original ]]; then
        export DS4_BENCH_DECODE_LOGITS_TRACE=1 DS4_QWEN4_MAMBA_ROUTE_AUDIT=1
        export DS4_QWEN4_MAMBA_REUSE_TRACE=1
    fi
    if [[ $mode == original ]]; then
        export BENCH_CREATE=1
    elif [[ $mode != stable ]]; then
        export DS4_QWEN4_MAMBA_PACK="$pack" DS4_QWEN4_MAMBA_REUSE=1
        export DS4_QWEN4_MAMBA_ROUTE_ONLY=1 DS4_QWEN4_MAMBA_DECODE_STRIDE=8
        export DS4_QWEN4_MAMBA_PROMOTIONS_PER_WINDOW=1
        if [[ $mode == classic* ]]; then
            export DS4_QWEN4_MAMBA_CLASSIC=1
        else
            export DS4_QWEN4_MAMBA_CPU_REUSE=1
        fi
        if [[ $mode != classic ]]; then export DS4_QWEN4_MAMBA_DECODE_BLOCKS=2; fi
        if [[ $mode == cost || $mode == hmm ]]; then export DS4_QWEN4_MAMBA_DECODE_BLOCKS=5; fi
        if [[ $mode == cost ]]; then export DS4_QWEN4_MAMBA_COST=1; fi
        if [[ $mode == hmm ]]; then export DS4_QWEN4_MAMBA_HMM=1; fi
        if [[ $mode == consensus ]]; then export DS4_QWEN4_MAMBA_CONSENSUS=1; fi
        if [[ $mode == future* || $tag == classic16-next* ]]; then export DS4_QWEN4_MAMBA_AFTER_BATCH=1; fi
    fi
    mkdir "$d/$tag"
    "$d/bench" "${args[@]}" --dump-frontier-logits-dir "$d/$tag" --csv "$d/$tag.csv" > "$d/$tag.log" 2>&1 ||
        { tail -c 800 "$d/$tag.log"; exit 1; }
    echo "$tag $(tail -1 "$d/$tag.csv")"
    grep -E 'Qwen background|Qwen reuse (traffic|policy=)|Mamba routes' "$d/$tag.log" || :
    if [[ $mode != original && $tag != *-mtp* && $tag != *-greedy* ]]; then
        for ext in logits decode; do cmp "$d/original/frontier_130944.$ext.json" "$d/$tag/frontier_130944.$ext.json"; done
    fi
); done
