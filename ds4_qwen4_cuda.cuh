/* Qwen3.8 Flash Next. Included by ds4_cuda.cu so model residency, streams
 * and temporary allocations have the same lifetime as the other CUDA paths. */

#include "ds4_qwen4_vision.h"
#include "ds4_qwen4_expert_cache.h"
#include "ds4_read_queue.h"
#include "ds4_qwen4_cpu.h"
#include "ds4_qwen4_runtime.h"

static bool qwen4_group_attention_arch_ok(void);

namespace qwen4_cuda {

__device__ __forceinline__ float sum(float x);
__device__ __forceinline__ float sigmoid(float x);
template<unsigned TYPE>
__device__ __forceinline__ float dot(const char *row, const float *x, unsigned n,
        const uint64_t *grid = NULL, const uint8_t *signs = NULL);
__device__ float injection(const float *inj, unsigned hc, unsigned stream);

struct rope_args { float freq[32], scale; unsigned nrot; };
static float rope_freq[32];
static float rope_scale = 1;
static bool rope_set;

static rope_args rope(unsigned nrot, float base) {
    rope_args r = {};
    r.nrot = nrot;
    r.scale = rope_set ? rope_scale : 1;
    for (unsigned i = 0; i < nrot / 2; i++)
        r.freq[i] = rope_set ? rope_freq[i] : powf(base, -2.0f * i / nrot);
    return r;
}

__device__ void apply_rope(float *row, const uint32_t *pos, rope_args r) {
    const unsigned i = threadIdx.x;
    if (i < r.nrot / 2) {
        const float theta = (float)pos[i % 3] * r.freq[i];
        const float c = cosf(theta) * r.scale, s = sinf(theta) * r.scale;
        const float a = row[i], b = row[i + r.nrot / 2];
        row[i] = a * c - b * s;
        row[i + r.nrot / 2] = a * s + b * c;
    }
    __syncwarp();
}

__global__ void attn_prep(float *qout, float *gate, __half *kc, __half *vc,
        float *iqout, float *ikc, const float *qg, const float *kp, const float *vp,
        const float *iq, const float *ik, const uint32_t *pos3,
        const float *gq, const float *gk, const float *giq,
        unsigned H, unsigned Hkv, unsigned D, unsigned Hi, unsigned Di,
        unsigned pos0, unsigned kv_pos0, float eps, rope_args rp) {
    const unsigned slot = blockIdx.x, t = blockIdx.y, pos = pos0 + t, lane = threadIdx.x;
    __shared__ float row[256];
    if (slot == H + Hkv + Hi) {
        for (unsigned i = lane; i < Di; i += 32) ikc[(uint64_t)pos * Di + i] = ik[(uint64_t)t * Di + i];
        return;
    }
    const bool isq = slot < H, isk = !isq && slot < H + Hkv;
    const unsigned h = isq ? slot : isk ? slot - H : slot - H - Hkv;
    const unsigned dim = isq || isk ? D : Di;
    const float *src = isq ? qg + ((uint64_t)t * H + h) * 2 * D :
                      isk ? kp + ((uint64_t)t * Hkv + h) * D : iq + ((uint64_t)t * Hi + h) * Di;
    const float *gamma = isq ? gq : isk ? gk : giq;
    const unsigned npt = dim / 32;
    float ss = 0;
    for (unsigned i = 0; i < npt; i++) { const float v = src[lane * npt + i]; ss += v * v; }
    const float inv = rsqrtf(sum(ss) / dim + eps);
    for (unsigned i = lane; i < dim; i += 32) row[i] = src[i] * inv * gamma[i];
    __syncwarp();
    apply_rope(row, pos3 + (uint64_t)pos * 4, rp);
    for (unsigned i = lane; i < dim; i += 32) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            kc[((uint64_t)(pos - kv_pos0) * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc[((uint64_t)(pos - kv_pos0) * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
    }
}

__global__ void block_key(__half *out, const float *ik, const uint32_t *pos3,
        const float *gamma, unsigned block0, unsigned ratio, unsigned D, float eps, rope_args rp) {
    const unsigned b = block0 + blockIdx.x, lane = threadIdx.x, npt = D / 32;
    __shared__ float row[128];
    float ss = 0, v[4];
    for (unsigned i = 0; i < npt; i++) {
        float a = 0;
        for (unsigned t = 0; t < ratio; t++) a += ik[((uint64_t)b * ratio + t) * D + lane * npt + i];
        v[i] = a / ratio;
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(sum(ss) / D + eps);
    for (unsigned i = 0; i < npt; i++) row[lane * npt + i] = v[i] * inv * gamma[lane * npt + i];
    __syncwarp();
    apply_rope(row, pos3 + (uint64_t)b * ratio * 4, rp);
    for (unsigned i = lane; i < D; i += 32) out[(uint64_t)b * D + i] = __float2half_rn(row[i]);
}

__global__ void idx_score(float *out, const float *q, const __half *key,
        unsigned N, unsigned H, unsigned D, unsigned pos0, unsigned ratio) {
    const unsigned b = blockIdx.x * 4 + threadIdx.x / 32, t = blockIdx.y, lane = threadIdx.x & 31;
    if (b >= N) return;
    float score = 0;
    if (b >= (pos0 + t + 1) / ratio) score = -3e38f;
    else for (unsigned h = 0; h < H; h++) {
        float a = 0;
        for (unsigned i = lane; i < D; i += 32)
            a += q[((uint64_t)t * H + h) * D + i] * __half2float(key[(uint64_t)b * D + i]);
        score += fmaxf(sum(a), 0);
    }
    if (!lane) out[(uint64_t)t * N + b] = score;
}

/* Reuse one pooled FP16 key across four queries. Strata's reduce-scatter
 * keeps the warp's XOR pairings while reducing the four head sums together. */
__global__ void idx_score_reuse4(float *out, const float *q, const __half *key,
        unsigned N, unsigned T, unsigned pos0, unsigned ratio) {
    constexpr unsigned D = 128, H = 4, Rows = 4, all = 0xffffffffu;
    const unsigned b = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned t0 = blockIdx.y * Rows, lane = threadIdx.x & 31;
    if (b >= N) return;
    const unsigned last = min(t0 + Rows, T) - 1;
    float k[D / 32] = {};
    if (b < (pos0 + last + 1) / ratio) {
#pragma unroll
        for (unsigned i = 0; i < D / 32; ++i)
            k[i] = __half2float(key[(uint64_t)b * D + lane + i * 32]);
    }
#pragma unroll
    for (unsigned row = 0; row < Rows; ++row) {
        const unsigned t = t0 + row;
        if (t >= T) break;
        float score = 0;
        if (b >= (pos0 + t + 1) / ratio) score = -3e38f;
        else {
            float dots[H];
#pragma unroll
            for (unsigned h = 0; h < H; ++h) {
                float a = 0;
#pragma unroll
                for (unsigned i = 0; i < D / 32; ++i)
                    a += q[((uint64_t)t * H + h) * D + lane + i * 32] * k[i];
                dots[h] = a;
            }
            const bool hi16 = (lane & 16u) != 0, hi8 = (lane & 8u) != 0;
            const float even = dots[hi16 ? 2 : 0] + __shfl_xor_sync(all, dots[hi16 ? 0 : 2], 16);
            const float odd = dots[hi16 ? 3 : 1] + __shfl_xor_sync(all, dots[hi16 ? 1 : 3], 16);
            float r = (hi8 ? odd : even) + __shfl_xor_sync(all, hi8 ? even : odd, 8);
            r += __shfl_xor_sync(all, r, 4);
            r += __shfl_xor_sync(all, r, 2);
            r += __shfl_xor_sync(all, r, 1);
            score += fmaxf(r, 0);
            score += fmaxf(__shfl_sync(all, r, 8), 0);
            score += fmaxf(__shfl_sync(all, r, 16), 0);
            score += fmaxf(__shfl_sync(all, r, 24), 0);
        }
        if (!lane) out[(uint64_t)t * N + b] = score;
    }
}

__global__ void tile_max(unsigned *out, const float *scores, unsigned N, unsigned tiles) {
    const unsigned tile = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (tile >= tiles) return;
    unsigned v = 0;
    for (unsigned i = tile * 8; i < min(N, tile * 8 + 8); i++)
        v = max(v, __float_as_uint(fmaxf(scores[(uint64_t)t * N + i], 0)));
    out[(uint64_t)t * tiles + tile] = v;
}

/* Shared by CUDA and ROCm. Each indexer row uses eight groups of 32 lanes.
 * Return the number of items preceding this lane in the whole block. */
__device__ __forceinline__ unsigned idx_prefix(unsigned count, unsigned *totals) {
    const unsigned lane = threadIdx.x % 32, group = threadIdx.x / 32;
    unsigned sum = count;
    #pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
#ifdef __HIP_PLATFORM_AMD__
        const unsigned prev = __shfl_up(sum, offset, 32);
#else
        const unsigned prev = __shfl_up_sync(0xffffffffu, sum, offset);
#endif
        if (lane >= offset) sum += prev;
    }
    if (lane == 31) totals[group] = sum;
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 8; i++)
        if (i < group) sum += totals[i];
    return sum - count;
}

/* Find the exact kth score a byte at a time. Scan the histogram from high
 * to low so just the lane containing the requested rank updates the prefix.
 * Gather in index order, with ties following the strictly greater scores. */
__global__ void idx_select_parallel(int *out, const float *score, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, t = blockIdx.x;
    __shared__ unsigned hist[256], greater[8], equal[8], threshold, need;
    const float *row = score + (uint64_t)t * N;
    if (!tid) { threshold = 0; need = K; }
    __syncthreads();
    for (unsigned pass = 0; pass < 4; pass++) {
        const unsigned shift = 24 - 8 * pass, mask = pass ? (0xffffffffu << (shift + 8)) : 0;
        const unsigned rank = need, prefix = threshold;
        hist[tid] = 0;
        __syncthreads();
        for (unsigned i = tid; i < N; i += 256) {
            const unsigned key = __float_as_uint(fmaxf(row[i], 0));
            if ((key & mask) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1u);
        }
        __syncthreads();
        const unsigned digit = 255 - tid, count = hist[digit];
        const unsigned before = idx_prefix(count, greater);
        if (before < rank && rank <= before + count) {
            threshold |= digit << shift;
            need = rank - before;
        }
        __syncthreads();
    }
    /* Give each lane a contiguous range so the output order is stable.
     * For long rows keep the ranges aligned to eight scores. Odd strides
     * make adjacent lanes touch more cache sectors during both passes. */
    const unsigned cutoff = threshold, ties = need;
    unsigned chunk = (N + 255) / 256;
    if (chunk >= 32) chunk = (chunk + 7) & ~7u;
    const unsigned begin = min(N, tid * chunk), end = min(N, begin + chunk);
    unsigned ng = 0, ne = 0;
    for (unsigned i = begin; i < end; i++) {
        const unsigned key = __float_as_uint(fmaxf(row[i], 0));
        ng += key > cutoff;
        ne += key == cutoff;
    }
    unsigned g = idx_prefix(ng, greater);
    unsigned e = idx_prefix(ne, equal);
    for (unsigned i = begin; i < end; i++) {
        const unsigned key = __float_as_uint(fmaxf(row[i], 0));
        if (key > cutoff) out[(uint64_t)t * K + g++] = i;
        else if (key == cutoff && e < ties) out[(uint64_t)t * K + K - ties + e++] = i;
    }
}

/* Exact radix threshold and stable gather, with the same greater-than then
 * equal-score ordering as Metal. No context-dependent candidate truncation. */
template<bool WarpHistogram = false>
__global__ void idx_select(int *out, const float *score, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, t = blockIdx.x;
    __shared__ unsigned hist[WarpHistogram ? 8 : 1][256], gt[256], eq[256], threshold, need;
    const float *row = score + (uint64_t)t * N;
    if (!tid) { threshold = 0; need = K; }
    __syncthreads();
    for (unsigned pass = 0; pass < 4; pass++) {
        const unsigned shift = 24 - 8 * pass, mask = pass ? (0xffffffffu << (shift + 8)) : 0;
#if __CUDA_ARCH__ >= 700
        if constexpr (WarpHistogram) {
            for (unsigned w = 0; w < 8; ++w) hist[w][tid] = 0;
            __syncthreads();
            const unsigned lane = tid & 31u, warp = tid / 32u;
            for (unsigned base = 0; base < N; base += 256) {
                const unsigned i = base + tid;
                unsigned bin = 256;
                if (i < N) {
                    const unsigned key = __float_as_uint(fmaxf(row[i], 0));
                    if ((key & mask) == threshold) bin = (key >> shift) & 255;
                }
                const unsigned peers = __match_any_sync(0xffffffffu, bin);
                if (bin != 256 && lane == (unsigned)(__ffs(peers) - 1))
                    atomicAdd(&hist[warp][bin], __popc(peers));
            }
            __syncthreads();
            unsigned total = 0;
            for (unsigned w = 0; w < 8; ++w) total += hist[w][tid];
            hist[0][tid] = total;
        } else
#endif
        {
            hist[0][tid] = 0;
            __syncthreads();
            for (unsigned i = tid; i < N; i += 256) {
                const unsigned key = __float_as_uint(fmaxf(row[i], 0));
                if ((key & mask) == threshold) atomicAdd(hist[0] + ((key >> shift) & 255), 1u);
            }
        }
        __syncthreads();
        if (!tid) for (int d = 255; d >= 0; d--) {
            if (hist[0][d] >= need) { threshold |= (unsigned)d << shift; break; }
            need -= hist[0][d];
        }
        __syncthreads();
    }
    const unsigned chunk = (N + 255) / 256, begin = min(N, tid * chunk), end = min(N, begin + chunk);
    unsigned ng = 0, ne = 0;
    for (unsigned i = begin; i < end; i++) {
        const unsigned key = __float_as_uint(fmaxf(row[i], 0));
        ng += key > threshold; ne += key == threshold;
    }
    gt[tid] = ng; eq[tid] = ne;
    __syncthreads();
    if (!tid) {
        unsigned pg = 0, pe = 0;
        for (unsigned i = 0; i < 256; i++) {
            const unsigned g = gt[i], e = eq[i];
            gt[i] = pg; eq[i] = pe; pg += g; pe += e;
        }
    }
    __syncthreads();
    unsigned g = gt[tid], e = eq[tid];
    for (unsigned i = begin; i < end; i++) {
        const unsigned key = __float_as_uint(fmaxf(row[i], 0));
        if (key > threshold) out[(uint64_t)t * K + g++] = i;
        else if (key == threshold) { if (e < need) out[(uint64_t)t * K + K - need + e] = i; e++; }
    }
}

/* Read every score once. Warp-private radix histograms avoid contention
 * between warps; integer scans preserve the original greater-then-equal
 * ordering, including causal sentinels and exact zero-score ties. */
template<unsigned NT, unsigned PER>
__global__ __launch_bounds__(NT) void idx_select_cached(int *out, const float *score, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, t = blockIdx.x, lane = tid & 31u, warp = tid / 32u;
    __shared__ unsigned hist[NT / 32][256], gt[NT / 32], eq[NT / 32], threshold, need;
    const unsigned chunk = (N + NT - 1u) / NT, begin = min(N, tid * chunk), end = min(N, begin + chunk);
    unsigned keys[PER];
#pragma unroll
    for (unsigned j = 0; j < PER; ++j)
        keys[j] = begin + j < end ? __float_as_uint(fmaxf(score[(uint64_t)t * N + begin + j], 0)) : 0;
    if (!tid) { threshold = 0; need = K; }
    __syncthreads();
    for (unsigned pass = 0; pass < 4; ++pass) {
        const unsigned shift = 24 - 8 * pass, mask = pass ? (0xffffffffu << (shift + 8)) : 0;
        for (unsigned i = tid; i < (NT / 32) * 256; i += NT) ((unsigned *)hist)[i] = 0;
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < PER; ++j)
            if (begin + j < end && (keys[j] & mask) == threshold)
                atomicAdd(&hist[warp][(keys[j] >> shift) & 255], 1u);
        __syncthreads();
        if (tid < 256) {
            unsigned total = 0;
            for (unsigned w = 0; w < NT / 32; ++w) total += hist[w][tid];
            hist[0][tid] = total;
        }
        __syncthreads();
        if (!tid) for (int d = 255; d >= 0; --d) {
            if (hist[0][d] >= need) { threshold |= (unsigned)d << shift; break; }
            need -= hist[0][d];
        }
        __syncthreads();
    }
    unsigned ng = 0, ne = 0;
#pragma unroll
    for (unsigned j = 0; j < PER; ++j) if (begin + j < end) { ng += keys[j] > threshold; ne += keys[j] == threshold; }
    unsigned pg = ng, pe = ne;
    for (unsigned off = 1; off < 32; off *= 2) {
        const unsigned g = __shfl_up_sync(0xffffffffu, pg, off), e = __shfl_up_sync(0xffffffffu, pe, off);
        if (lane >= off) { pg += g; pe += e; }
    }
    if (lane == 31) { gt[warp] = pg; eq[warp] = pe; }
    __syncthreads();
    if (tid < 32) {
        unsigned g = tid < NT / 32 ? gt[tid] : 0, e = tid < NT / 32 ? eq[tid] : 0;
        const unsigned oldg = g, olde = e;
        for (unsigned off = 1; off < 32; off *= 2) {
            const unsigned a = __shfl_up_sync(0xffffffffu, g, off), b = __shfl_up_sync(0xffffffffu, e, off);
            if (lane >= off) { g += a; e += b; }
        }
        if (tid < NT / 32) { gt[tid] = g - oldg; eq[tid] = e - olde; }
    }
    __syncthreads();
    unsigned g = gt[warp] + pg - ng, e = eq[warp] + pe - ne;
#pragma unroll
    for (unsigned j = 0; j < PER; ++j) if (begin + j < end) {
        if (keys[j] > threshold) out[(uint64_t)t * K + g++] = begin + j;
        else if (keys[j] == threshold) { if (e < need) out[(uint64_t)t * K + K - need + e] = begin + j; ++e; }
    }
}

__global__ void idx_expand(int *out, unsigned *count, const int *blocks,
        unsigned K, unsigned ratio, unsigned pos0, unsigned stride) {
    const unsigned t = blockIdx.x, pos = pos0 + t, tail = (pos + 1) / ratio * ratio;
    for (unsigned i = threadIdx.x; i < K * ratio; i += blockDim.x)
        out[(uint64_t)t * stride + i] = blocks[(uint64_t)t * K + i / ratio] * ratio + i % ratio;
    for (unsigned i = tail + threadIdx.x; i <= pos; i += blockDim.x)
        out[(uint64_t)t * stride + K * ratio + i - tail] = i;
    if (!threadIdx.x) count[t] = K * ratio + pos + 1 - tail;
}

template<unsigned D, unsigned Cells = 1>
__global__ void attention(float *out, float *partial, const float *q, const float *gate,
        const __half *kc, const __half *vc, const int *sel, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned pos0, unsigned stride, bool sparse,
        unsigned splits, unsigned per, float scale, const int *page_table) {
    const unsigned h = blockIdx.x * 4 + threadIdx.x / 32, t = blockIdx.y, split = blockIdx.z;
    if (h >= H) return;
    const unsigned lane = threadIdx.x & 31, kh = h / (H / Hkv), n = sparse ? counts[t] : pos0 + t + 1;
    float qv[D / 32], acc[D / 32] = {}, m = -3e38f, denom = 0;
    for (unsigned i = 0; i < D / 32; i++) qv[i] = q[((uint64_t)t * H + h) * D + lane + 32 * i] * scale;
    const unsigned end = min(n, (split + 1) * per);
    if constexpr (Cells == 1) {
        for (unsigned j = split * per; j < end; j++) {
            const unsigned logical = sparse ? (unsigned)sel[(uint64_t)t * stride + j] : j;
            if (logical > pos0 + t) continue;
            const unsigned p = page_table ? (unsigned)page_table[logical / 4u] * 4u + logical % 4u : logical;
            float score = 0;
            for (unsigned i = 0; i < D / 32; i++) score += qv[i] * __half2float(kc[((uint64_t)p * Hkv + kh) * D + lane + 32 * i]);
            score = sum(score);
            const float nm = fmaxf(m, score), correction = expf(m - nm), w = expf(score - nm);
            denom = denom * correction + w;
            for (unsigned i = 0; i < D / 32; i++) acc[i] = acc[i] * correction + w * __half2float(vc[((uint64_t)p * Hkv + kh) * D + lane + 32 * i]);
            m = nm;
        }
    } else {
        /* Preload independent V rows together, as in Strata's sm_86 QSA.
         * Keep the original K dot products and ascending online fold. */
        for (unsigned j = split * per; j < end; j += Cells) {
            bool valid[Cells];
            uint64_t row[Cells];
            __half values[Cells][D / 32];
#pragma unroll
            for (unsigned cell = 0; cell < Cells; cell++) {
                const unsigned k = j + cell;
                const unsigned logical = k < end ? (sparse ? (unsigned)sel[(uint64_t)t * stride + k] : k) : UINT_MAX;
                valid[cell] = logical <= pos0 + t;
                if (!valid[cell]) continue;
                const unsigned p = page_table ? (unsigned)page_table[logical / 4u] * 4u + logical % 4u : logical;
                row[cell] = ((uint64_t)p * Hkv + kh) * D + lane;
#pragma unroll
                for (unsigned i = 0; i < D / 32; i++) values[cell][i] = vc[row[cell] + 32 * i];
            }
#pragma unroll
            for (unsigned cell = 0; cell < Cells; cell++) {
                if (!valid[cell]) continue;
                float score = 0;
                for (unsigned i = 0; i < D / 32; i++) score += qv[i] * __half2float(kc[row[cell] + 32 * i]);
                score = sum(score);
                const float nm = fmaxf(m, score), correction = expf(m - nm), w = expf(score - nm);
                denom = denom * correction + w;
                for (unsigned i = 0; i < D / 32; i++) acc[i] = acc[i] * correction + w * __half2float(values[cell][i]);
                m = nm;
            }
        }
    }
    if (splits == 1) {
        for (unsigned i = 0; i < D / 32; i++) {
            const uint64_t p = ((uint64_t)t * H + h) * D + lane + 32 * i;
            out[p] = (denom > 0 ? acc[i] / denom : 0) * sigmoid(gate[p]);
        }
    } else {
        float *dst = partial + (((uint64_t)t * H + h) * splits + split) * (D + 2);
        if (!lane) { dst[0] = m; dst[1] = denom; }
        for (unsigned i = 0; i < D / 32; i++) dst[2 + lane + 32 * i] = acc[i];
    }
}

static bool device_is_sm86(const ds4_gpu_tensor *tensor) {
    const int tier = ds4_tensor_device_idx(tensor);
    if (tier >= g_n_gpus) return false;
    const int device = g_gpu[tier].device_id;
    static thread_local int checked_device = -1;
    static thread_local bool is_sm86 = false;
    if (device != checked_device) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return false;
        checked_device = device;
        is_sm86 = prop.major == 8 && prop.minor == 6;
    }
    return is_sm86;
}

static bool attention_v_prefetch_enabled(const ds4_gpu_tensor *out, unsigned T, unsigned keys) {
    return T == 1 && keys >= 256u &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_QSA_V_PREFETCH", 0) && device_is_sm86(out);
}

__global__ void attn_merge(float *out, const float *partial, const float *gate,
        unsigned H, unsigned D, unsigned splits) {
    const unsigned h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (d >= D) return;
    const float *p = partial + ((uint64_t)t * H + h) * splits * (D + 2);
    float m = -3e38f, denom = 0, acc = 0;
    for (unsigned s = 0; s < splits; s++) m = fmaxf(m, p[s * (D + 2)]);
    for (unsigned s = 0; s < splits; s++) {
        const float *row = p + s * (D + 2);
        const float w = row[1] > 0 ? expf(row[0] - m) : 0;
        denom += row[1] * w; acc += row[2 + d] * w;
    }
    const uint64_t i = ((uint64_t)t * H + h) * D + d;
    out[i] = (denom > 0 ? acc / denom : 0) * sigmoid(gate[i]);
}

/* The heads in a KV group share the same selected keys. Keep their output
 * accumulators in registers and use tensor cores for both products. Scaled
 * residual components retain the fine part of the FP32 queries/probabilities;
 * K and V are already half, so neither requires further rounding. */
__global__ void attention_group(float *out, const float *q, const float *gate,
        const __half *kc, const __half *vc, const int *sel, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned pos0, unsigned stride, bool sparse, float scale, const int *page_table) {
#if __CUDA_ARCH__ >= 800
    const unsigned D = 256, tid = threadIdx.x, lane = tid&31, warp = tid/32;
    const unsigned t = blockIdx.y, kh = blockIdx.x, group = H/Hkv;
    const unsigned qr = tid/16, col = tid%16, h = kh*group+qr;
    const unsigned n = sparse ? counts[t] : pos0+t+1;
    __shared__ __align__(32) __half qh[16][264], ql[16][264], kv[32][264];
    union Scores { float part[2][16][32]; __half prob[2][16][40]; };
    __shared__ __align__(32) Scores scores;
    __shared__ float qs[16], max_score[16], denom[16], correction[16];
    __shared__ unsigned positions[32];
    float mx = 0;
    for (unsigned d = col; d < D; d += 16)
        if (qr < group) mx = fmaxf(mx,fabsf(q[((uint64_t)t*H+h)*D+d]*scale));
    for (unsigned off = 8; off; off /= 2) mx = fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off,16));
    const int exp = mx > 0 ? max(-120,min(120,(int)((__float_as_uint(mx)>>23)&255)-127)) : 0;
    const float inv = ldexpf(1,-exp);
    if (!col) { qs[qr] = ldexpf(1,exp); max_score[qr] = -3e38f; denom[qr] = 0; }
    for (unsigned d = col; d < D; d += 16) {
        const float v = qr < group ? q[((uint64_t)t*H+h)*D+d]*scale*inv : 0;
        qh[qr][d] = __float2half_rn(v);
        ql[qr][d] = __float2half_rn((v-__half2float(qh[qr][d]))*4096);
    }
    float result[4][4] = {};
    __syncthreads();
    for (unsigned j0 = 0; j0 < n; j0 += 32) {
        if (tid < 32) {
            const unsigned j = j0+tid;
            const unsigned p = j < n ? (sparse ? (unsigned)sel[(uint64_t)t*stride+j] : j) : UINT_MAX;
            positions[tid] = p <= pos0+t ?
                (page_table ? (unsigned)page_table[p / 4u] * 4u + p % 4u : p) : UINT_MAX;
        }
        __syncthreads();
        for (unsigned i = tid*8; i < 32*D; i += 256*8) {
            const unsigned r = i/D, d = i%D, p = positions[r];
            tt_cp_async_16B(&kv[r][d],kc+((uint64_t)(p == UINT_MAX ? 0 : p)*Hkv+kh)*D+d,p != UINT_MAX);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        float hi[4] = {}, lo[4] = {};
        const unsigned split = warp/4, key0 = (warp%4)*8;
        for (unsigned k = split*128; k < (split+1)*128; k += 16) {
            uint32_t ah[4], al[4], b[2];
            tt_ldmatrix_x4(ah,&qh[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x4(al,&ql[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x2(b,&kv[key0+lane%8][k+((lane%16)/8)*8]);
            tt_mma_m16n8k16_f16_f32(hi,ah,b);
            tt_mma_m16n8k16_f16_f32(lo,al,b);
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; i++)
            scores.part[split][tt_mma_c_i(lane,i)][key0+tt_mma_c_j(lane,i)] = hi[i]+lo[i]*0x1p-12f;
        __syncthreads();
        float prob[2], peak = max_score[qr];
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned key = col+i*16;
            prob[i] = positions[key] != UINT_MAX ?
                (scores.part[0][qr][key]+scores.part[1][qr][key])*qs[qr] : -3e38f;
            peak = fmaxf(peak,prob[i]);
        }
        for (unsigned off = 8; off; off /= 2) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,off,16));
        const float old = expf(max_score[qr]-peak);
        float total = 0;
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            prob[i] = positions[col+i*16] != UINT_MAX ? expf(prob[i]-peak) : 0;
            total += prob[i];
        }
        for (unsigned off = 8; off; off /= 2) total += __shfl_xor_sync(0xffffffff,total,off,16);
        __syncthreads();
        if (!col) {
            correction[qr] = old;
            max_score[qr] = peak;
            denom[qr] = denom[qr]*old+total;
        }
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const __half p = __float2half_rn(prob[i]);
            scores.prob[0][qr][col+i*16] = p;
            scores.prob[1][qr][col+i*16] = __float2half_rn((prob[i]-__half2float(p))*4096);
        }
        for (unsigned i = tid*8; i < 32*D; i += 256*8) {
            const unsigned r = i/D, d = i%D, p = positions[r];
            tt_cp_async_16B(&kv[r][d],vc+((uint64_t)(p == UINT_MAX ? 0 : p)*Hkv+kh)*D+d,p != UINT_MAX);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        #pragma unroll
        for (unsigned tile = 0; tile < 4; tile++) {
            float hi[4] = {}, lo[4] = {};
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 16) {
                uint32_t ah[4], al[4], b[2];
                tt_ldmatrix_x4(ah,&scores.prob[0][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x4(al,&scores.prob[1][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x2_trans(b,&kv[k+lane%16][warp*32+tile*8]);
                tt_mma_m16n8k16_f16_f32(hi,ah,b);
                tt_mma_m16n8k16_f16_f32(lo,al,b);
            }
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) result[tile][i] =
                result[tile][i]*correction[tt_mma_c_i(lane,i)]+(hi[i]+lo[i]*0x1p-12f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned tile = 0; tile < 4; tile++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = tt_mma_c_i(lane,i), d = warp*32+tile*8+tt_mma_c_j(lane,i);
            if (r < group) {
                const uint64_t dst = ((uint64_t)t*H+kh*group+r)*D+d;
                out[dst] = (denom[r] > 0 ? result[tile][i]/denom[r] : 0)*sigmoid(gate[dst]);
            }
        }
    }
#endif
}

static bool tensor(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && bytes <= t->bytes;
}

static uint64_t row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
    case 0: return n * 4;
    case 1: case 30: return n * 2;
    case 2: return n % 32 ? 0 : n / 32 * 18;
    case 8: return n % 32 ? 0 : n / 32 * 34;
    case 39: return n % 32 ? 0 : n / 32 * 17;
    case 10: return n % 256 ? 0 : n / 256 * 84;
    case 12: return n % 256 ? 0 : n / 256 * 144;
    case 13: return n % 256 ? 0 : n / 256 * sizeof(cuda_block_q5_K);
    case 14: return n % 256 ? 0 : n / 256 * sizeof(cuda_block_q6_K);
    case 16: return n % 256 ? 0 : n / 256 * 66;
    case 20: return n % 32 ? 0 : n / 32 * sizeof(cuda_block_iq4_nl);
    case 23: return n % 256 ? 0 : n / 256 * sizeof(cuda_block_iq4_xs);
    default: return 0;
    }
}

static bool tiered_cache(const void *map) {
    return g_qwen4_tiered_cache &&
           map == g_model_host_base && g_n_gpus == 1;
}

static const char *expert_weight(const void *map, uint64_t size, uint64_t off, uint64_t bytes);
static uint64_t dense_reserved;
/* Primitive tests have no model directory; real graphs supply exact sizes. */
static uint64_t dense_required = 4ull * 1073741824ull;
static uint64_t expert_min_bytes, expert_max_bytes;
static uint32_t cache_ctx, cache_prefill;
static bool cache_budget_logged;

static const char *mapped_weight(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_resolve_weight_ptr(map, off, bytes, 0, "Qwen weights");
}

static const char *weight(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    /* Registration makes host weights addressable, not resident in VRAM.
     * Test dense residency independently of routed-expert placement; copy
     * the original GGUF bytes through the existing bounded CUDA arena. */
    if ((tiered_cache(map) || ds4_env_flag_enabled("DS4_CUDA_QWEN4_DENSE_CACHE", 0)) && g_n_gpus <= 1 &&
        cuda_model_cache_limit_bytes() != UINT64_MAX &&
        map == g_model_host_base && (g_model_registered || tiered_cache(map)) && g_model_fd >= 0) {
        auto exact = g_model_range_by_offset.find(off);
        if (exact == g_model_range_by_offset.end()) {
            const char *cached = cuda_model_range_ptr_from_fd(map, off, bytes, "Qwen dense weights");
            auto installed = g_model_range_by_offset.find(off);
            if (!cached || installed == g_model_range_by_offset.end() ||
                !g_model_ranges[installed->second].arena_allocated ||
                g_model_ranges[installed->second].host_base != map ||
                g_model_ranges[installed->second].bytes < bytes) {
                size_t free_bytes = 0, total_bytes = 0;
                (void)cudaMemGetInfo(&free_bytes, &total_bytes);
                fprintf(stderr, "ds4: Qwen dense admission failed bytes=%llu cached=%.2f/%.2f GiB fixed=%.2f/%.2f GiB free=%.2f GiB\n",
                        (unsigned long long)bytes, (double)g_model_range_bytes / 1073741824.0,
                        (double)cuda_model_cache_limit_bytes() / 1073741824.0,
                        (double)dense_reserved / 1073741824.0, (double)dense_required / 1073741824.0,
                        (double)free_bytes / 1073741824.0);
                return NULL;
            }
            dense_reserved += bytes;
        }
    }
    if (tiered_cache(map)) {
        auto hit = g_model_range_by_offset.find(off);
        if (hit == g_model_range_by_offset.end() || g_model_ranges[hit->second].bytes < bytes ||
            !g_model_ranges[hit->second].arena_allocated) {
            fprintf(stderr, "ds4: Qwen dense VRAM budget exhausted; refusing an unpinned host pointer\n");
            return NULL;
        }
        return g_model_ranges[hit->second].device_ptr;
    }
    return mapped_weight(map, size, off, bytes);
}

static const char *expert_weight(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    /* In tiered mode this address is only a range descriptor. Every routed
     * compute path below supplies staged device bytes before launching. */
    return tiered_cache(map) ? (const char *)map + off : mapped_weight(map, size, off, bytes);
}

static int launched(void) { return cuda_ok(cudaGetLastError(), "Qwen kernel"); }

__device__ __forceinline__ float sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float *shared) {
    x = sum(x);
    if (!(threadIdx.x & 31)) shared[threadIdx.x / 32] = x;
    __syncthreads();
    float result = 0;
    for (unsigned i = 0; i < blockDim.x / 32; i++) result += shared[i];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) {
    return x > 20 ? x : x < -20 ? expf(x) : log1pf(expf(x));
}

/* These readers preserve the GGUF values, including padded Q2_K down rows.
 * Templates remove unused formats from each matrix kernel. */
template<unsigned TYPE>
__device__ __forceinline__ float value(const char *row, unsigned i,
        const uint64_t *grid_table = NULL, const uint8_t *sign_table = NULL) {
    if (TYPE == 0) return ((const float *)row)[i];
    if (TYPE == 1) return __half2float(((const __half *)row)[i]);
    if (TYPE == 30) return __bfloat162float(((const __nv_bfloat16 *)row)[i]);
    if (TYPE == 8) {
        const char *b = row + (i / 32) * 34;
        return __half2float(*(const __half *)b) * (float)((const int8_t *)b)[2 + i % 32];
    }
    if (TYPE == 2) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 18;
        return __half2float(*(const __half *)b) *
            (float)((int)((b[2 + i % 16] >> (4 * (i % 32 / 16))) & 15) - 8);
    }
    if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 17;
        const unsigned q = (b[1 + i % 16] >> (4 * (i % 32 / 16))) & 15;
        const float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0] << 23);
        return (q & 8 ? -levels[q & 7] : levels[q & 7]) * scale;
    }
    if (TYPE == 10) {
        const cuda_block_q2_K *b = (const cuda_block_q2_K *)row + i / 256;
        const unsigned j = i % 256, sc = b->scales[j / 16];
        const unsigned q = (b->qs[j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3;
        return dev_f16_to_f32(b->d) * (sc & 15) * q - dev_f16_to_f32(b->dmin) * (sc >> 4);
    }
    if (TYPE == 12) {
        const cuda_block_q4_K *b = (const cuda_block_q4_K *)row + i / 256;
        const unsigned j = i % 256, group = j / 32;
        unsigned sc, mn;
        if (group < 4) { sc = b->scales[group] & 63; mn = b->scales[group + 4] & 63; }
        else {
            sc = (b->scales[group + 4] & 15) | ((b->scales[group - 4] >> 6) << 4);
            mn = (b->scales[group + 4] >> 4) | ((b->scales[group] >> 6) << 4);
        }
        const unsigned q = (b->qs[j / 64 * 32 + j % 32] >> (4 * (group & 1))) & 15;
        return dev_f16_to_f32(b->d) * sc * q - dev_f16_to_f32(b->dmin) * mn;
    }
    if (TYPE == 13) return dev_q5_K_value((const cuda_block_q5_K *)row + i / 256, i % 256);
    if (TYPE == 14) return dev_q6_K_value((const cuda_block_q6_K *)row + i / 256, i % 256);
    if (TYPE == 20) return dev_iq4_nl_value((const cuda_block_iq4_nl *)row + i / 32, i % 32);
    if (TYPE == 23) return dev_iq4_xs_value((const cuda_block_iq4_xs *)row + i / 256, i % 256);
    if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row + i / 256;
        const unsigned j = i % 256, group = j / 32, sub = j % 32 / 8;
        const uint16_t *p = b->qs + group * 4;
        const unsigned grid_ids = (unsigned)p[0] | ((unsigned)p[1] << 16);
        const unsigned signs_scale = (unsigned)p[2] | ((unsigned)p[3] << 16);
        const unsigned gi = (grid_ids >> (8 * sub)) & 255, si = (signs_scale >> (7 * sub)) & 127;
        const uint64_t grid = grid_table ? grid_table[gi] : cuda_iq2xxs_grid[gi];
        const unsigned signs = sign_table ? sign_table[si] : cuda_ksigns_iq2xs[si];
        float v = (float)((grid >> (8 * (j & 7))) & 255);
        if (signs & (1u << (j & 7))) v = -v;
        return dev_f16_to_f32(b->d) * (.5f + (signs_scale >> 28)) * .25f * v;
    }
    return 0;
}

__device__ __forceinline__ float scalar(const char *row, unsigned i, unsigned type) {
    switch (type) {
    case 0: return value<0>(row, i);
    case 1: return value<1>(row, i);
    case 2: return value<2>(row, i);
    case 8: return value<8>(row, i);
    case 13: return value<13>(row, i);
    case 14: return value<14>(row, i);
    case 20: return value<20>(row, i);
    case 23: return value<23>(row, i);
    case 30: return value<30>(row, i);
    case 39: return value<39>(row, i);
    default: return 0;
    }
}

template<unsigned TYPE>
__device__ __forceinline__ float4 value4(const char *row, unsigned i,
        const uint64_t *grid_table, const uint8_t *sign_table) {
    float4 out;
    float *v = (float *)&out;
    if (TYPE == 1) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        const float2 a = __half22float2(*(__half2 *)&bits.x), b = __half22float2(*(__half2 *)&bits.y);
        out = make_float4(a.x,a.y,b.x,b.y);
    } else if (TYPE == 0) {
        out = *(const float4 *)(row+i*4);
    } else if (TYPE == 8) {
        const char *b = row+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        out = make_float4((float)(int8_t)q[0]*scale,(float)(int8_t)(q[0]>>8)*scale,
                         (float)(int8_t)q[1]*scale,(float)(int8_t)(q[1]>>8)*scale);
    } else if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row+(i/32)*17;
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0]<<23);
        unsigned packed;
        memcpy(&packed,b+1+i%16,4);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned q = (packed>>(k*8+(i%32/16)*4))&15, mag = q&7;
            const float level = mag < 2 ? .5f*mag : __uint_as_float(((mag/2+126)<<23)|((mag&1)<<22));
            v[k] = (q&8 ? -level : level)*scale;
        }
    } else if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row+i/256;
        const unsigned j = i%256, sub = (j%32)/8;
        const uint16_t *p = b->qs+(j/32)*4;
        const unsigned ids = (unsigned)p[0]|((unsigned)p[1]<<16);
        const unsigned ss = (unsigned)p[2]|((unsigned)p[3]<<16);
        const uint64_t grid = grid_table[(ids>>(8*sub))&255];
        const unsigned signs = sign_table[(ss>>(7*sub))&127];
        const float scale = dev_f16_to_f32(b->d)*(.5f+(ss>>28))*.25f;
        /* Apply four signs before conversion. IQ2's nonzero magnitudes keep
         * the packed negations from carrying into neighboring bytes. */
        const unsigned offset = j&7;
        const unsigned bits = (((signs>>offset)&15)*0x00204081u)&0x01010101u;
        const unsigned packed = (((unsigned)(grid>>(8*offset)))^(bits*255u))+bits;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            v[k] = scale*(float)(int8_t)(packed>>(8*k));
        }
    } else if (TYPE == 10 || TYPE == 12) {
        const unsigned j = i%256;
        unsigned sc, mn, qs, shift;
        float d, dm;
        if (TYPE == 10) {
            const cuda_block_q2_K *b = (const cuda_block_q2_K *)row+i/256;
            const unsigned s = b->scales[j/16];
            sc = s&15; mn = s>>4;
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/128)*32+j%32);
            shift = 2*((j%128)/32);
        } else {
            const cuda_block_q4_K *b = (const cuda_block_q4_K *)row+i/256;
            const unsigned group = j/32;
            if (group < 4) { sc = b->scales[group]&63; mn = b->scales[group+4]&63; }
            else {
                sc = (b->scales[group+4]&15)|((b->scales[group-4]>>6)<<4);
                mn = (b->scales[group+4]>>4)|((b->scales[group]>>6)<<4);
            }
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/64)*32+j%32);
            shift = 4*(group&1);
        }
        const float scale = d*sc, offset = dm*mn;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = scale*((qs>>(8*k+shift))&(TYPE == 10 ? 3 : 15))-offset;
    } else if (TYPE == 13) {
        const cuda_block_q5_K *b = (const cuda_block_q5_K *)row + i / 256u;
        const unsigned j = i & 255u, group = j >> 5u, l = j & 31u;
        uint8_t sc_val = 0, m_val = 0;
        dev_q4_K_get_scale_min(group, b->scales, &sc_val, &m_val);
        const float scale = dev_f16_to_f32(b->d) * (float)sc_val;
        const float offset = dev_f16_to_f32(b->dmin) * (float)m_val;
        const unsigned ql_base = (group >> 1u) * 32u, shift = (group & 1u) * 4u;
        const uint8_t hmask = (uint8_t)(1u << group);
        uint32_t qs4, qh4;
        memcpy(&qs4, b->qs + ql_base + l, 4);
        memcpy(&qh4, b->qh + l, 4);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned q = ((qs4 >> (8u * k + shift)) & 0x0fu) +
                               (((qh4 >> (8u * k)) & hmask) ? 16u : 0u);
            v[k] = scale * (float)q - offset;
        }
    } else if (TYPE == 14) {
        const cuda_block_q6_K *b = (const cuda_block_q6_K *)row + i / 256u;
        const unsigned j = i & 255u, half = j >> 7u, within = j & 127u;
        const unsigned quad = within >> 5u, lane = within & 31u;
        const unsigned scale_idx = half * 8u + quad * 2u + (lane >> 4u);
        const float sc = dev_f16_to_f32(b->d) * (float)b->scales[scale_idx];
        const unsigned ql_off = half * 64u + (quad & 1u) * 32u + lane;
        const unsigned ql_shift = (quad >> 1u) * 4u;
        const unsigned qh_off = half * 32u + lane;
        const unsigned qh_shift = quad * 2u;
        uint32_t ql4, qh4;
        memcpy(&ql4, b->ql + ql_off, 4);
        memcpy(&qh4, b->qh + qh_off, 4);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned qlb = (ql4 >> (8u * k + ql_shift)) & 0x0fu;
            const unsigned qhb = (qh4 >> (8u * k + qh_shift)) & 0x03u;
            v[k] = sc * (float)((int)(qlb | (qhb << 4u)) - 32);
        }
    } else {
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = value<TYPE>(row,i+k,grid_table,sign_table);
    }
    return out;
}

static uint64_t expert_row_bytes(unsigned type, unsigned K) {
    if (type == 10 && K % 32) return 0;
    return row_bytes(type, type == 10 ? ((uint64_t)K + 255) / 256 * 256 : K);
}

template<bool WarpSelect>
__global__ void router(int *selected, float *weights, const float *logits,
        const float *x, const char *gate, float *shared_gate,
        unsigned NE, unsigned NS, unsigned K, unsigned type) {
    const unsigned t = blockIdx.x, tid = threadIdx.x;
    __shared__ float p[512], maxima[256], red[32];
    __shared__ unsigned ids[256];
    float mx = -FLT_MAX;
    for (unsigned e = tid; e < NE; e += 256) mx = fmaxf(mx, logits[(uint64_t)t * NE + e]);
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    mx = maxima[0];
    float ps = 0;
    for (unsigned e = tid; e < NE; e += 256) { p[e] = expf(logits[(uint64_t)t * NE + e] - mx); ps += p[e]; }
    const float total = block_sum(ps, red);
    for (unsigned e = tid; e < NE; e += 256) p[e] /= total;
    if (K) {
        float v = 0;
        for (unsigned i = tid; i < K; i += 256) v += scalar(gate, i, type) * x[(uint64_t)t * K + i];
        v = block_sum(v, red);
        if (!tid) shared_gate[t] = v;
    }
    __syncthreads();
    for (unsigned s = 0; s < NS; s++) {
        float best = -1;
        unsigned id = UINT_MAX;
        for (unsigned e = tid; e < NE; e += 256) if (p[e] > best) { best = p[e]; id = e; }
        if constexpr (WarpSelect) {
            /* Select from the same FP32 probabilities and keep the lower ID
             * on ties. Only the max reduction moves into warp registers. */
#pragma unroll
            for (int d = 16; d; d >>= 1) {
                const float other = __shfl_down_sync(0xffffffffu, best, d);
                const unsigned other_id = __shfl_down_sync(0xffffffffu, id, d);
                if (other > best || (other == best && other_id < id)) {
                    best = other;
                    id = other_id;
                }
            }
            if (!(tid & 31u)) { maxima[tid / 32u] = best; ids[tid / 32u] = id; }
            __syncthreads();
            if (!tid) {
#pragma unroll
                for (unsigned warp = 1; warp < 8; warp++) {
                    if (maxima[warp] > best || (maxima[warp] == best && ids[warp] < id)) {
                        best = maxima[warp];
                        id = ids[warp];
                    }
                }
            }
        } else {
            maxima[tid] = best; ids[tid] = id;
            __syncthreads();
            for (unsigned stride = 128; stride; stride /= 2) {
                if (tid < stride && (maxima[tid + stride] > maxima[tid] ||
                    (maxima[tid + stride] == maxima[tid] && ids[tid + stride] < ids[tid]))) {
                    maxima[tid] = maxima[tid + stride]; ids[tid] = ids[tid + stride];
                }
                __syncthreads();
            }
            if (!tid) { best = maxima[0]; id = ids[0]; }
        }
        if (!tid) {
            selected[(uint64_t)t * NS + s] = id;
            weights[(uint64_t)t * NS + s] = best;
            p[id] = -1;
        }
        __syncthreads();
    }
    if (tid < NS) {
        float denom = 0;
        for (unsigned s = 0; s < NS; s++) denom += weights[(uint64_t)t * NS + s];
        red[tid] = denom;
    }
    __syncthreads();
    if (tid < NS) weights[(uint64_t)t * NS + tid] /= red[tid];
}

/* Keep the original lane order while exposing repeated scale and packed
 * byte loads within each superblock to the compiler. */
template<bool PAIR>
__device__ __forceinline__ float2 dot_q6_k(const char *row0, const char *row1,
                                          const float *x, unsigned K) {
    const auto *a = (const cuda_block_q6_K *)row0;
    const auto *b = (const cuda_block_q6_K *)row1;
    const unsigned lane = threadIdx.x & 31;
    float gate = 0, up = 0;
    for (unsigned block = 0; block < K / 256u; block++) {
        const float *xb = x + block * 256u;
        #pragma unroll
        for (unsigned slice = 0; slice < 8; slice++) {
            const unsigned i = slice * 32u + lane;
            const float activation = xb[i];
            gate += dev_q6_K_value(a + block, i) * activation;
            if (PAIR) up += dev_q6_K_value(b + block, i) * activation;
        }
    }
    return make_float2(sum(gate), PAIR ? sum(up) : 0.0f);
}

template<unsigned TYPE, bool DOWN>
__global__ void moe_mv(float *out, const float *x, const int *selected,
        const char *w0, const char *w1, const char *sh0, const char *sh1,
        unsigned shared_type, unsigned NE, unsigned NS, unsigned K, unsigned M,
        uint64_t rb, uint64_t srb, const char *const *routed0, const char *const *routed1, unsigned skip_mode) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, slot = blockIdx.y, t = blockIdx.z;
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    if (row >= M) return;
    const bool shared = slot == NS;
    if ((!shared && (skip_mode & 2u)) || (shared && (skip_mode & 4u)) ||
        ((skip_mode & 1u) && !shared && selected[(uint64_t)t * NS + slot] < 0)) return;
    const unsigned stride = NS + (shared_type != UINT_MAX);
    const uint64_t pair = (uint64_t)t * stride + slot;
    const float *xt = x + (DOWN ? pair : t) * K;
    float a = 0, b = 0;
    if (shared) {
        for (unsigned i = threadIdx.x & 31; i < K; i += 32) {
            a += scalar(sh0 + row * srb, i, shared_type) * xt[i];
            if (!DOWN) b += scalar(sh1 + row * srb, i, shared_type) * xt[i];
        }
        a = sum(a); b = sum(b);
    } else {
        const int e = selected[(uint64_t)t * NS + slot];
        if (e >= 0 && (unsigned)e < NE) {
            const uint64_t route = (uint64_t)t * NS + slot;
            const char *expert0 = routed0 ? routed0[route] : w0 + (uint64_t)e * M * rb;
            const char *expert1 = routed1 ? routed1[route] : (w1 ? w1 + (uint64_t)e * M * rb : NULL);
            const uint64_t off = (uint64_t)row * rb;
            if (TYPE == 14) {
                const float2 pair_dot = dot_q6_k<!DOWN>(expert0 + off, DOWN ? NULL : expert1 + off, xt, K);
                a = pair_dot.x;
                b = pair_dot.y;
            } else if ((TYPE == 16 || TYPE == 10 || TYPE == 12 || TYPE == 39) && !((uintptr_t)xt&15)) {
                for (unsigned i = (threadIdx.x&31)*4; i < K; i += 128) {
                    const float4 xv = *(const float4 *)(xt+i);
                    const float4 av = value4<TYPE>(expert0+off,i,grid_table,sign_table);
                    a += av.x*xv.x; a += av.y*xv.y; a += av.z*xv.z; a += av.w*xv.w;
                    if (!DOWN) {
                        const float4 bv = value4<TYPE>(expert1+off,i,grid_table,sign_table);
                        b += bv.x*xv.x; b += bv.y*xv.y; b += bv.z*xv.z; b += bv.w*xv.w;
                    }
                }
                a = sum(a); b = sum(b);
            } else {
                a = dot<TYPE>(expert0+off,xt,K,grid_table,sign_table);
                if (!DOWN) b = dot<TYPE>(expert1+off,xt,K,grid_table,sign_table);
            }
        }
    }
    if (!(threadIdx.x & 31)) out[pair * M + row] = DOWN ? a : silu(a) * b;
}

/* The CUDA arena owns storage. This table owns only expert replacement
 * metadata; dense tensors are never candidates. Model-map release resets it. */
static std::vector<ds4_qwen4_expert_slot> expert_slots;
static std::unordered_map<uint64_t, size_t> expert_slot_by_offset;
static std::unordered_map<uint64_t, uint64_t> expert_frequency;
static uint64_t expert_epoch, expert_reserved, expert_hits, expert_misses, expert_evictions;
static std::vector<ds4_qwen4_expert_slot> ram_slots;
static std::vector<void *> ram_raw; /* slot starts, owned by ram_slabs */
static std::vector<void *> ram_slabs;
static std::vector<bool> ram_slab_pinned;
static bool ram_pageable;
static uint64_t ram_allocated, ram_slab_used, ram_slab_capacity, ram_budget;
static bool ram_budget_set;
static std::vector<uint64_t> ram_bytes;
static std::unordered_map<uint64_t, size_t> ram_slot_by_offset;
static uint64_t ram_reserved, ram_hits, ram_misses, ram_evictions, expert_disk_bytes, expert_disk_reads, expert_demotions, expert_h2d_bytes;
static uint64_t decode_expert_hits, decode_expert_misses, decode_h2d_bytes, decode_ssd_bytes;
static double expert_h2d_seconds, expert_gpu_wait_seconds;

/* Tracks async D2H demotions and pinned H2D reads per RAM slot so host reuse
 * synchronizes lazily only when a specific slot is still in flight. */
class expert_ram_fences {
    std::vector<uint64_t> demote_gen, read_gen;
    uint64_t demote_counter = 0, demote_synced_gen = 0;
    uint64_t read_counter = 0, read_synced_gen = 0;
    cudaEvent_t demote_done = NULL, read_done = NULL;
    cudaStream_t demote_stream = NULL, read_stream = NULL;
public:
    void on_slot_added(void) {
        demote_gen.push_back(0);
        read_gen.push_back(0);
    }
    int record_demote(size_t index, cudaStream_t stream) {
        if (!demote_done &&
            !cuda_ok(cudaEventCreateWithFlags(&demote_done, cudaEventDisableTiming), "Qwen RAM demote event"))
            return 0;
        if (!cuda_ok(cudaEventRecord(demote_done, stream), "Qwen expert demotion record")) return 0;
        demote_gen[index] = ++demote_counter;
        demote_stream = stream;
        return 1;
    }
    int record_read(size_t index, cudaStream_t stream) {
        if (!read_done &&
            !cuda_ok(cudaEventCreateWithFlags(&read_done, cudaEventDisableTiming), "Qwen RAM H2D event"))
            return 0;
        if (!cuda_ok(cudaEventRecord(read_done, stream), "Qwen RAM H2D record")) return 0;
        read_gen[index] = ++read_counter;
        read_stream = stream;
        return 1;
    }
    int sync_host(size_t index) {
        if (index < demote_gen.size() && demote_gen[index] > demote_synced_gen && demote_done) {
            if (!cuda_ok(cudaEventSynchronize(demote_done), "Qwen RAM demote sync")) return 0;
            demote_synced_gen = demote_counter;
        }
        if (index < read_gen.size() && read_gen[index] > read_synced_gen && read_done) {
            if (!cuda_ok(cudaEventSynchronize(read_done), "Qwen RAM H2D source sync")) return 0;
            read_synced_gen = read_counter;
        }
        return 1;
    }
    int wait_demote_stream(size_t index, cudaStream_t consumer) const {
        if (index < demote_gen.size() && demote_gen[index] > demote_synced_gen &&
            demote_done && consumer != demote_stream) {
            if (!cuda_ok(cudaStreamWaitEvent(consumer, demote_done, 0), "Qwen RAM demote dependency"))
                return 0;
        }
        return 1;
    }
    void reset(void) {
        if (demote_done) (void)cudaEventDestroy(demote_done);
        if (read_done) (void)cudaEventDestroy(read_done);
        demote_done = NULL; read_done = NULL;
        demote_stream = NULL; read_stream = NULL;
        demote_counter = demote_synced_gen = 0;
        read_counter = read_synced_gen = 0;
        demote_gen.clear(); read_gen.clear();
    }
};
static expert_ram_fences ram_fences;

struct expert_layer_desc {
    uint64_t gate, up, down;
    uint64_t gu_bytes, down_bytes;
    unsigned experts;
};

/* Maps weight byte offsets back to model layers and aggregates per-layer
 * hit/miss/eviction/transfer telemetry independently of replacement policy. */
class expert_layer_tracker {
    std::vector<expert_layer_desc> descs;
    std::unordered_map<uint64_t, unsigned> by_gate;
    std::vector<ds4_gpu_qwen4_layer_cache_stats> stats;
    unsigned last_layer = UINT_MAX;

    static bool contains(const expert_layer_desc &d, uint64_t off) {
        const uint64_t gu_span = d.gu_bytes * d.experts;
        const uint64_t dn_span = d.down_bytes * d.experts;
        return (off >= d.gate && off - d.gate < gu_span) ||
               (off >= d.up && off - d.up < gu_span) ||
               (off >= d.down && off - d.down < dn_span);
    }
public:
    struct warm_candidate { uint64_t off, bytes, freq; };
    bool empty(void) const { return descs.empty(); }
    void register_layers(const ds4_gpu_qwen4_expert_layout *layers, uint32_t count) {
        descs.clear(); by_gate.clear();
        stats.assign(count, ds4_gpu_qwen4_layer_cache_stats{});
        descs.reserve(count);
        last_layer = UINT_MAX;
        for (uint32_t l = 0; l < count; l++) {
            const uint64_t gb = expert_row_bytes(layers[l].gu_type, layers[l].embd) * layers[l].ff;
            const uint64_t db = expert_row_bytes(layers[l].down_type, layers[l].ff) * layers[l].embd;
            descs.push_back({layers[l].gate, layers[l].up, layers[l].down, gb, db, layers[l].experts});
            by_gate[layers[l].gate] = l;
        }
    }
    bool fully_resident(const std::unordered_map<uint64_t, size_t> &resident) const {
        if (descs.empty()) return false;
        size_t count = 0;
        for (const auto &d : descs) count += 3u * d.experts;
        if (resident.size() < count) return false;
        for (const auto &d : descs) {
            if (!d.gu_bytes || !d.down_bytes || !d.experts) return false;
            for (unsigned e = 0; e < d.experts; ++e) {
                if (!resident.count(d.gate + e * d.gu_bytes) ||
                    !resident.count(d.up + e * d.gu_bytes) ||
                    !resident.count(d.down + e * d.down_bytes)) return false;
            }
        }
        return true;
    }
    unsigned layer_for_offset(uint64_t off) {
        if (descs.empty()) return UINT_MAX;
        if (last_layer < descs.size() && contains(descs[last_layer], off)) return last_layer;
        for (unsigned l = 0; l < (unsigned)descs.size(); l++) {
            if (contains(descs[l], off)) { last_layer = l; return l; }
        }
        return UINT_MAX;
    }
    const expert_layer_desc *find_by_gate(uint64_t gate, unsigned NE) const {
        const auto found = by_gate.find(gate);
        if (found != by_gate.end() && found->second < descs.size() &&
            descs[found->second].experts == NE)
            return &descs[found->second];
        return NULL;
    }
    void record_hit(unsigned layer, bool is_decode) {
        if (layer >= stats.size()) return;
        stats[layer].hits++;
        if (is_decode) stats[layer].decode_hits++;
    }
    void record_miss(unsigned layer, bool is_decode) {
        if (layer >= stats.size()) return;
        stats[layer].misses++;
        if (is_decode) stats[layer].decode_misses++;
    }
    void record_admit(unsigned layer, uint64_t bytes) {
        if (layer >= stats.size()) return;
        stats[layer].resident_slots++;
        stats[layer].resident_bytes += bytes;
    }
    void record_evict(uint64_t old_off, uint64_t old_bytes, unsigned new_layer, uint64_t new_bytes) {
        const unsigned old_layer = layer_for_offset(old_off);
        if (old_layer < stats.size()) {
            stats[old_layer].evictions++;
            if (stats[old_layer].resident_slots) stats[old_layer].resident_slots--;
            if (stats[old_layer].resident_bytes >= old_bytes) stats[old_layer].resident_bytes -= old_bytes;
        }
        record_admit(new_layer, new_bytes);
    }
    void record_ssd(uint64_t off, uint64_t bytes, bool is_decode) {
        const unsigned l = layer_for_offset(off);
        if (l >= stats.size()) return;
        stats[l].ssd_bytes += bytes;
        if (is_decode) stats[l].decode_ssd_bytes += bytes;
    }
    void record_h2d(uint64_t off, uint64_t bytes, bool is_decode) {
        const unsigned l = layer_for_offset(off);
        if (l >= stats.size()) return;
        stats[l].h2d_bytes += bytes;
        if (is_decode) stats[l].decode_h2d_bytes += bytes;
    }
    void log_summary(uint64_t dec_h2d_bytes, uint64_t dec_ssd_bytes) const {
        if (stats.empty()) return;
        double min_hr = 100.0, max_hr = 0.0, sum_hr = 0.0;
        double min_dhr = 100.0, max_dhr = 0.0, sum_dhr = 0.0;
        unsigned active_layers = 0, active_dec = 0;
        const bool per_layer = ds4_env_flag_enabled("DS4_CUDA_QWEN4_LAYER_STATS", 0);
        for (unsigned l = 0; l < (unsigned)stats.size(); l++) {
            const auto &st = stats[l];
            const uint64_t tot = st.hits + st.misses;
            const uint64_t dtot = st.decode_hits + st.decode_misses;
            if (tot) {
                const double hr = 100.0 * (double)st.hits / (double)tot;
                min_hr = std::min(min_hr, hr); max_hr = std::max(max_hr, hr);
                sum_hr += hr; active_layers++;
            }
            if (dtot) {
                const double dhr = 100.0 * (double)st.decode_hits / (double)dtot;
                min_dhr = std::min(min_dhr, dhr); max_dhr = std::max(max_dhr, dhr);
                sum_dhr += dhr; active_dec++;
            }
            if (per_layer && tot) {
                fprintf(stderr, "ds4: Qwen layer=%02u hit=%.1f%% (%llu/%llu) dec_hit=%.1f%% (%llu/%llu) evict=%llu h2d=%.1fMiB ssd=%.1fMiB res_slots=%llu\n",
                        l, 100.0 * (double)st.hits / (double)tot,
                        (unsigned long long)st.hits, (unsigned long long)tot,
                        dtot ? 100.0 * (double)st.decode_hits / (double)dtot : 0.0,
                        (unsigned long long)st.decode_hits, (unsigned long long)dtot,
                        (unsigned long long)st.evictions,
                        (double)st.h2d_bytes / 1048576.0, (double)st.ssd_bytes / 1048576.0,
                        (unsigned long long)st.resident_slots);
            }
        }
        if (active_layers) {
            fprintf(stderr, "ds4: Qwen layer hit_rate layers=%u min=%.1f%% avg=%.1f%% max=%.1f%% decode_hit=%.1f%% (min=%.1f%% max=%.1f%% dec_h2d=%.1fMiB dec_ssd=%.1fMiB)\n",
                    active_layers, min_hr, sum_hr / active_layers, max_hr,
                    active_dec ? sum_dhr / active_dec : 0.0,
                    active_dec ? min_dhr : 0.0, active_dec ? max_dhr : 0.0,
                    (double)dec_h2d_bytes / 1048576.0, (double)dec_ssd_bytes / 1048576.0);
        }
    }
    int export_stats(ds4_gpu_qwen4_layer_cache_stats *out, uint32_t max_layers, uint32_t *out_count) const {
        if (!out_count) return 0;
        const uint32_t count = (uint32_t)stats.size();
        *out_count = count;
        if (!out || !max_layers) return 1;
        const uint32_t copy = std::min(count, max_layers);
        for (uint32_t i = 0; i < copy; i++) out[i] = stats[i];
        return 1;
    }
    std::vector<warm_candidate> collect_warm_candidates(
            const std::unordered_map<uint64_t, size_t> &resident,
            const std::unordered_map<uint64_t, uint64_t> &frequencies) const {
        std::vector<warm_candidate> list;
        list.reserve(frequencies.size());
        for (const auto &d : descs) {
            const uint64_t bases[3] = {d.gate, d.up, d.down};
            const uint64_t szs[3] = {d.gu_bytes, d.gu_bytes, d.down_bytes};
            for (unsigned w = 0; w < 3; w++) {
                for (unsigned e = 0; e < d.experts; e++) {
                    const uint64_t off = bases[w] + (uint64_t)e * szs[w];
                    if (resident.count(off)) continue;
                    const auto it = frequencies.find(off);
                    if (it != frequencies.end() && it->second > 0)
                        list.push_back({off, szs[w], it->second});
                }
            }
        }
        return list;
    }
    void reset(void) {
        descs.clear(); by_gate.clear(); stats.clear();
        last_layer = UINT_MAX;
    }
};
static expert_layer_tracker expert_layers;

struct expert_decay_window {
    unsigned experts = 0;
    unsigned step = 0;
    double total_weight = 0.0;
    std::vector<double> scores;
};
static std::unordered_map<uint64_t, expert_decay_window> expert_decays;
static FILE *expert_trace;
static bool expert_trace_opened;
/* The list builder gives a new generation even when a session reuses the same
 * tensor addresses. Read T*NS selected IDs once; gate/up/down share the plan. */
static const int *route_selected, *route_lists, *route_counts;
static unsigned route_T, route_NS, route_NE, route_cap;
static int *route_host;
static uint64_t route_host_capacity, route_readback_bytes, route_readbacks;
static uint64_t decode_resident_tables;
static uint64_t decode_reused_down_tables;

/* Borrowed only for one target layer. The source must be the exact ordered
 * IDs from that layer's already-synchronized route readback. */
struct expert_routes_tap {
    const int *selected;
    unsigned rows, kept;
    int32_t *ids;
    bool *done;
};
static expert_routes_tap routes_tap;

static void expert_routes_capture(const int *selected, unsigned rows, unsigned used,
                                  const int *ids) {
    if (!routes_tap.done || *routes_tap.done || selected != routes_tap.selected ||
        rows != routes_tap.rows || used != 8u || routes_tap.kept > rows) return;
    memcpy(routes_tap.ids, ids + (size_t)(rows - routes_tap.kept) * used,
           (size_t)routes_tap.kept * used * sizeof(*ids));
    *routes_tap.done = true;
}
static bool route_ready;
static cudaStream_t expert_copy_stream;
static cudaEvent_t expert_copy_ready;
static cudaEvent_t expert_group_consumed[2];
static int *expert_group_counts;
static char *expert_group_host;
static uint64_t expert_group_capacity, expert_group_counts_capacity;
static uint64_t expert_copy_groups, expert_ring_groups;
static double expert_read_seconds;
struct gpu_victim_entry { size_t index; uint64_t frequency, last_used; };
struct gpu_victim_heap { uint64_t epoch = UINT64_MAX; std::vector<gpu_victim_entry> entries; };
static std::unordered_map<uint64_t, gpu_victim_heap> gpu_victim_heaps;
struct ram_victim_heap {
    uint64_t epoch = UINT64_MAX;
    std::vector<gpu_victim_entry> gpu, other;
};
static std::unordered_map<uint64_t, ram_victim_heap> ram_victim_heaps;
static double victim_cpu_seconds;
/* Restoring logical hints must not serialize unrelated physical slots that
 * accumulated after the snapshot. Retain the validated payload until the
 * next forward; current physical residency and budgets remain independent. */
static std::vector<char> expert_restored_payload;

enum expert_eviction_policy {
    EXPERT_POLICY_RECENT = 0,
    EXPERT_POLICY_LRU = 1,
    EXPERT_POLICY_DECAY = 2,
    EXPERT_POLICY_STABLE = 3
};

enum expert_prefill_admit_policy {
    EXPERT_PREFILL_ADMIT_ALWAYS = 0,
    EXPERT_PREFILL_ADMIT_FILL = 1,
    EXPERT_PREFILL_ADMIT_NEVER = 2
};

static expert_eviction_policy expert_eviction_policy_current(void) {
    const char *policy = getenv("DS4_CUDA_QWEN4_EXPERT_POLICY");
    if (!policy || !*policy) return EXPERT_POLICY_RECENT;
    if (!strcmp(policy, "lru")) return EXPERT_POLICY_LRU;
    if (!strcmp(policy, "decay")) return EXPERT_POLICY_DECAY;
    if (!strcmp(policy, "stable")) return EXPERT_POLICY_STABLE;
    return EXPERT_POLICY_RECENT;
}

static expert_prefill_admit_policy expert_prefill_admit_current(void) {
    const char *env = getenv("DS4_CUDA_QWEN4_PREFILL_ADMIT");
    if (!env || !*env || !strcmp(env, "always")) return EXPERT_PREFILL_ADMIT_ALWAYS;
    if (!strcmp(env, "fill")) return EXPERT_PREFILL_ADMIT_FILL;
    if (!strcmp(env, "never")) return EXPERT_PREFILL_ADMIT_NEVER;
    return EXPERT_PREFILL_ADMIT_ALWAYS;
}

static double expert_decay_halflife(void) {
    const char *env = getenv("DS4_CUDA_QWEN4_DECAY_HALFLIFE");
    if (!env || !*env) return 64.0;
    char *end = NULL;
    const double v = strtod(env, &end);
    if (end == env || *end || !std::isfinite(v) || v < 1.0 || v > 4096.0) return 64.0;
    return v;
}

#include "ds4_qwen4_transfer.cuh"
#include "ds4_qwen4_kv.cuh"
#include "ds4_qwen4_ranks.cuh"
static void hybrid_reset(void);
static void profile_reset(void);
static int ring_ahead_clear(void);
static void ring_ahead_reset(void);
static void profile_observe(uint64_t gate, unsigned T, unsigned NS, const int *ids);
static uint64_t profile_frequency(uint64_t offset, uint64_t recent, unsigned rows);
static ds4_qwen4_workload tuning_phase(unsigned T);

static inline bool expert_workload_is_decode(void) {
    return transfer_workload_rows && transfer_workload_rows <= 8u;
}
static inline bool expert_workload_is_prefill(void) {
    return transfer_workload_rows > 8u;
}

/* Single canonical expert VRAM quota across admission, residency and preloading. */
static uint64_t expert_vram_budget_bytes(bool include_physical_free) {
    const uint64_t limit = cuda_model_cache_limit_bytes();
    uint64_t budget = limit > dense_required ? limit - dense_required : 0;
    budget = g_qwen4_memory_plan.cap_expert_budget(budget);
    if (include_physical_free) {
        /* Match the allocator's physical ceiling and outstanding dense reserve.
         * The extra 256 MiB accounts for lazy prefill scratch, not weight bytes. */
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            uint64_t slack = 0;
            for (const auto &arena : g_model_arenas) slack += arena.bytes - arena.used;
            const uint64_t reserve = 2ull * 1073741824ull + 256ull * 1048576ull +
                (dense_required > dense_reserved ? dense_required - dense_reserved : 0);
            const uint64_t room = (uint64_t)free_bytes + slack;
            budget = std::min(budget, room > reserve ? room - reserve : 0);
        }
    }
    const char *env = getenv("DS4_CUDA_QWEN4_EXPERT_CACHE_MB");
    if (env && *env) {
        char *end = NULL;
        const uint64_t mb = strtoull(env, &end, 10);
        if (end != env && !*end && *env != '-' && mb <= UINT64_MAX / 1048576ull)
            budget = std::min<uint64_t>(budget, mb * 1048576ull);
    }
    return budget;
}

static void on_memory_plan_updated(void) {
    cache_budget_logged = false;
    if (!ram_allocated) ram_budget_set = false;
}

#include "ds4_qwen4_residency.cuh"

/* Exact-router read-ahead. Only the inference thread reserves/publishes RAM
 * slots. Workers own duplicated descriptors and write reserved, epoch-pinned
 * storage; they do not touch CUDA, cache maps, ranking, or counters. */
struct expert_read_result {
    const char *payload = NULL;
    int error = 0;
    bool page_cache_hit = false;
};

struct expert_read_request {
    ds4_read_task task;
    uint64_t offset, bytes, capacity;
    size_t slot;
    char *destination;
    expert_read_result result;
    double elapsed;
    bool active;
    bool uses_stage;
    bool speculative;
    unsigned stage_idx;
};
static ds4_read_queue expert_reads;
static expert_read_request expert_read_requests[DS4_READ_QUEUE_DEPTH];

/* Bounded O_DIRECT-aligned pinned staging ring for async SSD streaming when
 * RAM expert cache is disabled (ssd-streamed) or full. */
class expert_ssd_stage_ring {
    void *raw[DS4_READ_QUEUE_DEPTH] = {};
    char *aligned[DS4_READ_QUEUE_DEPTH] = {};
    uint64_t slot_bytes = 0;
    cudaEvent_t consumed[DS4_READ_QUEUE_DEPTH] = {};
    bool has_event[DS4_READ_QUEUE_DEPTH] = {};

    int ensure(uint64_t bytes) {
        const uint64_t align = std::max<uint64_t>(g_model_direct_align, 4096u);
        const uint64_t need = bytes + 3u * align;
        if (need <= slot_bytes && raw[0]) return 1;
        for (unsigned i = 0; i < DS4_READ_QUEUE_DEPTH; i++) {
            if (has_event[i] && consumed[i]) {
                (void)cudaEventSynchronize(consumed[i]);
                has_event[i] = false;
            }
            if (raw[i]) { (void)cudaFreeHost(raw[i]); raw[i] = NULL; }
            aligned[i] = NULL;
        }
        slot_bytes = 0;
        for (unsigned i = 0; i < DS4_READ_QUEUE_DEPTH; i++) {
            if (!consumed[i] &&
                !cuda_ok(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming),
                         "Qwen SSD stage lifetime")) return 0;
            if (!cuda_ok(cudaMallocHost(&raw[i], need), "Qwen SSD async staging")) {
                for (unsigned j = 0; j < i; j++) {
                    (void)cudaFreeHost(raw[j]);
                    raw[j] = NULL; aligned[j] = NULL;
                }
                return 0;
            }
            aligned[i] = (char *)cuda_align_ptr(raw[i], align);
        }
        slot_bytes = need;
        return 1;
    }
public:
    int prepare_slot(unsigned idx, uint64_t bytes, char **dst, uint64_t *cap) {
        if (!ensure(bytes)) return 0;
        if (has_event[idx]) {
            if (!cuda_ok(cudaEventSynchronize(consumed[idx]), "Qwen SSD stage reuse")) return 0;
            has_event[idx] = false;
        }
        const uint64_t align = std::max<uint64_t>(g_model_direct_align, 4096u);
        *dst = aligned[idx];
        *cap = slot_bytes - align;
        return 1;
    }
    int mark_consumed(unsigned idx, cudaStream_t stream) {
        if (!cuda_ok(cudaEventRecord(consumed[idx], stream), "Qwen async staged SSD consumed")) return 0;
        has_event[idx] = true;
        return 1;
    }
    uint64_t allocated_bytes(void) const {
        return raw[0] ? slot_bytes * DS4_READ_QUEUE_DEPTH : 0;
    }
    void reset(void) {
        for (unsigned i = 0; i < DS4_READ_QUEUE_DEPTH; i++) {
            if (consumed[i]) {
                if (has_event[i]) (void)cudaEventSynchronize(consumed[i]);
                (void)cudaEventDestroy(consumed[i]);
                consumed[i] = NULL;
            }
            has_event[i] = false;
            if (raw[i]) { (void)cudaFreeHost(raw[i]); raw[i] = NULL; }
            aligned[i] = NULL;
        }
        slot_bytes = 0;
    }
};
static expert_ssd_stage_ring ssd_stage_ring;

static std::vector<uint64_t> expert_read_offsets;
static std::vector<uint64_t> expert_read_sizes;
static size_t expert_read_cursor;
static uint64_t expert_read_bytes, expert_async_reads;
static uint64_t expert_page_cache_reads, expert_page_cache_bytes;
static double expert_read_wait_seconds;
static unsigned expert_read_workers, expert_read_active;

/* Encapsulates double-buffered decode staging, router readback reuse (mid->down)
 * and event-based copy/compute handoff for tiered decode. */
class decode_async_state {
    struct resident_down_table {
        const void *map;
        uint64_t offset, stride, table_offset;
        cudaStream_t stream;
        unsigned buffer;
    };
    const int *router_sel = NULL;
    bool router_armed = false;
    const int *route_sel = NULL;
    unsigned route_T = 0, route_NS = 0, route_NE = 0;
    bool route_valid = false;
    int *route_host = NULL;
    uint64_t route_host_cap = 0;
    const char **ptrs_host[2] = {};
    uint64_t ptrs_host_cap[2] = {};
    cudaEvent_t ptrs_done[2] = {};
    bool ptrs_busy[2] = {};
    unsigned ptrs_next = 0;
    char *stage_dev[2] = {};
    uint64_t stage_dev_cap[2] = {};
    cudaEvent_t stage_consumed[2] = {};
    bool stage_busy[2] = {};
    unsigned stage_active = 0;
    cudaEvent_t compute_done = NULL;
    bool compute_recorded = false;
    bool evict_waited = false;
    resident_down_table resident_down = {};
public:
    const int *route_ids(void) const { return route_host; }
    char *stage_device(unsigned buf) const { return stage_dev[buf]; }
    const char **ptrs_host_buf(unsigned buf) const { return ptrs_host[buf]; }
    void arm_router(const int *sel) {
        router_sel = sel;
        router_armed = true;
        route_valid = false;
        resident_down = {};
    }
    void invalidate_route(void) {
        route_valid = false;
        router_armed = false;
        resident_down = {};
    }
    unsigned next_buffer(void) {
        const unsigned buf = ptrs_next++ & 1u;
        stage_active = buf;
        return buf;
    }
    int ensure(uint64_t n, uint64_t n_ptrs, uint64_t stage_bytes, unsigned buf) {
        if (!expert_copy_stream &&
            !cuda_ok(cudaStreamCreateWithFlags(&expert_copy_stream, cudaStreamNonBlocking), "Qwen decode copy stream")) return 0;
        if (!expert_copy_ready &&
            !cuda_ok(cudaEventCreateWithFlags(&expert_copy_ready, cudaEventDisableTiming), "Qwen decode copy ready")) return 0;
        if (!compute_done &&
            !cuda_ok(cudaEventCreateWithFlags(&compute_done, cudaEventDisableTiming), "Qwen decode compute done")) return 0;
        for (unsigned i = 0; i < 2; i++) {
            if (!ptrs_done[i] &&
                !cuda_ok(cudaEventCreateWithFlags(&ptrs_done[i], cudaEventDisableTiming), "Qwen decode ptrs done")) return 0;
            if (!stage_consumed[i] &&
                !cuda_ok(cudaEventCreateWithFlags(&stage_consumed[i], cudaEventDisableTiming), "Qwen decode stage consumed")) return 0;
        }
        const uint64_t route_bytes = n * sizeof(int);
        if (route_bytes > route_host_cap) {
            if (route_host) {
                if (!cuda_ok(cudaStreamSynchronize(cuda_decode_stream()), "Qwen decode route resize")) return 0;
                (void)cudaFreeHost(route_host); route_host = NULL; route_host_cap = 0;
            }
            const uint64_t alloc = std::max<uint64_t>(route_bytes, 256u * sizeof(int));
            if (!cuda_ok(cudaMallocHost((void **)&route_host, alloc), "Qwen decode route host")) return 0;
            route_host_cap = alloc;
        }
        const uint64_t ptr_bytes = n_ptrs * sizeof(char *);
        if (ptr_bytes > ptrs_host_cap[buf]) {
            if (ptrs_busy[buf]) {
                if (!cuda_ok(cudaEventSynchronize(ptrs_done[buf]), "Qwen decode ptrs resize")) return 0;
                ptrs_busy[buf] = false;
            }
            if (ptrs_host[buf]) { (void)cudaFreeHost(ptrs_host[buf]); ptrs_host[buf] = NULL; ptrs_host_cap[buf] = 0; }
            const uint64_t alloc = std::max<uint64_t>(ptr_bytes, 512u * sizeof(char *));
            if (!cuda_ok(cudaMallocHost((void **)&ptrs_host[buf], alloc), "Qwen decode ptrs host")) return 0;
            ptrs_host_cap[buf] = alloc;
        }
        if (stage_bytes > stage_dev_cap[buf]) {
            if (stage_busy[buf]) {
                if (!cuda_ok(cudaEventSynchronize(stage_consumed[buf]), "Qwen decode stage resize")) return 0;
                stage_busy[buf] = false;
            }
            if (stage_dev[buf]) { (void)cudaFree(stage_dev[buf]); stage_dev[buf] = NULL; stage_dev_cap[buf] = 0; }
            if (!cuda_ok(cudaMalloc((void **)&stage_dev[buf], stage_bytes), "Qwen decode stage dev")) return 0;
            stage_dev_cap[buf] = stage_bytes;
        }
        return 1;
    }
    void remember_resident_down(const void *map, uint64_t offset, uint64_t stride,
                                uint64_t table_offset, cudaStream_t stream, unsigned buf) {
        if (route_valid) resident_down = {map, offset, stride, table_offset, stream, buf};
    }
    const char *const *take_resident_down(const void *map, uint64_t offset, uint64_t stride,
                                        cudaStream_t stream, const char *const *ptrs, unsigned n) {
        const resident_down_table saved = resident_down;
        resident_down = {};
        if (saved.map != map || saved.offset != offset || saved.stride != stride ||
            saved.stream != stream || !std::equal(ptrs, ptrs + n, ptrs_host[saved.buffer]+2u*n))
            return NULL;
        stage_active = saved.buffer;
        return (const char *const *)(stage_dev[saved.buffer] + saved.table_offset);
    }
    bool can_reuse_route(const int *selected, unsigned T, unsigned NS, unsigned NE, bool pair) const {
        return !pair && route_valid && route_sel == selected &&
               route_T == T && route_NS == NS && route_NE == NE;
    }
    int acquire_route(const int *selected, uint64_t n, unsigned T, unsigned NS, unsigned NE,
                      bool pair, cudaStream_t stream, bool *reused_out) {
        const bool reused = can_reuse_route(selected, T, NS, NE, pair);
        *reused_out = reused;
        if (reused) {
            route_valid = false;
            evict_waited = false;
            return 1;
        }
        resident_down = {};
        if (!cuda_ok(cudaMemcpyAsync(route_host, selected, n * sizeof(int),
                                     cudaMemcpyDeviceToHost, stream), "Qwen selected expert IDs") ||
            !cuda_ok(cudaStreamSynchronize(stream), "Qwen selected expert IDs ready")) return 0;
        route_readbacks++; route_readback_bytes += n * sizeof(int);
        compute_recorded = false;
        evict_waited = false;
        if (pair && router_armed && router_sel == selected) {
            route_valid = true; route_sel = selected;
            route_T = T; route_NS = NS; route_NE = NE;
        } else {
            route_valid = false;
        }
        router_armed = false;
        return 1;
    }
    int wait_buffers_ready(unsigned buf, cudaStream_t copy) {
        if (ptrs_busy[buf]) {
            if (!cuda_ok(cudaEventSynchronize(ptrs_done[buf]), "Qwen decode ptrs reuse")) return 0;
            ptrs_busy[buf] = false;
        }
        if (stage_busy[buf]) {
            if (!cuda_ok(cudaStreamWaitEvent(copy, stage_consumed[buf], 0), "Qwen decode stage reuse")) return 0;
            stage_busy[buf] = false;
        }
        return 1;
    }
    int wait_evict_if_needed(cudaStream_t stream) {
        if (compute_recorded && !evict_waited && stream == expert_copy_stream && compute_done) {
            if (!cuda_ok(cudaStreamWaitEvent(stream, compute_done, 0), "Qwen decode eviction wait")) return 0;
            evict_waited = true;
        }
        return 1;
    }
    int publish_and_handoff(unsigned buf, uint64_t table_off, uint64_t n_ptrs,
                            cudaStream_t copy, cudaStream_t compute) {
        if (!cuda_ok(cudaMemcpyAsync(stage_dev[buf] + table_off, ptrs_host[buf],
                                     n_ptrs * sizeof(char *), cudaMemcpyHostToDevice, copy),
                     "Qwen expert pointer table") ||
            !cuda_ok(cudaEventRecord(ptrs_done[buf], copy), "Qwen decode ptrs copied"))
            return 0;
        ptrs_busy[buf] = true;
        return copy == compute ||
            (cuda_ok(cudaEventRecord(expert_copy_ready, copy), "Qwen decode experts ready") &&
             cuda_ok(cudaStreamWaitEvent(compute, expert_copy_ready, 0), "Qwen decode compute wait"));
    }
    int record_compute_done(cudaStream_t stream) {
        if (!cuda_ok(cudaEventRecord(stage_consumed[stage_active], stream), "Qwen decode stage consumed") ||
            !cuda_ok(cudaEventRecord(compute_done, stream), "Qwen decode compute done"))
            return 0;
        stage_busy[stage_active] = true;
        compute_recorded = true;
        return 1;
    }
    bool has_live_resources(void) const {
        return route_host || stage_dev[0] || stage_dev[1];
    }
    uint64_t host_pinned_bytes(void) const {
        return route_host_cap + ptrs_host_cap[0] + ptrs_host_cap[1];
    }
    uint64_t dev_bytes(void) const {
        return stage_dev_cap[0] + stage_dev_cap[1];
    }
    void reset(void) {
        if (compute_done) (void)cudaEventDestroy(compute_done);
        compute_done = NULL;
        compute_recorded = false; evict_waited = false;
        for (unsigned i = 0; i < 2; i++) {
            if (ptrs_done[i]) (void)cudaEventDestroy(ptrs_done[i]);
            ptrs_done[i] = NULL; ptrs_busy[i] = false;
            if (ptrs_host[i]) (void)cudaFreeHost(ptrs_host[i]);
            ptrs_host[i] = NULL; ptrs_host_cap[i] = 0;
            if (stage_consumed[i]) (void)cudaEventDestroy(stage_consumed[i]);
            stage_consumed[i] = NULL; stage_busy[i] = false;
            if (stage_dev[i]) (void)cudaFree(stage_dev[i]);
            stage_dev[i] = NULL; stage_dev_cap[i] = 0;
        }
        ptrs_next = 0; stage_active = 0;
        if (route_host) (void)cudaFreeHost(route_host);
        route_host = NULL; route_host_cap = 0;
        router_sel = route_sel = NULL;
        invalidate_route();
    }
};
static decode_async_state decode_async;

static void expert_record_ssd_read(uint64_t off, uint64_t bytes, bool is_async) {
    expert_disk_bytes += bytes;
    expert_disk_reads++;
    if (is_async) expert_async_reads++;
    const bool is_decode = expert_workload_is_decode();
    if (is_decode) decode_ssd_bytes += bytes;
    expert_layers.record_ssd(off, bytes, is_decode);
}

class expert_page_cache_reader {
    bool initialized = false;
    uint64_t page_size = 0;

public:
    void configure() {
        if (initialized) return;
        initialized = true;
#if defined(__linux__) && defined(RWF_NOWAIT) && defined(SYS_cachestat)
        const long system_page_size = sysconf(_SC_PAGESIZE);
        if (system_page_size > 0 &&
            ds4_env_flag_enabled("DS4_CUDA_QWEN4_NOWAIT_EXPERT_READS", 0))
            page_size = (uint64_t)system_page_size;
#endif
    }

    bool try_read(int fd, uint64_t file_size, void *destination,
                  uint64_t capacity, uint64_t offset, uint64_t bytes) {
#if defined(__linux__) && defined(RWF_NOWAIT) && defined(SYS_cachestat)
        if (!page_size || !destination || !bytes || !file_size || bytes > SSIZE_MAX ||
            !cuda_model_stage_read_fits(file_size, capacity, offset, bytes)) return false;
        /* NOWAIT can submit readahead on a miss. Check residency first. */
        struct cachestat_range range = {offset, bytes};
        struct cachestat state = {};
        if (syscall(SYS_cachestat, fd, &range, &state, 0) != 0) {
            if (errno != EINTR) page_size = 0;
            return false;
        }
        const uint64_t first_page = offset / page_size;
        const uint64_t last_page = (offset + bytes - 1) / page_size;
        if (state.nr_cache < last_page - first_page + 1) return false;
        const struct iovec iov = {destination, (size_t)bytes};
        const ssize_t n = preadv2(fd, &iov, 1, (off_t)offset, RWF_NOWAIT);
        if (n == (ssize_t)bytes) return true;
        if (n < 0 && (errno == EOPNOTSUPP || errno == ENOSYS || errno == EINVAL))
            page_size = 0;
#else
        (void)fd; (void)file_size; (void)destination;
        (void)capacity; (void)offset; (void)bytes;
#endif
        return false;
    }
};

static expert_read_result expert_read_range(int fd, int &direct_fd, uint64_t align,
                                             uint64_t file_size, expert_page_cache_reader &cache,
                                             void *destination, uint64_t capacity,
                                             uint64_t offset, uint64_t bytes) {
    /* Buffered reads already use the page cache; only O_DIRECT bypasses it. */
    if (direct_fd >= 0 && cache.try_read(fd, file_size, destination, capacity, offset, bytes))
        return {static_cast<const char *>(destination), 0, true};
    /* A partial cached read stays unpublished until the fallback overwrites it. */
    expert_read_result result;
    errno = 0;
    if (!cuda_model_stage_read_from(fd, &direct_fd, align, file_size, destination,
                                   capacity, offset, bytes, &result.payload))
        result.error = errno ? errno : EIO;
    return result;
}

class expert_read_worker {
    int fd = -1;
    int direct_fd = -1;
    uint64_t align = 0;
    uint64_t file_size = 0;
    expert_page_cache_reader cache;

public:
    bool open(const expert_page_cache_reader &policy) {
        fd = dup(g_model_fd);
        if (fd < 0) return false;
        direct_fd = g_model_direct_fd >= 0 ? dup(g_model_direct_fd) : -1;
        align = g_model_direct_align;
        file_size = g_model_file_size;
        cache = policy;
        return true;
    }

    expert_read_result read(const expert_read_request &request) {
        return expert_read_range(fd, direct_fd, align, file_size, cache, request.destination,
                                 request.capacity, request.offset, request.bytes);
    }

    void close() {
        if (fd >= 0) ::close(fd);
        if (direct_fd >= 0) ::close(direct_fd);
        fd = direct_fd = -1;
    }
};

static expert_read_worker expert_read_files[DS4_READ_QUEUE_WORKERS];
static expert_page_cache_reader expert_sync_cache;

static void expert_record_read(uint64_t offset, uint64_t bytes, bool page_cache_hit, bool is_async) {
    if (!page_cache_hit) {
        expert_record_ssd_read(offset, bytes, is_async);
        return;
    }
    if (is_async) expert_async_reads++;
    expert_page_cache_reads++;
    expert_page_cache_bytes += bytes;
}

static void expert_read_run(void *, unsigned worker, void *payload) {
    auto *r = (expert_read_request *)payload;
    const double start = cuda_wall_sec();
    r->result = expert_read_files[worker].read(*r);
    r->elapsed = cuda_wall_sec() - start;
}

static int expert_read_sync(void *destination, uint64_t capacity, uint64_t offset, uint64_t bytes,
                            const char **payload) {
    expert_sync_cache.configure();
    const expert_read_result result = expert_read_range(g_model_fd, g_model_direct_fd,
        g_model_direct_align, g_model_file_size, expert_sync_cache, destination, capacity, offset, bytes);
    *payload = result.payload;
    if (result.error) {
        errno = result.error;
        return 0;
    }
    expert_record_read(offset, bytes, result.page_cache_hit, false);
    return 1;
}

static int expert_read_publish(expert_read_request *r) {
    const double start = cuda_wall_sec();
    ds4_read_queue_wait(&expert_reads, &r->task);
    expert_read_wait_seconds += cuda_wall_sec() - start;
    expert_read_seconds += r->elapsed;
    r->active = false; expert_read_active--;
    if (r->result.error) {
        if (!r->uses_stage) {
            ram_slot_by_offset.erase(r->offset);
            decode_rank_changed(true, r->slot);
        }
        fprintf(stderr, "ds4: Qwen async expert read failed offset=%llu: %s\n",
                (unsigned long long)r->offset, strerror(r->result.error));
        return 0;
    }
    if (!r->uses_stage) ram_slots[r->slot].device_ptr = (char *)r->result.payload;
    expert_record_read(r->offset, r->bytes, r->result.page_cache_hit, true);
    return 1;
}

static int expert_reads_finish(void) {
    int ok = 1;
    for (auto &r : expert_read_requests)
        if (r.active && !expert_read_publish(&r) && !r.speculative) ok = 0;
    expert_read_offsets.clear(); expert_read_sizes.clear(); expert_read_cursor = 0;
    return ok;
}

static void expert_reads_reset(void) {
    if (ds4_read_queue_workers(&expert_reads)) {
        (void)expert_reads_finish();
        const unsigned workers = ds4_read_queue_workers(&expert_reads);
        ds4_read_queue_stop(&expert_reads);
        for (unsigned i = 0; i < workers; i++) expert_read_files[i].close();
    }
    ssd_stage_ring.reset();
    expert_sync_cache = {};
}

static int expert_reads_start(void) {
    if (ds4_read_queue_workers(&expert_reads)) return 1;
    if (g_model_fd < 0 || ds4_env_flag_enabled("DS4_CUDA_QWEN4_SYNC_READS", 0)) return 0;
    unsigned workers = 4;
    const char *env = getenv("DS4_CUDA_QWEN4_IO_WORKERS");
    if (env && *env) {
        char *end = NULL; const unsigned long n = strtoul(env, &end, 10);
        if (end != env && !*end && n >= 1 && n <= DS4_READ_QUEUE_WORKERS) workers = (unsigned)n;
    }
    expert_sync_cache.configure();
    for (unsigned i = 0; i < workers; i++) {
        if (!expert_read_files[i].open(expert_sync_cache)) {
            for (unsigned j = 0; j < i; j++) expert_read_files[j].close();
            return 0;
        }
    }
    if (ds4_read_queue_start(&expert_reads, workers, expert_read_run, NULL)) {
        expert_read_workers = workers; return 1;
    }
    for (unsigned i = 0; i < workers; i++) expert_read_files[i].close();
    return 0; /* thread/descriptor pressure preserves the synchronous path */
}


/* Ranking is immutable during one projection: observe and pin all current
 * hits precede admission. New/reused slots are pinned and cannot be victims.
 * Build once instead of rescanning tens of thousands of slots per miss. */
static size_t expert_gpu_victim(uint64_t bytes) {
    const double start = cuda_wall_sec();
    if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_LINEAR_VICTIMS", 0)) {
        const size_t i = ds4_qwen4_expert_victim(expert_slots.data(), expert_slots.size(), bytes, expert_epoch);
        victim_cpu_seconds += cuda_wall_sec() - start;
        return i;
    }
    if (decode_rank_active) {
        const size_t i = decode_rank_victim(false, bytes);
        if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CHECK_VICTIMS", 0) &&
            i != ds4_qwen4_expert_victim(expert_slots.data(), expert_slots.size(), bytes, expert_epoch)) {
            fprintf(stderr, "ds4: Qwen persistent GPU rank differs from linear oracle\n"); abort();
        }
        victim_cpu_seconds += cuda_wall_sec() - start;
        return i;
    }
    auto worse = [](const gpu_victim_entry &a, const gpu_victim_entry &b) {
        if (a.frequency != b.frequency) return a.frequency > b.frequency;
        if (a.last_used != b.last_used) return a.last_used > b.last_used;
        return a.index > b.index;
    };
    auto &heap = gpu_victim_heaps[bytes]; auto &victims = heap.entries;
    if (heap.epoch != expert_epoch) {
        victims.clear();
        for (size_t i = 0; i < expert_slots.size(); i++)
            if (expert_slots[i].capacity >= bytes && expert_slots[i].pinned_epoch != expert_epoch && !expert_slots[i].permanent)
                victims.push_back({i, expert_slots[i].frequency, expert_slots[i].last_used});
        std::make_heap(victims.begin(), victims.end(), worse);
        heap.epoch = expert_epoch;
    }
    /* Keys are immutable snapshots. Admission can pin/change an entry also
     * present in another size's heap without corrupting that heap's order. */
    while (!victims.empty() && (expert_slots[victims.front().index].pinned_epoch == expert_epoch ||
                               expert_slots[victims.front().index].permanent)) {
        std::pop_heap(victims.begin(), victims.end(), worse); victims.pop_back();
    }
    const size_t i = victims.empty() ? SIZE_MAX : victims.front().index;
    if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CHECK_VICTIMS", 0)) {
        const size_t expected = ds4_qwen4_expert_victim(expert_slots.data(), expert_slots.size(), bytes, expert_epoch);
        if (i != expected) {
            fprintf(stderr, "ds4: Qwen size-specific victim differs from linear oracle (%zu != %zu)\n", i, expected);
            abort();
        }
    }
    victim_cpu_seconds += cuda_wall_sec() - start;
    return i; /* a low-frequency admission may reject it without consuming it */
}

static size_t expert_ram_victim(uint64_t capacity) {
    const double start = cuda_wall_sec();
    if (decode_rank_active && !ds4_env_flag_enabled("DS4_CUDA_QWEN4_LINEAR_VICTIMS", 0)) {
        const size_t i = decode_rank_victim(true, capacity);
        if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CHECK_VICTIMS", 0)) {
            size_t expected = SIZE_MAX;
            for (unsigned pass = 0; pass < 2 && expected == SIZE_MAX; ++pass)
                for (size_t j = 0; j < ram_slots.size(); ++j) {
                    const auto &s = ram_slots[j];
                    if (s.capacity < capacity || s.pinned_epoch == expert_epoch ||
                        (!pass && !expert_slot_by_offset.count(s.offset))) continue;
                    if (expected == SIZE_MAX || ds4_qwen4_expert_rank_before(ram_slots.data(), j, expected)) expected = j;
                }
            if (i != expected) { fprintf(stderr, "ds4: Qwen persistent RAM rank differs from linear oracle\n"); abort(); }
        }
        victim_cpu_seconds += cuda_wall_sec() - start;
        return i;
    }
    if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_LINEAR_VICTIMS", 0)) {
        size_t index = SIZE_MAX;
        for (unsigned pass = 0; pass < 2 && index == SIZE_MAX; pass++)
            for (size_t i = 0; i < ram_slots.size(); i++) {
                const auto &s = ram_slots[i];
                if (s.capacity < capacity || s.pinned_epoch == expert_epoch ||
                    (!pass && !expert_slot_by_offset.count(s.offset))) continue;
                if (index == SIZE_MAX || ds4_qwen4_expert_rank_before(ram_slots.data(), i, index)) index = i;
            }
        victim_cpu_seconds += cuda_wall_sec() - start;
        return index;
    }
    auto worse = [](const gpu_victim_entry &a, const gpu_victim_entry &b) {
        if (a.frequency != b.frequency) return a.frequency > b.frequency;
        if (a.last_used != b.last_used) return a.last_used > b.last_used;
        return a.index > b.index;
    };
    auto &heap = ram_victim_heaps[capacity];
    if (heap.epoch != expert_epoch) {
        heap.gpu.clear(); heap.other.clear();
        for (size_t i = 0; i < ram_slots.size(); i++) {
            const auto &s = ram_slots[i];
            if (s.capacity < capacity || s.pinned_epoch == expert_epoch) continue;
            auto &v = expert_slot_by_offset.count(s.offset) ? heap.gpu : heap.other;
            v.push_back({i, s.frequency, s.last_used});
        }
        std::make_heap(heap.gpu.begin(), heap.gpu.end(), worse);
        std::make_heap(heap.other.begin(), heap.other.end(), worse);
        heap.epoch = expert_epoch;
    }
    /* Demoting a GPU victim can change its RAM preference during a projection.
     * Reclassify lazily before selecting; the frequency/recency order remains. */
    for (unsigned pass = 0; pass < 2; pass++) {
        auto &v = pass ? heap.other : heap.gpu;
        while (!v.empty()) {
            const gpu_victim_entry entry = v.front(); const size_t i = entry.index;
            std::pop_heap(v.begin(), v.end(), worse); v.pop_back();
            const auto &s = ram_slots[i];
            if (s.pinned_epoch == expert_epoch) continue;
            if (!pass && !expert_slot_by_offset.count(s.offset)) {
                heap.other.push_back(entry);
                std::push_heap(heap.other.begin(), heap.other.end(), worse);
                continue;
            }
            if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_CHECK_VICTIMS", 0)) {
                size_t expected = SIZE_MAX;
                for (unsigned tier = 0; tier < 2 && expected == SIZE_MAX; tier++)
                    for (size_t j = 0; j < ram_slots.size(); j++) {
                        const auto &candidate = ram_slots[j];
                        if (candidate.capacity < capacity || candidate.pinned_epoch == expert_epoch ||
                            (!tier && !expert_slot_by_offset.count(candidate.offset))) continue;
                        if (expected == SIZE_MAX || ds4_qwen4_expert_rank_before(ram_slots.data(), j, expected)) expected = j;
                    }
                if (i != expected) { fprintf(stderr, "ds4: Qwen RAM victim differs from linear oracle (%zu != %zu)\n", i, expected); abort(); }
            }
            victim_cpu_seconds += cuda_wall_sec() - start;
            return i;
        }
    }
    victim_cpu_seconds += cuda_wall_sec() - start;
    return SIZE_MAX;
}


static void route_reset(void) {
    route_selected = route_lists = route_counts = NULL;
    route_ready = false;
}

static void route_invalidate(const void *ptr, uint64_t bytes) {
    const uintptr_t first = (uintptr_t)ptr;
    const uintptr_t selected = (uintptr_t)route_selected;
    const uintptr_t lists = (uintptr_t)route_lists, counts = (uintptr_t)route_counts;
    if ((selected >= first && selected - first < bytes) ||
        (lists >= first && lists - first < bytes) || (counts >= first && counts - first < bytes)) {
        route_reset();
    }
}

static uint64_t expert_group_pointer_offset(uint64_t count_bytes) {
    return (count_bytes + alignof(const char *) - 1u) & ~(uint64_t)(alignof(const char *) - 1u);
}

struct expert_group_metadata {
    int *counts;
    const char **pointers;
};

static expert_group_metadata expert_group_clear_metadata(unsigned NE, unsigned groups,
                                                          unsigned projections) {
    const uint64_t count_bytes = (uint64_t)NE * groups * sizeof(int);
    auto *counts = reinterpret_cast<int *>(expert_group_host);
    auto *pointers = reinterpret_cast<const char **>(
        expert_group_host + expert_group_pointer_offset(count_bytes));
    memset(counts, 0, count_bytes);
    memset(pointers, 0, (uint64_t)NE * projections * sizeof(char *));
    return {counts, pointers};
}

/* Metadata lives beyond an async launch. The next route readback drains all
 * preceding groups before this storage or a cache victim can be reused. */
static int expert_group_ensure(unsigned NE, unsigned groups, unsigned projections = 2) {
    const uint64_t count_bytes = (uint64_t)NE * groups * sizeof(int);
    const uint64_t bytes = expert_group_pointer_offset(count_bytes) + (uint64_t)NE * projections * sizeof(char *);
    if (!expert_copy_stream && !cuda_ok(cudaStreamCreateWithFlags(&expert_copy_stream,
                     cudaStreamNonBlocking), "Qwen expert copy stream")) return 0;
    if (!expert_copy_ready && !cuda_ok(cudaEventCreateWithFlags(&expert_copy_ready,
                     cudaEventDisableTiming), "Qwen expert copy ready event")) return 0;
    for (unsigned i = 0; i < 2; i++)
        if (!expert_group_consumed[i] && !cuda_ok(cudaEventCreateWithFlags(&expert_group_consumed[i],
                     cudaEventDisableTiming), "Qwen group consumed event")) return 0;
    if (bytes <= expert_group_capacity && count_bytes <= expert_group_counts_capacity) return 1;
    if (!cuda_ok(cudaDeviceSynchronize(), "Qwen group buffer resize")) return 0;
    if (expert_group_host) (void)cudaFreeHost(expert_group_host);
    if (expert_group_counts) (void)cudaFree(expert_group_counts);
    expert_group_host = NULL; expert_group_counts = NULL;
    expert_group_capacity = expert_group_counts_capacity = 0;
    if (!cuda_ok(cudaMallocHost((void **)&expert_group_host, bytes), "Qwen group host metadata") ||
        !cuda_ok(cudaMalloc((void **)&expert_group_counts, count_bytes), "Qwen group device counts")) return 0;
    expert_group_capacity = bytes; expert_group_counts_capacity = count_bytes;
    return 1;
}


static int route_read(const int *selected, unsigned T, unsigned NS, unsigned NE,
                      cudaStream_t stream) {
    const uint64_t n = (uint64_t)T * NS, bytes = (n + NE) * sizeof(int);
    if (bytes > route_host_capacity) {
        if (!cuda_ok(cudaStreamSynchronize(stream), "Qwen routing buffer resize")) return 0;
        if (route_host) { (void)cudaFreeHost(route_host); route_host = NULL; route_host_capacity = 0; }
        if (!cuda_ok(cudaMallocHost((void **)&route_host, bytes), "Qwen routing host buffer")) return 0;
        route_host_capacity = bytes;
    }
    if (!cuda_ok(cudaMemcpyAsync(route_host, selected, n * sizeof(int),
                      cudaMemcpyDeviceToHost, stream), "Qwen compact routing") ||
        !cuda_ok(cudaStreamSynchronize(stream), "Qwen compact routing ready")) return 0;
    int *uses = route_host + n;
    memset(uses, 0, NE * sizeof(int));
    for (uint64_t i = 0; i < n; i++) if (route_host[i] >= 0 && (unsigned)route_host[i] < NE) uses[route_host[i]]++;
    route_readback_bytes += n * sizeof(int); route_readbacks++;
    return 1;
}

struct expert_usage_window {
    unsigned experts, selected, cursor, rows;
    uint64_t bytes;
    std::vector<int> history;
    std::vector<unsigned> counts;
};
static std::unordered_map<uint64_t, expert_usage_window> expert_windows;
static std::unordered_map<uint64_t, bool> expert_upload_observed;
static uint64_t reuse_h2d[DS4_QWEN4_WORKLOAD_COUNT], reuse_reload[DS4_QWEN4_WORKLOAD_COUNT];
static bool reuse_measure_h2d;


static void expert_cache_reset(void) {
    /* Host staging jobs and DMA descriptors still refer to cache sources and
     * copy streams. Drain them before either owner can be released. */
    ring_ahead_reset();
    transfer_reset();
    hybrid_reset();
    profile_reset();
    kv_total_hits = kv_total_misses = kv_total_uploaded = 0;
    if (!expert_upload_observed.empty()) {
        fprintf(stderr, "ds4: Qwen reuse traffic prefill=%llu/%llu decode=%llu/%llu mtp=%llu/%llu\n",
            (unsigned long long)reuse_h2d[DS4_QWEN4_WORKLOAD_PREFILL],
            (unsigned long long)reuse_reload[DS4_QWEN4_WORKLOAD_PREFILL],
            (unsigned long long)reuse_h2d[DS4_QWEN4_WORKLOAD_DECODE],
            (unsigned long long)reuse_reload[DS4_QWEN4_WORKLOAD_DECODE],
            (unsigned long long)reuse_h2d[DS4_QWEN4_WORKLOAD_MTP],
            (unsigned long long)reuse_reload[DS4_QWEN4_WORKLOAD_MTP]);
    }
    expert_upload_observed.clear();
    memset(reuse_h2d, 0, sizeof(reuse_h2d));
    memset(reuse_reload, 0, sizeof(reuse_reload));
    reuse_measure_h2d = ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE_STATS", 0);
    expert_reads_reset();
    if (!ram_slots.empty() || route_host || expert_copy_stream || decode_async.has_live_resources())
        (void)cudaDeviceSynchronize();
    if (expert_copy_ready) (void)cudaEventDestroy(expert_copy_ready);
    ram_fences.reset();
    decode_async.reset();
    for (unsigned i = 0; i < 2; i++) {
        if (expert_group_consumed[i]) (void)cudaEventDestroy(expert_group_consumed[i]);
        expert_group_consumed[i] = NULL;
    }
    if (expert_copy_stream) (void)cudaStreamDestroy(expert_copy_stream);
    if (expert_group_host) (void)cudaFreeHost(expert_group_host);
    if (expert_group_counts) (void)cudaFree(expert_group_counts);
    expert_copy_stream = NULL; expert_copy_ready = NULL;
    expert_group_host = NULL; expert_group_counts = NULL;
    expert_group_capacity = expert_group_counts_capacity = 0;
    if (route_host) (void)cudaFreeHost(route_host);
    route_host = NULL; route_host_capacity = 0;
    route_reset();
    const bool has_cache_activity = route_readbacks || expert_hits || expert_misses ||
        expert_async_reads || expert_copy_groups || expert_ring_groups;
    if (has_cache_activity && ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0)) {
        if (decode_resident_tables)
            fprintf(stderr, "ds4: Qwen decode resident pointer tables=%llu reused_down=%llu\n",
                    (unsigned long long)decode_resident_tables,
                    (unsigned long long)decode_reused_down_tables);
        fprintf(stderr, "ds4: Qwen routing readbacks=%llu bytes=%llu copy_groups=%llu ring_groups=%llu expert_read_ms=%.3f expert_h2d_ms=%.3f gpu_wait_ms=%.3f victim_select_ms=%.3f\n",
                (unsigned long long)route_readbacks, (unsigned long long)route_readback_bytes,
                (unsigned long long)expert_copy_groups, (unsigned long long)expert_ring_groups,
                expert_read_seconds * 1000.0, expert_h2d_seconds * 1000.0,
                expert_gpu_wait_seconds * 1000.0, victim_cpu_seconds * 1000.0);
        fprintf(stderr, "ds4: Qwen async reads=%llu host_wait_ms=%.3f workers=%u\n",
                (unsigned long long)expert_async_reads, expert_read_wait_seconds * 1000.0, expert_read_workers);
        if (expert_page_cache_reads) {
            fprintf(stderr, "ds4: Qwen page cache reads=%llu bytes=%llu\n",
                    (unsigned long long)expert_page_cache_reads, (unsigned long long)expert_page_cache_bytes);
        }
        expert_layers.log_summary(decode_h2d_bytes, decode_ssd_bytes);
    }
    expert_async_reads = 0; expert_read_wait_seconds = 0; expert_read_workers = 0;
    expert_page_cache_reads = expert_page_cache_bytes = 0;
    route_readbacks = route_readback_bytes = expert_copy_groups = expert_ring_groups = 0;
    decode_resident_tables = 0;
    decode_reused_down_tables = 0;
    expert_read_seconds = expert_h2d_seconds = expert_gpu_wait_seconds = victim_cpu_seconds = 0;
    decode_expert_hits = decode_expert_misses = decode_h2d_bytes = decode_ssd_bytes = 0;
    gpu_victim_heaps.clear(); ram_victim_heaps.clear();
    decode_rank_reset();
    stable_reset();
    if (expert_trace) fclose(expert_trace);
    expert_trace = NULL; expert_trace_opened = false;
    if (!ram_slots.empty() && (ds4_env_flag_enabled("DS4_CUDA_QWEN4_EXPERT_CACHE_VERBOSE", 0) || ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0)))
        fprintf(stderr, "ds4: Qwen RAM cache slots=%zu reserved=%llu allocated=%llu hits=%llu misses=%llu evictions=%llu disk_bytes=%llu demotions=%llu h2d_bytes=%llu direct_io=%d\n",
            ram_slots.size(), (unsigned long long)ram_reserved, (unsigned long long)ram_allocated, (unsigned long long)ram_hits,
            (unsigned long long)ram_misses, (unsigned long long)ram_evictions,
            (unsigned long long)expert_disk_bytes, (unsigned long long)expert_demotions, (unsigned long long)expert_h2d_bytes, g_model_direct_fd >= 0);
    for (size_t i = 0; i < ram_slabs.size(); i++) {
        if (ram_slab_pinned[i]) (void)cudaFreeHost(ram_slabs[i]);
        else free(ram_slabs[i]);
    }
    ram_slab_pinned.clear(); ram_pageable = false;
    ram_slabs.clear(); ram_allocated = ram_slab_used = ram_slab_capacity = ram_budget = 0;
    ram_budget_set = false;
    ram_slots.clear(); ram_raw.clear(); ram_bytes.clear();
    ram_slot_by_offset.clear();
    ram_reserved = ram_hits = ram_misses = ram_evictions = expert_disk_bytes = expert_disk_reads = expert_demotions = expert_h2d_bytes = 0;
    if (!expert_slots.empty() && (ds4_env_flag_enabled("DS4_CUDA_QWEN4_EXPERT_CACHE_VERBOSE", 0) || ds4_env_flag_enabled("DS4_CUDA_QWEN4_CACHE_STATS", 0)))
        fprintf(stderr, "ds4: Qwen expert cache slots=%zu reserved=%llu hits=%llu misses=%llu evictions=%llu\n",
                expert_slots.size(), (unsigned long long)expert_reserved,
                (unsigned long long)expert_hits, (unsigned long long)expert_misses,
                (unsigned long long)expert_evictions);
    expert_slots.clear(); expert_slot_by_offset.clear(); expert_frequency.clear();
    expert_windows.clear(); expert_decays.clear();
    expert_layers.reset();
    expert_restored_payload.clear();
    expert_epoch = expert_reserved = expert_hits = expert_misses = expert_evictions = dense_reserved = 0;
    dense_required = 4ull * 1073741824ull;
    expert_min_bytes = expert_max_bytes = 0;
    cache_ctx = cache_prefill = 0;
    cache_budget_logged = false;
}

static bool expert_cache_enabled(const void *map) {
    return (tiered_cache(map) || ds4_env_flag_enabled("DS4_CUDA_QWEN4_EXPERT_CACHE", 0)) &&
           map == g_model_host_base && (g_model_registered || tiered_cache(map)) && g_n_gpus <= 1 &&
           cuda_model_cache_limit_bytes() != UINT64_MAX;
}

#include "ds4_qwen4_promote.cuh"

/* A caller which reads the experts of one layer only waits for that layer. */
static void expert_cache_next_epoch(unsigned layer = PROMOTION_ALL_LAYERS) {
    promotion_wait(layer);
    expert_restored_payload.clear();
    if (++expert_epoch == 0) {
        expert_epoch = 1;
        decode_rank_reset();
        for (auto &entry : gpu_victim_heaps) entry.second.epoch = UINT64_MAX;
        for (auto &entry : ram_victim_heaps) entry.second.epoch = UINT64_MAX;
        for (auto &slot : expert_slots) slot.last_used = slot.pinned_epoch = 0;
        for (auto &slot : ram_slots) slot.last_used = slot.pinned_epoch = 0;
    }
    decode_rank_next_epoch();
    /* Keep any in-flight async SSD worker target RAM slots pinned across epoch advance. */
    if (expert_read_active) {
        for (const auto &r : expert_read_requests) {
            if (r.active && !r.uses_stage && r.slot < ram_slots.size()) {
                const bool newly_pinned = ram_slots[r.slot].pinned_epoch != expert_epoch;
                ram_slots[r.slot].pinned_epoch = expert_epoch;
                decode_rank_changed(true, r.slot, newly_pinned);
            }
        }
    }
}

static const char *expert_cache_touch(uint64_t off) {
    const uint64_t frequency = expert_frequency[off];
    auto ram = ram_slot_by_offset.find(off);
    if (ram != ram_slot_by_offset.end()) {
        auto &slot = ram_slots[ram->second];
        const bool newly_pinned = slot.pinned_epoch != expert_epoch;
        slot.frequency = frequency; slot.last_used = slot.pinned_epoch = expert_epoch;
        decode_rank_changed(true, ram->second, newly_pinned);
    }
    auto hit = expert_slot_by_offset.find(off);
    if (hit != expert_slot_by_offset.end()) {
        auto &slot = expert_slots[hit->second];
        const bool newly_pinned = slot.pinned_epoch != expert_epoch;
        slot.frequency = frequency; slot.last_used = slot.pinned_epoch = expert_epoch;
        decode_rank_changed(false, hit->second, newly_pinned);
        return slot.device_ptr;
    }
    return NULL;
}

static void expert_cache_observe(uint64_t base, uint64_t bytes, unsigned NE,
        unsigned T, unsigned NS, const int *ids) {
    stable_observe(base, NE, T, NS, ids);
    if (!expert_trace_opened) {
        expert_trace_opened = true;
        const char *path = getenv("DS4_CUDA_QWEN4_EXPERT_TRACE");
        if (path && *path) expert_trace = fopen(path, "w");
    }
    if (expert_trace) for (unsigned t = 0; t < T; t++) {
        fprintf(expert_trace, "%llu,%llu,%u,%u,%u", (unsigned long long)base,
                (unsigned long long)bytes, NE, NS, T);
        for (unsigned k = 0; k < NS; k++) fprintf(expert_trace, ",%d", ids[(uint64_t)t * NS + k]);
        fputc('\n', expert_trace);
    }
    auto &window = expert_windows[base];
    if (window.experts != NE || window.selected != NS || T >= 128) {
        window = {NE, NS, 0, 0, bytes, std::vector<int>(128u * NS, -1), std::vector<unsigned>(3u * NE, 0)};
    }
    const unsigned skip = T > 128 ? T - 128 : 0;
    ds4_qwen4_expert_observe(window.history.data(), window.counts.data(), NE, NS,
                            &window.cursor, &window.rows, T - skip, ids + (uint64_t)skip * NS);
    /* Measured pressure workloads favor recent LFU over 128 rows or exponential
     * temporal decay. Both adapt on every route; shorter and change-detected
     * windows remain diagnostic comparisons. */
    unsigned width = 128;
    const char *fixed = getenv("DS4_CUDA_QWEN4_EXPERT_WINDOW");
    if (fixed && !strcmp(fixed, "adaptive"))
        width = ds4_qwen4_expert_window(window.counts.data(), window.counts.data() + NE,
                                       NE, window.rows, NS);
    else if (fixed && (atoi(fixed) == 32 || atoi(fixed) == 64 || atoi(fixed) == 128)) width = (unsigned)atoi(fixed);
    const unsigned index = width == 32 ? 0 : width == 64 ? 1 : 2;
    const unsigned divisor = std::min(width, window.rows);
    const expert_eviction_policy policy = expert_eviction_policy_current();
    const bool lru = policy == EXPERT_POLICY_LRU;
    const bool decay = policy == EXPERT_POLICY_DECAY;
    expert_decay_window *dw = NULL;
    bool partial_decay = false;
    if (decay) {
        const double hl = expert_decay_halflife();
        dw = &expert_decays[base];
        if (dw->experts != NE) {
            dw->experts = NE; dw->step = 0; dw->total_weight = 0.0; dw->scores.assign(NE, 0.0);
        }
        ds4_qwen4_expert_decay_observe(dw->scores.data(), &dw->total_weight, NE, NS, T, ids, hl);
        const unsigned stride = std::max<unsigned>(1u, std::min<unsigned>(16u, (unsigned)(hl / 8.0)));
        if (T == 1 && (dw->step % stride) != 0) partial_decay = true;
        dw->step += T;
    }
    auto sync_expert = [&](unsigned e) {
        const uint64_t off = base + (uint64_t)e * bytes;
        const uint64_t raw_freq = lru ? 0 :
            decay ? ds4_qwen4_expert_decay_frequency(dw->scores[e], dw->total_weight) :
                    ((uint64_t)window.counts[index * NE + e] << 20) / divisor;
        const uint64_t frequency = lru ? 0 : profile_frequency(off, raw_freq, window.rows);
        expert_frequency[off] = frequency;
        auto hit = expert_slot_by_offset.find(off);
        if (hit != expert_slot_by_offset.end() && expert_slots[hit->second].frequency != frequency) {
            expert_slots[hit->second].frequency = frequency;
            decode_rank_changed(false, hit->second);
        }
        auto ram = ram_slot_by_offset.find(off);
        if (ram != ram_slot_by_offset.end() && ram_slots[ram->second].frequency != frequency) {
            ram_slots[ram->second].frequency = frequency;
            decode_rank_changed(true, ram->second);
        }
    };
    if (partial_decay) {
        for (unsigned k = 0; k < NS; k++) {
            const int id = ids[k];
            if (id >= 0 && (unsigned)id < NE) sync_expert((unsigned)id);
        }
    } else {
        for (unsigned e = 0; e < NE; e++) sync_expert(e);
    }
}

/* Initialize RAM cache budget and pageability once per placement plan.
 * Callers query expert_ram_is_pageable() before opening a transfer batch so
 * begin/end never observe a mid-loop transition from false to true. */
static void expert_ram_ensure_configured(void) {
    if (ram_budget_set) return;
    const bool fallback_pageable = g_qwen4_tiered_cache &&
        (ds4_env_flag_enabled("DS4_CUDA_QWEN4_HYBRID_MOE", 0) ||
         ds4_env_flag_enabled("DS4_CUDA_QWEN4_KV_STREAMING", 0));
    const bool default_pageable = g_qwen4_memory_plan.resolve_default_pageable(fallback_pageable);
    ram_pageable = g_qwen4_tiered_cache &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_RAM_PAGEABLE", default_pageable);
    ram_budget = 16ull * 1073741824ull; /* fallback when host memory is unknown */
    uint64_t available = 0;
    (void)ds4_linux_nonmovable_memory(&available);
    if (g_qwen4_memory_plan.has_ram_budget()) {
        ram_budget = g_qwen4_memory_plan.ram_budget();
    } else {
        /* A fixed 16 GiB ceiling thrashes on Flash even when host RAM is free.
         * Allocate slabs lazily within the available-memory reserve, so smaller
         * hosts remain bounded without stranding RAM on larger machines. */
        if (available)
            ram_budget = ds4_qwen4_ram_auto_budget(available > kv_host_reserved ? available - kv_host_reserved : 0, UINT64_MAX);
        const char *env = getenv("DS4_CUDA_QWEN4_RAM_CACHE_MB");
        if (env && *env && strcmp(env, "auto")) {
            char *end = NULL; const uint64_t mb = strtoull(env, &end, 10);
            if (end != env && !*end && *env != '-' && mb <= UINT64_MAX / 1048576ull)
                ram_budget = mb * 1048576ull;
            else fprintf(stderr, "ds4: invalid DS4_CUDA_QWEN4_RAM_CACHE_MB; using auto budget\n");
        }
    }
    ram_budget_set = true;
    fprintf(stderr, "ds4: Qwen %s RAM budget %.2f GiB (available %.2f GiB; 64 MiB slabs)\n",
            ram_pageable ? "pageable" : "pinned", (double)ram_budget / 1073741824.0, (double)available / 1073741824.0);
}

static bool expert_ram_is_pageable(void) {
    expert_ram_ensure_configured();
    return ram_pageable;
}

static uint64_t expert_ram_slot_capacity(uint64_t bytes) {
    const uint64_t align = std::max<uint64_t>(g_model_direct_align, 1);
    return bytes + 3 * align;
}

static bool expert_ram_can_admit(uint64_t bytes, uint64_t frequency) {
    const uint64_t align = std::max<uint64_t>(g_model_direct_align, 1);
    const uint64_t capacity = expert_ram_slot_capacity(bytes);
    const uint64_t allocation = (capacity + align - 1u) / align * align;
    if (allocation <= ram_slab_capacity - ram_slab_used) return true;
    if (ram_allocated <= ram_budget && allocation <= ram_budget - ram_allocated) return true;
    for (const auto &s : ram_slots) {
        if (s.capacity < capacity || s.pinned_epoch == expert_epoch) continue;
        if (expert_slot_by_offset.count(s.offset) || s.frequency < frequency) return true;
    }
    return false;
}

/* RAM contains unchanged quantized bytes. GPU copies are cheap RAM victims:
 * prefer retaining the middle tier for experts currently absent from VRAM. */
static size_t expert_ram_slot(uint64_t off, uint64_t bytes, bool allow_victim = true) {
    auto hit = ram_slot_by_offset.find(off);
    if (hit != ram_slot_by_offset.end()) return hit->second;
    if (!promotion_settle_all()) return SIZE_MAX;
    const uint64_t align = std::max<uint64_t>(g_model_direct_align, 1);
    const uint64_t capacity = expert_ram_slot_capacity(bytes);
    expert_ram_ensure_configured();
    void *raw = NULL;
    size_t index = SIZE_MAX;
    /* cudaMallocHost can synchronize the device. Amortize it over many slots;
     * charge whole slabs, including padding and the unused tail, to the budget. */
    const uint64_t allocation = (capacity + align - 1u) / align * align;
    if (allocation <= ram_slab_capacity - ram_slab_used) {
        raw = (char *)ram_slabs.back() + ram_slab_used;
        ram_slab_used += allocation;
    } else if (ram_allocated <= ram_budget && allocation <= ram_budget - ram_allocated) {
        const uint64_t slab = std::min<uint64_t>(std::max<uint64_t>(allocation, 64ull * 1048576ull), ram_budget - ram_allocated);
        void *storage = NULL;
        const bool allocated = ram_pageable ? (storage = malloc(slab)) != NULL : cudaMallocHost(&storage, slab) == cudaSuccess;
        if (allocated) {
            ram_slabs.push_back(storage); ram_allocated += slab;
            ram_slab_pinned.push_back(!ram_pageable);
            ram_slab_capacity = slab; ram_slab_used = allocation; raw = storage;
        } else if (!ram_pageable) (void)cudaGetLastError();
    }
    if (raw) {
        index = ram_slots.size();
        ram_slots.push_back({off, capacity, expert_frequency[off], expert_epoch, expert_epoch, NULL, 0});
        ram_raw.push_back(raw); ram_bytes.push_back(bytes);
        ram_fences.on_slot_added();
        ram_reserved += capacity;
    } else {
        if (!allow_victim) return SIZE_MAX;
        index = expert_ram_victim(capacity);
        if (index == SIZE_MAX) return index;
        if (!ram_fences.sync_host(index)) return SIZE_MAX;
        ram_slot_by_offset.erase(ram_slots[index].offset); ram_evictions++;
        ram_slots[index].offset = off; ram_bytes[index] = bytes;
    }
    auto &slot = ram_slots[index];
    slot.frequency = expert_frequency[off]; slot.last_used = slot.pinned_epoch = expert_epoch;
    slot.device_ptr = (char *)cuda_align_ptr(ram_raw[index], align);
    ram_slot_by_offset[off] = index;
    decode_rank_changed(true, index, true);
    return index;
}

static bool expert_vram_has_free_room(uint64_t bytes) {
    const uint64_t limit = cuda_model_cache_limit_bytes();
    const uint64_t budget = expert_vram_budget_bytes(false);
    return bytes <= budget && expert_reserved <= budget - bytes &&
           g_model_range_bytes <= limit && bytes <= limit - g_model_range_bytes;
}

static bool expert_direct_vram_fill_active(uint64_t bytes) {
    if (!ds4_env_flag_enabled("DS4_CUDA_QWEN4_DIRECT_VRAM_FILL", 1)) return false;
    if (expert_workload_is_prefill() && expert_prefill_admit_current() == EXPERT_PREFILL_ADMIT_NEVER)
        return false;
    return expert_vram_has_free_room(bytes);
}

/* Keep at most sixteen reads reserved ahead, in the same projection/group
 * order as copies. When VRAM still has free capacity (direct VRAM fill) or
 * RAM=0 / RAM full, stage through bounded pinned buffers to avoid synchronous
 * cudaMallocHost stalls and duplicate RAM mirroring of VRAM residents. */
static void expert_reads_pump(bool speculative_ram = false) {
    for (unsigned idx = 0; idx < DS4_READ_QUEUE_DEPTH; idx++) {
        auto &r = expert_read_requests[idx];
        if (r.active) continue;
        while (expert_read_cursor < expert_read_offsets.size()) {
            const uint64_t bytes = expert_read_sizes.empty() ? expert_read_bytes : expert_read_sizes[expert_read_cursor];
            const uint64_t off = expert_read_offsets[expert_read_cursor++];
            if (expert_slot_by_offset.count(off) || ram_slot_by_offset.count(off)) continue;
            bool dup_stage = false;
            if (expert_read_active) {
                for (const auto &other : expert_read_requests)
                    if (other.active && other.offset == off) { dup_stage = true; break; }
            }
            if (dup_stage) continue;
            const size_t slot = speculative_ram ? expert_ram_slot(off, bytes, false) :
                expert_direct_vram_fill_active(bytes) ? SIZE_MAX : expert_ram_slot(off, bytes);
            if (slot != SIZE_MAX) {
                r.offset = off; r.bytes = bytes; r.slot = slot;
                r.uses_stage = false; r.speculative = speculative_ram; r.stage_idx = idx;
                r.destination = ram_slots[slot].device_ptr;
                r.capacity = ram_slots[slot].capacity - g_model_direct_align;
                r.result = {}; r.elapsed = 0;
                if (!ds4_read_queue_submit(&expert_reads, &r.task, &r)) {
                    ram_slot_by_offset.erase(off); decode_rank_changed(true, slot); break;
                }
                r.active = true; expert_read_active++;
                break;
            }
            if (speculative_ram) return; /* No eviction or pinned fallback for a prediction. */
            /* Bounded pinned staging fallback for RAM=0 / SSD-streamed mode. */
            if (!ssd_stage_ring.prepare_slot(idx, bytes, &r.destination, &r.capacity)) break;
            r.offset = off; r.bytes = bytes; r.slot = SIZE_MAX;
            r.uses_stage = true; r.speculative = false; r.stage_idx = idx;
            r.result = {}; r.elapsed = 0;
            if (!ds4_read_queue_submit(&expert_reads, &r.task, &r)) break;
            r.active = true; expert_read_active++;
            break;
        }
    }
}

static void expert_reads_begin(uint64_t o0, uint64_t o1, uint64_t bytes,
                               unsigned NE, unsigned width, const int *uses, bool down) {
    if (!expert_reads_start()) return;
    expert_read_bytes = bytes; expert_read_cursor = 0;
    expert_read_offsets.clear(); expert_read_sizes.clear();
    for (unsigned first = 0; first < NE; first += width)
        for (unsigned w = 0; w < (down ? 1u : 2u); w++)
            for (unsigned e = first; e < std::min(first + width, NE); e++)
                if (uses[e] > 0) expert_read_offsets.push_back((w ? o1 : o0) + e * bytes);
    expert_reads_pump();
}

static int expert_ram_source(uint64_t off, uint64_t bytes, const char **ptr,
                             size_t *out_index = NULL, bool allow_ram_alloc = true) {
    *ptr = NULL;
    if (out_index) *out_index = SIZE_MAX;
    if (!promotion_source_ready(off)) return 0;
    auto hit = ram_slot_by_offset.find(off);
    if (hit != ram_slot_by_offset.end()) {
        if (expert_read_active) for (auto &r : expert_read_requests) if (r.active && !r.uses_stage && r.offset == off) {
            ram_misses++;
            if (!expert_read_publish(&r)) {
                if (!r.speculative) return 0;
                /* Optional read failed. Its slot has been invalidated. */
                return expert_ram_source(off, bytes, ptr, out_index, allow_ram_alloc);
            }
            *ptr = ram_slots[r.slot].device_ptr;
            if (out_index) *out_index = r.slot;
            expert_reads_pump();
            return 1;
        }
        *ptr = ram_slots[hit->second].device_ptr;
        if (out_index) *out_index = hit->second;
        if (!transfer_source_ready(*ptr, bytes)) return 0;
        ram_hits++; return 1;
    }
    ram_misses++;
    if (!allow_ram_alloc) return 1; /* direct VRAM fill: skip duplicate RAM slab allocation */
    const size_t index = expert_ram_slot(off, bytes);
    if (index == SIZE_MAX) return 1; /* bounded transient disk staging below */
    auto &slot = ram_slots[index];
    const char *payload = NULL;
    const double read_start = cuda_wall_sec();
    const int read_ok = expert_read_sync(slot.device_ptr, slot.capacity - g_model_direct_align,
                                             off, bytes, &payload);
    expert_read_seconds += cuda_wall_sec() - read_start;
    if (!read_ok) {
        ram_slot_by_offset.erase(off);
        decode_rank_changed(true, index);
        fprintf(stderr, "ds4: Qwen expert disk read failed offset=%llu: %s\n", (unsigned long long)off, strerror(errno));
        return 0;
    }
    slot.device_ptr = (char *)payload;
    *ptr = payload;
    if (out_index) *out_index = index;
    return 1;
}

static void expert_account_h2d(uint64_t off, uint64_t bytes, bool is_decode) {
    expert_h2d_bytes += bytes;
    if (reuse_measure_h2d) {
        const ds4_qwen4_workload phase = tuning_phase(transfer_workload_rows);
        if (phase >= 0 && phase < DS4_QWEN4_WORKLOAD_COUNT) {
            reuse_h2d[phase] += bytes;
            if (!expert_upload_observed.emplace(off, true).second) reuse_reload[phase] += bytes;
        }
    }
    if (is_decode) decode_h2d_bytes += bytes;
    expert_layers.record_h2d(off, bytes, is_decode);
}

static int expert_transfer(const void *map, uint64_t off, uint64_t bytes,
                           char *dst, cudaStream_t stream, bool allow_ram_alloc = true) {
    expert_account_h2d(off, bytes, expert_workload_is_decode());
    if (!tiered_cache(map)) return cuda_ok(cudaMemcpyAsync(dst, (const char *)map + off,
                                            bytes, cudaMemcpyHostToDevice, stream), "Qwen expert transfer");
    if (promotion_active) return promotion_upload(off, bytes, dst, stream);
    /* Check async pinned-stage read first (used on direct VRAM fill, RAM=0 or RAM full). */
    if (expert_read_active) {
        for (auto &r : expert_read_requests) {
            if (r.active && r.uses_stage && r.offset == off) {
                if (!expert_read_publish(&r)) return 0;
                const double h2d_start = cuda_wall_sec();
                const int ok = cuda_ok(cudaMemcpyAsync(dst, r.result.payload, bytes,
                                                       cudaMemcpyHostToDevice, stream),
                                       "Qwen async staged SSD H2D") &&
                               ssd_stage_ring.mark_consumed(r.stage_idx, stream);
                expert_h2d_seconds += cuda_wall_sec() - h2d_start;
                if (!ok) return 0;
                expert_reads_pump();
                return 1;
            }
        }
    }
    const char *src = NULL;
    size_t ram_idx = SIZE_MAX;
    if (!expert_ram_source(off, bytes, &src, &ram_idx, allow_ram_alloc)) return 0;
    if (src) {
        if (ram_pageable) {
            if (ram_idx != SIZE_MAX && !ram_fences.sync_host(ram_idx)) return 0;
            const double h2d_start = cuda_wall_sec();
            const int ok = transfer_upload(dst, src, bytes, stream);
            expert_h2d_seconds += cuda_wall_sec() - h2d_start;
            return ok;
        }
        if (ram_idx != SIZE_MAX && !ram_fences.wait_demote_stream(ram_idx, stream)) return 0;
        const double h2d_start = cuda_wall_sec();
        const int ok = cuda_ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), "Qwen RAM expert transfer");
        if (ok && ram_idx != SIZE_MAX && !ram_fences.record_read(ram_idx, stream)) return 0;
        expert_h2d_seconds += cuda_wall_sec() - h2d_start;
        return ok;
    }
    /* No RAM victim is safe (or RAM disabled) and no async read was queued. */
    if (!cuda_ok(cudaStreamSynchronize(stream), "Qwen transient source drain") ||
        !cuda_model_stage_pool_alloc(bytes + 3 * g_model_direct_align)) return 0;
    const double read_start = cuda_wall_sec();
    const int read_ok = expert_read_sync(g_model_stage[0], g_model_stage_bytes - g_model_direct_align, off, bytes, &src);
    expert_read_seconds += cuda_wall_sec() - read_start;
    if (!read_ok) return 0;
    const double h2d_start = cuda_wall_sec();
    const int ok = cuda_ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), "Qwen disk expert transfer") &&
                   cuda_ok(cudaStreamSynchronize(stream), "Qwen transient source ready");
    expert_h2d_seconds += cuda_wall_sec() - h2d_start;
    return ok;
}

static int expert_demote(const void *map, const ds4_qwen4_expert_slot &slot,
                         uint64_t bytes, cudaStream_t stream) {
    if (!tiered_cache(map) || ram_slot_by_offset.find(slot.offset) != ram_slot_by_offset.end()) return 1;
    if (promotion_active) return promotion_demote(slot.offset, bytes, stream);
    const size_t index = expert_ram_slot(slot.offset, bytes);
    if (index == SIZE_MAX) return 1; /* capacity pressure leaves the expert on disk */
    expert_demotions++;
    if (ram_pageable) return transfer_download(ram_slots[index].device_ptr, slot.device_ptr, bytes, stream);
    /* Async D2H on the same copy stream preserves FIFO order before the GPU
     * slot is overwritten; host reuse syncs via ram_fences lazily. */
    if (!cuda_ok(cudaMemcpyAsync(ram_slots[index].device_ptr, slot.device_ptr, bytes,
                                 cudaMemcpyDeviceToHost, stream), "Qwen expert demotion")) return 0;
    return ram_fences.record_demote(index, stream);
}

/* Demote a VRAM expert to RAM only when RAM has room or holds a strictly colder
 * (or already GPU-resident) victim, so bulk reclaim never displaces hotter RAM. */
static int expert_demote_if_valuable(const void *map, const ds4_qwen4_expert_slot &slot,
                                     uint64_t bytes, cudaStream_t stream, bool *demoted_out) {
    if (demoted_out) *demoted_out = false;
    if (!tiered_cache(map) || ram_slot_by_offset.find(slot.offset) != ram_slot_by_offset.end())
        return 1;
    if (!expert_ram_can_admit(bytes, slot.frequency)) return 1;
    if (!expert_demote(map, slot, bytes, stream)) return 0;
    if (demoted_out && ram_slot_by_offset.find(slot.offset) != ram_slot_by_offset.end())
        *demoted_out = true;
    return 1;
}

static int expert_cache_get(const void *map, uint64_t off, uint64_t bytes,
                            cudaStream_t stream, const char **ptr, size_t reuse_victim = SIZE_MAX) {
    *ptr = NULL;
    const bool is_decode = expert_workload_is_decode();
    const bool in_prefill = expert_workload_is_prefill();
    const unsigned layer = expert_layers.layer_for_offset(off);
    auto hit = expert_slot_by_offset.find(off);
    if (hit != expert_slot_by_offset.end()) {
        *ptr = expert_slots[hit->second].device_ptr;
        expert_hits++;
        if (is_decode) decode_expert_hits++;
        expert_layers.record_hit(layer, is_decode);
        return 1;
    }
    expert_misses++;
    if (is_decode) decode_expert_misses++;
    expert_layers.record_miss(layer, is_decode);
    /* Stable residents own their complete triplets for the engine lifetime.
     * Misses stream through bounded staging without changing the RAM/VRAM
     * complement. An allocation failure also preserves this ownership. */
    if (reuse_victim == SIZE_MAX && stable_prefill && !stable_layers.empty() && !stable_offsets.count(off)) return 1;
    const expert_prefill_admit_policy prefill_mode =
        in_prefill ? expert_prefill_admit_current() : EXPERT_PREFILL_ADMIT_ALWAYS;
    if (reuse_victim == SIZE_MAX && prefill_mode == EXPERT_PREFILL_ADMIT_NEVER) return 1;
    const uint64_t limit = cuda_model_cache_limit_bytes(), reserve = dense_required;
    const uint64_t budget = expert_vram_budget_bytes(false);
    if (!cache_budget_logged && cache_ctx) {
        cache_budget_logged = true;
        /* The total-cache bound also charges auxiliary weights such as the
         * vision projector. Report the effective quota, not just the separate
         * expert bound, which could otherwise count that space twice. */
        const uint64_t fixed_cached = g_model_range_bytes >= expert_reserved ?
            g_model_range_bytes - expert_reserved : 0;
        const uint64_t available = std::min(budget, limit > fixed_cached ? limit - fixed_cached : 0);
        fprintf(stderr, "ds4: Qwen VRAM cache ctx=%u prefill=%u fixed_weights=%.2f GiB other_weights=%.2f GiB expert_budget=%.2f GiB complete_expert_capacity=%llu..%llu (gate/up/down; variable quant sizes)\n",
                cache_ctx, cache_prefill, (double)reserve / 1073741824.0,
                (double)(fixed_cached > dense_reserved ? fixed_cached - dense_reserved : 0) / 1073741824.0,
                (double)available / 1073741824.0,
                (unsigned long long)(expert_max_bytes ? available / expert_max_bytes : 0),
                (unsigned long long)(expert_min_bytes ? available / expert_min_bytes : 0));
    }
    if (bytes > budget) return 1;
    char *dst = NULL;
    size_t slot_index = SIZE_MAX, range_index = SIZE_MAX;
    /* expert_reserved excludes dense tensors. Reserve them once in the
     * expert quota; charging the reserve again against total resident bytes
     * would strand several GiB even after all dense weights are loaded. */
    if (reuse_victim == SIZE_MAX && bytes <= budget && expert_reserved <= budget - bytes &&
        g_model_range_bytes <= limit && bytes <= limit - g_model_range_bytes) {
        /* Dense projections of later layers and MTP have not necessarily
         * been touched yet. Reserve their outstanding physical bytes as well
         * as logical quota, otherwise a full cold prefill can cache experts
         * before the dense projections fit. The reserve shrinks as they load. */
        dst = cuda_model_arena_alloc(bytes, "Qwen routed expert",
                                    reserve > dense_reserved ? reserve - dense_reserved : 0,
                                    g_qwen4_reclaimable_experts);
    }
    if (!dst) {
        if (reuse_victim == SIZE_MAX &&
            ((stable_prefill && !stable_layers.empty()) || prefill_mode == EXPERT_PREFILL_ADMIT_FILL ||
             (reuse_managed_layer != UINT_MAX && layer == reuse_managed_layer))) return 1;
        slot_index = reuse_victim != SIZE_MAX ? reuse_victim : expert_gpu_victim(bytes);
        if (slot_index == SIZE_MAX) return 1; /* all eligible slots active: stage the miss */
        const auto &slot = expert_slots[slot_index];
        /* A single cold request is still executed from transient VRAM, but
         * cannot evict a more valuable recent working set. */
        if (reuse_victim == SIZE_MAX && expert_frequency[off] < slot.frequency) return 1;
        auto range = g_model_range_by_offset.find(slot.offset);
        if (range == g_model_range_by_offset.end()) return 0;
        range_index = range->second;
        const auto &r = g_model_ranges[range_index];
        if (r.host_base != map || r.device_ptr != slot.device_ptr || !r.arena_allocated) return 0;
        /* In decode async mode, ensure prior compute finished reading any GPU
         * cache slot before overwriting or demoting the victim on copy_stream. */
        if (is_decode && !decode_async.wait_evict_if_needed(stream)) return 0;
        if (!expert_demote(map, slot, r.bytes, stream)) return 0;
        dst = slot.device_ptr;
    }
    const bool allow_ram_alloc =
        !(slot_index == SIZE_MAX && ds4_env_flag_enabled("DS4_CUDA_QWEN4_DIRECT_VRAM_FILL", 1));
    if (!expert_transfer(map, off, bytes, dst, stream, allow_ram_alloc)) return 0;
    if (slot_index == SIZE_MAX) {
        range_index = g_model_ranges.size();
        g_model_ranges.push_back({map, off, bytes, dst, NULL, NULL, 0, 0, 1});
        g_model_range_bytes += bytes;
        expert_reserved += bytes;
        slot_index = expert_slots.size();
        expert_slots.push_back({off, bytes, expert_frequency[off], expert_epoch, expert_epoch, dst, 0});
        expert_layers.record_admit(layer, bytes);
    } else {
        /* All size-specific heaps discard this newly pinned entry lazily;
         * their immutable ranking keys do not change under an in-flight heap. */
        auto &slot = expert_slots[slot_index];
        if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_EXPERT_CACHE_VERBOSE", 0))
            fprintf(stderr, "ds4: Qwen expert eviction old=%llu new=%llu old_frequency=%llu bytes=%llu\n",
                    (unsigned long long)slot.offset, (unsigned long long)off,
                    (unsigned long long)slot.frequency, (unsigned long long)bytes);
        auto &r = g_model_ranges[range_index];
        expert_layers.record_evict(slot.offset, r.bytes, layer, bytes);
        expert_slot_by_offset.erase(slot.offset);
        decode_rank_ram_residency(slot.offset);
        g_model_range_by_offset.erase(slot.offset);
        slot.offset = off; slot.frequency = expert_frequency[off];
        slot.last_used = slot.pinned_epoch = expert_epoch;
        r.offset = off; r.bytes = bytes;
        /* Reserved capacity remains charged: shrinking a live range cannot
         * create imaginary free VRAM in the arena's budget. */
        expert_evictions++;
    }
    g_model_range_by_offset[off] = range_index;
    expert_slot_by_offset[off] = slot_index;
    decode_rank_changed(false, slot_index, true);
    decode_rank_ram_residency(off);
    *ptr = dst;
    return 1;
}

#include "ds4_qwen4_reuse.cuh"
} // namespace qwen4_cuda

/* Call at request frontiers under the inference guard. Tiered allocation is
 * independent of whether the GPU shares physical memory with the CPU. */
extern "C" bool ds4_gpu_qwen4_streams_experts(const void *map) {
    using namespace qwen4_cuda;
    return tiered_cache(map) && !expert_layers.empty() &&
           !expert_layers.fully_resident(expert_slot_by_offset);
}

/* Read only the host slot indices. Cost is a forecast, never a cache reservation.
 * There are three consecutive 40 x 256 planes of per-row inclusion probabilities. */
extern "C" int ds4_gpu_qwen4_prefix_cost(const float *prob, const uint8_t *previous,
                                         double *h2d, double *file, double *overlap) {
    using namespace qwen4_cuda;
    const unsigned layers = DS4_QWEN4_REUSE_LAYERS, ne = DS4_QWEN4_REUSE_EXPERTS;
    if (!g_qwen4_tiered_cache || stable_layers.size() < layers ||
        !prob || !h2d || !file || !overlap) return 0;
    for (unsigned r = 0; r < 3; ++r) h2d[r] = file[r] = overlap[r] = 0;
    for (unsigned l = 0; l < layers; ++l) {
        const auto &layer = stable_layers[l];
        const auto &p = layer.layout;
        if (!layer.selected || p.experts != ne) return 0;
        const uint64_t gb = expert_row_bytes(p.gu_type, p.embd) * p.ff;
        const uint64_t db = expert_row_bytes(p.down_type, p.ff) * p.embd;
        const uint64_t base[] = {p.gate, p.up, p.down}, sizes[] = {gb, gb, db};
        bool last[DS4_QWEN4_REUSE_EXPERTS] = {};
        if (previous) for (unsigned k = 0; k < 8; ++k) last[previous[l*8 + k]] = true;
        for (unsigned e = 0; e < ne; ++e) {
            uint64_t copy = 0, read = 0;
            for (unsigned w = 0; w < 3; ++w) {
                const uint64_t off = base[w] + e*sizes[w];
                if (expert_slot_by_offset.count(off)) continue;
                copy += sizes[w];
                if (!ram_slot_by_offset.count(off)) read += sizes[w];
            }
            double unseen = 1.0;
            for (unsigned r = 0; r < 3; ++r) {
                const double hit = prob[(r*layers + l)*ne + e];
                h2d[r] += unseen * hit * copy;
                file[r] += unseen * hit * read;
                if (last[e]) overlap[r] += hit;
                unseen *= 1.0 - hit;
            }
        }
    }
    return 1;
}

extern "C" void ds4_gpu_qwen4_reuse_set(const float *scores, uint64_t history_epoch,
                                         uint32_t origin, uint32_t position, bool retain_ranked) {
    qwen4_cuda::reuse_scores = scores;
    qwen4_cuda::reuse_classic = NULL;
    qwen4_cuda::reuse_cost = false;
    qwen4_cuda::reuse_retain_ranked = retain_ranked;
    qwen4_cuda::reuse_history_epoch = history_epoch;
    qwen4_cuda::reuse_origin = origin;
    qwen4_cuda::reuse_position = position;
    qwen4_cuda::reuse_managed_layer = UINT_MAX;
}

extern "C" void ds4_gpu_qwen4_reuse_consensus_set(const float *classic, const float *forecast, bool cost,
                                                   uint64_t history_epoch, uint32_t origin, uint32_t position) {
    ds4_gpu_qwen4_reuse_set(forecast, history_epoch, origin, position, false);
    qwen4_cuda::reuse_classic = classic;
    qwen4_cuda::reuse_cost = cost;
}

extern "C" void ds4_gpu_qwen4_routes_tap(const ds4_gpu_tensor *selected, uint32_t rows,
                             uint32_t kept, int32_t *ids, bool *done) {
    qwen4_cuda::routes_tap = {selected ? (const int *)selected->ptr : NULL, rows, kept, ids, done};
}

namespace qwen4_cuda {
/* A preloaded draft can be dormant at a checkpoint taken after prefill.
 * Its physical weights are engine-owned, not fake routing history. Keep
 * the legacy logical format and include its residency hints only once the
 * corresponding projection has an actual router window. */
static bool expert_state_hint_ready(const ds4_qwen4_expert_slot &slot) {
    for (const auto &entry : expert_windows) {
        const auto &w = entry.second;
        if (w.rows && slot.offset >= entry.first && slot.offset < entry.first + w.bytes * w.experts &&
            (slot.offset - entry.first) % w.bytes == 0) return true;
    }
    return false;
}

static uint64_t expert_state_bytes(void) {
    if (!expert_restored_payload.empty()) return expert_restored_payload.size();
    if (expert_windows.empty()) return 0;
    uint64_t n = 32;
    for (const auto &slot : expert_slots) if (expert_state_hint_ready(slot)) n += 24u;
    for (const auto &slot : ram_slots) if (expert_state_hint_ready(slot)) n += 24u;
    for (const auto &entry : expert_windows) n += 32 + 4ull * entry.second.rows * entry.second.selected;
    return n;
}

static void cache_put32(char **p, uint32_t v) {
    for (unsigned i = 0; i < 4; i++) *(*p)++ = (char)(v >> (8 * i));
}
static uint32_t cache_get32(const char **p) {
    uint32_t v = 0; for (unsigned i = 0; i < 4; i++) v |= (uint32_t)(uint8_t)*(*p)++ << (8 * i); return v;
}
static void cache_put64(char **p, uint64_t v) { cache_put32(p, (uint32_t)v); cache_put32(p, (uint32_t)(v >> 32)); }
static uint64_t cache_get64(const char **p) { uint64_t v = cache_get32(p); return v | ((uint64_t)cache_get32(p) << 32); }

static int expert_state_export(void *buffer, uint64_t size) {
    if (!buffer || size != expert_state_bytes()) return 0;
    if (!expert_restored_payload.empty()) {
        memcpy(buffer, expert_restored_payload.data(), size);
        return 1;
    }
    char *p = (char *)buffer;
    cache_put32(&p, 0x31434551u); cache_put32(&p, 2);
    cache_put64(&p, g_model_registered_size);
    uint32_t gpu_hints = 0, ram_hints = 0;
    for (const auto &slot : expert_slots) gpu_hints += expert_state_hint_ready(slot);
    for (const auto &slot : ram_slots) ram_hints += expert_state_hint_ready(slot);
    cache_put32(&p, expert_windows.size()); cache_put32(&p, gpu_hints);
    cache_put32(&p, ram_hints); cache_put32(&p, 0);
    /* Sorting makes snapshots deterministic; the ring is stored chronologically. */
    std::vector<uint64_t> bases;
    for (const auto &entry : expert_windows) bases.push_back(entry.first);
    std::sort(bases.begin(), bases.end());
    for (uint64_t base : bases) {
        const auto &w = expert_windows[base];
        cache_put64(&p, base); cache_put64(&p, w.bytes);
        cache_put32(&p, w.experts); cache_put32(&p, w.selected); cache_put32(&p, w.rows); cache_put32(&p, 0);
        for (unsigned t = 0; t < w.rows; t++) for (unsigned k = 0; k < w.selected; k++)
            cache_put32(&p, w.history[((w.cursor + 128 - w.rows + t) % 128) * w.selected + k]);
    }
    for (unsigned tier = 0; tier < 2; tier++) {
        const auto &slots = tier ? ram_slots : expert_slots;
        for (const auto &slot : slots) {
            if (!expert_state_hint_ready(slot)) continue;
            cache_put64(&p, slot.offset); cache_put64(&p, expert_epoch - slot.last_used);
            cache_put32(&p, tier); cache_put32(&p, 0);
        }
    }
    return (uint64_t)(p - (char *)buffer) == size;
}

static int expert_state_import(const void *buffer, uint64_t size) {
    if (!buffer || size < 32 || size > 16ull * 1048576ull) return 0;
    const char *p = (const char *)buffer, *end = p + size;
    if (cache_get32(&p) != 0x31434551u) return 0;
    const unsigned version = cache_get32(&p);
    if ((version != 1 && version != 2) || cache_get64(&p) != g_model_registered_size) return 0;
    const unsigned count = cache_get32(&p), gpu = cache_get32(&p), ram = cache_get32(&p);
    if (cache_get32(&p) || count > 4096 || gpu > 262144 || ram > 262144) return 0;
    struct saved_window { uint64_t base, bytes; unsigned NE, NS, rows; std::vector<int> ids; };
    std::vector<saved_window> saved;
    for (unsigned i = 0; i < count; i++) {
        if (end - p < 32) return 0;
        saved_window w; w.base = cache_get64(&p); w.bytes = cache_get64(&p);
        w.NE = cache_get32(&p); w.NS = cache_get32(&p); w.rows = cache_get32(&p);
        if (cache_get32(&p) || !w.NE || w.NE > 512 || !w.NS || w.NS > 512 || !w.rows || w.rows > 128 ||
            !w.bytes || w.base > g_model_registered_size || w.bytes > (g_model_registered_size - w.base) / w.NE ||
            (uint64_t)(end - p) < 4ull * w.rows * w.NS) return 0;
        for (const auto &old : saved) if (old.base == w.base) return 0;
        w.ids.resize(w.rows * w.NS);
        for (auto &id : w.ids) { id = (int)cache_get32(&p); if (id < -1 || (id >= 0 && (unsigned)id >= w.NE)) return 0; }
        saved.push_back(w);
    }
    if ((uint64_t)(end - p) != 24ull * ((uint64_t)gpu + ram)) return 0;
    const char *hints = p;
    uint64_t max_age = 0;
    for (unsigned i = 0; i < gpu + ram; i++) {
        const uint64_t off = cache_get64(&p), age = cache_get64(&p);
        if (version == 2) max_age = std::max<uint64_t>(max_age, std::min<uint64_t>(age, UINT32_MAX));
        const unsigned tier = cache_get32(&p);
        if (cache_get32(&p) || tier != (i < gpu ? 0u : 1u)) return 0;
        bool found = false;
        for (const auto &w : saved) if (off >= w.base && off < w.base + w.bytes * w.NE && (off - w.base) % w.bytes == 0) found = true;
        if (!found) return 0;
    }
    /* Complete validation precedes mutation. Physical residency is rebuilt on
     * demand under CURRENT budgets; child/cache pointers cannot enter a parent. */
    expert_windows.clear(); expert_decays.clear(); expert_frequency.clear();
    decode_rank_reset();
    for (auto &entry : gpu_victim_heaps) entry.second.epoch = UINT64_MAX;
    for (auto &entry : ram_victim_heaps) entry.second.epoch = UINT64_MAX;
    route_reset();
    expert_epoch = max_age + 1;
    for (auto &slot : expert_slots) { slot.frequency = 0; slot.last_used = slot.pinned_epoch = 0; }
    for (auto &slot : ram_slots) { slot.frequency = 0; slot.last_used = slot.pinned_epoch = 0; }
    p = hints;
    for (unsigned i = 0; i < gpu + ram; i++) {
        const uint64_t off = cache_get64(&p), age = cache_get64(&p);
        (void)cache_get32(&p); (void)cache_get32(&p);
        const uint64_t last = version == 2 ? expert_epoch - std::min<uint64_t>(age, UINT32_MAX) : 0;
        auto g = expert_slot_by_offset.find(off); if (g != expert_slot_by_offset.end()) expert_slots[g->second].last_used = last;
        auto r = ram_slot_by_offset.find(off); if (r != ram_slot_by_offset.end()) ram_slots[r->second].last_used = last;
    }
    FILE *trace = expert_trace; expert_trace = NULL; const bool opened = expert_trace_opened; expert_trace_opened = true;
    for (const auto &w : saved) expert_cache_observe(w.base, w.bytes, w.NE, w.rows, w.NS, w.ids.data());
    expert_trace = trace; expert_trace_opened = opened;
    expert_restored_payload.assign((const char *)buffer, (const char *)buffer + size);
    if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_EXPERT_CACHE_VERBOSE", 0))
        fprintf(stderr, "ds4: Qwen expert checkpoint restored windows=%u GPU_hints=%u RAM_hints=%u (lazy residency, current budgets)\n", count, gpu, ram);
    return 1;
}

static void decode_async_prefetch_misses(uint64_t o0, uint64_t o1, uint64_t bytes,
        const int *ids, uint64_t n, unsigned NE, bool pair,
        const expert_layer_desc *layer_desc) {
    if (!expert_reads_start()) return;
    expert_read_cursor = 0;
    expert_read_offsets.clear();
    expert_read_sizes.clear();
    auto enqueue_missing = [&](uint64_t base, uint64_t sz) {
        for (uint64_t i = 0; i < n; i++) {
            if (ids[i] < 0 || (unsigned)ids[i] >= NE) continue;
            const uint64_t off = base + (uint64_t)ids[i] * sz;
            if (!expert_slot_by_offset.count(off) && !ram_slot_by_offset.count(off)) {
                expert_read_offsets.push_back(off);
                expert_read_sizes.push_back(sz);
            }
        }
    };
    enqueue_missing(o0, bytes);
    if (pair) enqueue_missing(o1, bytes);
    if (layer_desc && layer_desc->down_bytes) enqueue_missing(layer_desc->down, layer_desc->down_bytes);
    if (!expert_read_offsets.empty()) expert_reads_pump();
}

static int stage_experts_tiered(const void *map, uint64_t o0, uint64_t o1,
        uint64_t bytes, const int *selected, unsigned NE, unsigned T, unsigned NS,
        bool pair, bool cache_enabled, uint64_t table_off, uint64_t total_stage,
        cudaStream_t stream, const char *const **p0, const char *const **p1) {
    const uint64_t n = (uint64_t)T * NS;
    bool resident = cache_enabled && T == 1 && NS <= 32u &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_DECODE_RESIDENT_TABLES", 0);
    const uint64_t extra = resident && pair ? n : 0u;
    const unsigned buf = decode_async.next_buffer();
    if (!decode_async.ensure(n, 2u*n + extra, total_stage + extra*sizeof(char *), buf)) return 0;
    const double wait_start = cuda_wall_sec();
    if (!decode_async.can_reuse_route(selected, T, NS, NE, pair) &&
        expert_read_active && !expert_reads_finish()) return 0;
    bool reuse_route = false;
    if (!decode_async.acquire_route(selected, n, T, NS, NE, pair, stream, &reuse_route)) return 0;
    const int *ids = decode_async.route_ids();
    if (pair) {
        expert_routes_capture(selected, T, NS, ids);
        profile_observe(o0, T, NS, ids);
    }

    const expert_layer_desc *layer_desc = pair ? expert_layers.find_by_gate(o0, NE) : NULL;
    bool bundle_down = resident && layer_desc && layer_desc->down_bytes;
    const char *down_ptrs[32] = {};
    if (cache_enabled) {
        expert_cache_next_epoch();
        expert_cache_observe(o0, bytes, NE, T, NS, ids);
        if (pair) expert_cache_observe(o1, bytes, NE, T, NS, ids);
        for (uint64_t i = 0; i < n; i++) {
            if (ids[i] < 0 || (unsigned)ids[i] >= NE) continue;
            const uint64_t e = (uint64_t)ids[i];
            const char *first = expert_cache_touch(o0 + e * bytes);
            if (!first) resident = false;
            if (!pair && reuse_route && i < 32u) down_ptrs[i] = first;
            if (pair && !expert_cache_touch(o1 + e * bytes)) resident = false;
            if (layer_desc && layer_desc->down_bytes) {
                const char *down = expert_cache_touch(layer_desc->down + e * layer_desc->down_bytes);
                if (bundle_down) {
                    down_ptrs[i] = down;
                    if (!down) bundle_down = false;
                }
            }
        }
    }
    if (resident && reuse_route) {
        const char *const *table =
            decode_async.take_resident_down(map, o0, bytes, stream, down_ptrs, (unsigned)n);
        if (table) {
            for (uint64_t i = 0; i < n; i++) {
                if (!down_ptrs[i]) continue;
                const char *cached = NULL;
                if (!expert_cache_get(map, o0 + (uint64_t)ids[i]*bytes, bytes, stream, &cached)) return 0;
            }
            if (expert_read_active && !expert_reads_finish()) return 0;
            decode_reused_down_tables++;
            expert_gpu_wait_seconds += cuda_wall_sec() - wait_start;
            *p0 = table;
            *p1 = NULL;
            return 1;
        }
    }
    /* Submit async SSD reads for gate/up and deterministic down prefetch. */
    if (!reuse_route) decode_async_prefetch_misses(o0, o1, bytes, ids, n, NE, pair, layer_desc);
    /* A resident group only uploads the pointer table. Queue it on the
     * consumer stream while retaining the two buffer-lifetime events. */
    const cudaStream_t copy = resident ? stream : expert_copy_stream;
    if (!decode_async.wait_buffers_ready(buf, copy)) return 0;

    char *tmp = decode_async.stage_device(buf);
    const char **ptrs = decode_async.ptrs_host_buf(buf);
    memset(ptrs, 0, n * 2u * sizeof(char *));
    const bool pageable_batch = !resident && expert_ram_is_pageable();
    if (pageable_batch && !transfer_batch_begin(copy)) { (void)expert_reads_finish(); return 0; }
    const bool manage_reuse = pair && cache_enabled && reuse_scores &&
        tuning_phase(T) != DS4_QWEN4_WORKLOAD_PREFILL &&
        ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE_ALL", 0);
    int ok = !pair || !cache_enabled || expert_reuse_apply(map, o0, ids, n, NE, copy,
        manage_reuse ? &reuse_managed_layer : NULL);
    const bool share_staging = T > 1u && NE == DS4_QWEN4_REUSE_EXPERTS &&
        ds4_env_flag_enabled("DS4_QWEN4_STAGE_DEDUP", 0);
    uint64_t first_slot[DS4_QWEN4_REUSE_EXPERTS];
    if (share_staging) std::fill_n(first_slot, NE, n);
    for (uint64_t i = 0; i < n && ok; i++) {
        const int e = ids[i];
        if (e < 0 || (unsigned)e >= NE) continue;
        if (share_staging) {
            /* The pointer table and expert bytes belong to this staging
             * buffer until its existing decode consumer event completes. */
            if (first_slot[e] != n) {
                ptrs[i] = ptrs[first_slot[e]];
                if (pair) ptrs[n + i] = ptrs[n + first_slot[e]];
                continue;
            }
            first_slot[e] = i;
        }
        for (unsigned w = 0; w < (pair ? 2u : 1u) && ok; w++) {
            const uint64_t off = (w ? o1 : o0) + (uint64_t)ids[i] * bytes;
            const char *cached = NULL;
            if (cache_enabled && !expert_cache_get(map, off, bytes, copy, &cached)) { ok = 0; break; }
            char *dst = tmp + (w * n + i) * bytes;
            if (!cached && !expert_transfer(map, off, bytes, dst, copy)) { ok = 0; break; }
            ptrs[w * n + i] = cached ? cached : dst;
        }
    }
    if (pageable_batch && !transfer_batch_end()) ok = 0;
    if (!ok) {
        (void)expert_reads_finish();
        (void)cudaStreamSynchronize(copy);
        return 0;
    }
    bundle_down = bundle_down && resident;
    if (bundle_down) std::copy_n(down_ptrs, n, ptrs+2u*n);
    if (!decode_async.publish_and_handoff(buf, table_off, n*(bundle_down ? 3u : 2u), copy, stream)) {
        (void)expert_reads_finish();
        return 0;
    }
    if (bundle_down)
        decode_async.remember_resident_down(map, layer_desc->down, layer_desc->down_bytes,
                                            table_off + 2u*n*sizeof(char *), stream, buf);
    if (resident) decode_resident_tables++;
    if (!pair && expert_read_active && !expert_reads_finish()) return 0;
    expert_gpu_wait_seconds += cuda_wall_sec() - wait_start;
    *p0 = (const char *const *)(tmp + table_off);
    *p1 = pair ? *p0 + n : NULL;
    return 1;
}

/* Compact only the selected experts into bounded staging.
 * The kernels keep their original slot ordering and dot products. In tiered
 * mode, decode uses a single router readback per layer, async SSD prefetch
 * across gate/up/down, double-buffered device staging and a dedicated copy stream. */
static int stage_experts(const void *map, uint64_t size, uint64_t o0, uint64_t o1,
        uint64_t bytes, const int *selected, unsigned NE, unsigned T, unsigned NS,
        bool pair, const char *const **p0, const char *const **p1) {
    transfer_workload_rows = T;
    *p0 = NULL; *p1 = NULL;
    if ((!tiered_cache(map) && (!ds4_env_flag_enabled("DS4_CUDA_QWEN4_STAGE_EXPERTS", 0) || T > 8)) || g_n_gpus > 1) return 1;
    const uint64_t n = (uint64_t)T * NS;
    if (!bytes || !n || (!tiered_cache(map) && n > 256) || o0 > size || bytes * NE > size - o0 ||
        (pair && (o1 > size || bytes * NE > size - o1))) return 0;
    const cudaStream_t stream = cuda_decode_stream();
    const bool cache_enabled = expert_cache_enabled(map);
    const uint64_t data_bytes = n * bytes * (pair ? 2u : 1u);
    const uint64_t table_off = (data_bytes + 255u) & ~255ull;
    const uint64_t total_stage = table_off + n * sizeof(char *) * 2u;

    if (tiered_cache(map)) {
        return stage_experts_tiered(map, o0, o1, bytes, selected, NE, T, NS, pair,
                                    cache_enabled, table_off, total_stage, stream, p0, p1);
    }

    std::vector<int> ids(n);
    if (!cuda_ok(cudaMemcpyAsync(ids.data(), selected, n * sizeof(int),
                                cudaMemcpyDeviceToHost, stream), "Qwen selected expert IDs") ||
        !cuda_ok(cudaStreamSynchronize(stream), "Qwen selected expert IDs ready")) return 0;
    if (pair) profile_observe(o0, T, NS, ids.data());
    char *tmp = (char *)cuda_tmp_alloc_on(0, total_stage, "Qwen selected expert bytes");
    if (!tmp) return 0;
    std::vector<const char *> ptrs(n * 2u, NULL);
    if (cache_enabled) {
        expert_cache_next_epoch();
        expert_cache_observe(o0, bytes, NE, T, NS, ids.data());
        if (pair) expert_cache_observe(o1, bytes, NE, T, NS, ids.data());
        for (uint64_t i = 0; i < n; i++) {
            if (ids[i] < 0 || (unsigned)ids[i] >= NE) continue;
            for (unsigned w = 0; w < (pair ? 2u : 1u); w++)
                expert_cache_touch((w ? o1 : o0) + (uint64_t)ids[i] * bytes);
        }
    }
    for (uint64_t i = 0; i < n; i++) {
        if (ids[i] < 0 || (unsigned)ids[i] >= NE) continue;
        for (unsigned w = 0; w < (pair ? 2u : 1u); w++) {
            const uint64_t off = (w ? o1 : o0) + (uint64_t)ids[i] * bytes;
            const char *cached = NULL;
            if (cache_enabled && !expert_cache_get(map, off, bytes, stream, &cached)) return 0;
            char *dst = tmp + (w * n + i) * bytes;
            if (!cached && !expert_transfer(map, off, bytes, dst, stream)) return 0;
            ptrs[w * n + i] = cached ? cached : dst;
        }
    }
    if (!cuda_ok(cudaMemcpyAsync(tmp + table_off, ptrs.data(), n * sizeof(char *) * 2u,
                                cudaMemcpyHostToDevice, stream), "Qwen expert pointer table") ||
        !cuda_ok(cudaStreamSynchronize(stream), "Qwen selected experts ready")) return 0;
    *p0 = (const char *const *)(tmp + table_off);
    *p1 = pair ? *p0 + n : NULL;
    return 1;
}

static int moe_mv_dispatch(float *out, const float *x, const int *sel,
        const char *w0, const char *w1, const char *s0, const char *s1,
        unsigned type, unsigned st, unsigned NE, unsigned T, unsigned NS, unsigned K, unsigned M, bool down,
        const char *const *routed0 = NULL, const char *const *routed1 = NULL, unsigned skip_mode = 0) {
    const uint64_t rb = expert_row_bytes(type, K), srb = row_bytes(st, K);
    const dim3 grid((M + 3) / 4, NS + (st != UINT_MAX), T);
#define QWEN_MOE(TYPE) case TYPE: \
    if (down) moe_mv<TYPE, true><<<grid,128,0,cuda_decode_stream()>>>(out,x,sel,w0,w1,s0,s1,st,NE,NS,K,M,rb,srb,routed0,routed1,skip_mode); \
    else moe_mv<TYPE, false><<<grid,128,0,cuda_decode_stream()>>>(out,x,sel,w0,w1,s0,s1,st,NE,NS,K,M,rb,srb,routed0,routed1,skip_mode); break
    switch (type) {
    QWEN_MOE(0); QWEN_MOE(1); QWEN_MOE(2); QWEN_MOE(8); QWEN_MOE(10);
    QWEN_MOE(12); QWEN_MOE(13); QWEN_MOE(14); QWEN_MOE(16);
    QWEN_MOE(20); QWEN_MOE(23); QWEN_MOE(30); QWEN_MOE(39);
    default: return 0;
    }
#undef QWEN_MOE
    return launched();
}

__global__ void moe_reduce(float *out, float *R, const float *inj, const float *part,
        const float *weights, const float *gate, const float *shared,
        unsigned NS, unsigned stride, unsigned D, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    __syncthreads();
    if (d >= D) return;
    float v = 0;
    for (unsigned s = 0; s < NS; s++) v += weights[(uint64_t)t * NS + s] * part[((uint64_t)t * stride + s) * D + d];
    if (gate) v += sigmoid(gate[t]) * (shared ? shared[(uint64_t)t * D + d] : part[((uint64_t)t * stride + NS) * D + d]);
    out[(uint64_t)t * D + d] = v;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
}

__global__ void expert_lists(int *lists, int *counts, const int *selected,
        unsigned pairs, unsigned NE, unsigned cap) {
    __shared__ unsigned counters[512];
    for (unsigned e = threadIdx.x; e < NE; e += blockDim.x) counters[e] = 0;
    __syncthreads();
    for (unsigned p = threadIdx.x; p < pairs; p += blockDim.x) {
        const unsigned e = (unsigned)selected[p];
        if (e < NE) {
            const unsigned i = atomicAdd(counters + e, 1u);
            if (i < cap) lists[(uint64_t)e * cap + i] = p;
        }
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < NE; e += blockDim.x) counts[e] = min(counters[e], cap);
}

/* Tiles share dequantized weights across 16 tokens without requantizing the
 * activations. Expert counts determine the work; no expert list is truncated. */
template<unsigned TYPE, bool DOWN, bool EXPERT>
__global__ void matrix(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, unsigned T, unsigned NS, unsigned NO,
        unsigned K, unsigned M, unsigned cap, uint64_t rb,
        const char *const *routed0, const char *const *routed1) {
    const unsigned r = threadIdx.x % 16, c = threadIdx.x / 16, e = blockIdx.y;
    const unsigned row = blockIdx.x * 16 + r;
    const unsigned count = EXPERT ? (unsigned)counts[e] : T;
    if (EXPERT && !count) return;
    if (EXPERT && routed0) { w0 = routed0[e]; if (!DOWN) w1 = routed1[e]; }
    __shared__ float a[16][33], b[16][33], v[16][33];
    for (unsigned t0 = blockIdx.z * 16; t0 < count; t0 += gridDim.z * 16) {
        const unsigned item = t0 + c;
        const int pair = EXPERT && item < count ? lists[(uint64_t)e * cap + item] : (int)item;
        const unsigned tok = EXPERT ? pair / NS : item, slot = EXPERT ? pair % NS : 0;
        float acc = 0, up = 0;
        for (unsigned k0 = 0; k0 < K; k0 += 32) {
            for (unsigned j = threadIdx.x; j < 16 * 32; j += 256) {
                const unsigned rr = j / 32, kk = j % 32, global_row = blockIdx.x * 16 + rr;
                const unsigned logical = k0 + kk;
                const char *wr = w0 + ((uint64_t)(EXPERT && !routed0 ? e : 0) * M + global_row) * rb;
                a[rr][kk] = global_row < M && logical < K ? value<TYPE>(wr, logical) : 0;
                if (EXPERT && !DOWN) {
                    const char *ur = w1 + ((uint64_t)(routed1 ? 0 : e) * M + global_row) * rb;
                    b[rr][kk] = global_row < M && logical < K ? value<TYPE>(ur, logical) : 0;
                }
                const unsigned ti = t0 + rr;
                const int pp = EXPERT && ti < count ? lists[(uint64_t)e * cap + ti] : (int)ti;
                const unsigned tt = EXPERT ? pp / NS : ti, ss = EXPERT ? pp % NS : 0;
                const uint64_t xx = DOWN && EXPERT ? (uint64_t)tt * NO + ss : tt;
                v[rr][kk] = ti < count && logical < K ? x[xx * K + logical] : 0;
            }
            __syncthreads();
            #pragma unroll
            for (unsigned k = 0; k < 32; k++) {
                acc += a[r][k] * v[c][k];
                if (EXPERT && !DOWN) up += b[r][k] * v[c][k];
            }
            __syncthreads();
        }
        if (row < M && item < count) {
            const uint64_t op = EXPERT ? (uint64_t)tok * NO + slot : item;
            out[op * M + row] = EXPERT && !DOWN ? silu(acc) * up : acc;
        }
    }
}

__global__ void expert_tiles(unsigned *prefix, const int *counts, unsigned NE, unsigned nt) {
    unsigned n = 0;
    prefix[0] = 0;
    for (unsigned e = 0; e < NE; e++) {
        n += ((unsigned)counts[e]+nt-1)/nt;
        prefix[e+1] = n;
    }
}

/* Two TF32 components retain the fine part of each FP32 operand. Keep the
 * correction products in their own accumulator: repeatedly adding them to
 * the much larger leading product loses their precision on tensor cores. */
template<unsigned TYPE>
__global__ void matrix_tc(float *out, const float *x, const char *w0,
        unsigned T, unsigned K, unsigned M, uint64_t rb) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32, r0 = blockIdx.x*64;
    /* Padding separates the banks of adjacent rows in the TF32 fragment
     * loads. The leading planes also hold the completed output tiles. */
    __shared__ __align__(32) float ah[64][36], al[64][36];
    __shared__ __align__(32) float bh[16][36], bl[16][36];
    for (unsigned t0 = blockIdx.z*16; t0 < T; t0 += gridDim.z*16) {
        wm::fragment<wm::accumulator,16,16,8,float> acc, corr, total;
        wm::fill_fragment(acc,0);
        wm::fill_fragment(corr,0);
        wm::fill_fragment(total,0);
        for (unsigned k0 = 0; k0 < K; k0 += 32) {
            for (unsigned j = tid; j < 64*32; j += 128) {
                const unsigned r = j/32, kk = j%32, row = r0+r, col = k0+kk;
                const uint64_t off = (uint64_t)row*rb;
                const float a = row < M && col < K ? value<TYPE>(w0+off,col) : 0;
                ah[r][kk] = wm::__float_to_tf32(a);
                al[r][kk] = wm::__float_to_tf32(a-ah[r][kk]);
            }
            for (unsigned j = tid; j < 16*32; j += 128) {
                const unsigned item = t0+j/32, kk = j%32, col = k0+kk;
                const float b = item < T && col < K ? x[(uint64_t)item*K+col] : 0;
                bh[j/32][kk] = wm::__float_to_tf32(b);
                bl[j/32][kk] = wm::__float_to_tf32(b-bh[j/32][kk]);
            }
            __syncthreads();
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 8) {
                wm::fragment<wm::matrix_a,16,16,8,wm::precision::tf32,wm::row_major> a, alo;
                wm::fragment<wm::matrix_b,16,16,8,wm::precision::tf32,wm::col_major> b, blo;
                wm::load_matrix_sync(a,&ah[warp*16][k],36);
                wm::load_matrix_sync(alo,&al[warp*16][k],36);
                wm::load_matrix_sync(b,&bh[0][k],36);
                wm::load_matrix_sync(blo,&bl[0][k],36);
                wm::mma_sync(corr,alo,blo,corr);
                wm::mma_sync(corr,alo,b,corr);
                wm::mma_sync(corr,a,blo,corr);
                wm::mma_sync(acc,a,b,acc);
            }
            __syncthreads();
            /* Bound tensor-core accumulation depth. CUDA FP32 adds the
             * partial sums, avoiding drift on long HC projection rows. */
            if ((k0+32)%256 == 0 || k0+32 >= K) {
                for (unsigned i = 0; i < acc.num_elements; i++) {
                    total.x[i] += acc.x[i] + corr.x[i];
                }
                wm::fill_fragment(acc,0);
                wm::fill_fragment(corr,0);
            }
        }
        wm::store_matrix_sync(&ah[warp*16][0],total,36,wm::mem_row_major);
        __syncthreads();
        for (unsigned j = tid; j < 64*16; j += 128) {
            const unsigned row = r0+j/16, item = t0+j%16;
            if (row < M && item < T) out[(uint64_t)item*M+row] = ah[j/16][j%16];
        }
        __syncthreads();
    }
#endif
}

__device__ __forceinline__ void mma_tf32(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

template<unsigned TYPE, bool DOWN, unsigned NC>
__global__ void matrix_reg(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, const unsigned *tiles, unsigned NE,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, uint64_t rb,
        const char *const *routed0, const char *const *routed1) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x&31, warp = threadIdx.x/32;
    const unsigned row_tiles = (M+31)/32, job = blockIdx.x/row_tiles;
    if (job >= tiles[NE]) return;
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e = mid+1;
        else end = mid;
    }
    if (routed0) { w0 = routed0[e]; if (!DOWN) w1 = routed1[e]; }
    const unsigned count = counts[e], t0 = (job-tiles[e])*16*NC;
    const unsigned r0 = (blockIdx.x%row_tiles)*32+(warp%2)*16, c0 = t0+(warp/2)*8*NC;
    if (r0 >= M || c0 >= count) return;
    float acc[NC][4] = {}, corr[NC][4] = {}, total[NC][4] = {};
    float uacc[NC][4] = {}, ucorr[NC][4] = {}, utotal[NC][4] = {};
    const float *xp[NC];
    #pragma unroll
    for (unsigned nc = 0; nc < NC; nc++) {
        const unsigned item = c0+nc*8+lane/4;
        const unsigned pair = item < count ? lists[(uint64_t)e*cap+item] : 0;
        xp[nc] = x+(DOWN ? (uint64_t)(pair/NS)*NO+pair%NS : pair/NS)*K;
    }
    for (unsigned k0 = 0; k0 < K; k0 += 8) {
        unsigned a[4], al[4], u[4], ul[4], b[2], bl[2];
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = r0+lane/4+(i%2)*8, k = k0+lane%4+(i/2)*4;
            const uint64_t off = ((uint64_t)(routed0 ? 0 : e)*M+r)*rb;
            const float v = r < M && k < K ? value<TYPE>(w0+off,k,grid_table,sign_table) : 0;
            const float hi = nvcuda::wmma::__float_to_tf32(v);
            a[i] = __float_as_uint(hi);
            al[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            if (!DOWN) {
                const float v = r < M && k < K ? value<TYPE>(w1+off,k,grid_table,sign_table) : 0;
                const float hi = nvcuda::wmma::__float_to_tf32(v);
                u[i] = __float_as_uint(hi);
                ul[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            }
        }
        #pragma unroll
        for (unsigned nc = 0; nc < NC; nc++) {
            if (c0+nc*8 >= count) continue;
            const unsigned item = c0+nc*8+lane/4;
            #pragma unroll
            for (unsigned i = 0; i < 2; i++) {
                const unsigned k = k0+lane%4+i*4;
                const float v = item < count && k < K ? xp[nc][k] : 0;
                const float hi = nvcuda::wmma::__float_to_tf32(v);
                b[i] = __float_as_uint(hi);
                bl[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            }
            mma_tf32(corr[nc],al,bl);
            mma_tf32(corr[nc],al,b);
            mma_tf32(corr[nc],a,bl);
            mma_tf32(acc[nc],a,b);
            if (!DOWN) {
                mma_tf32(ucorr[nc],ul,bl);
                mma_tf32(ucorr[nc],ul,b);
                mma_tf32(ucorr[nc],u,bl);
                mma_tf32(uacc[nc],u,b);
            }
            if ((k0+8)%256 == 0 || k0+8 >= K) {
                #pragma unroll
                for (unsigned i = 0; i < 4; i++) {
                    total[nc][i] += acc[nc][i]+corr[nc][i];
                    acc[nc][i] = corr[nc][i] = 0;
                    if (!DOWN) { utotal[nc][i] += uacc[nc][i]+ucorr[nc][i]; uacc[nc][i] = ucorr[nc][i] = 0; }
                }
            }
        }
    }
    #pragma unroll
    for (unsigned nc = 0; nc < NC; nc++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned row = r0+lane/4+(i/2)*8, item = c0+nc*8+(lane%4)*2+(i%2);
            if (row < M && item < count) {
                const unsigned pair = lists[(uint64_t)e*cap+item];
                out[((uint64_t)(pair/NS)*NO+pair%NS)*M+row] = DOWN ? total[nc][i] : silu(total[nc][i])*utotal[nc][i];
            }
        }
    }
#endif
}

/* Match the half operands of the production Metal expert tiles. Products
 * accumulate in FP32; only the matrix operands are rounded to half. */
template<unsigned TYPE, bool DOWN, unsigned NT, unsigned NR = 64>
__global__ void matrix_half_tile(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, const unsigned *tiles, unsigned NE,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, uint64_t rb,
        const char *const *routed0, const char *const *routed1) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32, nr = (M+NR-1)/NR, job = blockIdx.x/nr;
    if (job >= tiles[NE]) return;
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e = mid+1; else end = mid;
    }
    if (routed0) { w0 = routed0[e]; if (!DOWN) w1 = routed1[e]; }
    const unsigned count = counts[e], t0 = (job-tiles[e])*NT, r0 = (blockIdx.x%nr)*NR;
    const unsigned wr = warp%(NR/16), wc = warp/(NR/16);
    constexpr unsigned NC = NT/(8/(NR/16));
    union Tile {
        __half ab[(NR+(DOWN ? 0 : NR)+NT)*72];
        float c[NR][NT];
    };
    __shared__ __align__(32) Tile tile;
    __half (*a)[72] = (__half (*)[72])tile.ab;
    __half (*u)[72] = a+NR;
    __half (*b)[72] = a+NR+(DOWN ? 0 : NR);
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = tid; i < 256; i += 256) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = tid; i < 128; i += 256) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    wm::fragment<wm::accumulator,16,16,16,float> acc[NC/16], up[NC/16];
    #pragma unroll
    for (unsigned j = 0; j < NC/16; j++) {
        wm::fill_fragment(acc[j],0);
        if (!DOWN) wm::fill_fragment(up[j],0);
    }
    for (unsigned k0 = 0; k0 < K; k0 += 64) {
        for (unsigned i = tid*4; i < NR*64; i += 256*4) {
            const unsigned row = r0+i/64, k = k0+i%64;
            const uint64_t off = ((uint64_t)(routed0 ? 0 : e)*M+row)*rb;
            const float4 av = row < M && k < K ? value4<TYPE>(w0+off,k,grid_table,sign_table) : make_float4(0,0,0,0);
            *(__half2 *)&a[i/64][i%64] = __floats2half2_rn(av.x,av.y);
            *(__half2 *)&a[i/64][i%64+2] = __floats2half2_rn(av.z,av.w);
            if (!DOWN) {
                const float4 uv = row < M && k < K ? value4<TYPE>(w1+off,k,grid_table,sign_table) : make_float4(0,0,0,0);
                *(__half2 *)&u[i/64][i%64] = __floats2half2_rn(uv.x,uv.y);
                *(__half2 *)&u[i/64][i%64+2] = __floats2half2_rn(uv.z,uv.w);
            }
        }
        for (unsigned i = tid; i < NT*64; i += 256) {
            const unsigned item = t0+i/64, k = k0+i%64;
            const unsigned pair = item < count ? lists[(uint64_t)e*cap+item] : 0;
            const uint64_t row = DOWN ? (uint64_t)(pair/NS)*NO+pair%NS : pair/NS;
            b[i/64][i%64] = __float2half_rn(item < count && k < K ? x[row*K+k] : 0);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned k = 0; k < 64; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major> af, uf;
            wm::load_matrix_sync(af,&a[wr*16][k],72);
            if (!DOWN) wm::load_matrix_sync(uf,&u[wr*16][k],72);
            #pragma unroll
            for (unsigned j = 0; j < NC/16; j++) {
                wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major> bf;
                wm::load_matrix_sync(bf,&b[wc*NC+j*16][k],72);
                wm::mma_sync(acc[j],af,bf,acc[j]);
                if (!DOWN) wm::mma_sync(up[j],uf,bf,up[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned j = 0; j < NC/16; j++) {
        if (!DOWN) for (unsigned i = 0; i < acc[j].num_elements; i++)
            acc[j].x[i] = silu(acc[j].x[i])*up[j].x[i];
        wm::store_matrix_sync(&tile.c[wr*16][wc*NC+j*16],acc[j],NT,wm::mem_row_major);
    }
    __syncthreads();
    for (unsigned i = tid; i < NR*NT; i += 256) {
        const unsigned row = r0+i/NT, item = t0+i%NT;
        if (row < M && item < count) {
            const unsigned pair = lists[(uint64_t)e*cap+item];
            out[((uint64_t)(pair/NS)*NO+pair%NS)*M+row] = tile.c[i/NT][i%NT];
        }
    }
#endif
}

static int matrix_dispatch(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, unsigned type, unsigned NE, unsigned T,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, bool down,
        const char *const *routed0 = NULL, const char *const *routed1 = NULL,
        unsigned active_pairs = 0, unsigned active_experts = 0) {
    const uint64_t pairs = active_pairs ? active_pairs : (uint64_t)T * NS;
    const unsigned padding = active_experts ? active_experts : NE;
    const dim3 grid((M + 15) / 16, lists ? NE : 1, std::min(8u, (T + 15) / 16));
    const uint64_t rb = expert_row_bytes(type, K);
    if (!rb) return 0;
    const bool fp32_mixed = type == 20 || type == 23;
    if (!fp32_mixed && ds4_cuda_attn_tokentile_arch_ok() && !getenv("DS4_CUDA_NO_TF32")) {
        /* The mixed-quant oracle exceeds its FP32 tolerance when Q5_K/Q6_K
         * expert tiles round both operands to FP16. */
        const bool default_tf32 = type == 13 || type == 14;
        if (lists && !g_quality_mode && !ds4_env_flag_enabled("DS4_CUDA_QWEN4_MOE_TF32", default_tf32) &&
            (type == 16 || type == 10 || type == 12 || type == 13 || type == 14 || type == 39)) {
            const unsigned nt = T >= 2048 ? 64 : 32;
            unsigned *tiles = (unsigned *)cuda_tmp_alloc(((uint64_t)NE+1)*4,"Qwen expert tiles");
            if (!tiles) return 0;
            expert_tiles<<<1,1,0,cuda_decode_stream()>>>(tiles,counts,NE,nt);
            if (!launched()) return 0;
            /* Wider rows reuse activations; Q2_K down is faster at 64 rows. */
            const unsigned nr = nt == 64 && type != 10 ? 128 : 64;
            const uint64_t blocks = ((pairs+nt-1)/nt+padding)*((M+nr-1)/nr);
            if (blocks > INT_MAX) return 0;
#define QWEN_HALF(TYPE, DOWN) \
            if (nt == 64) matrix_half_tile<TYPE,DOWN,64,(TYPE == 10 ? 64 : 128)><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb,routed0,routed1); \
            else matrix_half_tile<TYPE,DOWN,32><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb,routed0,routed1)
#define QWEN_HALF_TYPE(TYPE) case TYPE: if (down) { QWEN_HALF(TYPE,true); } else { QWEN_HALF(TYPE,false); } break
            switch (type) { QWEN_HALF_TYPE(16); QWEN_HALF_TYPE(10); QWEN_HALF_TYPE(12); QWEN_HALF_TYPE(13); QWEN_HALF_TYPE(14); QWEN_HALF_TYPE(39); }
#undef QWEN_HALF_TYPE
#undef QWEN_HALF
            return launched();
        }
        unsigned *tiles = NULL;
        dim3 tcgrid((M+63)/64,1,std::min(8u,(T+15)/16));
        if (lists) {
            tiles = (unsigned *)cuda_tmp_alloc(((uint64_t)NE+1)*4,"Qwen expert tile schedule");
            if (!tiles) return 0;
            expert_tiles<<<1,1,0,cuda_decode_stream()>>>(tiles,counts,NE,32);
            if (!launched()) return 0;
            const uint64_t jobs = (pairs+31)/32+padding;
            const uint64_t blocks = jobs*((M+31)/32);
            if (blocks > INT_MAX) return 0;
            tcgrid = dim3((unsigned)blocks,1,1);
        }
#define QWEN_TC(TYPE) case TYPE: \
        if (!lists) matrix_tc<TYPE><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,T,K,M,rb); \
        else if (down) matrix_reg<TYPE,true,2><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb,routed0,routed1); \
        else matrix_reg<TYPE,false,2><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb,routed0,routed1); break
        switch (type) {
        QWEN_TC(0); QWEN_TC(1); QWEN_TC(2); QWEN_TC(8); QWEN_TC(10);
        QWEN_TC(12); QWEN_TC(13); QWEN_TC(14); QWEN_TC(16); QWEN_TC(30); QWEN_TC(39);
        default: return 0;
        }
#undef QWEN_TC
        return launched();
    }
#define QWEN_MM(TYPE) case TYPE: \
    if (!lists) matrix<TYPE,false,false><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb,routed0,routed1); \
    else if (down) matrix<TYPE,true,true><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb,routed0,routed1); \
    else matrix<TYPE,false,true><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb,routed0,routed1); break
    switch (type) {
    QWEN_MM(0); QWEN_MM(1); QWEN_MM(2); QWEN_MM(8); QWEN_MM(10);
    QWEN_MM(12); QWEN_MM(13); QWEN_MM(14); QWEN_MM(16);
    QWEN_MM(20); QWEN_MM(23); QWEN_MM(30); QWEN_MM(39);
    default: return 0;
    }
#undef QWEN_MM
    return launched();
}

template<unsigned TYPE>
__device__ __forceinline__ float dot(const char *row, const float *x, unsigned n,
        const uint64_t *grid, const uint8_t *signs) {
    if (TYPE == 14) return dot_q6_k<false>(row, NULL, x, n).x;
    float acc = 0;
    if (TYPE == 1 && !(n%4) && !((uintptr_t)x&15) && !((uintptr_t)row&7)) {
        for (unsigned i = (threadIdx.x&31)*4; i < n; i += 128) {
            const float4 w = value4<TYPE>(row,i,grid,signs), v = *(const float4 *)(x+i);
            acc += w.x*v.x; acc += w.y*v.y; acc += w.z*v.z; acc += w.w*v.w;
        }
    } else {
        for (unsigned i = threadIdx.x & 31; i < n; i += 32) acc += value<TYPE>(row, i, grid, signs) * x[i];
    }
    return sum(acc);
}

template<unsigned TYPE>
__global__ void matvec(float *out, const char *w, const float *x,
                       unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, tok = blockIdx.y;
    if (row >= M) return;
    const float v = dot<TYPE>(w + row * stride, x + (uint64_t)tok * K, K);
    if (!(threadIdx.x & 31)) out[(uint64_t)tok * M + row] = v;
}

template<unsigned TYPE, unsigned ROWS, unsigned WIDTH = 0>
__global__ void matvec_rows(float *out, const char *w, const float *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    float a[ROWS] = {};
    const char *wr = w+(uint64_t)row*stride;
    if (TYPE == 1 && !(K%4) && !((uintptr_t)x&15) && !((uintptr_t)wr&7)) {
        for (unsigned i = lane*4; i < K; i += 128) {
            const float4 v = value4<TYPE>(wr,i,NULL,NULL);
            #pragma unroll
            for (unsigned t = 0; t < ROWS; t++) if (t < T) {
                const float4 xv = *(const float4 *)(x+(uint64_t)t*K+i);
                a[t] += v.x*xv.x; a[t] += v.y*xv.y; a[t] += v.z*xv.z; a[t] += v.w*xv.w;
            }
        }
    } else {
        /* Specialize the trip count, retaining the original lane order. */
        constexpr int factor = WIDTH ? 4 : 1;
        #pragma unroll factor
        for (unsigned i = lane; i < (WIDTH ? WIDTH : K); i += 32) {
            const float v = value<TYPE>(wr,i);
            #pragma unroll
            for (unsigned t = 0; t < ROWS; t++) if (t < T) a[t] += v*x[(uint64_t)t*K+i];
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(a[t]);
        if (!lane) out[(uint64_t)t*M+row] = v;
    }
}

template<unsigned ROWS>
__global__ void matvec_q8(float *out, const char *w, const float *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    const char *wr = w+(uint64_t)row*stride;
    float acc[ROWS] = {};
    for (unsigned i = lane*4; i < K; i += 128) {
        const char *b = wr+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        const unsigned q01 = q[0], q23 = q[1];
        #pragma unroll
        for (unsigned t = 0; t < ROWS; t++) if (t < T) {
            const float4 v = *(const float4 *)(x+(uint64_t)t*K+i);
            float part = (float)(int8_t)q01*v.x;
            part += (float)(int8_t)(q01>>8)*v.y;
            part += (float)(int8_t)q23*v.z;
            part += (float)(int8_t)(q23>>8)*v.w;
            acc[t] += part*scale;
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(acc[t]);
        if (!lane) out[(uint64_t)t*M+row] = v;
    }
}

static int matvec_dispatch(float *out, const char *w, const float *x,
                           unsigned type, unsigned T, unsigned K, unsigned M) {
    const dim3 grid((M + 3) / 4, T);
    const uint64_t stride = row_bytes(type, K);
    if (!stride) return 0;
    if (type == 8 && T <= 8 && !((uintptr_t)x&15)) {
#define QWEN_Q8_ROWS(N) matvec_q8<N><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride)
        if (T == 1) { QWEN_Q8_ROWS(1); }
        else if (T == 2) { QWEN_Q8_ROWS(2); }
        else if (T <= 4) { QWEN_Q8_ROWS(4); }
        else { QWEN_Q8_ROWS(8); }
#undef QWEN_Q8_ROWS
        return launched();
    }
    if (type == 30 && T <= 2 && ds4_env_flag_enabled("DS4_CUDA_QWEN4_BF16_UNROLL", 0)) {
#define QWEN_BF16_WIDTH(N) case N: \
        if (T == 1) matvec_rows<30,1,N><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
        else matvec_rows<30,2,N><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
        return launched()
        switch (K) {
            QWEN_BF16_WIDTH(2048);
            QWEN_BF16_WIDTH(4096);
            QWEN_BF16_WIDTH(8192);
        }
#undef QWEN_BF16_WIDTH
    }
#define QWEN_MV(TYPE) case TYPE: \
    if (T == 2) matvec_rows<TYPE,2><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else if (T > 2 && T <= 4) matvec_rows<TYPE,4><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else if (T > 4 && T <= 8) matvec_rows<TYPE,8><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else matvec<TYPE><<<grid,128,0,cuda_decode_stream()>>>(out,w,x,K,M,stride); break
    switch (type) {
    QWEN_MV(0); QWEN_MV(1); QWEN_MV(2); QWEN_MV(8); QWEN_MV(10);
    QWEN_MV(12); QWEN_MV(13); QWEN_MV(14); QWEN_MV(16);
    QWEN_MV(20); QWEN_MV(23); QWEN_MV(30); QWEN_MV(39);
    default: return 0;
    }
#undef QWEN_MV
    return launched();
}

template<unsigned TYPE>
__global__ void unpack(float *out, const char *w, unsigned K, unsigned M, uint64_t rb) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i < (uint64_t)K*M) out[i] = value<TYPE>(w+(i/K)*rb,i%K);
}

/* Power-of-two row scaling protects half range. Preserve the residual too,
 * so dense projections retain substantially more than half precision. */
template<unsigned TYPE>
__global__ void pack_half_components(float *scales, __half *hi, __half *lo,
        const char *x, unsigned K, uint64_t rb) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    __shared__ float maxima[256], inv;
    float mx = 0;
    for (unsigned k = tid; k < K; k += 256) mx = fmaxf(mx,fabsf(value<TYPE>(x+(uint64_t)row*rb,k)));
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (tid < d) maxima[tid] = fmaxf(maxima[tid],maxima[tid+d]);
        __syncthreads();
    }
    if (!tid) {
        const int e = maxima[0] > 0 ? max(-120,min(120,(int)((__float_as_uint(maxima[0])>>23)&255)-127)) : 0;
        inv = ldexpf(1,-e); scales[row] = ldexpf(1,e);
    }
    __syncthreads();
    for (unsigned k = tid; k < K; k += 256) {
        const float v = value<TYPE>(x+(uint64_t)row*rb,k)*inv;
        const __half h = __float2half_rn(v);
        hi[(uint64_t)row*K+k] = h;
        lo[(uint64_t)row*K+k] = __float2half_rn((v-__half2float(h))*4096);
    }
}

__global__ void dense_rescale(float *out, const float *scales,
        unsigned M, unsigned N) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i < (uint64_t)M*N) out[i] *= scales[i/M];
}

/* Short projections reuse the weights for both activation components.
 * Keep separate FP32 sums and the same scaled residual as the cuBLAS path. */
__global__ void dense_f16_components(float *out, const __half *xh, const __half *xl,
        const __half *w, const float *scales, unsigned T, unsigned K, unsigned M) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32;
    const unsigned m0 = blockIdx.x*64, t0 = blockIdx.y*64;
    union Tile { __half data[3][64][72]; float result[64][64]; };
    __shared__ __align__(32) Tile tile;
    wm::fragment<wm::accumulator,16,16,16,float> hi[2], lo[2];
    for (unsigned j = 0; j < 2; j++) {
        wm::fill_fragment(hi[j],0);
        wm::fill_fragment(lo[j],0);
    }
    for (unsigned k0 = 0; k0 < K; k0 += 64) {
        for (unsigned i = tid*8; i < 4096; i += 2048) {
            const unsigned r = i/64, k = i%64;
            const bool valid_w = m0+r < M, valid_x = t0+r < T;
            tt_cp_async_16B(&tile.data[0][r][k],w+((uint64_t)(valid_w ? m0+r : 0))*K+k0+k,valid_w);
            tt_cp_async_16B(&tile.data[1][r][k],xh+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
            tt_cp_async_16B(&tile.data[2][r][k],xl+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        for (unsigned k = 0; k < 64; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major> a;
            wm::load_matrix_sync(a,&tile.data[0][(warp%4)*16][k],72);
            for (unsigned j = 0; j < 2; j++) {
                wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major> b, c;
                wm::load_matrix_sync(b,&tile.data[1][(warp/4)*32+j*16][k],72);
                wm::load_matrix_sync(c,&tile.data[2][(warp/4)*32+j*16][k],72);
                wm::mma_sync(hi[j],a,b,hi[j]);
                wm::mma_sync(lo[j],a,c,lo[j]);
            }
        }
        __syncthreads();
    }
    for (unsigned j = 0; j < 2; j++) {
        for (unsigned i = 0; i < hi[j].num_elements; i++) hi[j].x[i] += lo[j].x[i]*0x1p-12f;
        wm::store_matrix_sync(&tile.result[(warp%4)*16][(warp/4)*32+j*16],hi[j],64,wm::mem_row_major);
    }
    __syncthreads();
    for (unsigned i = tid; i < 4096; i += 256) {
        const unsigned m = m0+i%64, t = t0+i/64;
        if (m < M && t < T) out[(uint64_t)t*M+m] = tile.result[i%64][i/64]*scales[t];
    }
#endif
}

static int dense_f16_blas(float *out, const float *x, const __half *w,
        unsigned T, unsigned K, unsigned M) {
    const uint64_t xn = (uint64_t)T*K;
    __half *hi = (__half *)cuda_tmp_alloc((xn+T)*4, "Qwen F16 projection scratch");
    if (!hi) return 0;
    __half *lo = hi+xn;
    float *scales = (float *)(lo+xn);
    pack_half_components<0><<<T,256,0,cuda_decode_stream()>>>(scales,hi,lo,(const char *)x,K,(uint64_t)K*4);
    if (!launched()) return 0;
    if (K <= 512 && K%64 == 0 && T >= 32 && ds4_cuda_attn_tokentile_arch_ok()) {
        dense_f16_components<<<dim3((M+63)/64,(T+63)/64),256,0,cuda_decode_stream()>>>(out,hi,lo,w,scales,T,K,M);
        return launched();
    }
    const float zero = 0, one = 1, low = 0x1p-12f;
    if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                M,T,K,&low,w,CUDA_R_16F,K,lo,CUDA_R_16F,K,&zero,out,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "Qwen F16 residual projection") ||
        !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                M,T,K,&one,w,CUDA_R_16F,K,hi,CUDA_R_16F,K,&one,out,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "Qwen F16 leading projection")) return 0;
    dense_rescale<<<((uint64_t)M*T+255)/256,256,0,cuda_decode_stream()>>>(out,scales,M,T);
    return launched();
}

__global__ void dense_rescale2(float *out, const float *xs, const float *ws,
        unsigned M, unsigned T, unsigned stride) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i < (uint64_t)M*T) {
        const uint64_t dst = (i/M)*stride+i%M;
        out[dst] = out[dst]*xs[i/M]*ws[i%M];
    }
}

/* Single-pass warp-coalesced Q8_0 -> (hi, lo) half splitter: computes a safe
 * power-of-two row scale from block scales (128 * max|d|) without scanning qs
 * twice, then unpacks each 32-element block coalesced per warp. */
__global__ void pack_q8_half_components(float *scales, __half *hi, __half *lo,
        const char *w, unsigned K, uint64_t rb) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const unsigned n_blks = K / 32u;
    const char *wr = w + (uint64_t)row * rb;
    __shared__ float maxima[256], inv;
    float mx = 0.0f;
    for (unsigned b = tid; b < n_blks; b += 256u) {
        const float d = fabsf(__half2float(*(const __half *)(wr + (uint64_t)b * 34u)));
        mx = fmaxf(mx, d * 128.0f);
    }
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned d = 128u; d; d >>= 1u) {
        if (tid < d) maxima[tid] = fmaxf(maxima[tid], maxima[tid + d]);
        __syncthreads();
    }
    if (!tid) {
        const int e = maxima[0] > 0.0f
            ? max(-120, min(120, (int)((__float_as_uint(maxima[0]) >> 23) & 255) - 127)) : 0;
        inv = ldexpf(1.0f, -e);
        scales[row] = ldexpf(1.0f, e);
    }
    __syncthreads();
    const unsigned warp = tid >> 5u, lane = tid & 31u;
    const float row_inv = inv;
    for (unsigned b = warp; b < n_blks; b += 8u) {
        const char *blk = wr + (uint64_t)b * 34u;
        const float d_scaled = __half2float(*(const __half *)blk) * row_inv;
        const float v = d_scaled * (float)((const int8_t *)blk)[2u + lane];
        const __half h = __float2half_rn(v);
        const uint64_t dst = (uint64_t)row * K + (uint64_t)b * 32u + lane;
        hi[dst] = h;
        lo[dst] = __float2half_rn((v - __half2float(h)) * 4096.0f);
    }
}

static int dense_q8_blas(float *out, const float *x, const char *w,
        unsigned T, unsigned K, unsigned M) {
    const unsigned bound = (unsigned)std::max(UINT64_C(1), (UINT64_C(32) << 20) / ((uint64_t)K * 4u));
    const unsigned tile = std::min(M, bound >= 64 ? bound / 64 * 64 : bound);
    const unsigned t_chunk = std::min(T, 2048u);
    const uint64_t xn = (uint64_t)t_chunk * K, wn = (uint64_t)tile * K;
    __half *xh = (__half *)cuda_tmp_alloc((xn + wn + t_chunk + tile) * 4u, "Qwen Q8 projection scratch");
    if (!xh) return 0;
    __half *xl = xh + xn, *wh = xl + xn, *wl = wh + wn;
    float *xs = (float *)(wl + wn), *ws = xs + t_chunk;
    const float zero = 0.0f, one = 1.0f, low = 0x1p-12f;
    const uint64_t rb = row_bytes(8, K);
    /* Unpack each Q8_0 weight tile once across up to 2048 tokens while keeping
     * exact 256-row cuBLAS GEMM slices for chunk-invariant FP32 precision. */
    for (unsigned t_base = 0; t_base < T; t_base += t_chunk) {
        const unsigned tc = std::min(t_chunk, T - t_base);
        pack_half_components<0><<<tc, 256, 0, cuda_decode_stream()>>>(
            xs, xh, xl, (const char *)(x + (uint64_t)t_base * K), K, (uint64_t)K * 4u);
        if (!launched()) return 0;
        for (unsigned r = 0; r < M; r += tile) {
            const unsigned n = std::min(tile, M - r);
            pack_q8_half_components<<<n, 256, 0, cuda_decode_stream()>>>(
                ws, wh, wl, w + (uint64_t)r * rb, K, rb);
            if (!launched()) return 0;
            for (unsigned t0 = 0; t0 < tc; t0 += 256u) {
                const unsigned sub_t = std::min(256u, tc - t0);
                const __half *xh_s = xh + (uint64_t)t0 * K;
                const __half *xl_s = xl + (uint64_t)t0 * K;
                float *out_s = out + (uint64_t)(t_base + t0) * M + r;
                if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N,
                        n, sub_t, K, &low, wl, CUDA_R_16F, K, xh_s, CUDA_R_16F, K, &zero, out_s, CUDA_R_32F, M,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "Qwen Q8 weight residual") ||
                    !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N,
                        n, sub_t, K, &low, wh, CUDA_R_16F, K, xl_s, CUDA_R_16F, K, &one, out_s, CUDA_R_32F, M,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "Qwen Q8 input residual") ||
                    !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N,
                        n, sub_t, K, &one, wh, CUDA_R_16F, K, xh_s, CUDA_R_16F, K, &one, out_s, CUDA_R_32F, M,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "Qwen Q8 leading product")) return 0;
                dense_rescale2<<<((uint64_t)n * sub_t + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
                    out_s, xs + t0, ws, n, sub_t, M);
                if (!launched()) return 0;
            }
        }
    }
    return 1;
}

/* Bound the temporary weight expansion instead of retaining an FP32 copy
 * of each projection. cuBLAS uses FP32 math, including FP32 activations. */
static int dense_blas(float *out, const float *x, const char *w,
        unsigned type, unsigned T, unsigned K, unsigned M) {
    const unsigned tile = std::min(M, (unsigned)std::max(UINT64_C(1), (UINT64_C(64)*1024*1024)/((uint64_t)K*4)));
    float *scratch = type ? (float *)cuda_tmp_alloc((uint64_t)tile*K*4, "Qwen dense FP32 tile") : NULL;
    if (type && !scratch) return 0;
    const uint64_t rb = row_bytes(type,K);
    const float alpha = 1, beta = 0;
    for (unsigned r = 0; r < M; r += tile) {
        const unsigned n = std::min(tile,M-r);
        const float *wf = type ? scratch : (const float *)w+(uint64_t)r*K;
        if (type) {
#define QWEN_UNPACK(TYPE) case TYPE: unpack<TYPE><<<((uint64_t)n*K+255)/256,256,0,cuda_decode_stream()>>>(scratch,w+(uint64_t)r*rb,K,n,rb); break
            switch (type) {
            QWEN_UNPACK(1); QWEN_UNPACK(2); QWEN_UNPACK(8); QWEN_UNPACK(10);
            QWEN_UNPACK(12); QWEN_UNPACK(13); QWEN_UNPACK(14); QWEN_UNPACK(16);
            QWEN_UNPACK(20); QWEN_UNPACK(23); QWEN_UNPACK(30); QWEN_UNPACK(39);
            default: return 0;
            }
#undef QWEN_UNPACK
            if (!launched()) return 0;
        }
        if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&alpha,wf,CUDA_R_32F,K,x,CUDA_R_32F,K,&beta,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT), "Qwen FP32 projection")) return 0;
    }
    return 1;
}

/* cuBLAS may choose a different reduction when its column dimension grows.
 * Preserve the qualified 256-row projection geometry while routed MoE still
 * reuses expert transfers over the complete forward batch. */
static int dense_project(float *out, const float *x, const char *w,
        unsigned type, unsigned T, unsigned K, unsigned M) {
    if (type == 8 && T >= 32 && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && !getenv("DS4_CUDA_NO_TF32"))
        return dense_q8_blas(out,x,w,T,K,M);
    if (T > 256u) {
        for (unsigned t = 0; t < T; t += 256u)
            if (!dense_project(out+(uint64_t)t*M, x+(uint64_t)t*K, w, type,
                               std::min(256u,T-t), K, M)) return 0;
        return 1;
    }
    if (T <= 8u) return matvec_dispatch(out,w,x,type,T,K,M);
    if (type == 1 && T >= 32 && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && !getenv("DS4_CUDA_NO_TF32"))
        return dense_f16_blas(out,x,(const __half *)w,T,K,M);
    if (g_cublas_ready && T >= 32 && K <= INT_MAX && M <= INT_MAX && T <= INT_MAX)
        return dense_blas(out,x,w,type,T,K,M);
    return matrix_dispatch(out,x,w,NULL,NULL,NULL,type,1,T,1,1,K,M,0,false);
}

template<bool GROUPED>
__global__ void mtp_stage(float *cat, const float *e, const float *R,
        const float *ge, const float *gh, unsigned E, unsigned hc, float eps) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const bool emb = row == 0;
    const float *src = emb ? e : R + (uint64_t)(row - 1) * E;
    const unsigned n = (emb || GROUPED) ? E : E * hc;
    const float *rs = (emb || GROUPED) ? src : R;
    __shared__ float red[32];
    float ss = 0;
    for (unsigned i = tid; i < n; i += blockDim.x) ss += rs[i] * rs[i];
    const float inv = rsqrtf(block_sum(ss, red) / n + eps);
    const float *g = emb ? ge : gh + (uint64_t)(row - 1) * E;
    float *o = cat + (uint64_t)row * 2 * E;
    for (unsigned i = tid; i < E; i += blockDim.x) {
        o[(emb ? 0 : E) + i] = src[i] * inv * g[i];
        o[(emb ? E : 0) + i] = 0;
    }
}

__global__ void mtp_combine(float *out, const float *proj, unsigned E, unsigned hc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E * hc) out[i] = proj[i % E] + proj[E + i];
}

struct max_pair { float value; int index; };
template<bool FINISH>
__global__ void argmax(int *out, max_pair *scratch, const float *logits, unsigned n) {
    const unsigned tid = threadIdx.x;
    __shared__ max_pair best[256];
    max_pair v = {-1e30f, 0};
    for (unsigned i = (FINISH ? 0 : blockIdx.x * 4096) + tid;
         i < (FINISH ? n : min(n, (blockIdx.x + 1) * 4096)); i += 256) {
        const max_pair p = FINISH ? scratch[i] : max_pair{logits[i], (int)i};
        if (p.value > v.value || (p.value == v.value && p.index < v.index)) v = p;
    }
    best[tid] = v;
    __syncthreads();
    for (unsigned s = 128; s; s /= 2) {
        if (tid < s) {
            const max_pair p = best[tid + s], q = best[tid];
            if (p.value > q.value || (p.value == q.value && p.index < q.index)) best[tid] = p;
        }
        __syncthreads();
    }
    if (!tid) { if (FINISH) *out = best[0].index; else scratch[blockIdx.x] = best[0]; }
}

/* Auxiliary statistics for a full-vocabulary greedy draft. Leave the
 * argmax (including its tie rule) untouched and reuse its scalar readback. */
__global__ void draft_confidence(int *out, const float *logits, unsigned n) {
    __shared__ float mass[256], runner[256];
    const unsigned tid = threadIdx.x, winner = (unsigned)out[0];
    const float top = logits[winner];
    float sum = 0, second = -INFINITY;
    for (unsigned i = tid; i < n; i += 256) {
        const float x = logits[i];
        sum += expf(x - top);
        if (i != winner) second = fmaxf(second, x);
    }
    mass[tid] = sum;
    runner[tid] = second;
    __syncthreads();
    for (unsigned s = 128; s; s /= 2) {
        if (tid < s) {
            mass[tid] += mass[tid+s];
            runner[tid] = fmaxf(runner[tid], runner[tid+s]);
        }
        __syncthreads();
    }
    if (!tid) {
        out[1] = __float_as_int(1.0f / mass[0]);
        out[2] = __float_as_int(n == 1 ? 0 : top - runner[0]);
    }
}

__global__ void vis_patch(float *x, const float *a, const float *b, const float *bias,
        const float *pos, unsigned N, unsigned E) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (uint64_t)N * E) x[i] = a[i] + b[i] + bias[i % E] + pos[i];
}

__global__ void vis_norm(float *out, const float *x, const float *w, const float *b, unsigned E, float eps) {
    const unsigned tid = threadIdx.x;
    const uint64_t base = (uint64_t)blockIdx.x * E;
    __shared__ float red[32];
    float v = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) v += x[base + i];
    const float mean = block_sum(v, red) / E;
    v = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) { const float d = x[base + i] - mean; v += d*d; }
    const float inv = rsqrtf(block_sum(v, red) / E + eps);
    for (unsigned i = tid; i < E; i += blockDim.x) out[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
}

__global__ void vis_qkv(float *q, float *k, float *v, const float *qkv, const float *bias,
        unsigned H, unsigned D, unsigned grid_w) {
    const unsigned row = blockIdx.x, tid = threadIdx.x, E = H*D, hd = D/2, qd = D/4;
    const unsigned blk = row/4, within = row%4, w2 = grid_w/2;
    const float hp = (blk/w2)*2 + within/2, wp = (blk%w2)*2 + within%2;
    const float *src = qkv + (uint64_t)row*3*E;
    const uint64_t off = (uint64_t)row*E;
    for (unsigned idx = tid; idx < 2*H*hd; idx += blockDim.x) {
        const unsigned part = idx/(H*hd), rem = idx%(H*hd), h = rem/hd, i = rem%hd;
        const unsigned base = part*E + h*D;
        const float x0 = src[base+i] + bias[base+i], x1 = src[base+i+hd] + bias[base+i+hd];
        const unsigned j = i < qd ? i : i-qd;
        const float theta = (i < qd ? hp : wp) * powf(10000.0f, -2.0f*j/hd);
        float s, c; sincosf(theta, &s, &c);
        float *dst = part ? k : q;
        dst[off+h*D+i] = x0*c - x1*s;
        dst[off+h*D+i+hd] = x0*s + x1*c;
    }
    for (unsigned i = tid; i < E; i += blockDim.x) v[off+i] = src[2*E+i] + bias[2*E+i];
}

__global__ void vis_attention(float *out, const float *q, const float *k, const float *v,
        unsigned N, unsigned H, unsigned D) {
    const unsigned row = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, E = H*D;
    const uint64_t qb = (uint64_t)row*E + h*D;
    float query[3] = {}, acc[3] = {};
    for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) query[j] = q[qb+lane+j*32];
    float mx = -INFINITY, denom = 0;
    for (unsigned p = 0; p < N; p++) {
        const uint64_t kb = (uint64_t)p*E + h*D;
        float score = 0;
        for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) score += query[j]*k[kb+lane+j*32];
        score = sum(score) * rsqrtf((float)D);
        const float nm = fmaxf(mx, score), old = expf(mx-nm), prob = expf(score-nm);
        denom = denom*old + prob;
        for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) acc[j] = acc[j]*old + prob*v[kb+lane+j*32];
        mx = nm;
    }
    for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) out[qb+lane+j*32] = acc[j]/denom;
}

__global__ void vis_add(float *x, const float *add, const float *bias, unsigned N, unsigned E, unsigned mode) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (uint64_t)N*E) return;
    if (add) { x[i] += add[i] + bias[i%E]; return; }
    float t = x[i] + bias[i%E];
    if (!mode) t *= .5f * (1 + tanhf(fminf(30, fmaxf(-30, .7978845608f*(t+.044715f*t*t*t)))));
    else if (mode == 1) t *= .5f * (1 + erff(t*.70710678f));
    x[i] = t;
}

__global__ void hc_norm(float *xn, float *inj, const float *R, const float *gamma,
                        const char *wi, unsigned type, unsigned E, unsigned hc,
                        unsigned ni, float eps) {
    const unsigned stream = blockIdx.x / 8, chunk = blockIdx.x % 8, tok = blockIdx.y;
    const unsigned tid = threadIdx.x, dim = E * hc;
    const uint64_t base = ((uint64_t)tok * hc + stream) * E;
    __shared__ float red[32];
    float ss = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) ss += R[base + i] * R[base + i];
    const float inv = rsqrtf(block_sum(ss, red) / E + eps);
    float acc[4] = {};
    const unsigned per = (E + 7) / 8, end = min(E, (chunk + 1) * per);
    for (unsigned i = chunk * per + tid; i < end; i += blockDim.x) {
        const float v = R[base + i] * inv * gamma[stream * E + i];
        xn[base + i] = v;
        for (unsigned j = 0; j < ni; j++) acc[j] += scalar(wi, j * dim + stream * E + i, type) * v;
    }
    for (unsigned j = 0; j < ni; j++) {
        const float v = block_sum(acc[j], red);
        if (!tid) inj[((uint64_t)tok * hc * 8 + stream * 8 + chunk) * ni + j] = v;
    }
}

/* Prefill has enough tokens to share one normalization across all eight
 * injection chunks. Each warp preserves the four partial sums of the
 * decode kernel, including their order, without rereading R eight times. */
template<unsigned TYPE>
__global__ void hc_norm_prefill(float *xn, float *inj, const float *R,
        const float *gamma, const char *wi, unsigned E, unsigned hc,
        unsigned ni, float eps) {
    const unsigned stream = blockIdx.x, tok = blockIdx.y;
    const unsigned tid = threadIdx.x, lane = tid & 31, chunk = tid / 32;
    const unsigned dim = E * hc, per = (E + 7) / 8;
    const uint64_t base = ((uint64_t)tok * hc + stream) * E;
    __shared__ float red[32];
    float ss = 0;
    if (tid < 128) for (unsigned i = tid; i < E; i += 128)
        ss += R[base+i] * R[base+i];
    const float inv = rsqrtf(block_sum(ss,red) / E + eps);
    float acc[4][4] = {};
    const unsigned end = min(E,(chunk+1)*per);
    #pragma unroll
    for (unsigned part = 0; part < 4; part++) {
        for (unsigned i = chunk*per+lane+part*32; i < end; i += 128) {
            const float v = R[base+i] * inv * gamma[stream*E+i];
            xn[base+i] = v;
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) if (j < ni)
                acc[j][part] += value<TYPE>(wi,j*dim+stream*E+i) * v;
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; j++) if (j < ni) {
        float v = 0;
        #pragma unroll
        for (unsigned part = 0; part < 4; part++) v += sum(acc[j][part]);
        if (!lane) inj[((uint64_t)tok*hc*8+stream*8+chunk)*ni+j] = v;
    }
}

template<unsigned TYPE>
__global__ void hc_mix(float *out, const float *xn, const float *lo,
                       const char *up, unsigned E, unsigned hc, unsigned rank, uint64_t rb) {
    const unsigned d = blockIdx.x * 4 + threadIdx.x / 32, tok = blockIdx.y;
    __shared__ __align__(16) float activated[512];
    if (rank <= 512) {
        for (unsigned r = threadIdx.x; r < rank; r += blockDim.x)
            activated[r] = silu(lo[(uint64_t)tok*rank+r]/hc);
        __syncthreads();
    }
    if (d >= E) return;
    const unsigned lane = threadIdx.x & 31, stream = lane / 8, l = lane % 8;
    float a = 0;
    if (stream < hc) {
        const char *row = up+((uint64_t)stream*E+d)*rb;
        if (!(rank%4) && rank <= 512 &&
            !(TYPE == 0 ? (uintptr_t)row&15 : TYPE == 1 ? (uintptr_t)row&7 : 0)) {
            for (unsigned r = l*4; r < rank; r += 32) {
                const float4 w = value4<TYPE>(row,r,NULL,NULL), v = *(const float4 *)(activated+r);
                a += w.x*v.x; a += w.y*v.y; a += w.z*v.z; a += w.w*v.w;
            }
        } else {
            for (unsigned r = l; r < rank; r += 8)
                a += value<TYPE>(row,r) *
                    (rank <= 512 ? activated[r] : silu(lo[(uint64_t)tok * rank + r] / hc));
        }
    }
    for (unsigned off = 1; off <= 4; off *= 2) a += __shfl_xor_sync(0xffffffff, a, off);
    float v = stream < hc ? sigmoid(a) * xn[((uint64_t)tok * hc + stream) * E + d] : 0;
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    if (!lane) out[(uint64_t)tok * E + d] = v / hc;
}

__device__ float injection(const float *inj, unsigned hc, unsigned stream) {
    float v = 0;
    for (unsigned i = 0; i < hc * 8; i++) v += inj[i * hc + stream];
    return 2 * sigmoid(v / hc);
}

__global__ void hc_combine(float *R, const float *out, const float *inj, unsigned E, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    __shared__ float weights[4];
    if (threadIdx.x < hc) weights[threadIdx.x] = injection(inj + (uint64_t)tok * hc * hc * 8, hc, threadIdx.x);
    __syncthreads();
    if (d >= E) return;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)tok * hc + s) * E + d] += weights[s] * out[(uint64_t)tok * E + d];
}

__global__ void hc_lo(float *dst, const float *src, uint64_t n, unsigned hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = silu(src[i] / hc);
}

__global__ void hc_rows(float *dst, const float *up, const float *xn, unsigned E, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= E) return;
    float v = 0;
    for (unsigned s = 0; s < hc; s++) {
        const uint64_t i = ((uint64_t)t * hc + s) * E + d;
        v += sigmoid(up[i]) * xn[i];
    }
    dst[(uint64_t)t * E + d] = v / hc;
}

} // namespace qwen4_cuda

namespace qwen4_cuda {

/* Save the three input rows crossing each tile boundary before the
 * in-place convolution overwrites them. Only the last tile updates history. */
static constexpr unsigned conv_tile = 64;
__global__ void conv_boundary(float *halo, const float *x, const float *history, unsigned C) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned start = blockIdx.y * conv_tile;
    const float *src = start ? x + (uint64_t)(start - 3) * C : history;
    for (unsigned i = 0; i < 3; i++)
        halo[((uint64_t)blockIdx.y * 3 + i) * C + c] = src[(uint64_t)i * C + c];
}

template<bool tiled>
__global__ void conv(float *x, float *history, const float *w, unsigned T,
                     unsigned C, unsigned K, bool activate,
                     float *snap, unsigned snap_t, float *snap2, unsigned snap2_t,
                     const float *halo) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned start = tiled ? blockIdx.y * conv_tile : 0;
    const unsigned end = tiled ? start + min(T - start, conv_tile) : T;
    if (tiled) K = 4;
    const float *initial = tiled ? halo + (uint64_t)blockIdx.y * 3 * C : history;
    float win[3], taps[4];
    for (unsigned i = 0; i < K - 1; i++) win[i] = initial[(uint64_t)i * C + c];
    for (unsigned i = 0; i < K; i++) taps[i] = w[c * K + i];
    constexpr int unroll_factor = tiled ? 4 : 1;
    #pragma unroll unroll_factor
    for (unsigned t = start; t < end; t++) {
        const uint64_t pos = (uint64_t)t * C + c;
        const float raw = x[pos];
        float v = taps[K - 1] * raw;
        /* With four known taps the compiler can fuse the first two products the
         * other way around. Keep the same rounding as the streaming loop. */
        for (unsigned i = 0; i < K - 1; i++) {
            if (tiled) v = fmaf(taps[i], win[i], v);
            else v += taps[i] * win[i];
        }
        for (unsigned i = 0; i + 2 < K; i++) win[i] = win[i + 1];
        win[K - 2] = raw;
        x[pos] = activate ? silu(v) : v;
        if (!tiled && snap && t == snap_t) for (unsigned i = 0; i < K - 1; i++) snap[(uint64_t)i * C + c] = win[i];
        if (!tiled && snap2 && t == snap2_t) for (unsigned i = 0; i < K - 1; i++) snap2[(uint64_t)i * C + c] = win[i];
    }
    if (end != T) return;
    for (unsigned i = 0; i < K - 1; i++) history[(uint64_t)i * C + c] = win[i];
}

static int launch_conv(float *x, float *history, const float *w, unsigned T, unsigned C,
        unsigned K, bool activate, float *snap, unsigned st, float *snap2, unsigned st2) {
    const cudaStream_t stream = cuda_decode_stream();
    const unsigned tiles = (T - 1) / conv_tile + 1;
    if (tiles > 1 && tiles <= 65535 && K == 4 && !snap && !snap2 &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_CONV_TILES", 0)) {
        const uint64_t bytes = (uint64_t)tiles * 3 * C * sizeof(float);
        float *halo = (float *)cuda_tmp_alloc(bytes, "Qwen convolution boundaries");
        if (halo) {
            const dim3 grid((C+127)/128, tiles);
            conv_boundary<<<grid,128,0,stream>>>(halo,x,history,C);
            if (!launched()) return 0;
            conv<true><<<grid,128,0,stream>>>(x,history,w,T,C,K,activate,NULL,0,NULL,0,halo);
            return launched();
        }
    }
    conv<false><<<(C+255)/256,256,0,stream>>>(x,history,w,T,C,K,activate,snap,st,snap2,st2,NULL);
    return launched();
}


__global__ void gdn_prep(float *qkv, float *a, float *b, const float *A, const float *bias,
                         unsigned Hk, unsigned Hv, unsigned D) {
    const unsigned h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const unsigned C = (2 * Hk + Hv) * D, npt = D / 32;
    float *q = qkv + (uint64_t)t * C + h * D + lane * npt, *k = q + Hk * D;
    float qs = 0, ks = 0;
    for (unsigned i = 0; i < npt; i++) { qs += q[i] * q[i]; ks += k[i] * k[i]; }
    qs = rsqrtf(sum(qs) + 1e-6f) * rsqrtf((float)D);
    ks = rsqrtf(sum(ks) + 1e-6f);
    for (unsigned i = 0; i < npt; i++) { q[i] *= qs; k[i] *= ks; }
    if (!h) for (unsigned j = lane; j < Hv; j += 32) {
        const uint64_t p = (uint64_t)t * Hv + j;
        a[p] = expf(A[j] * softplus(a[p] + bias[j]));
        b[p] = sigmoid(b[p]);
    }
}

template<unsigned N, bool VECTORIZED>
__device__ __forceinline__ void gdn_scan_load(float (&dst)[4], const float *src) {
    if constexpr (VECTORIZED) {
        static_assert(N == 4);
        const float4 v = *reinterpret_cast<const float4 *>(src);
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) dst[i] = src[i];
    }
}

template<unsigned N, bool VECTORIZED>
__device__ __forceinline__ void gdn_scan_store(float *dst, const float (&src)[4]) {
    if constexpr (VECTORIZED) {
        static_assert(N == 4);
        *reinterpret_cast<float4 *>(dst) = make_float4(src[0], src[1], src[2], src[3]);
    } else {
        #pragma unroll
        for (unsigned i = 0; i < N; ++i) dst[i] = src[i];
    }
}

/* One warp owns a state row across the whole chunk. In particular, MTP
 * snapshots contain the state after the requested token, not the final row. */
template<unsigned ROWS, unsigned D, bool VECTORIZED = false>
__global__ void gdn_scan(float *out, float *state, const float *qkv,
                         const float *a, const float *b, unsigned T, unsigned Hk,
                         unsigned Hv, float *snap, unsigned st,
                         float *snap2, unsigned st2) {
    const unsigned dv = (blockIdx.x * 4 + threadIdx.x / 32)*ROWS, h = blockIdx.y;
    if (dv >= D) return;
    const unsigned npt = D / 32, k0 = (threadIdx.x & 31) * npt, kh = h % Hk;
    const unsigned C = (2 * Hk + Hv) * D;
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;
    float s[ROWS][4];
    #pragma unroll
    for (unsigned r = 0; r < ROWS; r++)
        gdn_scan_load<npt, VECTORIZED>(s[r], state + idx + (uint64_t)r * D);
    for (unsigned t = 0; t < T; t++) {
        const float *q = qkv + (uint64_t)t * C + kh * D + k0, *k = q + Hk * D;
        const float decay = a[(uint64_t)t * Hv + h], beta = b[(uint64_t)t * Hv + h];
        float qv[4], kv[4];
        gdn_scan_load<npt, VECTORIZED>(qv, q);
        gdn_scan_load<npt, VECTORIZED>(kv, k);
        #pragma unroll
        for (unsigned r = 0; r < ROWS; r++) {
            const float v = qkv[(uint64_t)t*C+2*Hk*D+h*D+dv+r];
            float u = 0;
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { s[r][i] *= decay; u += s[r][i]*kv[i]; }
            const float delta = (v-sum(u))*beta;
            float o = 0;
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { s[r][i] += kv[i]*delta; o += s[r][i]*qv[i]; }
            o = sum(o);
            if (!(threadIdx.x&31)) out[((uint64_t)t*Hv+h)*D+dv+r] = o;
            const uint64_t row = idx + (uint64_t)r * D;
            if (snap && t == st) gdn_scan_store<npt, VECTORIZED>(snap + row, s[r]);
            if (snap2 && t == st2) gdn_scan_store<npt, VECTORIZED>(snap2 + row, s[r]);
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < ROWS; r++)
        gdn_scan_store<npt, VECTORIZED>(state + idx + (uint64_t)r * D, s[r]);
}

__global__ void gdn_out(float *o, const float *z, const float *w, unsigned H, unsigned D, float eps) {
    const unsigned h = blockIdx.x, t = blockIdx.y, npt = D / 32, k0 = threadIdx.x * npt;
    const uint64_t idx = ((uint64_t)t * H + h) * D + k0;
    float ss = 0;
    for (unsigned i = 0; i < npt; i++) ss += o[idx + i] * o[idx + i];
    const float r = rsqrtf(sum(ss) / D + eps);
    for (unsigned i = 0; i < npt; i++) o[idx + i] = o[idx + i] * r * w[k0 + i] * sigmoid(z[idx + i]);
}

__global__ void ngram_gate(float *gated, float *normed, const float *R, const float *key,
                           const float *val, const float *gk, const float *gq, const float *gc,
                           unsigned E, unsigned hc, float eps) {
    const unsigned s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];
    float sk = 0, sq = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) { sk += key[base + i] * key[base + i]; sq += R[base + i] * R[base + i]; }
    const float ik = rsqrtf(block_sum(sk, red) / E + eps);
    const float iq = rsqrtf(block_sum(sq, red) / E + eps);
    float dot = 0;
    for (unsigned i = tid; i < E; i += blockDim.x)
        dot += (key[base + i] * ik * gk[s * E + i]) * (R[base + i] * iq * gq[s * E + i]);
    const float a = block_sum(dot, red) * rsqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float gate = sigmoid(a > 0 ? mag : a < 0 ? -mag : 0);
    float ss = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) {
        const float v = gate * val[(uint64_t)t * E + i];
        gated[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / E + eps);
    for (unsigned i = tid; i < E; i += blockDim.x) normed[base + i] = gated[base + i] * inv * gc[s * E + i];
}

__global__ void ngram_conv(float *R, const float *gated, const float *normed, float *history,
                           const char *w, unsigned type, unsigned T, unsigned C, unsigned K,
                           unsigned dilation, float *snap, unsigned st, float *snap2, unsigned st2) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned H = (K - 1) * dilation;
    float hist[9], taps[4];
    for (unsigned i = 0; i < H; i++) hist[i] = history[(uint64_t)i * C + c];
    for (unsigned i = 0; i < K; i++) taps[i] = scalar(w, c * K + i, type);
    for (unsigned t = 0; t < T; t++) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        float v = taps[K - 1] * cur;
        for (unsigned i = 0; i < K - 1; i++) v += taps[i] * hist[i * dilation];
        for (unsigned i = 0; i + 1 < H; i++) hist[i] = hist[i + 1];
        hist[H - 1] = cur;
        R[p] += gated[p] + silu(v);
        if (snap && t == st) for (unsigned i = 0; i < H; i++) snap[(uint64_t)i * C + c] = hist[i];
        if (snap2 && t == st2) for (unsigned i = 0; i < H; i++) snap2[(uint64_t)i * C + c] = hist[i];
    }
    for (unsigned i = 0; i < H; i++) history[(uint64_t)i * C + c] = hist[i];
}

} // namespace qwen4_cuda

extern "C" int ds4_gpu_qwen4_conv_stream_tensor(ds4_gpu_tensor *x, ds4_gpu_tensor *history,
        const void *map, uint64_t size, uint64_t offset, uint32_t T, uint32_t C, uint32_t K, bool activate) {
    using namespace qwen4_cuda;
    if (!T || !C || K < 2 || K > 4 || !tensor(x, (uint64_t)T * C * 4) || !tensor(history, (uint64_t)(K - 1) * C * 4)) return 0;
    const char *w = weight(map, size, offset, (uint64_t)C * K * 4);
    if (!w) return 0;
    return launch_conv((float *)x->ptr, (float *)history->ptr, (const float *)w,
                       T, C, K, activate, NULL, UINT_MAX, NULL, UINT_MAX);
}

extern "C" int ds4_gpu_qwen4_gdn_prep_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *a, ds4_gpu_tensor *b,
        const void *map, uint64_t size, uint64_t ao, uint64_t bo, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D) {
    using namespace qwen4_cuda;
    if (!T || !Hk || !Hv || D < 32 || D > 128 || D % 32 ||
        !tensor(qkv, (uint64_t)T * (2 * Hk + Hv) * D * 4) ||
        !tensor(a, (uint64_t)T * Hv * 4) || !tensor(b, (uint64_t)T * Hv * 4)) return 0;
    const char *A = weight(map, size, ao, (uint64_t)Hv * 4), *bias = weight(map, size, bo, (uint64_t)Hv * 4);
    if (!A || !bias) return 0;
    gdn_prep<<<dim3(Hk, T), 32, 0, cuda_decode_stream()>>>((float *)qkv->ptr,
        (float *)a->ptr, (float *)b->ptr, (const float *)A, (const float *)bias, Hk, Hv, D);
    return launched();
}

extern "C" void ds4_gpu_qwen4_set_verify_rows_exact(bool on) { (void)on; }

extern "C" int ds4_gpu_qwen4_gdn_scan_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t bytes = (uint64_t)Hv * D * D * 4;
    if (!T || !Hk || !Hv || Hv % Hk || D < 32 || D > 128 || D % 32 ||
        !tensor(out, (uint64_t)T * Hv * D * 4) || !tensor(state, bytes) ||
        !tensor(qkv, (uint64_t)T * (2 * Hk + Hv) * D * 4) ||
        !tensor(a, (uint64_t)T * Hv * 4) || !tensor(b, (uint64_t)T * Hv * 4) ||
        (snap && !tensor(snap, bytes)) || (snap2 && !tensor(snap2, bytes))) return 0;
    const uintptr_t vector_bases = (uintptr_t)state->ptr | (uintptr_t)qkv->ptr |
        (snap ? (uintptr_t)snap->ptr : 0u) | (snap2 ? (uintptr_t)snap2->ptr : 0u);
#define QWEN_GDN(ROWS, DIM, VEC) gdn_scan<ROWS,DIM,VEC><<<dim3((DIM+4*ROWS-1)/(4*ROWS),Hv),128,0,cuda_decode_stream()>>>((float *)out->ptr, \
        (float *)state->ptr,(const float *)qkv->ptr,(const float *)a->ptr,(const float *)b->ptr, \
        T,Hk,Hv,snap ? (float *)snap->ptr : NULL,st,snap2 ? (float *)snap2->ptr : NULL,st2)
    if (D == 128 && !(vector_bases & (alignof(float4) - 1u))) {
        if (T > 8 && ds4_env_flag_enabled("DS4_CUDA_QWEN4_GDN_TWO_ROWS", 0)) { QWEN_GDN(2,128,true); }
        else if (T > 8) { QWEN_GDN(4,128,true); }
        else { QWEN_GDN(1,128,true); }
        return launched();
    }
#define QWEN_GDN_DIM(DIM) case DIM: if (T > 8) { QWEN_GDN(4,DIM,false); } else { QWEN_GDN(1,DIM,false); } break
    switch (D) { QWEN_GDN_DIM(32); QWEN_GDN_DIM(64); QWEN_GDN_DIM(96); QWEN_GDN_DIM(128); }
#undef QWEN_GDN_DIM
#undef QWEN_GDN
    return launched();
}

extern "C" int ds4_gpu_qwen4_gdn_out_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *z,
        const void *map, uint64_t size, uint64_t off, uint32_t T, uint32_t H, uint32_t D, float eps) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * H * D;
    if (!n || D < 32 || D > 128 || D % 32 || !tensor(out, n * 4) || !tensor(z, n * 4)) return 0;
    const char *w = weight(map, size, off, (uint64_t)D * 4);
    if (!w) return 0;
    gdn_out<<<dim3(H, T), 32, 0, cuda_decode_stream()>>>((float *)out->ptr, (const float *)z->ptr, (const float *)w, H, D, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_ple_upload_tensor(ds4_gpu_tensor *out, const float *rows, uint64_t bytes) {
    using namespace qwen4_cuda;
    if (!rows || !bytes || !tensor(out, bytes)) return 0;
    /* A transfer batch may borrow its source. PLE scratch is reused once
     * the call returns, so this path submits immediately and owns the copy. */
    if (transfer_batch_on || !transfer_prepare())
        return ds4_gpu_tensor_write(out, 0, rows, bytes);
    return transfer_upload(out->ptr, rows, bytes, cuda_decode_stream());
}

extern "C" int ds4_gpu_qwen4_ple_gate_tensor(ds4_gpu_tensor *gated, ds4_gpu_tensor *normed,
        const ds4_gpu_tensor *R, const ds4_gpu_tensor *key, const ds4_gpu_tensor *val,
        const void *map, uint64_t size, uint64_t ko, uint64_t qo, uint64_t co,
        uint32_t T, uint32_t E, uint32_t hc, float eps) {
    using namespace qwen4_cuda;
    const uint64_t bytes = (uint64_t)T * E * hc * 4, wb = (uint64_t)E * hc * 4;
    if (!T || !E || !hc || hc > 4 || !tensor(gated, bytes) || !tensor(normed, bytes) ||
        !tensor(R, bytes) || !tensor(key, bytes) || !tensor(val, (uint64_t)T * E * 4)) return 0;
    const char *gk = weight(map, size, ko, wb), *gq = weight(map, size, qo, wb), *gc = weight(map, size, co, wb);
    if (!gk || !gq || !gc) return 0;
    ngram_gate<<<dim3(hc, T), 128, 0, cuda_decode_stream()>>>((float *)gated->ptr, (float *)normed->ptr,
        (const float *)R->ptr, (const float *)key->ptr, (const float *)val->ptr,
        (const float *)gk, (const float *)gq, (const float *)gc, E, hc, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_ple_conv_tensor(ds4_gpu_tensor *R, const ds4_gpu_tensor *gated,
        const ds4_gpu_tensor *normed, ds4_gpu_tensor *history, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t T, uint32_t C, uint32_t K, uint32_t dilation,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * C * 4, hb = (uint64_t)(K - 1) * dilation * C * 4;
    if (!T || !C || K < 2 || K > 4 || !dilation || dilation > 3 ||
        (type != 0 && type != 1) || !tensor(R, n) || !tensor(gated, n) || !tensor(normed, n) ||
        !tensor(history, hb) || (snap && !tensor(snap, hb)) || (snap2 && !tensor(snap2, hb))) return 0;
    const char *w = weight(map, size, off, row_bytes(type, (uint64_t)C * K));
    if (!w) return 0;
    ngram_conv<<<(C + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)R->ptr,
        (const float *)gated->ptr, (const float *)normed->ptr, (float *)history->ptr, w, type, T, C, K,
        dilation, snap ? (float *)snap->ptr : NULL, st, snap2 ? (float *)snap2->ptr : NULL, st2);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_norm_tensor(ds4_gpu_tensor *xn, ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t go, uint64_t io,
        uint32_t type, uint32_t T, uint32_t E, uint32_t hc, uint32_t ni, float eps) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * E * hc;
    if (!T || !E || !hc || hc > 8 || ni > 4 ||
        !tensor(xn, n * 4) || !tensor(R, n * 4) ||
        (ni && !tensor(inj, (uint64_t)T * hc * 8 * ni * 4))) return 0;
    const char *gamma = weight(map, size, go, (uint64_t)E * hc * 4);
    const char *wi = ni ? weight(map, size, io, row_bytes(type, (uint64_t)E * hc) * ni) : gamma;
    if (!gamma || !wi || (type != 0 && type != 1 && type != 8 && type != 30)) return 0;
    if (T > 8) {
#define QWEN_HC_NORM(TYPE) hc_norm_prefill<TYPE><<<dim3(hc,T),256,0,cuda_decode_stream()>>>((float *)xn->ptr, \
        ni ? (float *)inj->ptr : NULL,(const float *)R->ptr,(const float *)gamma,wi,E,hc,ni,eps)
        if (type == 0) { QWEN_HC_NORM(0); }
        else if (type == 1) { QWEN_HC_NORM(1); }
        else if (type == 30) { QWEN_HC_NORM(30); }
        else { QWEN_HC_NORM(8); }
#undef QWEN_HC_NORM
        return launched();
    }
    hc_norm<<<dim3(hc * 8, T), 128, 0, cuda_decode_stream()>>>((float *)xn->ptr,
        ni ? (float *)inj->ptr : NULL, (const float *)R->ptr, (const float *)gamma, wi, type, E, hc, ni, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_gate_mix_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo, const void *map, uint64_t size,
        uint64_t offset, uint32_t type, uint32_t T, uint32_t E, uint32_t hc, uint32_t rank) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !rank || !tensor(out, (uint64_t)T * E * 4) ||
        !tensor(xn, (uint64_t)T * E * hc * 4) || !tensor(lo, (uint64_t)T * rank * 4)) return 0;
    const char *w = weight(map, size, offset, row_bytes(type, rank) * E * hc);
    if (!w || (type != 0 && type != 1 && type != 8 && type != 30)) return 0;
#define QWEN_HC(TYPE) hc_mix<TYPE><<<dim3((E + 3) / 4, T),128,0,cuda_decode_stream()>>>((float *)out->ptr, \
        (const float *)xn->ptr,(const float *)lo->ptr,w,E,hc,rank,row_bytes(TYPE,rank))
    if (type == 0) { QWEN_HC(0); }
    else if (type == 1) { QWEN_HC(1); }
    else if (type == 30) { QWEN_HC(30); }
    else { QWEN_HC(8); }
#undef QWEN_HC
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_combine_tensor(ds4_gpu_tensor *R,
        const ds4_gpu_tensor *out, const ds4_gpu_tensor *inj, uint32_t T, uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !tensor(R, (uint64_t)T * E * hc * 4) ||
        !tensor(out, (uint64_t)T * E * 4) || !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    hc_combine<<<dim3((E + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (float *)R->ptr, (const float *)out->ptr, (const float *)inj->ptr, E, hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_lo_act_tensor(ds4_gpu_tensor *dst,
        const ds4_gpu_tensor *src, uint32_t T, uint32_t hc, uint32_t rank) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * rank;
    if (!n || !hc || !tensor(dst, n * 4) || !tensor(src, n * 4)) return 0;
    hc_lo<<<(n + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)dst->ptr, (const float *)src->ptr, n, hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_mix_rows_tensor(ds4_gpu_tensor *dst,
        const ds4_gpu_tensor *up, const ds4_gpu_tensor *xn, uint32_t T, uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !tensor(dst, (uint64_t)T * E * 4) ||
        !tensor(up, (uint64_t)T * hc * E * 4) || !tensor(xn, (uint64_t)T * hc * E * 4)) return 0;
    hc_rows<<<dim3((E + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (float *)dst->ptr, (const float *)up->ptr, (const float *)xn->ptr, E, hc);
    return launched();
}

extern "C" void ds4_gpu_qwen4_set_rope(const float *freq, uint32_t n, float scale) {
    qwen4_cuda::rope_set = freq != NULL;
    qwen4_cuda::rope_scale = freq ? scale : 1;
    memset(qwen4_cuda::rope_freq, 0, sizeof(qwen4_cuda::rope_freq));
    if (freq) memcpy(qwen4_cuda::rope_freq, freq, std::min(n, 32u) * sizeof(float));
}

extern "C" int ds4_gpu_qwen4_attn_prep_tensor(ds4_gpu_tensor *q, ds4_gpu_tensor *gate,
        ds4_gpu_tensor *kc, ds4_gpu_tensor *vc, ds4_gpu_tensor *iqout, ds4_gpu_tensor *ikc,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kp, const ds4_gpu_tensor *vp,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *map, uint64_t size, uint64_t qo, uint64_t ko, uint64_t io,
        uint32_t T, uint32_t H, uint32_t Hkv, uint32_t D, uint32_t nrot,
        uint32_t Hi, uint32_t Di, uint32_t pos0, uint32_t cap, float base, float eps) {
    using namespace qwen4_cuda;
    const uint64_t qb = (uint64_t)T * H * D * 4, kb = (uint64_t)T * Hkv * D * 4, ib = (uint64_t)T * Hi * Di * 4;
    if (!T || !H || !Hkv || H % Hkv || D < 32 || D > 256 || D % 32 ||
        Di < 32 || Di > 128 || Di % 32 || nrot > 64 || nrot > D || nrot > Di || nrot % 2 ||
        (uint64_t)pos0 + T > cap || !tensor(q, qb) || !tensor(gate, qb) || !tensor(qg, qb * 2) ||
        !tensor(kp, kb) || !tensor(vp, kb) || (Hi && (!tensor(iq, ib) || !tensor(iqout, ib))) ||
        !tensor(ik, (uint64_t)T * Di * 4) || !tensor(ikc, (uint64_t)cap * Di * 4) ||
        !tensor(kc, (uint64_t)cap * Hkv * D * 2) || !tensor(vc, (uint64_t)cap * Hkv * D * 2) ||
        !tensor(pos3, (uint64_t)cap * 16)) return 0;
    const char *gq = weight(map, size, qo, D * 4), *gk = weight(map, size, ko, D * 4), *giq = Hi ? weight(map, size, io, Di * 4) : NULL;
    if (!gq || !gk || (Hi && !giq)) return 0;
    kv_cache *cache = kv_lookup(kc->ptr);
    if (cache && (kv_lookup(vc->ptr) != cache || cache->Hkv != Hkv || cache->D != D || T > cache->max_tokens)) return 0;
    attn_prep<<<dim3(H + Hkv + Hi + 1, T), 32, 0, cuda_decode_stream()>>>((float *)q->ptr,
        (float *)gate->ptr, (__half *)(cache ? cache->append_k->ptr : kc->ptr),
        (__half *)(cache ? cache->append_v->ptr : vc->ptr), Hi ? (float *)iqout->ptr : NULL, (float *)ikc->ptr,
        (const float *)qg->ptr, (const float *)kp->ptr, (const float *)vp->ptr, Hi ? (const float *)iq->ptr : NULL,
        (const float *)ik->ptr, (const uint32_t *)pos3->ptr, (const float *)gq, (const float *)gk, (const float *)giq,
        H, Hkv, D, Hi, Di, pos0, cache ? pos0 : 0u, eps, rope(nrot, base));
    return launched() && (!cache || kv_append(cache, pos0, T));
}

extern "C" int ds4_gpu_qwen4_idx_block_key_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3, const void *map, uint64_t size,
        uint64_t off, uint32_t b0, uint32_t N, uint32_t ratio, uint32_t D, uint32_t nrot,
        float base, float eps) {
    using namespace qwen4_cuda;
    const uint64_t rows = (uint64_t)b0 + N;
    if (!N || !ratio || D < 32 || D > 128 || D % 32 || nrot > D || nrot > 64 || nrot % 2 ||
        !tensor(out, rows * D * 2) || !tensor(ik, rows * ratio * D * 4) || !tensor(pos3, rows * ratio * 16)) return 0;
    const char *w = weight(map, size, off, D * 4);
    if (!w) return 0;
    block_key<<<N, 32, 0, cuda_decode_stream()>>>((__half *)out->ptr, (const float *)ik->ptr,
        (const uint32_t *)pos3->ptr, (const float *)w, b0, ratio, D, eps, rope(nrot, base));
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_score_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *tiles,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *key, uint32_t T, uint32_t N,
        uint32_t H, uint32_t D, uint32_t pos0, uint32_t ratio) {
    using namespace qwen4_cuda;
    const unsigned nt = (N + 7) / 8;
    if (!T || !N || !H || !D || !ratio || !tensor(out, (uint64_t)T * N * 4) ||
        !tensor(q, (uint64_t)T * H * D * 4) || !tensor(key, (uint64_t)N * D * 2) ||
        (tiles && !tensor(tiles, (uint64_t)T * nt * 4))) return 0;
    if (H == 4 && D == 128 && N >= 8192u &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_QSA_REUSE_KEYS", 0) && device_is_sm86(out)) {
        idx_score_reuse4<<<dim3((N + 3) / 4, (T + 3) / 4), 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)q->ptr, (const __half *)key->ptr, N, T, pos0, ratio);
    } else {
        idx_score<<<dim3((N + 3) / 4, T), 128, 0, cuda_decode_stream()>>>((float *)out->ptr,
            (const float *)q->ptr, (const __half *)key->ptr, N, H, D, pos0, ratio);
    }
    if (!launched()) return 0;
    if (tiles) tile_max<<<dim3((nt + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (unsigned *)tiles->ptr, (const float *)out->ptr, N, nt);
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_select_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *score,
        const ds4_gpu_tensor *tiles, uint32_t N, uint32_t T, uint32_t K) {
    using namespace qwen4_cuda;
    (void)tiles;
    if (!T || !K || K > N || !tensor(out, (uint64_t)T * K * 4) || !tensor(score, (uint64_t)T * N * 4)) return 0;
    if (g_n_gpus == 1 && T <= 8u && N >= 8192u && N <= 1024u * 33u &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_QSA_REGISTER_KEYS", 0))
        idx_select_cached<1024,33><<<T,1024,0,cuda_decode_stream()>>>((int *)out->ptr, (const float *)score->ptr, N, K);
    else if (T >= 512u && N >= 32768u &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_QSA_WARP_HIST", 0) && device_is_sm86(out))
        idx_select<true><<<T, 256, 0, cuda_decode_stream()>>>((int *)out->ptr, (const float *)score->ptr, N, K);
    else if (ds4_env_flag_enabled("DS4_CUDA_QWEN4_RADIX_SCAN", 0))
        idx_select_parallel<<<T,256,0,cuda_decode_stream()>>>((int *)out->ptr, (const float *)score->ptr, N, K);
    else idx_select<><<<T, 256, 0, cuda_decode_stream()>>>((int *)out->ptr, (const float *)score->ptr, N, K);
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_expand_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *count,
        const ds4_gpu_tensor *blocks, uint32_t T, uint32_t K, uint32_t ratio, uint32_t pos0, uint32_t stride) {
    using namespace qwen4_cuda;
    if (!T || !K || !ratio || (uint64_t)K * ratio + ratio - 1 > stride ||
        !tensor(out, (uint64_t)T * stride * 4) || !tensor(count, (uint64_t)T * 4) || !tensor(blocks, (uint64_t)T * K * 4)) return 0;
    idx_expand<<<T, 256, 0, cuda_decode_stream()>>>((int *)out->ptr, (unsigned *)count->ptr,
        (const int *)blocks->ptr, K, ratio, pos0, stride);
    return launched();
}

extern "C" uint64_t ds4_gpu_qwen4_attn_part_floats(uint32_t T, uint32_t H, uint32_t D) {
    return (uint64_t)T * H * 64 * (D + 2);
}

extern "C" int ds4_gpu_qwen4_dense_mm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t off, uint32_t type, uint32_t T, uint32_t K, uint32_t M) {
    using namespace qwen4_cuda;
    if (!T || !K || !M || !tensor(x, (uint64_t)T*K*4) || !tensor(out, (uint64_t)T*M*4)) return 0;
    const uint64_t rb = row_bytes(type,K);
    if (!rb) return 0;
    const char *w = weight(map, size, off, rb*M);
    if (!w) return 0;
    return dense_project((float *)out->ptr,(const float *)x->ptr,w,type,T,K,M);
}

extern "C" int ds4_gpu_qwen4_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *map,
        uint64_t size, uint64_t off, uint64_t K, uint64_t M, const ds4_gpu_tensor *x, uint64_t T) {
    if (K > UINT_MAX || M > UINT_MAX || T > UINT_MAX) return 0;
    return ds4_gpu_qwen4_dense_mm_tensor(out, x, map, size, off, 8, T, K, M);
}

extern "C" int ds4_gpu_qwen4_matmul_q8_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
        uint32_t K, uint32_t M, const ds4_gpu_tensor *x) {
    using namespace qwen4_cuda;
    const uint64_t rb = row_bytes(8, K);
    if (!K || !M || !rb || !tensor(w, rb*M) || !tensor(x, (uint64_t)K*4) || !tensor(out, (uint64_t)M*4)) return 0;
    return matvec_dispatch((float *)out->ptr, (const char *)w->ptr, (const float *)x->ptr, 8, 1, K, M);
}

extern "C" int ds4_gpu_qwen4_multi_gemv_tensor(const ds4_gpu_tensor *x, uint32_t T,
        uint32_t K, uint32_t N, ds4_gpu_tensor *const *outs, const void *map, uint64_t size,
        const uint64_t *offsets, const uint32_t *types, const uint32_t *rows) {
    if (!N || N > 4 || !outs || !offsets || !types || !rows) return 0;
    for (unsigned i = 0; i < N; i++)
        if (!ds4_gpu_qwen4_dense_mm_tensor(outs[i], x, map, size, offsets[i], types[i], T, K, rows[i])) return 0;
    return 1;
}

extern "C" int ds4_gpu_qwen4_q8_pair_tensor(ds4_gpu_tensor *o0, ds4_gpu_tensor *o1,
        const void *map, uint64_t size, uint64_t w0, uint64_t w1, uint64_t K,
        uint64_t M0, uint64_t M1, const ds4_gpu_tensor *x, uint64_t T) {
    if ((M0 & 1) || (M1 & 1)) return 0;
    return ds4_gpu_qwen4_matmul_q8_0_tensor(o0, map, size, w0, K, M0, x, T) &&
           ds4_gpu_qwen4_matmul_q8_0_tensor(o1, map, size, w1, K, M1, x, T);
}

extern "C" void ds4_gpu_qwen4_router_replayed(const ds4_gpu_tensor *selected) {
    qwen4_cuda::decode_async.arm_router((const int *)selected->ptr);
}

extern "C" int ds4_gpu_qwen4_router_topk_tensor(ds4_gpu_tensor *sel, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, const ds4_gpu_tensor *x, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t K, ds4_gpu_tensor *sg, uint32_t T, uint32_t NE, uint32_t NS) {
    using namespace qwen4_cuda;
    if (!T || !NE || NE > 512 || !NS || NS > NE || NS > 32 ||
        !tensor(sel, (uint64_t)T*NS*4) || !tensor(weights, (uint64_t)T*NS*4) || !tensor(logits, (uint64_t)T*NE*4)) return 0;
    const char *wg = K ? weight(map, size, off, row_bytes(type, K)) : NULL;
    if (K && (!wg || !tensor(x, (uint64_t)T*K*4) || !tensor(sg, (uint64_t)T*4))) return 0;
    decode_async.arm_router((const int *)sel->ptr);
    const bool warp_select = NE == 256 && NS == 8 &&
        ds4_env_flag_enabled("DS4_CUDA_QWEN4_ROUTER_WARP", 0) && device_is_sm86(sel);
#define QWEN_ROUTER(WARP_SELECT) router<WARP_SELECT><<<T,256,0,cuda_decode_stream()>>>( \
        (int *)sel->ptr, (float *)weights->ptr, (const float *)logits->ptr, \
        K ? (const float *)x->ptr : NULL, wg, K ? (float *)sg->ptr : NULL, NE, NS, K, type)
    if (warp_select) { QWEN_ROUTER(true); }
    else { QWEN_ROUTER(false); }
#undef QWEN_ROUTER
    return launched();
}

extern "C" int ds4_gpu_qwen4_moe_mid_tensor(ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *sel, const void *map, uint64_t size, uint64_t go, uint64_t uo,
        uint32_t type, uint32_t NE, uint32_t T, uint32_t NS, uint32_t K, uint32_t M,
        uint64_t sgo, uint64_t suo, uint32_t st) {
    using namespace qwen4_cuda;
    const unsigned NO = NS + (st != UINT_MAX);
    if (!T || !NE || !NS || !K || !M || !tensor(mid, (uint64_t)T*NO*M*4) ||
        !tensor(x, (uint64_t)T*K*4) || !tensor(sel, (uint64_t)T*NS*4)) return 0;
    const uint64_t bytes = expert_row_bytes(type, K)*M*NE, sb = row_bytes(st, K)*M;
    const char *g = expert_weight(map,size,go,bytes), *u = expert_weight(map,size,uo,bytes);
    const char *sg = st != UINT_MAX ? weight(map,size,sgo,sb) : NULL;
    const char *su = st != UINT_MAX ? weight(map,size,suo,sb) : NULL;
    if (!g || !u || (st != UINT_MAX && (!sg || !su))) return 0;
    const char *const *p0 = NULL, *const *p1 = NULL;
    if (!stage_experts(map,size,go,uo,bytes/NE,(const int *)sel->ptr,NE,T,NS,true,&p0,&p1)) return 0;
    const int ok = moe_mv_dispatch((float *)mid->ptr,(const float *)x->ptr,(const int *)sel->ptr,
                           g,u,sg,su,type,st,NE,T,NS,K,M,false,p0,p1);
    if (ok && tiered_cache(map) && !decode_async.record_compute_done(cuda_decode_stream())) return 0;
    return ok;
}

extern "C" int ds4_gpu_qwen4_moe_down_tensor(ds4_gpu_tensor *part, const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *sel, const void *map, uint64_t size, uint64_t off,
        uint32_t type, uint32_t NE, uint32_t T, uint32_t NS, uint32_t K, uint32_t M,
        uint64_t so, uint32_t st) {
    using namespace qwen4_cuda;
    const unsigned NO = NS + (st != UINT_MAX);
    if (!T || !NE || !NS || !K || !M || !tensor(part,(uint64_t)T*NO*M*4) ||
        !tensor(mid,(uint64_t)T*NO*K*4) || !tensor(sel,(uint64_t)T*NS*4)) return 0;
    const char *w = expert_weight(map,size,off,expert_row_bytes(type,K)*M*NE);
    const char *sw = st != UINT_MAX ? weight(map,size,so,row_bytes(st,K)*M) : NULL;
    if (!w || (st != UINT_MAX && !sw)) return 0;
    const char *const *p0 = NULL, *const *p1 = NULL;
    if (!stage_experts(map,size,off,0,expert_row_bytes(type,K)*M,(const int *)sel->ptr,
                       NE,T,NS,false,&p0,&p1)) return 0;
    const int ok = moe_mv_dispatch((float *)part->ptr,(const float *)mid->ptr,(const int *)sel->ptr,
                           w,NULL,sw,NULL,type,st,NE,T,NS,K,M,true,p0,p1);
    if (ok && tiered_cache(map) && !decode_async.record_compute_done(cuda_decode_stream())) return 0;
    return ok;
}

extern "C" int ds4_gpu_qwen4_moe_reduce_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *part,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg, const ds4_gpu_tensor *sh,
        ds4_gpu_tensor *R, const ds4_gpu_tensor *inj, uint32_t T, uint32_t NS, uint32_t stride,
        uint32_t D, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !NS || !D || stride < NS + (sg && !sh) || hc > 4 ||
        !tensor(out,(uint64_t)T*D*4) || !tensor(part,(uint64_t)T*stride*D*4) ||
        !tensor(weights,(uint64_t)T*NS*4) || (sg && !tensor(sg,(uint64_t)T*4)) ||
        (sh && !tensor(sh,(uint64_t)T*D*4)) ||
        (hc && (!tensor(R,(uint64_t)T*hc*D*4) || !tensor(inj,(uint64_t)T*hc*hc*8*4)))) return 0;
    moe_reduce<<<dim3((D+255)/256,T),256,0,cuda_decode_stream()>>>((float *)out->ptr,
        hc ? (float *)R->ptr : NULL, hc ? (const float *)inj->ptr : NULL, (const float *)part->ptr,
        (const float *)weights->ptr, sg ? (const float *)sg->ptr : NULL, sh ? (const float *)sh->ptr : NULL,
        NS,stride,D,hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_moe_build_lists_tensor(ds4_gpu_tensor *lists, ds4_gpu_tensor *counts,
        const ds4_gpu_tensor *sel, uint32_t T, uint32_t NS, uint32_t NE, uint32_t cap) {
    using namespace qwen4_cuda;
    if (!T || !NS || NS > NE || !NE || NE > 512 || cap < T || (uint64_t)T*NS > INT_MAX ||
        !tensor(lists,(uint64_t)NE*cap*4) || !tensor(counts,(uint64_t)NE*4) || !tensor(sel,(uint64_t)T*NS*4)) return 0;
    route_selected = (const int *)sel->ptr; route_lists = (const int *)lists->ptr;
    route_counts = (const int *)counts->ptr;
    route_T = T; route_NS = NS; route_NE = NE; route_cap = cap; route_ready = false;
    expert_lists<<<1,256,0,cuda_decode_stream()>>>((int *)lists->ptr,(int *)counts->ptr,(const int *)sel->ptr,T*NS,NE,cap);
    return launched();
}

static int qwen4_moe_mm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t o0, uint64_t o1, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap, bool down) {
    using namespace qwen4_cuda;
    transfer_workload_rows = T;
    decode_async.invalidate_route();
    if (expert_read_active && !expert_reads_finish()) return 0;
    if (!T || !NE || !NS || NS > NE || NO < NS || !K || !M || cap < T ||
        !tensor(out,(uint64_t)T*NO*M*4) || !tensor(x,(uint64_t)T*(down ? NO : 1)*K*4) ||
        !tensor(lists,(uint64_t)NE*cap*4) || !tensor(counts,(uint64_t)NE*4)) return 0;
    const uint64_t bytes = expert_row_bytes(type,K)*M*NE;
    std::vector<int> fallback_uses, fallback_ids;
    const int *uses = NULL, *ids = NULL;
    const char *const *routed0 = NULL, *const *routed1 = NULL;
    if (expert_cache_enabled(map)) {
        const cudaStream_t stream = cuda_decode_stream();
        if ((!route_ready || down) && route_lists == lists->ptr && route_counts == counts->ptr &&
            route_T == T && route_NS == NS && route_NE == NE && route_cap == cap) {
            if (!route_ready && !route_read(route_selected, T, NS, NE, stream)) return 0;
            route_ready = true;
            ids = route_host; uses = route_host + (uint64_t)T * NS;
            if (!down) expert_routes_capture(route_selected, T, NS, ids);
        } else {
            /* External callers may supply prebuilt lists. Preserve that API;
             * only the engine/list-builder path can reuse compact routing. */
            fallback_uses.resize(NE); fallback_ids.resize((uint64_t)T * NS, -1);
            std::vector<int> routes((uint64_t)NE * cap);
            if (!cuda_ok(cudaMemcpyAsync(fallback_uses.data(), counts->ptr, NE * sizeof(int),
                         cudaMemcpyDeviceToHost, stream), "Qwen prefill expert usage") ||
                !cuda_ok(cudaMemcpyAsync(routes.data(), lists->ptr, routes.size() * sizeof(int),
                         cudaMemcpyDeviceToHost, stream), "Qwen prefill routes") ||
                !cuda_ok(cudaStreamSynchronize(stream), "Qwen prefill routes ready")) return 0;
            for (unsigned e = 0; e < NE; e++) for (int j = 0; j < fallback_uses[e]; j++) {
                const int r = routes[(uint64_t)e * cap + j];
                if (r >= 0 && (uint64_t)r < (uint64_t)T * NS) fallback_ids[r] = e;
            }
            ids = fallback_ids.data(); uses = fallback_uses.data();
        }
        /* Even when down reuses the host plan, drain the preceding GEMM before
         * eviction can overwrite an allocation it consumes. */
        if (down && !cuda_ok(cudaStreamSynchronize(stream), "Qwen prior experts consumed")) return 0;
        expert_cache_next_epoch();
        expert_cache_observe(o0, bytes / NE, NE, T, NS, ids);
        if (!down) profile_observe(o0, T, NS, ids);
        if (!down) expert_cache_observe(o1, bytes / NE, NE, T, NS, ids);
        for (unsigned e = 0; e < NE; e++) if (uses[e] > 0) {
            expert_cache_touch(o0 + e * (bytes / NE));
            if (!down) expert_cache_touch(o1 + e * (bytes / NE));
        }
    }
    const char *w0 = expert_weight(map,size,o0,bytes), *w1 = down ? NULL : expert_weight(map,size,o1,bytes);
    if (!w0 || (!down && !w1)) return 0;
    if ((tiered_cache(map) || (ds4_env_flag_enabled("DS4_CUDA_QWEN4_PREFILL_STAGE", 0) && T >= 64)) && g_n_gpus <= 1) {
        /* The legacy staging path retains its full-expert layout. Tiered
         * staging uses two bounded groups with explicit consumption events;
         * its storage is separate from the kernel's tile-schedule scratch. */
        cuda_stream_selected_cache &cache = g_stream_selected_cache;
        cache.logical_tier = 0;
        const cudaStream_t stream = cuda_decode_stream();
        if (tiered_cache(map)) {
            /* All current hits were pinned above. Reuse the same immutable
             * expert slots as decode, without copying hits into a second
             * full-layer buffer. Cold experts that cannot enter the cache
             * still execute from transient VRAM; no route is omitted. */
            unsigned width = 64;
            const char *group_env = getenv("DS4_CUDA_QWEN4_COPY_GROUP");
            if (group_env && *group_env) {
                char *end = NULL; const unsigned long v = strtoul(group_env, &end, 10);
                if (end != group_env && !*end && v >= 1 && v <= NE) width = (unsigned)v;
            }
            const bool overlap = !ds4_env_flag_enabled("DS4_CUDA_QWEN4_NO_OVERLAP", 0);
            if (!overlap) width = NE;
            width = std::min(width, NE);
            const unsigned groups = (NE + width - 1u) / width;
            if (!expert_group_ensure(NE, groups)) return 0;
            const unsigned buffers = overlap ? 2u : 1u;
            const uint64_t projection_bytes = (uint64_t)width * (bytes / NE);
            const uint64_t group_bytes = projection_bytes * (down ? 1u : 2u);
            const uint64_t table_offset = (group_bytes * buffers + 255u) & ~255ull;
            if (!cuda_stream_selected_ensure_bytes(&cache.prefill_ptr, &cache.prefill_capacity,
                         table_offset + (uint64_t)NE * 2u * sizeof(char *), "Qwen grouped prefill weights")) return 0;
            const auto metadata = expert_group_clear_metadata(NE, groups, 2);
            int *host_counts = metadata.counts;
            const char **ptrs = metadata.pointers;
            char *table = cache.prefill_ptr + table_offset;
            const cudaStream_t copy = overlap ? expert_copy_stream : stream;
            expert_reads_begin(o0, o1, bytes / NE, NE, width, uses, down);
            int ok = 0;
            for (unsigned group = 0; group < groups; group++) {
                const unsigned first = group * width, last = std::min(first + width, NE);
                unsigned pairs = 0, active = 0;
                for (unsigned e = first; e < last; e++) if (uses[e] > 0) {
                    host_counts[(uint64_t)group * NE + e] = std::min(uses[e], (int)cap);
                    pairs += host_counts[(uint64_t)group * NE + e]; active++;
                }
                if (!pairs) continue;
                const unsigned buffer = group % buffers;
                /* An empty previous group has no writes/consumer. Waiting on
                 * a prior recorded event is harmless; an unrecorded event is
                 * complete by CUDA's contract. */
                if (overlap && group >= buffers && !cuda_ok(cudaStreamWaitEvent(copy,
                        expert_group_consumed[buffer], 0), "Qwen staging reuse")) goto prefill_reads_done;
                /* The hybrid/KV arena is ordinary RAM. Aggregate small
                 * projection copies here as in the hybrid scheduler, so the
                 * fallback does not wait for each pair of pinned buffers. */
                const bool pageable_batch = expert_ram_is_pageable();
                if (pageable_batch && !transfer_batch_begin(copy)) goto prefill_reads_done;
                char *group_weights = cache.prefill_ptr + buffer * group_bytes;
                for (unsigned w = 0; w < (down ? 1u : 2u); w++) for (unsigned e = first; e < last; e++) {
                    if (uses[e] <= 0) continue;
                    const uint64_t off = (w ? o1 : o0) + e * (bytes / NE);
                    const char *cached = NULL;
                    if (!expert_cache_get(map, off, bytes / NE, copy, &cached)) goto prefill_reads_done;
                    char *dst = group_weights + w * projection_bytes + (e - first) * (bytes / NE);
                    if (!cached && !expert_transfer(map, off, bytes / NE, dst, copy)) goto prefill_reads_done;
                    ptrs[w * NE + e] = cached ? cached : dst;
                }
                if (pageable_batch && !transfer_batch_end()) goto prefill_reads_done;
                int *group_counts = expert_group_counts + (uint64_t)group * NE;
                if (!cuda_ok(cudaMemcpyAsync(group_counts, host_counts + (uint64_t)group * NE,
                             NE * sizeof(int), cudaMemcpyHostToDevice, copy), "Qwen group counts")) goto prefill_reads_done;
                for (unsigned w = 0; w < (down ? 1u : 2u); w++)
                    if (!cuda_ok(cudaMemcpyAsync(table + (w * NE + first) * sizeof(char *),
                                 ptrs + w * NE + first, (last - first) * sizeof(char *),
                                 cudaMemcpyHostToDevice, copy), "Qwen group pointers")) goto prefill_reads_done;
                /* Groups write disjoint (token, slot) outputs. Their reductions
                 * remain in the original final kernel and slot order. The host
                 * wait is replaced by the precise copy -> compute dependency. */
                if (overlap && (!cuda_ok(cudaEventRecord(expert_copy_ready, copy), "Qwen group ready") ||
                    !cuda_ok(cudaStreamWaitEvent(stream, expert_copy_ready, 0), "Qwen group dependency"))) goto prefill_reads_done;
                expert_copy_groups++;
                if (!matrix_dispatch((float *)out->ptr, (const float *)x->ptr,
                        group_weights, down ? NULL : group_weights + projection_bytes,
                        (const int *)lists->ptr, group_counts, type, NE, T, NS, NO, K, M, cap,
                        down, (const char *const *)table, down ? NULL : (const char *const *)table + NE,
                        pairs, active)) goto prefill_reads_done;
                if (overlap && !cuda_ok(cudaEventRecord(expert_group_consumed[buffer], stream),
                                       "Qwen staging consumed")) goto prefill_reads_done;
            }
            ok = 1;
prefill_reads_done:
            const int transfer_ok = transfer_batch_end();
            const int read_ok = expert_reads_finish();
            return ok && transfer_ok && read_ok;
        } else {
            if (!cuda_stream_selected_ensure_bytes(&cache.prefill_ptr, &cache.prefill_capacity,
                             bytes * (down ? 1u : 2u), "Qwen prefill weights")) return 0;
            if (!cuda_ok(cudaMemcpyAsync(cache.prefill_ptr, (const char *)map + o0, bytes,
                                        cudaMemcpyHostToDevice, stream), "Qwen prefill expert transfer")) return 0;
            if (!down && !cuda_ok(cudaMemcpyAsync(cache.prefill_ptr + bytes, (const char *)map + o1, bytes,
                                                  cudaMemcpyHostToDevice, stream), "Qwen prefill up transfer")) return 0;
        }
        w0 = cache.prefill_ptr;
        if (!down) w1 = cache.prefill_ptr + bytes;
    }
    return matrix_dispatch((float *)out->ptr,(const float *)x->ptr,w0,w1,(const int *)lists->ptr,
        (const int *)counts->ptr,type,NE,T,NS,NO,K,M,cap,down,routed0,routed1);
}

extern "C" int ds4_gpu_qwen4_moe_mm_mid_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t go, uint64_t uo, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap) {
    return qwen4_moe_mm(out,x,lists,counts,map,size,go,uo,type,NE,T,NS,NO,K,M,cap,false);
}

extern "C" int ds4_gpu_qwen4_moe_mm_down_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap) {
    const int ok = qwen4_moe_mm(out,x,lists,counts,map,size,off,0,type,NE,T,NS,NO,K,M,cap,true);
    /* The compact plan belongs to one mid/down pair. A later external call
     * with the same list addresses must read back and drain its predecessor. */
    qwen4_cuda::route_reset();
    return ok;
}

#include "ds4_qwen4_ring.cuh"

extern "C" int ds4_gpu_qwen4_gdn_front_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *map, uint64_t size, uint64_t co, uint64_t ao, uint64_t bo, uint64_t so, uint64_t dto,
        uint32_t type, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D, uint32_t CK, uint32_t K,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t C = ((uint64_t)2*Hk+Hv)*D, hb = (CK-1)*C*4;
    if (!T || !Hk || !Hv || !D || !K || C > UINT_MAX || CK < 2 || CK > 4 ||
        !tensor(qkv,(uint64_t)T*C*4) || !tensor(state,hb) ||
        (snap && (st >= T || !tensor(snap,hb))) || (snap2 && (st2 >= T || !tensor(snap2,hb)))) return 0;
    const char *w = weight(map,size,co,C*CK*4);
    if (!w || !ds4_gpu_qwen4_dense_mm_tensor(ga,mixed,map,size,ao,type,T,K,Hv) ||
              !ds4_gpu_qwen4_dense_mm_tensor(gb,mixed,map,size,bo,type,T,K,Hv)) return 0;
    if (!launch_conv((float *)qkv->ptr, (float *)state->ptr, (const float *)w, T,C,CK,true,
                     snap ? (float *)snap->ptr : NULL,st,snap2 ? (float *)snap2->ptr : NULL,st2)) return 0;
    return ds4_gpu_qwen4_gdn_prep_tensor(qkv,ga,gb,map,size,so,dto,T,Hk,Hv,D);
}

extern "C" int ds4_gpu_qwen4_decode_fusions_enabled(void) { return 1; }

extern "C" int ds4_gpu_qwen4_hc_combine_norm_tensor(ds4_gpu_tensor *next, const ds4_gpu_tensor *blk,
        const ds4_gpu_tensor *oldinj, ds4_gpu_tensor *xn, ds4_gpu_tensor *inj, const ds4_gpu_tensor *R,
        const void *map, uint64_t size, uint64_t go, uint64_t io, uint32_t type,
        uint32_t T, uint32_t E, uint32_t hc, uint32_t ni, float eps) {
    const uint64_t bytes = (uint64_t)T*E*hc*4;
    if (!qwen4_cuda::tensor(next,bytes) || !qwen4_cuda::tensor(R,bytes) || next->ptr == R->ptr ||
        !inj || !oldinj || inj->ptr == oldinj->ptr) return 0;
    if (!cuda_ok(cudaMemcpyAsync(next->ptr,R->ptr,bytes,cudaMemcpyDeviceToDevice,cuda_decode_stream()),"Qwen HC copy")) return 0;
    return ds4_gpu_qwen4_hc_combine_tensor(next,blk,oldinj,T,E,hc) &&
           ds4_gpu_qwen4_hc_norm_tensor(xn,inj,next,map,size,go,io,type,T,E,hc,ni,eps);
}

template<bool GROUPED>
static int cuda_qwen4_mtp_stage_tensor(ds4_gpu_tensor *cat, const ds4_gpu_tensor *e,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t eo, uint64_t ho,
        uint32_t E, uint32_t hc, float eps) {
    using namespace qwen4_cuda;
    if (!E || !hc || hc > 4 || !tensor(cat,(uint64_t)(hc+1)*2*E*4) ||
        !tensor(e,(uint64_t)E*4) || !tensor(R,(uint64_t)hc*E*4)) return 0;
    const char *ge = weight(map,size,eo,(uint64_t)E*4), *gh = weight(map,size,ho,(uint64_t)hc*E*4);
    if (!ge || !gh) return 0;
    mtp_stage<GROUPED><<<hc+1,256,0,cuda_decode_stream()>>>((float *)cat->ptr,(const float *)e->ptr,
        (const float *)R->ptr,(const float *)ge,(const float *)gh,E,hc,eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_mtp_stage_tensor(ds4_gpu_tensor *cat, const ds4_gpu_tensor *e,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t eo, uint64_t ho,
        uint32_t E, uint32_t hc, float eps) {
    return cuda_qwen4_mtp_stage_tensor<false>(cat, e, R, map, size, eo, ho, E, hc, eps);
}

extern "C" int ds4_gpu_qwen4_mtp_stage_grouped_tensor(ds4_gpu_tensor *cat, const ds4_gpu_tensor *e,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t eo, uint64_t ho,
        uint32_t E, uint32_t hc, float eps) {
    return cuda_qwen4_mtp_stage_tensor<true>(cat, e, R, map, size, eo, ho, E, hc, eps);
}

extern "C" int ds4_gpu_qwen4_mtp_combine_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *proj,
        uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!E || !hc || hc > 4 || !tensor(out,(uint64_t)hc*E*4) || !tensor(proj,(uint64_t)(hc+1)*E*4)) return 0;
    mtp_combine<<<((uint64_t)E*hc+255)/256,256,0,cuda_decode_stream()>>>((float *)out->ptr,(const float *)proj->ptr,E,hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_argmax_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *scratch,
        const ds4_gpu_tensor *logits, uint32_t N) {
    using namespace qwen4_cuda;
    const uint64_t blocks = ((uint64_t)N+4095)/4096;
    if (!N || !tensor(out,4) || !tensor(logits,(uint64_t)N*4) || !tensor(scratch,blocks*sizeof(max_pair))) return 0;
    argmax<false><<<blocks,256,0,cuda_decode_stream()>>>((int *)out->ptr,(max_pair *)scratch->ptr,(const float *)logits->ptr,N);
    argmax<true><<<1,256,0,cuda_decode_stream()>>>((int *)out->ptr,(max_pair *)scratch->ptr,NULL,blocks);
    return launched();
}

extern "C" int ds4_gpu_qwen4_draft_confidence_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *logits, uint32_t N) {
    using namespace qwen4_cuda;
    if (!N || !tensor(out,12) || !tensor(logits,(uint64_t)N*4)) return 0;
    draft_confidence<<<1,256,0,cuda_decode_stream()>>>((int *)out->ptr,(const float *)logits->ptr,N);
    return launched();
}

extern "C" uint64_t ds4_gpu_qwen4_vision_scratch_bytes(
        const ds4_qwen4_vision_weights *w, uint32_t patches) {
    if (!w || !patches || patches > 65532u || patches % 4u ||
        w->n_patch != 16u || w->n_merge != 2u || !w->n_embd || !w->n_ff || !w->n_out)
        return UINT64_MAX;
    /* patch, five hidden buffers, qkv, q/k/v/attention, FFN, merged and output. */
    return ((uint64_t)patches * (3u * 16u * 16u + 13ull * w->n_embd + w->n_ff) +
            (uint64_t)(patches / 4u) * w->n_out) * sizeof(float);
}

extern "C" int ds4_gpu_qwen4_vision_encode(float *out, const float *patches, const float *pos_embed,
        uint32_t N, uint32_t grid_w, const void *map, uint64_t size, const ds4_qwen4_vision_weights *w) {
    using namespace qwen4_cuda;
    if (!out || !patches || !pos_embed || !w || !map || !N || N > 65535 || ds4_gpu_commands_active()) return 0;
    const unsigned E = w->n_embd, FF = w->n_ff, H = w->n_head, D = H ? E/H : 0;
    const unsigned P = w->n_patch, M = w->n_merge, O = w->n_out;
    if (M != 2 || !grid_w || grid_w%M || N%grid_w || (N/grid_w)%M ||
        (D != 64 && D != 72) || H*D != E || !FF || !O || !P || P > 32 || E%32) return 0;
    const unsigned IP = 3*P*P, ME = E*M*M, merged = N/(M*M);
    std::vector<ds4_gpu_tensor *> buffers;
    auto alloc = [&](uint64_t n) {
        ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n*4);
        buffers.push_back(t);
        return t;
    };
    ds4_gpu_tensor *patch = alloc((uint64_t)N*IP), *a0 = alloc((uint64_t)N*E), *a1 = alloc((uint64_t)N*E);
    ds4_gpu_tensor *pos = alloc((uint64_t)N*E), *x = alloc((uint64_t)N*E), *tmp = alloc((uint64_t)N*E);
    ds4_gpu_tensor *qkv = alloc((uint64_t)N*3*E), *q = alloc((uint64_t)N*E), *k = alloc((uint64_t)N*E);
    ds4_gpu_tensor *v = alloc((uint64_t)N*E), *attn = alloc((uint64_t)N*E), *ffn = alloc((uint64_t)N*FF);
    ds4_gpu_tensor *m0 = alloc((uint64_t)merged*ME), *res = alloc((uint64_t)merged*O);
    bool ok = true, active = false;
    for (const auto b : buffers) if (!b) ok = false;
    auto ptr = [](ds4_gpu_tensor *t) { return (float *)t->ptr; };
    auto wf = [&](uint64_t off, unsigned n) { return (const float *)weight(map,size,off,(uint64_t)n*4); };
    auto mm = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t off, unsigned type,
                  unsigned rows, unsigned K, unsigned M) {
        return ds4_gpu_qwen4_dense_mm_tensor(dst,src,map,size,off,type,rows,K,M);
    };
    auto norm = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t wo, uint64_t bo) {
        const float *wgt = wf(wo,E), *bias = wf(bo,E);
        if (!wgt || !bias) return 0;
        vis_norm<<<N,256,0,cuda_decode_stream()>>>(ptr(dst),(const float *)src->ptr,wgt,bias,E,w->eps);
        return launched();
    };
    auto add = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bo, unsigned rows,
                   unsigned width, unsigned mode) {
        const float *bias = wf(bo,width);
        if (!bias) return 0;
        vis_add<<<((uint64_t)rows*width+255)/256,256,0,cuda_decode_stream()>>>(ptr(dst),
            src ? (const float *)src->ptr : NULL,bias,rows,width,mode);
        return launched();
    };
    do {
        if (!ok) break;
        ok = ds4_gpu_tensor_write(patch,0,patches,(uint64_t)N*IP*4) &&
             ds4_gpu_tensor_write(pos,0,pos_embed,(uint64_t)N*E*4);
        if (!ok || !(active = ds4_gpu_begin_commands())) { ok = false; break; }
        ok = mm(a0,patch,w->patch_w0,w->patch_type,N,IP,E) && mm(a1,patch,w->patch_w1,w->patch_type,N,IP,E);
        const float *pb = wf(w->patch_b,E);
        if (!ok || !pb) { ok = false; break; }
        vis_patch<<<((uint64_t)N*E+255)/256,256,0,cuda_decode_stream()>>>(ptr(x),ptr(a0),ptr(a1),pb,ptr(pos),N,E);
        ok = launched();
        for (unsigned l = 0; ok && l < DS4_QWEN4_VISION_LAYERS; l++) {
            const auto &lw = w->layer[l];
            ok = norm(tmp,x,lw.ln1_w,lw.ln1_b) && mm(qkv,tmp,lw.qkv_w,lw.qkv_type,N,E,3*E);
            const float *qb = wf(lw.qkv_b,3*E);
            if (!ok || !qb) { ok = false; break; }
            vis_qkv<<<N,256,0,cuda_decode_stream()>>>(ptr(q),ptr(k),ptr(v),ptr(qkv),qb,H,D,grid_w);
            vis_attention<<<dim3(N,H),32,0,cuda_decode_stream()>>>(ptr(attn),ptr(q),ptr(k),ptr(v),N,H,D);
            ok = launched() && mm(tmp,attn,lw.out_w,lw.out_type,N,E,E) && add(x,tmp,lw.out_b,N,E,2) &&
                 norm(tmp,x,lw.ln2_w,lw.ln2_b) && mm(ffn,tmp,lw.up_w,lw.up_type,N,E,FF) &&
                 add(ffn,NULL,lw.up_b,N,FF,0) && mm(tmp,ffn,lw.down_w,lw.down_type,N,FF,E) &&
                 add(x,tmp,lw.down_b,N,E,2);
        }
        ok = ok && norm(tmp,x,w->post_ln_w,w->post_ln_b) && mm(m0,tmp,w->mm0_w,w->mm0_type,merged,ME,ME) &&
             add(m0,NULL,w->mm0_b,merged,ME,1) && mm(res,m0,w->mm2_w,w->mm2_type,merged,ME,O) &&
             add(res,NULL,w->mm2_b,merged,O,2);
    } while (false);
    if (active && !ds4_gpu_end_commands()) ok = false;
    if (ok) ok = ds4_gpu_tensor_read(res,0,out,(uint64_t)merged*O*4);
    for (auto it = buffers.rbegin(); it != buffers.rend(); ++it) ds4_gpu_tensor_free(*it);
    return ok;
}

/* The grouped tensor-core attention kernel faults on the audited sm_86
 * CUDA 12.4 path. Keep the existing scalar/split kernels for this device;
 * their independent double-precision gates cover the same model shapes. */
static bool qwen4_group_attention_arch_ok(void) {
    int device = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess) return false;
    return !(prop.major == 8 && prop.minor == 6);
}

extern "C" int ds4_gpu_qwen4_attn_decode_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *gate, const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc,
        const ds4_gpu_tensor *sel, const ds4_gpu_tensor *count, ds4_gpu_tensor *partial,
        uint32_t T, uint32_t H, uint32_t Hkv, uint32_t D, uint32_t pos0, bool sparse, uint32_t stride, float scale) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * H * D * 4, cb = ((uint64_t)pos0 + T) * Hkv * D * 2;
    if (!T || !H || !Hkv || H % Hkv || (D != 32 && D != 128 && D != 256) ||
        !tensor(out, n) || !tensor(q, n) || !tensor(gate, n) || !tensor(kc, cb) || !tensor(vc, cb) ||
        (sparse && (!stride || !tensor(sel, (uint64_t)T * stride * 4) || !tensor(count, (uint64_t)T * 4)))) return 0;
    kv_cache *cache = kv_lookup(kc->ptr);
    if (cache) return kv_lookup(vc->ptr) == cache &&
        kv_attention(cache, out, q, gate, sel, count, partial, T, H, Hkv, D, pos0, sparse, stride, scale);
    const unsigned keys = sparse ? stride : pos0 + T;
    if (!partial && T >= 32 && D == 256 && H/Hkv <= 16 &&
        !((uintptr_t)kc->ptr&15) && !((uintptr_t)vc->ptr&15) &&
        ds4_cuda_attn_tokentile_arch_ok() && qwen4_group_attention_arch_ok() &&
        !g_quality_mode && !getenv("DS4_QWEN4_NO_ATTN_MM")) {
        attention_group<<<dim3(Hkv,T),256,0,cuda_decode_stream()>>>((float *)out->ptr,
            (const float *)q->ptr,(const float *)gate->ptr,(const __half *)kc->ptr,(const __half *)vc->ptr,
            sparse ? (const int *)sel->ptr : NULL,sparse ? (const unsigned *)count->ptr : NULL,
            H,Hkv,pos0,stride,sparse,scale,NULL);
        return launched();
    }
    const unsigned splits = partial ? std::min(64u, (keys + 31) / 32) : 1;
    if (partial && !tensor(partial, (uint64_t)T * H * splits * (D + 2) * 4)) return 0;
    const dim3 grid((H + 3) / 4, T, splits);
#define QWEN_ATTN(DIM, CELLS) attention<DIM, CELLS><<<grid, 128, 0, cuda_decode_stream()>>>((float *)out->ptr, \
        partial ? (float *)partial->ptr : NULL, (const float *)q->ptr, (const float *)gate->ptr, \
        (const __half *)kc->ptr, (const __half *)vc->ptr, sparse ? (const int *)sel->ptr : NULL, \
        sparse ? (const unsigned *)count->ptr : NULL, H, Hkv, pos0, stride, sparse, splits, (keys + splits - 1) / splits, scale,NULL)
    if (D == 32) { QWEN_ATTN(32, 1); }
    else if (D == 128) { QWEN_ATTN(128, 1); }
    else if (attention_v_prefetch_enabled(out, T, keys)) { QWEN_ATTN(256, 4); }
    else { QWEN_ATTN(256, 1); }
#undef QWEN_ATTN
    if (!launched()) return 0;
    if (splits > 1) attn_merge<<<dim3(H, T), D, 0, cuda_decode_stream()>>>((float *)out->ptr,
        (const float *)partial->ptr, (const float *)gate->ptr, H, D, splits);
    return launched();
}

extern "C" int ds4_gpu_qwen4_cache_prepare(uint32_t ctx, uint32_t prefill,
        const void *map, uint64_t size,
        const uint64_t *offsets, const uint64_t *sizes, uint32_t count,
        uint64_t min_bytes, uint64_t max_bytes) {
    using namespace qwen4_cuda;
    if (!ctx || !prefill || !tiered_cache(map) || !offsets || !sizes || !count) return 0;
    uint64_t dense_bytes = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (!sizes[i] || offsets[i] > size || sizes[i] > size - offsets[i] ||
            dense_bytes > UINT64_MAX - sizes[i]) return 0;
        dense_bytes += sizes[i];
    }
    if (cache_ctx != ctx || cache_prefill != prefill || dense_required != dense_bytes) {
        /* Free VRAM already reflects all graphs and the auxiliary model.
         * Recompute for a newly allocated context; conversation length alone
         * cannot release a KV allocation made for a larger --ctx. */
        g_model_auto_cache_limit = 0;
        cache_budget_logged = false;
    }
    cache_ctx = ctx; cache_prefill = prefill; dense_required = dense_bytes;
    expert_min_bytes = min_bytes; expert_max_bytes = max_bytes;
    for (uint32_t i = 0; i < count; i++)
        if (!weight(map, size, offsets[i], sizes[i])) return 0;
    return 1;
}

extern "C" uint64_t ds4_gpu_qwen4_expert_state_bytes(void) { return qwen4_cuda::expert_state_bytes(); }
extern "C" int ds4_gpu_qwen4_expert_state_export(void *buffer, uint64_t bytes) { return qwen4_cuda::expert_state_export(buffer, bytes); }
extern "C" int ds4_gpu_qwen4_expert_state_import(const void *buffer, uint64_t bytes) { return qwen4_cuda::expert_state_import(buffer, bytes); }

#include "ds4_qwen4_tuning.cuh"
#include "ds4_qwen4_hybrid.cuh"
#include "ds4_qwen4_profile.cuh"
#include "ds4_qwen4_reclaim.cuh"

/* Low-level diagnostic used by the CUDA primitive gate. Exercise mixed
 * DMA, publication inside a batch and reuse beyond both 64 MiB buffers. */
extern "C" int ds4_gpu_qwen4_transfer_selftest(void) {
    using namespace qwen4_cuda;
    const uint64_t block = 1048576u; const unsigned count = 180;
    std::vector<unsigned char> input(block * 2u), output(block * count, 0);
    for (uint64_t i = 0; i < block; i++) {
        input[i] = (unsigned char)(i * 31u + 17u); input[block + i] = (unsigned char)(i * 13u + 91u);
    }
    ds4_gpu_tensor *device = ds4_gpu_tensor_alloc(block * 4u);
    cudaStream_t copy = NULL;
    if (!device || !cuda_ok(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "Qwen test DMA stream")) {
        ds4_gpu_tensor_free(device); return 0;
    }
    unsigned state[4] = {}, expected[count]; bool ok = true;
    for (unsigned i = 0; i < 4 && ok; i++)
        ok = transfer_upload((char *)device->ptr + i * block, input.data(), block, copy) != 0;
    ok = ok && transfer_batch_begin(copy);
    for (unsigned i = 0; i < count && ok; i++) {
        const unsigned slot = i % 4u; expected[i] = state[slot]; state[slot] ^= 1u;
        ok = transfer_download(output.data() + i * block, (char *)device->ptr + slot * block, block, copy) &&
             transfer_upload((char *)device->ptr + slot * block, input.data() + state[slot] * block, block, copy);
        if (i == 5u && ok) {
            ok = transfer_source_ready(output.data() + i * block, block) &&
                 !memcmp(output.data() + i * block, input.data() + expected[i] * block, block);
            if (ok) ok = transfer_upload((char *)device->ptr + slot * block, output.data() + i * block, block, copy);
            if (ok) state[slot] = expected[i];
        }
    }
    const int finished = transfer_batch_end();
    ok = finished && ok;
    for (unsigned i = 0; i < count && ok; i++)
        ok = !memcmp(output.data() + i * block, input.data() + expected[i] * block, block);
    (void)cudaStreamSynchronize(copy); (void)cudaStreamDestroy(copy); ds4_gpu_tensor_free(device);
    return ok;
}

extern "C" int ds4_gpu_qwen4_tier_stats_get(ds4_gpu_qwen4_tier_stats *out) {
    using namespace qwen4_cuda;
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!g_qwen4_tiered_cache) return 0;
    out->weight_hits = expert_hits; out->cpu_pairs = hybrid_cpu_pairs;
    out->gpu_pairs = hybrid_gpu_hits; out->pcie_pairs = hybrid_pcie_pairs;
    out->ssd_bytes = expert_disk_bytes; out->ssd_reads = expert_disk_reads;
    out->expert_h2d_bytes = expert_h2d_bytes;
    out->kv_h2d_bytes = kv_total_uploaded; out->kv_hits = kv_total_hits; out->kv_misses = kv_total_misses;
    out->host_weight_bytes = ram_allocated; out->kv_host_bytes = kv_host_reserved;
    out->staging_bytes = (transfer_host[0] != NULL) * transfer_capacity + (transfer_host[1] != NULL) * transfer_capacity;
    out->staging_bytes += expert_group_capacity + decode_async.host_pinned_bytes() + ssd_stage_ring.allocated_bytes();
    out->hybrid_workspace_bytes += g_stream_selected_cache.prefill_capacity + expert_group_counts_capacity +
        decode_async.dev_bytes();
    for (const auto &pair : kv_prefill_stage) for (const auto *t : pair) if (t) out->kv_workspace_bytes += t->bytes;
    out->expert_vram_bytes = expert_reserved; out->cpu_wait_seconds = hybrid_cpu_seconds;
    out->cpu_h2d_bytes = hybrid_cpu_h2d_bytes; out->activation_d2h_bytes = hybrid_activation_d2h_bytes;
    out->cpu_stage_jobs = transfer_stage_jobs;
    out->hybrid_host_bytes += decode_rank_bytes();
    out->staging_wait_seconds = transfer_stage_wait; out->victim_select_seconds = victim_cpu_seconds;
    out->expert_misses = expert_misses; out->expert_evictions = expert_evictions;
    out->ram_hits = ram_hits; out->ram_misses = ram_misses; out->ram_evictions = ram_evictions;
    out->expert_demotions = expert_demotions; out->async_reads = expert_async_reads;
    out->decode_hits = decode_expert_hits; out->decode_misses = decode_expert_misses;
    out->decode_h2d_bytes = decode_h2d_bytes; out->decode_ssd_bytes = decode_ssd_bytes;
    out->ssd_read_seconds = expert_read_seconds; out->ssd_wait_seconds = expert_read_wait_seconds;
    out->h2d_seconds = expert_h2d_seconds; out->gpu_weight_wait_seconds = expert_gpu_wait_seconds;
    out->host_pinned_bytes = out->staging_bytes + route_host_capacity;
    out->host_pageable_bytes = kv_host_reserved + out->hybrid_host_bytes;
    if (ram_pageable) out->host_pageable_bytes += ram_allocated;
    else out->host_pinned_bytes += ram_allocated;
    for (const auto &entry : kv_caches) {
        const kv_cache *c = entry.second;
        if (entry.first != c->device[0]) continue;
        out->kv_resident_bytes += (uint64_t)c->resident * c->row_bytes * 2u;
        out->kv_workspace_bytes += c->append_k->bytes + c->append_v->bytes + c->table->bytes;
    }
    for (const auto &h : hybrid_states) if (h.capacity) {
        const ds4_gpu_tensor *tensors[] = {h.lists, h.counts, h.d_cpu_pairs, h.d_output, h.d_raw_gu, h.d_cpu_mid, h.staging,
            h.d_mask[0], h.d_mask[1], h.d_mask[2], h.d_ptrs[0], h.d_ptrs[1], h.d_ptrs[2]};
        for (const auto *t : tensors) if (t) out->hybrid_workspace_bytes += t->bytes;
        out->hybrid_host_bytes += h.capacity * (8u + 3u * sizeof(int)) +
            9u * std::max(h.capacity, (uint64_t)h.uses.size()) * sizeof(char *);
        if (h.cpu_buffers) out->hybrid_host_bytes +=
            (h.capacity / h.NS) * h.E * sizeof(float) + h.capacity * (h.E + 3ull * h.F) * sizeof(float);
    }
    return 1;
}

extern "C" int ds4_gpu_qwen4_layer_stats_get(ds4_gpu_qwen4_layer_cache_stats *out,
        uint32_t max_layers, uint32_t *out_count) {
    return qwen4_cuda::expert_layers.export_stats(out, max_layers, out_count);
}

/* Proactively restore hot experts into VRAM after parking/checkpoint restore,
 * bounded by current VRAM budget and optional caller cap. Never evicts hotter
 * residents or exceeds budgets. */
extern "C" int ds4_gpu_qwen4_expert_preload_warm(uint64_t max_bytes) {
    using namespace qwen4_cuda;
    if (!g_qwen4_tiered_cache || !g_model_host_base || expert_layers.empty() || expert_frequency.empty())
        return 1;
    const uint64_t budget_total = expert_placement_budget();
    uint64_t available = budget_total > expert_reserved ? budget_total - expert_reserved : 0;
    if (max_bytes && max_bytes < available) available = max_bytes;
    if (!available) return 1;

    using candidate = expert_layer_tracker::warm_candidate;
    std::vector<candidate> list = expert_layers.collect_warm_candidates(expert_slot_by_offset, expert_frequency);
    if (list.empty()) return 1;
    std::sort(list.begin(), list.end(), [](const candidate &a, const candidate &b) {
        return a.freq != b.freq ? a.freq > b.freq : a.off < b.off;
    });
    if (!expert_copy_stream &&
        !cuda_ok(cudaStreamCreateWithFlags(&expert_copy_stream, cudaStreamNonBlocking), "Qwen warm preload stream")) return 0;
    const cudaStream_t copy = expert_copy_stream;
    transfer_workload_rows = 1;
    expert_cache_next_epoch();
    uint64_t planned = 0;
    std::vector<candidate> chosen;
    for (const auto &c : list) {
        if (c.bytes > available - planned) break;
        chosen.push_back(c);
        planned += c.bytes;
    }
    if (chosen.empty()) return 1;
    if (expert_reads_start()) {
        expert_read_cursor = 0; expert_read_offsets.clear(); expert_read_sizes.clear();
        for (const auto &c : chosen) {
            expert_read_offsets.push_back(c.off); expert_read_sizes.push_back(c.bytes);
        }
        expert_reads_pump();
    }
    const bool pageable_batch = expert_ram_is_pageable();
    if (pageable_batch && !transfer_batch_begin(copy)) { (void)expert_reads_finish(); return 0; }
    int ok = 1;
    for (const auto &c : chosen) {
        const char *ptr = NULL;
        if (!expert_cache_get(g_model_host_base, c.off, c.bytes, copy, &ptr)) { ok = 0; break; }
    }
    if (pageable_batch && !transfer_batch_end()) ok = 0;
    const int reads_ok = expert_reads_finish();
    const int sync_ok = cuda_ok(cudaStreamSynchronize(copy), "Qwen warm preload ready");
    return ok && reads_ok && sync_ok;
}
