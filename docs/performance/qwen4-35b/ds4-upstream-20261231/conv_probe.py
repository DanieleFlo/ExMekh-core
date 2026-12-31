#!/usr/bin/env python3
"""Compare the two unmodified CUDA kernels from git. Run from the ds4 root."""
import pathlib
import subprocess
import tempfile

FORK = "2294c6f2fbef4a3f737134dcb0ffc15811a70b23"
UPSTREAM = "18495dccf94a1f15c5e3442437dcfc01f1649859"

PREAMBLE = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cstring>
#include <climits>
#include <cstdlib>

#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); exit(1); } } while (0)
"""

BENCH = r"""
static uint32_t seed = 1234567;
static void init(float **ptr, size_t count, float scale) {
    std::vector<float> v(count);
    for (auto &x: v) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        x = ((seed >> 8) * 0x1p-23f - 1.f) * scale;
    }
    CHECK(cudaMalloc(ptr, count * sizeof(float)));
    CHECK(cudaMemcpy(*ptr, v.data(), count * sizeof(float), cudaMemcpyHostToDevice));
}

int main() {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    puts("tokens,pair,first,serial_us,tiled_us");
    constexpr unsigned C = 8192;
    for (unsigned T: {65u, 128u, 256u, 513u, 1024u, 2048u}) {
        const size_t n = C * T, m = 3 * C;
        const dim3 grid((C+127)/128, (T-1)/64+1);
        float *x0, *h0, *x, *h, *w, *halo;
        init(&x0, n, 1.f);
        init(&h0, m, 1.f);
        init(&w, 4*C, .2f);
        CHECK(cudaMalloc(&x, n*sizeof(float)));
        CHECK(cudaMalloc(&h, m*sizeof(float)));
        CHECK(cudaMalloc(&halo, grid.y*m*sizeof(float)));
        std::vector<float> result[2];
        for (auto &v: result) v.resize(n + m);
        for (int i = -4; i < 32; ++i) {
            float ms[2];
            for (int j = 0; j < 2; ++j) {
                int tiled = (i+4+j)%2;
                CHECK(cudaMemcpy(x, x0, n*sizeof(float), cudaMemcpyDeviceToDevice));
                CHECK(cudaMemcpy(h, h0, m*sizeof(float), cudaMemcpyDeviceToDevice));
                CHECK(cudaEventRecord(start));
                if (tiled) {
                    upstream::conv_boundary<<<grid,128>>>(halo,x,h,C);
                    upstream::conv<true><<<grid,128>>>(x,h,w,T,C,4,true,nullptr,0,nullptr,0,halo);
                } else {
                    local::conv<<<(C+255)/256,256>>>(x,h,w,T,C,4,true,nullptr,0,nullptr,0);
                }
                CHECK(cudaEventRecord(stop));
                CHECK(cudaGetLastError());
                CHECK(cudaEventSynchronize(stop));
                CHECK(cudaEventElapsedTime(&ms[tiled], start, stop));
                if (i == -4 || i == 31) {
                    float *p = result[tiled].data();
                    CHECK(cudaMemcpy(p, x, n*sizeof(float), cudaMemcpyDeviceToHost));
                    CHECK(cudaMemcpy(p+n, h, m*sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
            if ((i == -4 || i == 31) &&
                memcmp(result[0].data(), result[1].data(), (n+m)*sizeof(float))) {
                fprintf(stderr, "Output or history mismatch at T=%u, i=%d\n", T, i);
                return 2;
            }
            if (i >= 0) printf("%u,%d,%s,%.3f,%.3f\n", T,i,i%2 ? "tiled" : "serial",
                               ms[0]*1000, ms[1]*1000);
        }
        for (auto p: {x0,h0,x,h,w,halo}) CHECK(cudaFree(p));
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}
"""


def main():
    def source(revision, path):
        return subprocess.check_output(["git", "show", f"{revision}:{path}"], text=True)

    local = source(FORK, "ds4_qwen4_cuda.cuh")
    upstream = source(UPSTREAM, "ds4_qwen4_conv.cuh")
    first = local.index("__device__ __forceinline__ float sigmoid(float x) {")
    last = local.index("__device__ __forceinline__ float softplus(float x)", first)
    start = local.index("__global__ void conv(float *x, float *history")
    end = local.index("\n}", start) + 2
    unit = (PREAMBLE + local[first:last] + "namespace local {\n" + local[start:end]
            + "\n}\nnamespace upstream {\n" + upstream[:upstream.index("static int launch_conv")]
            + "\n}\n" + BENCH)
    with tempfile.TemporaryDirectory() as work:
        path = pathlib.Path(work) / "conv.cu"
        exe = path.with_suffix("")
        path.write_text(unit)
        subprocess.run(["/usr/local/cuda/bin/nvcc", "-O3", "--use_fast_math", "-std=c++17",
                        "-arch=sm_86", str(path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
