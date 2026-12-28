"""Isolated CUDA check of the actual Qwen4 argmax and draft reduction."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    args = parser.parse_args()
    kernel = (Path(__file__).resolve().parents[1] / "ds4_qwen4_cuda.cuh").read_text()
    source = '#include <cuda_runtime.h>\n#include <cmath>\n#include <vector>\n#include <cassert>\n#include <cstdio>\n'+kernel[kernel.index("struct max_pair { float value; int index; };"):kernel.index("__global__ void vis_patch(")]+r"""
int main() {
 int *out; float *x; max_pair *buf;
 assert(!cudaMallocManaged(&out,12)); assert(!cudaMallocManaged(&x,248320*4));
 assert(!cudaMallocManaged(&buf,64*sizeof(max_pair)));
 for (int n : {1,35,4096,4097,248320}) for (int tie=0;tie<2;tie++) {
   for(int i=0;i<n;++i)x[i]=sinf(i*0.02f)*4.0f;
   x[n-1]=12; if(tie)x[0]=12;
   int winner=tie?0:n-1; double mass=0;float r=-INFINITY;
   for(int i=0;i<n;++i){mass+=std::exp(double(x[i])-12);if(i!=winner)r=fmaxf(r,x[i]);}
   int blocks=(n+4095)/4096;
   argmax<false><<<blocks,256>>>(out,buf,x,n);
   argmax<true><<<1,256>>>(out,buf,nullptr,blocks);
   draft_confidence<<<1,256>>>(out,x,n);
   assert(!cudaDeviceSynchronize());float prob,gap; memcpy(&prob,out+1,4);memcpy(&gap,out+2,4);
   printf("n=%d tie=%d id=%d abs_prob_error=%.9g abs_gap_error=%.9g\n",n,tie,*out,fabs(prob-1/mass),fabs(gap-(n>1?12-r:0)));
   assert(*out==winner && fabs(prob-1/mass)<1e-6 && gap==(n>1?12-r:0));
 }
 cudaFree(x);cudaFree(out);cudaFree(buf);
}
"""
    with tempfile.TemporaryDirectory(prefix="qwen4-confidence-") as directory:
        path = Path(directory) / "check.cu"
        exe = path.with_suffix("")
        path.write_text(source)
        subprocess.run([args.nvcc, "-arch=native", "--use_fast_math", "-O3",
                        str(path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
