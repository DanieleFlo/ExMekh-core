// Independent CPU evaluator for a fixed ranking per layer at each origin.
// Input routes are token-major. Read targets only after the ranking is fixed.
#include <cstdint>
#include <algorithm>
extern "C" void accumulate_hits(int n,const uint8_t* route,const uint8_t* top,
                                int64_t* sums,int64_t* sizes) {
    for(int t=0;t<n;t++) {
        const int valid=std::min(n+39-t,120);
        for(int h=0;h<valid;h++) sizes[h]+=320;
        for(int l=0;l<40;l++) {
            // Sum packed independent counters for K=8,16,32 (max 320).
            uint32_t ranks[256]={};
            for(int j=0;j<32;j++)
                ranks[top[(t*40+l)*32+j]]= (1u<<20)+(j<16 ? 1024u : 0)+(j<8);
            for(int h=0;h<valid;h++) {
                const auto* ids=route+((t+h+1)*40+l)*8;
                uint32_t tot=0;
                for(int j=0;j<8;j++) tot+=ranks[ids[j]];
                sums[h]+=tot&1023;
                sums[h+120]+=(tot>>10)&1023;
                sums[h+240]+=tot>>20;
            }
        }
    }
}
