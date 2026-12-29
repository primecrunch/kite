import sys
v,p=int(sys.argv[1]),sys.argv[2]+'/src/cuda.cu'; s=open(p).read()
i=s.index('    k_reduce(const uint32_t *w, const uint64_t *zc'); j=s.index('#include "cuda_tp3.cuh"',i); k=s[i:j]
def r(a,b):
    global k
    assert k.count(a)==1,a; k=k.replace(a,b)
if v==1:
    r('''        while (*(volatile unsigned *)&flags[blk - 1] != gen) {
        }
''','')
if v==2:
    r('    if (t == 0) tk = atomicAdd(&ctr[0], 1ull);\n    __syncthreads();\n','')
    r('(uint32_t)(tk % nb)','blockIdx.x'); r('    const unsigned gen = (unsigned)(tk / nb) + 1;\n','')
    r('    __shared__ unsigned long long tk;\n    __shared__ bool last;\n','')
    a=k.index('        bcar[blk] = c;'); b=k.index('        if (base + RED_T >= lim)'); k=k[:a]+'        bcar[blk] = c;\n'+k[b:]
    a=k.index('        while (*(volatile'); b=k.index('    // carry-in: split'); k=k[:a]+'        c = *(volatile int64_t *)&bcar[blk - 1];\n    }\n'+k[b:]
    a=k.index('    __threadfence();\n    __syncthreads();\n    if (t == 0) last'); k=k[:a]+'}\n\n'
if v==3:
    r('    static_assert(NP - 1 <= RED_H, "pieces reach past the digits loaded below the block");\n','    if (P) return;  // timing only\n    static_assert(NP - 1 <= RED_H, "pieces reach past the digits loaded below the block");\n')
s=s[:i]+k+s[j:]
open(p,'w').write(s)
