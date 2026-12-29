import sys
v,root=sys.argv[1:]
def cut(s,name,fn,end):
    i=s.index(name); j=s.index(end,i); return s[:i]+fn(s[i:j])+s[j:]
def one(k,a,b):
    assert k.count(a)==1,(k.count(a),a); return k.replace(a,b)
TICK='    if (t == 0) tk = atomicAdd(&ctr[0], 1ull);\n    __syncthreads();\n'
def tickets(k):
    k=one(k,TICK,''); k=one(k,'(uint32_t)(tk % nb)','blockIdx.x'); k=one(k,'    const unsigned gen = (unsigned)(tk / nb) + 1;\n','')
    k=one(k,'    __shared__ unsigned long long tk;\n','')
    k=one(k,'        __threadfence();\n        atomicExch(&flags[blk], gen);\n','')
    a=k.index('    } else if (blk == 0) {\n        c = 0;\n'); b=k.index('    }\n',k.index('c = *(volatile int64_t *)&bcar[blk - 1];'))
    return k[:a]+'    } else {\n        c = 0;  // the block below\'s carry is added by k_carry_fold2\n'+k[b:]
def last(k):
    k=one(k,'    __shared__ bool last;\n','')
    a=k.index('    __threadfence();\n    __syncthreads();\n    if (t == 0) last'); 
    c=k.find('    // The block\'s last digits are written'); a=c if c>=0 else a
    return k[:a]+'}\n'
p=root+'/src/cuda.cu'; s=open(p).read(); q=root+'/src/cuda_tp3.cuh'; s3=open(q).read()
E2='#include "cuda_tp3.cuh"'; N2='    k_reduce(const uint32_t *w, const uint64_t *zc'
if v=='T': s=cut(s,N2,tickets,E2)
if v=='L': s=cut(s,N2,lambda k:last(k)+'\n',E2)
if v=='P':
    s=cut(s,N2,lambda k:last(tickets(k))+'''
// After k_reduce, in one block: each reduction block's carry into the block above, then fold 2. A
// launch of its own, so k_reduce's blocks need no order, no flags and no count of the finished.
template <typename T>
__global__ void k_carry_fold2(T *r, uint32_t lim, uint32_t M, uint32_t b, uint32_t d, uint64_t n,
                              int64_t k, const int64_t *bcar, uint32_t nb, int *err) {
    const int64_t half = 1ll << (b - 1), B = 1ll << b;
    for (uint32_t blk = threadIdx.x + 1; blk < nb; blk += blockDim.x) {
        T *p = r + (size_t)blk * RED_T;
        int64_t c = bcar[blk - 1];
        int q = 0;
        for (; q < RED_D - 1 && (c > 2 || c < -2); q++) {  // split until small, then add
            int64_t x = (int64_t)p[q] + c;
            c = (x + half) >> b;
            p[q] = (T)(x - c * B);
        }
        if (c > 2 || c < -2) atomicOr(err, 16);
        p[q] = (T)((int64_t)p[q] + c);
    }
    __syncthreads();
    if (threadIdx.x < 32) fold2_warp(r, lim, M, b, d, n, k, err);
}

''',E2)
    s3=cut(s3,'    k_reduce3(const uint32_t *w',lambda k:last(tickets(k)),'\x00') if '\x00' in s3 else None or s3
    i=s3.index('    k_reduce3(const uint32_t *w'); j=s3.index('\n}\n',i)+3; s3=s3[:i]+last(tickets(s3[i:j]))+s3[j:]
    # signatures and launches
    sig='''int64_t *bcar, unsigned *flags, unsigned long long *ctr, int *err'''
    s=one(s,sig,'int64_t *bcar, int *err'); s3=one(s3,'''int64_t *bcar, unsigned *flags,
              unsigned long long *ctr, int *err''','int64_t *bcar, int *err')
    assert s.count('st->bcar, st->flags, st->rctr, st->err')==3; s=s.replace('st->bcar, st->flags, st->rctr, st->err','st->bcar, st->err')
    s=one(s,'''    x->g = st->r;  // swap the result in''','''    const uint32_t nt = nb >= 1024 ? 1024 : (nb + 31) / 32 * 32;
    if (st->tp == 2)
        k_carry_fold2<<<1, nt, 0, st->s>>>((tdig_t *)st->r, st->Lw, st->M, st->b, st->d, ctx->n,
                                           (int64_t)ctx->k, st->bcar, nb, st->err);
    else
        k_carry_fold2<<<1, nt, 0, st->s>>>(st->r, st->Lw, st->M, st->b, st->d, ctx->n, (int64_t)ctx->k,
                                           st->bcar, nb, st->err);
    x->g = st->r;  // swap the result in''')
    for l in ('    CK(cudaMemsetAsync(st->rctr, 0, 2 * sizeof(unsigned long long), st->s));\n','    CK(cudaMemsetAsync(st->flags, 0, (size_t)(st->nchw / CARRY_T) * sizeof(unsigned), st->s));\n','    CK(gpu_alloc(&st->rctr, 2 * sizeof(unsigned long long)));\n','    CK(gpu_alloc(&st->flags, (size_t)(st->nchw / CARRY_T) * sizeof(unsigned)));\n','    pool_put(st->rctr);\n','    pool_put(st->flags);\n',"    unsigned long long *rctr;    // k_reduce's block order and finished-block counters\n","    unsigned *flags;             // k_reduce's carry-ready marks\n"): s=one(s,l,'')
    open(q,'w').write(s3)
open(p,'w').write(s)
