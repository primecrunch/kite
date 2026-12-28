# throwaway: time kite's CUDA calls that can wait on other tests; totals go to $KITE_CALL_LOG each time a context is freed
import re,sys
p=sys.argv[1]; s=open(p).read()
names=["cudaMalloc","cudaFree","cudaMallocHost","cudaFreeHost","cudaStreamCreateWithFlags","cudaStreamDestroy","cudaGraphInstantiate","cudaGraphExecDestroy","cudaEventCreateWithFlags","cudaEventDestroy","cudaStreamSynchronize"]
inc='#include "plat.h"\n'; assert s.count(inc)==1
head,body=s.split(inc)
for n in names: body=re.sub(r'\b'+n+r'\(',f'T_{n}(',body)
w='#include <atomic>\n#include <chrono>\nstruct tcall { const char *n; std::atomic<long> c, ns, mx; };\n'
w+='static tcall tc[]={'+",".join('{"%s",{0},{0},{0}}'%n for n in names)+'};\n'
w+='template<class F> static auto tcall_run(int i,F f){auto a=std::chrono::steady_clock::now();auto r=f();long d=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-a).count();tc[i].c++;tc[i].ns+=d;long m=tc[i].mx;while(d>m&&!tc[i].mx.compare_exchange_weak(m,d));return r;}\n'
for i,n in enumerate(names): w+=f'#define T_{n}(...) tcall_run({i},[&]{{return {n}(__VA_ARGS__);}})\n'
w+='static void tc_dump(){const char*e=getenv("KITE_CALL_LOG");if(!e)return;FILE*f=fopen(e,"a");if(!f)return;fprintf(f,"--\\n");for(auto&t:tc)if(t.c)fprintf(f,"%-26s %6ld calls %9.1f ms total %8.2f ms mean %8.1f ms max\\n",t.n,(long)t.c,t.ns/1e6,t.ns/1e6/t.c,t.mx/1e6);fclose(f);}\n'
s=head+inc+w+body
a="    release(st);\n    free(st);\n    ctx->bk = NULL;\n"; assert s.count(a)==1
s=s.replace(a,"    release(st);\n    tc_dump();\n    free(st);\n    ctx->bk = NULL;\n")
open(p,"w").write(s)
