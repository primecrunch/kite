"""Where a kite test's time goes: stages.py KITE K N AT_ONCE ROUNDS DIR. One host, AT_ONCE workers, ROUNDS tests each."""
import os,re,shutil,subprocess,sys,threading,time
kite,k,n,c,rounds,base=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
shutil.rmtree(base,ignore_errors=True); os.makedirs(base)
env=dict(os.environ,KITE_BACKEND="cuda",KITE_CUDA_TESTS_CACHE=os.path.expanduser("~/kite-prof/tests-c.txt"),KITE_CUDA_CACHE=os.path.expanduser("~/kite-prof/field.txt"),KITE_HOST=f"/tmp/kprof-{os.getpid()}")
host=subprocess.Popen([kite,"-host",env["KITE_HOST"]],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); time.sleep(1)
T=[]; P=[]
smi=subprocess.Popen(["nvidia-smi","--query-gpu=power.draw,utilization.gpu","--format=csv,noheader,nounits","-lms","200"],stdout=subprocess.PIPE,text=True)
threading.Thread(target=lambda:[P.append((time.time(),*map(float,l.split(",")))) for l in smi.stdout],daemon=True).start()
def worker(w):
    for r in range(rounds):
        d=f"{base}/{w}-{r}"; os.mkdir(d); t={"start":time.time()}
        p=subprocess.Popen([kite,f"{k}*2^{n}-1","-d","-fermat","a","3","-proof","save","512","-time","progress","0.05"],cwd=d,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        buf=b""
        while True:
            b=os.read(p.stdout.fileno(),65536)
            if not b: break
            now=time.time(); buf+=b
            for key,pat in (("announced",b"Fermat probabilistic"),("first",b"% done"),("result",b"RES64: "),("compressed",b" compressed ")):
                if key not in t and pat in buf: t[key]=now
        p.wait(); t["end"]=time.time(); t["res"]=re.search(rb"not prime. RES64: (\w+), time: ([\d.]+)",buf).groups(); t["ct"]=re.search(rb"compressed.*time: ([\d.]+)",buf).group(1); T.append(t); shutil.rmtree(d)
W=[threading.Thread(target=worker,args=(i,)) for i in range(c)]
a=time.time(); [w.start() for w in W]; [w.join() for w in W]; z=time.time(); smi.terminate(); host.terminate()
S=[("start to announced","start","announced"),("to first progress","announced","first"),("squaring","first","result"),("compress and check","result","compressed"),("exit","compressed","end"),("whole test","start","end")]
print(f"n={n} at once={c} tests={len(T)} wall/test={(z-a)/len(T):.3f} s  overall {len(T)*n/(z-a)/1e3:.1f}k sq/s  residues {set(t['res'][0].decode() for t in T)}")
for name,x,y in S:
    v=sorted(t[y]-t[x] for t in T); print(f"  {name:20s} mean {sum(v)/len(v):7.3f}  min {v[0]:7.3f}  max {v[-1]:7.3f} s")
# GPU use while every test is squaring and while some are not
sq=lambda s:sum(t["first"]<=s<=t["result"] for t in T); cp=lambda s:sum(t["result"]<s<=t["compressed"] for t in T)
for lab,f in (("all squaring",lambda s:sq(s)==c),("some compressing",lambda s:cp(s)>0),("neither",lambda s:sq(s)<c and cp(s)==0)):
    v=[p for p in P if a<=p[0]<=z and f(p[0])]
    if v: print(f"  {lab:18s} {len(v)*0.2:6.1f} s  {sum(p[1] for p in v)/len(v):5.0f} W  util {sum(p[2] for p in v)/len(v):3.0f}%")
