#!/usr/bin/env python3
"""Known residues of many sizes through one kite-prst host, several at once, so that tests hand their
GPU memory on to tests of other sizes: check-host.py KITE-PRST [AT_ONCE] [ROUNDS] [MAXN]

The other checks start a process for each candidate and never do that. Rows come from
tests/known_residues.csv and tests/reference_residues.txt, shuffled the same way each time (SEED=N gives
another order). From n = 300000 a test also saves a proof, which kite checks itself. Counts and graphs
(KITE_CUDA_GRAPH, default off) are fixed rather than measured. Exits 1 on any failure."""
import os, random, re, shutil, subprocess, sys, tempfile, threading, time

kite = os.path.abspath(sys.argv[1])
at_once, rounds, maxn = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 8), (3, 2), (4, 1000100)))
tests = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests")
rows = {}
for name, sep in (("known_residues.csv", ","), ("reference_residues.txt", None)):
    for line in open(os.path.join(tests, name)):
        w = line.split(sep)
        if line.startswith("#") or len(w) < 3 or int(w[1]) > maxn:
            continue
        k, n = int(w[0]), int(w[1])
        if all((k * pow(2, n, q) - 1) % q for q in range(3, 1000, 2)):  # else kite-prst skips the test
            rows[k, n] = w[2]
seed = int(os.environ.get("SEED", 1))
random.seed(seed)
work = [r for _ in range(rounds) for r in random.sample(sorted(rows.items()), len(rows))]
tmp = tempfile.mkdtemp(prefix="kite-host-")
version = re.search(r"\d+\.\d+\.\d+", subprocess.run([kite, "-v"], capture_output=True, text=True).stdout)[0]
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
gpu = gpu.stdout.splitlines()[0].replace(" ", "_")
graphs = "on" if os.environ.get("KITE_CUDA_GRAPH", "0") != "0" else "off"
with open(tmp + "/tests.txt", "w") as f:
    for field in ("tp", "tp3", "gold"):
        for r in (1, 3, 5):
            for m in range(12, 23):
                key = f"kite-{version}|{gpu}|{field}:{r}*2^{m}"
                f.write(f"{key}|graphs {graphs} 1 1\n{key} {at_once} 1\n")
env = dict(os.environ, KITE_BACKEND="cuda", KITE_HOST=tmp + "/sock", KITE_CUDA_TESTS_CACHE=tmp + "/tests.txt")
env.setdefault("KITE_CUDA_CACHE", tmp + "/field.txt")
log = open(tmp + "/host.log", "wb")
host = subprocess.Popen([kite, "-host", env["KITE_HOST"]], env=env, stdout=log, stderr=log)
time.sleep(1)
lock, bad, done = threading.Lock(), [], 0


def worker(i):
    global done
    while True:
        with lock:
            if not work:
                return
            (k, n), want = work.pop()
        d = f"{tmp}/{i}"
        os.mkdir(d)
        cmd = [kite, f"{k}*2^{n}-1", "-d", "-fermat", "a", "3"] + (["-proof", "save", "512"] if n >= 300000 else [])
        p = subprocess.run(cmd, cwd=d, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = p.stdout.decode(errors="replace")
        m = re.search(r"not prime\. RES64: (\w+)", out)
        got = m[1] if m else "0000000000000001" if "prime" in out and "not prime" not in out else "none"
        with lock:
            done += 1
            if got != want or p.returncode and got != "0000000000000001":
                bad.append(f"{k}*2^{n}-1: exit {p.returncode}, {got}, expected {want}\n{out[-600:]}")
        shutil.rmtree(d)


began = time.time()
threads = [threading.Thread(target=worker, args=(i,)) for i in range(at_once)]
[t.start() for t in threads]
[t.join() for t in threads]
died = host.poll()
host.terminate()
host.wait()
print(f"seed {seed}, graphs {graphs}: {done} tests of {len(rows)} candidates, {at_once} at once, "
      f"{time.time() - began:.0f} s, {len(bad)} failed" + (f", THE HOST EXITED {died}" if died is not None else ""))
print("\n".join(bad[:5]))
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(bool(bad) or died is not None)
