#!/usr/bin/env python3
"""kite against PRPS on one NVIDIA GPU: total speed with several tests at once, and residues.

  gpu-vs-prps.py --kite kite-prst --prps PRPS --out DIR [--sizes 1000011,5520152] [--full-max N]

Both programs run real tests of the same candidate, saving 512-point proofs. A rate is the squarings
done by all tests in a window in which every one is squaring. Progress is exact at certain moments:
for PRPS each proof point (n/512 squarings) reaching its file; for kite each 0.1% its progress line
ticks over (its points reach the disk in batches, after each Gerbicz check, so they can't be used).
Below n = 2M whole tests, start to proof files, are timed too.
PRPS runs as processes under NVIDIA MPS (one test: without);
kite shares the GPU through its own host. Results are appended to DIR/results.jsonl; a rerun
skips what is there.
"""
import argparse, json, math, os, re, shutil, signal, struct, subprocess, sys, tempfile, threading, time

# k, n, RES64 (base 3): kite's tests/reference_residues.txt, and a known prime (t5k 134120)
CANDIDATES = [
    (9993, 600002, "C547FB3A70083532"), (9999, 1000011, "5AAEF95E899FE396"),
    (9987, 1900002, "3A43C0BF1DFF466A"), (1129, 3450009, "405CDC474ED99403"),
    (2027, 4200050, "A9ECD4951D56D4AD"), (1005, 5520152, "93146BC2C2811B82"),
    (6883, 6900111, "45338388DD8D4322"), (6883, 8300511, "18F0E7C690673C4F"),
    (1005, 10000029, "D3DA25136E1298F7"), (3761, 11978874, "0000000000000001"),
]
POINTS = 512
now = time.time


class Power:
    """Board power and clock, sampled twice a second."""
    def __init__(self):
        self.rows = []
        self.p = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,clocks.sm,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.p.stdout:
            try:
                self.rows.append((now(), *[float(x) for x in line.split(",")]))
            except ValueError:
                pass

    def mean(self, a, b):
        r = [x for x in self.rows if a <= x[0] <= b]
        if not r:
            return None
        return dict(zip(("watts", "mhz", "util", "temp"),
                        (round(sum(c) / len(r), 1) for c in list(zip(*r))[1:])))


class Test:
    """One run of one program on one candidate, in its own directory."""
    def __init__(self, B, prog, k, n, env):
        self.B, self.prog, self.k, self.n = B, prog, k, n
        self.dir = tempfile.mkdtemp(dir=B.tmp)
        self.log = os.path.join(self.dir, "log")
        self.start, self.events, self.words = now(), [], 0
        self.read, self.pct = 0, 0.0
        e = dict(os.environ, **env)
        if prog == "kite":
            cmd = [B.kite, f"{k}*2^{n}-1", "-d", "-fermat", "a", "3", "-proof", "save", str(POINTS),
                   "-time", "progress", "0.05"]
        else:
            os.mkdir(self.dir + "/notes")
            e.update(PRPS_POINTS=self.dir + "/points", PRPS_COUNT=str(POINTS),
                     PRPS_CERT=self.dir + "/cert", PRPS_PROOFNOTES=self.dir + "/notes")
            cmd = [B.prps, "--tuning-cache-dir", B.prps_cache, "--check", f"{k}*2^{n}-1", "3"]
        self.p = subprocess.Popen(cmd, cwd=self.dir, env=e, stdin=subprocess.DEVNULL,
                                  stdout=open(self.log, "wb"), stderr=subprocess.STDOUT)

    def poll(self):
        """Record points saved since the last poll as (time, squarings)."""
        if self.prog == "kite":
            with open(self.log, "rb") as f:
                f.seek(self.read)
                new = f.read()
            end = new.rfind(b"% done") + 6
            if end < 6:
                return
            self.read += end
            pct = float(re.findall(rb"([\d.]+)% done", new[:end])[-1])
            if pct > self.pct:  # it has just ticked over: rounding puts that at half a step below
                self.pct = pct
                self.events.append((now(), int(self.n * (pct - 0.05) / 100)))
        else:
            try:
                size = os.stat(self.dir + "/points").st_size
            except FileNotFoundError:
                return
            if size < 24:
                return
            if not self.words:  # the header: magic, points, words a point, radix
                with open(self.dir + "/points", "rb") as f:
                    self.words = struct.unpack("<8sIIQ", f.read(24))[2]
            i = (size - 24) // (4 + 4 * self.words) - 1  # point 0 is the start
            i = min(i, POINTS)
            if i > 0 and (not self.events or self.n * i // POINTS > self.events[-1][1]):
                self.events.append((now(), self.n * i // POINTS))

    def text(self):
        return open(self.log, "rb").read().decode(errors="replace").replace("\r", "\n")

    def residue(self):
        t = self.text()
        m = re.findall(r"is not prime\. RES64: ([0-9A-F]{16})", t) + re.findall(r"prps-res64: ([0-9A-F]{16})", t)
        if m:
            return m[-1]
        return "0000000000000001" if re.search(r"is a probable prime", t) else None

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGINT if self.prog == "prps" else signal.SIGTERM)

    def reap(self):
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


class Bench:
    def __init__(self, a):
        self.kite, self.prps = os.path.abspath(a.kite), os.path.abspath(a.prps)
        self.out = os.path.abspath(a.out)
        os.makedirs(self.out, exist_ok=True)
        # the proof files go to memory where there is room, so that a slow disk is not what is timed
        shm = os.path.isdir("/dev/shm") and shutil.disk_usage("/dev/shm").free > 12e9
        self.tmp = "/dev/shm/gpu-vs-prps" if shm else os.path.join(self.out, "tmp")
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp)
        self.prps_cache = os.path.join(self.out, "prps-tuning")
        os.makedirs(self.prps_cache, exist_ok=True)
        self.results = os.path.join(self.out, "results.jsonl")
        self.done = {}
        if os.path.exists(self.results):
            for line in open(self.results):
                r = json.loads(line)
                self.done[r["id"]] = r
        self.power = Power()
        self.mps = {"CUDA_MPS_PIPE_DIRECTORY": self.out + "/mps", "CUDA_MPS_LOG_DIRECTORY": self.out + "/mps-log"}
        self.host, self.host_exit, self.hosts = None, None, 0

    def save(self, id, **r):
        r = dict(id=id, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **r)
        with open(self.results, "a") as f:
            f.write(json.dumps(r) + "\n")
        self.done[id] = r
        print(json.dumps(r), flush=True)
        return r

    # -- the two programs' set-up

    def mps_start(self):
        for d in self.mps.values():
            os.makedirs(d, exist_ok=True)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=dict(os.environ, **self.mps), check=True)

    def mps_works(self):
        """A PRPS test must appear as a client of the MPS server: without MPS they take turns."""
        t = Test(self, "prps", *CANDIDATES[2][:2], self.mps)
        seen = ""
        while t.p.poll() is None and now() - t.start < 60 and not re.search(r"^\d+\s*$", seen, re.M):
            time.sleep(1)
            for q in self.mps_ask("get_server_list").split():
                if q.isdigit():
                    seen = self.mps_ask(f"get_client_list {q}")
        t.stop()
        t.reap()
        return bool(re.search(r"^\d+\s*$", seen, re.M))

    def mps_ask(self, q):
        return subprocess.run(["nvidia-cuda-mps-control"], input=q + "\n", text=True, capture_output=True,
                              env=dict(os.environ, **self.mps)).stdout

    def mps_stop(self):
        self.mps_ask("quit")

    def kite_env(self, **e):
        return dict(KITE_BACKEND="cuda", KITE_CUDA_CACHE=self.out + "/kite-field.txt",
                    KITE_CUDA_TESTS_CACHE=self.out + "/kite-tests.txt", **e)

    def kite_pick(self, k, n):
        r = subprocess.run([self.kite, "-gpu-tests", str(k), str(n)], text=True, capture_output=True,
                           env=dict(os.environ, **self.kite_env()))
        return int(r.stdout.split()[-1])

    def kite_host(self, count):
        """A host that admits `count` tests: a copy of kite's cache with its counts replaced."""
        self.host_stop()
        self.hosts += 1
        cache = f"{self.tmp}/tests-{self.hosts}.txt"
        with open(cache, "w") as f:
            for line in open(self.out + "/kite-tests.txt"):
                w = line.split()
                if "|graphs" not in w[0]:
                    w[1] = str(count)
                f.write(" ".join(w) + "\n")
        sock = f"/tmp/kbench-{os.getpid()}-{self.hosts}"
        env = self.kite_env(KITE_HOST=sock)
        env["KITE_CUDA_TESTS_CACHE"] = cache
        self.host = subprocess.Popen([self.kite, "-host", sock], env=dict(os.environ, **env),
                                     stdout=open(self.out + "/kite-host.log", "ab"), stderr=subprocess.STDOUT)
        time.sleep(1)
        return env

    def host_stop(self):
        if self.host:
            self.host_exit = self.host.poll()  # None: it was still up, as it should be
            self.host.terminate()
            self.host.wait(60)
            self.host = None

    def env(self, prog, count):
        if prog == "kite":
            return self.kite_host(count)
        return dict(self.mps) if count > 1 else {"PRIMESEEKER_LAYOUT_MODE": "serial"}

    def prps_tune(self, k, n):
        """PRPS times its layouts in a size's first test and keeps the winner; do it alone, for both modes."""
        for count in (1, 2):
            t = Test(self, "prps", k, n, self.env("prps", count))
            while t.p.poll() is None and not t.events and now() - t.start < 300:
                time.sleep(0.05)
                t.poll()
            t.stop()
            t.reap()

    # -- measuring

    def rate(self, prog, k, n, count, secs):
        """Squarings a second of `count` tests, over a window in which all of them are squaring."""
        env = self.env(prog, count)
        tests = [Test(self, prog, k, n, env) for _ in range(count)]
        begin, a, error = now(), None, None
        while True:
            time.sleep(0.02)
            ended = [t for t in tests if t.p.poll() is not None]
            for t in tests:
                t.poll()
            if a is None and all(t.events for t in tests):
                a = max(t.events[0][0] for t in tests) + 1
            last = [t.events[-1] if t.events else (0, 0) for t in tests]
            if a and min(e[0] for e in last) >= a + secs:
                b = a + secs
                break
            if any(e[1] >= n * 510 // POINTS for e in last) or ended:
                b = min(e[0] for e in last)
                break
            if now() - begin > 300:
                b = 0
                break
        if not a or b - a < 2:
            error = f"no window in which all {count} squared: " + tests[0].text()[-500:]
        for t in tests:
            t.stop()
        for t in tests:
            t.reap()
        self.host_stop()
        if error:
            return dict(error=error)
        total = sum(self.at(t, b) - self.at(t, a) for t in tests)
        r = dict(rate=round(total / (b - a), 1), secs=round(b - a, 1), **(self.power.mean(a, b) or {}))
        if r.get("watts"):
            r["squarings_per_joule"] = round(r["rate"] / r["watts"], 2)
        return r

    @staticmethod
    def at(t, when):
        """Squarings a test had done at `when`, straight-line between points."""
        pts = [(t.start, 0)] + t.events
        for (t0, s0), (t1, s1) in zip(pts, pts[1:]):
            if t0 <= when <= t1:
                return s0 + (s1 - s0) * (when - t0) / (t1 - t0) if t1 > t0 else s1
        raise RuntimeError("no point around the window's edge")

    def whole(self, c, prog, count, each):
        """`count` workers, `each` tests apiece from start to certificate or proof files: seconds a test."""
        k, n, want = c
        id = f"whole/{n}/{prog}"
        if id in self.done:
            return
        env = self.env(prog, count)
        begin, bad, files = now(), [], None
        running, left = [Test(self, prog, k, n, env) for _ in range(count)], count * (each - 1)
        while running:
            time.sleep(0.02)
            for t in list(running):
                if t.p.poll() is not None:
                    if t.residue() != want or t.p.returncode:
                        bad.append(f"exit {t.p.returncode}, {t.residue()}: {t.text()[-600:]}")
                    if not files:
                        files = sorted(f"{os.path.relpath(os.path.join(d, x), t.dir)} {os.path.getsize(os.path.join(d, x))}"
                                       for d, _, fs in os.walk(t.dir) for x in fs if not x.endswith(".md5"))
                    running.remove(t)
                    if left:
                        left -= 1
                        running.append(Test(self, prog, k, n, env))
                    t.reap()
        end = now()
        self.host_stop()
        self.save(id, phase="whole", prog=prog, k=k, n=n, count=count, tests=count * each, expected=want,
                  ok=not bad, files=files, seconds_a_test=round((end - begin) / (count * each), 3), **(self.power.mean(begin, end) or {}))
        if bad:
            sys.exit("WRONG RESIDUE: " + bad[0])

    def step(self, id, prog, c, count, secs, **more):
        if id in self.done and not self.done[id].get("error"):
            return self.done[id]
        k, n, _ = c
        r = self.rate(prog, k, n, count, secs)
        if "error" in r:
            self.save(id + "/failed", prog=prog, n=n, count=count, host_exit=self.host_exit, **r)
            r = self.rate(prog, k, n, count, secs)
        return self.save(id, prog=prog, k=k, n=n, count=count, **more, **r)

    def size(self, c, secs, short):
        k, n, _ = c
        pick = self.kite_pick(k, n)
        self.prps_tune(k, n)
        best = {}
        for prog in ("kite", "prps"):
            rates = {}

            def at(count):
                if count not in rates:
                    rates[count] = self.step(f"sweep/{n}/{prog}/{count}", prog, c, count, short,
                                             phase="sweep").get("rate", 0)
                return rates[count]

            at(1)
            # from kite's own choice, half as many again until that gains under 1%; if the first
            # step up gained nothing, down the same way
            here = max(pick, 2)
            while here < 32 and at(math.ceil(here * 1.5)) > at(here) * 1.01:
                here = math.ceil(here * 1.5)
            if here == max(pick, 2):
                while here > 2 and at(here * 2 // 3) > at(here):
                    here = here * 2 // 3
            best[prog] = max(rates, key=rates.get)
        self.save(f"best/{n}", phase="best", n=n, kite=best["kite"], prps=best["prps"], kite_pick=pick)
        for i, prog in enumerate(("kite", "prps", "prps", "kite")):
            self.step(f"final/{n}/{i}", prog, c, best[prog], secs, phase="final")

        if n < 2_000_000:
            for prog in ("kite", "prps"):
                self.whole(c, prog, best[prog], 3 if n < 1_000_000 else 1)

    def residues(self, cands, at_once):
        """Whole tests, longest first."""
        for prog in ("kite", "prps"):
            todo = [c for c in sorted(cands, key=lambda c: -c[1]) if c[1] >= 2_000_000 and f"full/{c[1]}/{prog}" not in self.done]
            if not todo:
                continue
            env, running, bad = self.env(prog, at_once), [], []
            while todo or running:
                while todo and len(running) < at_once:
                    c = todo.pop(0)
                    running.append((c, Test(self, prog, c[0], c[1], env)))
                time.sleep(0.2)
                for c, t in list(running):
                    if t.p.poll() is not None:
                        got = t.residue()
                        self.save(f"full/{c[1]}/{prog}", phase="full", prog=prog, k=c[0], n=c[1], residue=got,
                                  expected=c[2], ok=got == c[2], wall=round(now() - t.start, 1))
                        if got != c[2]:
                            bad.append(t.text()[-800:])
                        running.remove((c, t))
                        t.reap()
            self.host_stop()
            if bad:
                sys.exit("WRONG RESIDUE:\n" + "\n".join(bad))


def out(cmd):
    try:
        r = subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=300)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return "timed out"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kite", required=True)
    p.add_argument("--prps", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", help="n values from the list, default all")
    p.add_argument("--full-max", type=int, default=1900002, help="largest n tested to the end")
    p.add_argument("--secs", type=float, default=20)
    p.add_argument("--short", type=float, default=10)
    a = p.parse_args()
    B = Bench(a)
    cands = [c for c in CANDIDATES if not a.sizes or str(c[1]) in a.sizes.split(",")]
    B.save("machine", proof_files=B.tmp, gpu=out("nvidia-smi --query-gpu=name,driver_version,power.limit,power.max_limit,"
                              "clocks.max.sm,clocks.max.mem,memory.total --format=csv,noheader"),
           cpu=out("lscpu | grep 'Model name' | head -1"), kite=out(f"{B.kite} -v"),
           kite_sha256=out(f"sha256sum {B.kite}")[:64], prps_sha256=out(f"sha256sum {B.prps}")[:64],
           gpu_info=out(f"{B.kite} -gpu-info"), prps_selftest=out(f"{B.prps} --selftest")[-300:])
    B.mps_start()
    try:
        if not B.mps_works():
            sys.exit("MPS DOES NOT WORK HERE: PRPS's tests would take turns; stopping")
        print("MPS works", flush=True)
        for c in cands:
            B.size(c, a.secs, a.short)
        B.residues([c for c in cands if c[1] <= a.full_max], 4)
        print("ALL DONE", flush=True)
    finally:
        B.host_stop()
        B.mps_stop()
        B.power.p.terminate()


if __name__ == "__main__":
    main()
