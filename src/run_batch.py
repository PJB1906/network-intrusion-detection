"""Resumable two-queue scheduler (design v5.1; critique feasibility-[4]).

A plan is a JSON list of jobs {"protocol", "model", "seed", optional "paper": true}. Jobs are grouped by
(queue, protocol, seed); every group runs in its OWN subprocess (python -m src.run_batch --worker FILE), so a crash,
GPU-allocator fragmentation or memory growth cannot take the whole queue down. Two queues run in parallel:
  gpu: deep models, XGBoost, logistic regression (torch), 1-NN probe
  cpu: LightGBM, Random Forest, shallow tree, dummy, TTL rule
Finished runs are skipped (train.run checks versions + config hash + outputs), so the batch can be stopped and
restarted at any time. Progress: experiments/batch_log_v5.jsonl; per-group logs in experiments/logs_v5/.
Usage: python -m src.run_batch --plan experiments/plans/main.json [--queues gpu cpu]
"""
import argparse, json, os, pathlib, subprocess, sys, threading, time, traceback
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "experiments" / "batch_log_v5.jsonl"
LOGDIR = ROOT / "experiments" / "logs_v5"
CPU_MODELS = {"lightgbm", "random_forest", "shallow_tree", "dummy", "ttl_rule"}
_lock = threading.Lock()


def queue_of(model):
    return "cpu" if model in CPU_MODELS else "gpu"


def _log(rec):
    with _lock, open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def worker(path):
    from .train import run                      # imported here so the env/CUDA set-up happens in the subprocess
    jobs = json.load(open(path))
    for j in jobs:
        t0, status = time.time(), "ok"
        try:
            r = run(j["protocol"], j["model"], j["seed"], paper=j.get("paper", False), cfg_key=j.get("cfg_key"))
            if r is None:
                status = "not-applicable"
        except Exception as e:
            status = f"error: {e!r}"
            traceback.print_exc()
        _log(dict(protocol=j["protocol"], model=j["model"], seed=j["seed"], paper=j.get("paper", False),
                  status=status, seconds=round(time.time() - t0, 1), at=time.strftime("%Y-%m-%d %H:%M:%S"),
                  pid=os.getpid(), group=os.environ.get("NIDS_GROUP_TOKEN")))
        print(f"{j['protocol']} {j['model']} s{j['seed']} -> {status} ({time.time() - t0:.0f}s)", flush=True)


DEADLINE_FILE = ROOT / "experiments" / "runner" / "DEADLINE"    # one line "YYYY-MM-DD HH:MM" (local time)


def _past_deadline():
    """Amendment 3: no NEW group starts after the deadline. The plan is ordered by priority tier, so only the
    lowest-priority work is lost. Edit or delete the file to move or lift the deadline."""
    try:
        t = time.mktime(time.strptime(DEADLINE_FILE.read_text().strip()[:16], "%Y-%m-%d %H:%M"))
    except (OSError, ValueError):
        return False
    return time.time() > t


def _run_queue(name, groups):
    """groups is SHARED by every thread of one queue: each thread takes the next group in plan order."""
    LOGDIR.mkdir(parents=True, exist_ok=True)
    while True:
        with _lock:
            if not groups or _past_deadline():
                if groups:
                    print(f"[{name}] deadline reached; {len(groups)} groups not started", flush=True)
                return
            (q, prot, seed, tier), jobs = groups.pop(0)
        f = LOGDIR / f"{q}_{prot}_s{seed}_t{tier}.jobs.json"
        json.dump(jobs, open(f, "w"))
        with open(LOGDIR / f"{q}_{prot}_s{seed}_t{tier}.log", "a") as lg:
            lg.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} ({len(jobs)} jobs)\n"); lg.flush()
            subprocess.run([sys.executable, "-m", "src.run_batch", "--worker", str(f)], cwd=ROOT,
                           stdout=lg, stderr=subprocess.STDOUT)
        print(f"[{name}] finished group {prot} s{seed} t{tier} ({len(jobs)} jobs)", flush=True)


OOM_MARKS = ("MemoryError", "out of memory", "bad allocation", "cudaErrorMemoryAllocation")


def _mem_free_gb():
    """(available physical RAM, available commit) in GiB; (inf, inf) where unsupported."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                       [(n, ctypes.c_ulonglong) for n in ("tp", "ap", "tf", "af", "tv", "av", "ae")]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ap / 2**30, m.af / 2**30
    except Exception:
        return float("inf"), float("inf")


def _run_group(name, key, jobs):
    """Run one group in its own subprocess; return the jobs that ran out of memory (or never logged a result)."""
    q, prot, seed, tier = key
    tag = f"{q}_{prot}_s{seed}_t{tier}" + (f"_{jobs[0]['model']}" if len(jobs) == 1 else "")
    f = LOGDIR / f"{tag}.jobs.json"
    json.dump(jobs, open(f, "w"))
    with open(LOGDIR / f"{tag}.log", "a") as lg:
        lg.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} ({len(jobs)} jobs)\n"); lg.flush()
        # Match results by a per-group token, not by PID: the venv python.exe is a launcher whose child (the real
        # interpreter, which writes the log) has a different PID, so PID matching flagged every job as missing.
        token = f"{tag}-{os.getpid()}-{time.time_ns()}"
        p = subprocess.Popen([sys.executable, "-m", "src.run_batch", "--worker", str(f)], cwd=ROOT,
                             stdout=lg, stderr=subprocess.STDOUT, env={**os.environ, "NIDS_GROUP_TOKEN": token})
        p.wait()
    seen = {}
    with _lock:
        for line in open(LOG):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("group") == token:
                seen[(r["protocol"], r["model"], r["seed"])] = r["status"]
    print(f"[{name}] finished group {tag} ({len(jobs)} jobs)", flush=True)
    return [j for j in jobs if (st := seen.get((j["protocol"], j["model"], j["seed"]))) is None
            or (st.startswith("error") and any(m in st for m in OOM_MARKS))]


def _main_lowmem(a, order, groups):
    """Memory-aware schedule for large datasets (CIC). Every job runs in its own process (memory is fully returned
    between jobs). Lanes: --gpu-workers GPU lanes + one CPU lane, each taking its queue's light jobs first, then its
    heavy (--heavy) jobs. Admission (atomic, one at a time) needs:
      light job : >= --min-free-gb RAM and commit free;
      heavy job : >= --heavy-free-gb free, fewer than --max-heavy heavy jobs running, and no split-building job
                  running. A heavy job whose split cache does not exist yet (it builds the split, ~20 GB peak) runs as
                  the ONLY heavy job and needs >= --build-free-gb free.
    While the most recently started job still runs, a new start waits --start-gap s (light) / --heavy-gap s (heavy)
    after it, so its memory growth is visible; once it has finished, the next job may start at once. Jobs that ran out of memory (RAM or VRAM) are retried at the end
    strictly one at a time. Scheduling only: which jobs run and their settings are unchanged."""
    LOGDIR.mkdir(parents=True, exist_ok=True)
    # Skip jobs whose latest logged attempt is ok and whose metrics exist (saves a process start + spacing per job;
    # train.run would skip them anyway). Anything else is handed to train.run, which re-checks versions/config.
    latest = {}
    for line in open(LOG):
        try:
            r = json.loads(line)
            latest[(r["protocol"], r["model"], r["seed"], r.get("paper", False))] = r["status"]
        except (ValueError, KeyError):
            continue
    results = ROOT / "experiments" / "results_v5"
    splits = ROOT / "data" / "processed" / "splits_v5"          # = src.data.SPLIT_CACHE (not imported: no torch here)
    done = lambda j: (latest.get((j["protocol"], j["model"], j["seed"], j.get("paper", False))) == "ok"
                      and not j.get("paper") and not j.get("cfg_key")
                      and (results / j["protocol"] / j["model"] / f"seed{j['seed']}" / "metrics.json").exists())
    single = [(k, [j]) for k in order for j in groups[k] if not done(j)]
    todo = {q: [(k, js) for k, js in single if k[0] == q and k[1] not in a.heavy]
               + [(k, js) for k, js in single if k[0] == q and k[1] in a.heavy] for q in a.queues}
    is_heavy = lambda k: k[1] in a.heavy
    builds = lambda k: is_heavy(k) and not (splits / f"{k[1]}_s{k[2]}.npz").exists()
    retry = []
    st = dict(last_start=0.0, gap=0.0, running=0, heavy=0, building=0, last_token=None)
    gate = threading.Lock()

    def admit(q):
        """Pop and return the next job of queue q if it may start now; None to wait; False when q is empty."""
        with gate:
            if not todo[q]:
                return False
            key, jobs = todo[q][0]
            phys, commit = _mem_free_gb()
            free = min(phys, commit)
            if st["running"] and time.time() - st["last_start"] < st["gap"]:
                return None
            if is_heavy(key):
                b = builds(key)
                if st["building"] or (b and st["heavy"]) or st["heavy"] >= a.max_heavy:
                    return None
                if free < (a.build_free_gb if b else a.heavy_free_gb):
                    return None
            elif free < a.min_free_gb:
                return None
            todo[q].pop(0)
            b = builds(key)
            tok = object()
            st.update(last_start=time.time(), gap=a.heavy_gap if is_heavy(key) else a.start_gap, last_token=tok,
                      running=st["running"] + 1, heavy=st["heavy"] + is_heavy(key), building=st["building"] + b)
            print(f"{time.strftime('%H:%M:%S')} admit {key[1]}/{jobs[0]['model']}/s{key[2]} "
                  f"(free {free:.1f} GB, heavy={is_heavy(key)}, builds_split={b}, running={st['running']})", flush=True)
            return key, jobs, b, tok

    def lane(name, q):
        while not _past_deadline():
            got = admit(q)
            if got is False:
                return
            if got is None:
                time.sleep(5)
                continue
            key, jobs, b, tok = got
            try:
                oom = _run_group(name, key, jobs)
            finally:
                with gate:
                    st["running"] -= 1
                    st["heavy"] -= is_heavy(key)
                    st["building"] -= b
                    if st["last_token"] is tok:            # the job the spacing protects is gone: no wait needed
                        st["gap"] = 0.0
            with _lock:
                retry.extend((key, [j]) for j in oom)

    lanes = [(f"gpu{i}", "gpu") for i in range(max(1, a.gpu_workers)) if "gpu" in todo] +             [("cpu0", "cpu")] * ("cpu" in todo)
    print(f"low-memory mode: {sum(len(v) for v in todo.values())} jobs on {len(lanes)} lane(s) "
          f"({ {q: len(v) for q, v in todo.items()} }); heavy={a.heavy} max_heavy={a.max_heavy}", flush=True)
    threads = [threading.Thread(target=lane, args=l) for l in lanes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"parallel phase done; {len(retry)} out-of-memory job(s) re-run one at a time", flush=True)
    for key, jobs in retry:
        if _past_deadline():
            break
        left = _run_group("solo", key, jobs)
        if left:
            print(f"[solo] still out of memory alone: {[(j['protocol'], j['model'], j['seed']) for j in left]}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan")
    ap.add_argument("--queues", nargs="+", default=["gpu", "cpu"])
    ap.add_argument("--gpu-workers", type=int, default=2,
                    help="parallel GPU worker processes (small models leave the GPU mostly idle; results unchanged)")
    ap.add_argument("--worker")
    ap.add_argument("--lowmem", action="store_true", help="memory-aware schedule (see _main_lowmem)")
    ap.add_argument("--heavy", nargs="*", default=[], help="protocols that must run alone (with --lowmem)")
    ap.add_argument("--min-free-gb", type=float, default=10.0, help="with --lowmem: free RAM/commit needed to start")
    ap.add_argument("--start-gap", type=float, default=240.0, help="with --lowmem: seconds between job starts")
    ap.add_argument("--heavy-gap", type=float, default=600.0, help="with --lowmem: seconds after a heavy job start")
    ap.add_argument("--heavy-free-gb", type=float, default=16.0, help="with --lowmem: free GB to start a heavy job")
    ap.add_argument("--build-free-gb", type=float, default=22.0,
                    help="with --lowmem: free GB to start a heavy job that must build its split cache")
    ap.add_argument("--max-heavy", type=int, default=2, help="with --lowmem: heavy jobs allowed at once")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    jobs = json.load(open(a.plan))
    if a.lowmem:
        groups, order = defaultdict(list), []
        for j in jobs:
            k = (queue_of(j["model"]), j["protocol"], j["seed"], j.get("tier", 1))
            if k not in groups:
                order.append(k)
            groups[k].append(j)
        return _main_lowmem(a, order, groups)
    groups = defaultdict(list)
    order = []
    for j in jobs:                                   # keep plan order (seed-major order is set by the plan)
        k = (queue_of(j["model"]), j["protocol"], j["seed"], j.get("tier", 1))
        if k not in groups:
            order.append(k)
        groups[k].append(j)
    threads = []
    for q in a.queues:
        qg = [(k, groups[k]) for k in order if k[0] == q]
        n = max(1, a.gpu_workers) if q == "gpu" else 1
        print(f"queue {q}: {len(qg)} groups, {sum(len(v) for _, v in qg)} jobs, {n} worker(s)", flush=True)
        for i in range(n):
            t = threading.Thread(target=_run_queue, args=(f"{q}{i}", qg))
            t.start(); threads.append(t)
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
