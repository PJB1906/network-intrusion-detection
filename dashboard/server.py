"""Read-only, loopback-only experiment dashboard. Standard library; never imports training/CUDA."""
from __future__ import annotations

import argparse
import ast
import ctypes
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent
IST = timezone(timedelta(hours=5, minutes=30))
CPU_MODELS = {"lightgbm", "random_forest", "shallow_tree", "dummy", "ttl_rule"}
UNTUNED = {"dummy", "ttl_rule", "knn1"}
PROTOCOL = {"unsw_random": "clean_random", "unsw_temporal": "clean_temporal", "cic_random": "cic_clean_random"}
LABELS = {"01_stageA": ("A", "Model tuning", "Search for the best validation settings"),
          "02_stageA2": ("A2", "Additional tuning", "Seed-specific and data-pitfall checks"),
          "03_stageB": ("B", "UNSW evaluation", "Main experiments across models, setups and seeds"),
          "04_stageB2": ("B2", "Retuned comparisons", "Evaluate the separately tuned pitfall settings"),
          "05_stageC": ("C", "CIC replication", "Check whether the findings repeat on a second dataset"),
          "06_indomain": ("06", "In-domain controls", "Train target-dataset reference models"),
          "07_reproduction_unsw15": ("07", "Paper reproduction", "Reproduce published UNSW-NB15 pipelines")}


def read_text(path, limit=None):
    try:
        with Path(path).open("rb") as f:
            if limit:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - limit))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def read_json(path):
    try:
        return json.loads(read_text(path))
    except (ValueError, TypeError):
        return None


def literal(tree, name):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing constant {name}")


def load_plan(root):
    """Read plan definitions without importing torch, allocating CUDA memory, or writing plan files."""
    models = ast.parse(read_text(root / "src/models_dl.py"))
    hybrids = literal(models, "HYBRIDS")
    parents = {}
    for node in models.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "REGISTRY" for t in node.targets):
            for key, value in zip(node.value.keys, node.value.values):
                parents[ast.literal_eval(key)] = next(ast.literal_eval(k.value) for k in value.keywords if k.arg == "parent")
        if isinstance(node, ast.For) and isinstance(node.target, ast.Tuple):
            if [t.id for t in node.target.elts if isinstance(t, ast.Name)] == ["_parent", "_variants"]:
                for parent, variants in ast.literal_eval(node.iter):
                    parents.update({f"{parent}__{v}": parent for v in variants})
    components = {h: [m for m, p in parents.items() if p == h] for h in hybrids}
    components["tree_cnn_arya2025"] = ["xgboost"]
    plan_tree = ast.parse(read_text(root / "src/plan.py"))
    # Only the pure plan assignments and functions; exclude imports, paths and CLI entry point.
    nodes = [n for n in plan_tree.body if isinstance(n, (ast.Assign, ast.FunctionDef))
             and not (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"ROOT", "OUT"} for t in n.targets))]
    namespace = {"HYBRIDS": hybrids, "COMPONENTS": components}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<dashboard-plan>", "exec"), namespace)
    stages = ast.parse(read_text(root / "src/stages.py"))
    gpu, cpu, pitfalls = (literal(stages, n) for n in ("DL_GPU", "CPU", "PITFALLS"))
    searches = []
    for family, models_for_family in [("unsw_random", gpu + cpu), ("unsw_temporal", gpu + cpu),
                                      ("cic_random", ["xgboost", "logistic_regression"] + cpu)]:
        for model in models_for_family:
            searches.append(dict(family=family, model=model, protocol=PROTOCOL[family], seed=100, key=model))
    searches_a2 = []
    for model in ("xgboost", "lightgbm"):
        for seed in range(5):
            searches_a2.append(dict(family="unsw_random", model=model, protocol="clean_random", seed=seed,
                                    key=f"{model}__s{seed}"))
        for protocol in pitfalls:
            searches_a2.append(dict(family="unsw_random", model=model, protocol=protocol, seed=100,
                                    key=f"{model}__{protocol}"))
    jobs_b2 = [dict(protocol=p, model=m, seed=s, cfg_key=f"{m}__{p}") for s in range(5) for p in pitfalls
               for m in ("xgboost", "lightgbm")]
    # The second search stream's reserved work is read from its actual launch file.
    reserved = set()
    for line in read_text(root / "experiments/runner/stageA_gpu2.cmd").splitlines():
        match = re.search(r"--family\s+(\S+)\s+--models\s+(.+)", line)
        if match:
            reserved.update((match[1], m) for m in match[2].split())
    return dict(a=searches, a2=searches_a2, b=namespace["stage_b"](), c_builder=namespace["stage_c"],
                b2=jobs_b2, parents=parents, hybrids=hybrids, reserved=reserved,
                train_version=literal(ast.parse(read_text(root / "src/train.py")), "TRAIN_VERSION"),
                data_version=literal(ast.parse(read_text(root / "src/data.py")), "DATA_VERSION"))


def metric_valid(data, protocol, model, seed, train_version, data_version, tag):
    return bool(isinstance(data, dict) and data.get("train_version") == train_version
                and data.get("data_version") == data_version and data.get("protocol") == protocol
                and data.get("model") == model and data.get("seed") == seed and data.get("tag") == tag)


class Files:
    def __init__(self):
        self.cache = {}

    def json(self, path, compact=False):
        path = Path(path)
        try:
            stat = path.stat()
        except OSError:
            return None
        signature = (stat.st_mtime_ns, stat.st_size)
        old = self.cache.get(path)
        if old and old[0] == signature:
            return old[1]
        value = read_json(path)
        if value is None:  # A writer may still be replacing a result; try again next refresh.
            return None
        if compact:
            value = {**{k: value.get(k) for k in ("train_version", "config_hash", "protocol", "model", "seed", "tag")},
                     "data_version": value.get("data", {}).get("version"),
                     "seconds": value.get("train_info", {}).get("total_seconds", value.get("train_info", {}).get("fit_seconds", 0)),
                     "mtime": stat.st_mtime, "config_source": value.get("train_info", {}).get("config_source")}
        self.cache[path] = (signature, value)
        return value


def pid_alive(pid):
    if not pid:
        return False
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
        kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel.OpenProcess(0x1000, 0, int(pid))
        if not handle:
            return False
        code = ctypes.c_uint32()
        ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel.CloseHandle(handle)
        return bool(ok and code.value == 259)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def machine_memory():
    if os.name != "nt":
        return None
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (n, ctypes.c_uint64) for n in ("total", "available", "page_total", "page_available", "virtual_total",
                                         "virtual_available", "extended")]
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        return dict(percent=memory.load, used_gb=round((memory.total - memory.available) / 2**30, 1),
                    total_gb=round(memory.total / 2**30, 1))


def cpu_times():
    if os.name != "nt":
        return None
    idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
    if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return idle.value, kernel.value + user.value


class Telemetry:
    def __init__(self):
        self.value = {"gpu": None, "cpu_percent": None, "memory": None, "workers": [], "errors": []}
        self.lock = threading.Lock()
        self.previous_cpu = None
        self.stop = threading.Event()

    def command(self, args, timeout=5):
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                              creationflags=0x08000000 if os.name == "nt" else 0, check=True).stdout

    def sample(self):
        errors, gpu, workers = [], None, []
        try:
            raw = self.command(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                                "--format=csv,noheader,nounits"])
            fields = next(csv.reader(io.StringIO(raw)))
            def number(i):
                try:
                    return float(fields[i].strip())
                except ValueError:
                    return None
            gpu = dict(name=fields[0].strip(), percent=number(1), used_mb=number(2), total_mb=number(3),
                       temperature=number(4), watts=number(5), limit_watts=number(6))
        except (OSError, subprocess.SubprocessError, StopIteration) as e:
            errors.append(f"GPU telemetry unavailable: {type(e).__name__}")
        if os.name == "nt":
            script = ("$ErrorActionPreference='Stop'; @(Get-CimInstance Win32_Process -Filter \"name = 'python.exe'\" | "
                      "Where-Object { $_.CommandLine -match '-m src\\.(search|run_batch|indomain|reproduce)' } | "
                      "ForEach-Object { $p=Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue; "
                      "[pscustomobject]@{pid=$_.ProcessId; parent=$_.ParentProcessId; command=$_.CommandLine; "
                      "cpu=$p.CPU; priority=[string]$p.PriorityClass} }) | ConvertTo-Json -Compress")
            try:
                raw = self.command(["powershell.exe", "-NoProfile", "-Command", script], timeout=8)
                all_workers = json.loads(raw or "[]")
                if isinstance(all_workers, dict):
                    all_workers = [all_workers]
                # venv launcher + Python interpreter have the same command; keep the child interpreter.
                parent_ids = {w["parent"] for w in all_workers}
                workers = [w for w in all_workers if w["pid"] not in parent_ids]
            except (OSError, subprocess.SubprocessError, ValueError) as e:
                errors.append(f"Worker details unavailable: {type(e).__name__}")
        now_cpu = cpu_times()
        cpu = None
        if now_cpu and self.previous_cpu:
            idle = now_cpu[0] - self.previous_cpu[0]
            total = now_cpu[1] - self.previous_cpu[1]
            if total > 0:
                cpu = round(100 * (1 - idle / total), 1)
        self.previous_cpu = now_cpu
        value = dict(gpu=gpu, cpu_percent=cpu, memory=machine_memory(), workers=workers,
                     errors=errors, sampled_at=time.time(), logical_cpus=os.cpu_count())
        with self.lock:
            self.value = value

    def run(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as e:
                with self.lock:
                    self.value["errors"] = [f"Telemetry sample unavailable: {type(e).__name__}"]
            self.stop.wait(5)

    def snapshot(self):
        with self.lock:
            return dict(self.value)


def eta_searches(searches, reserved, parallel_workers):
    """Measured candidate times, model-first then model-class fallback. Never present as a deadline."""
    if all(s["complete"] for s in searches):
        return dict(low_hours=0, high_hours=0, confidence="complete", measured_fraction=1)
    timings = {}
    for s in searches:
        if s["durations"]:
            timings.setdefault((s["model"],), []).extend(s["durations"])
    pools = {"cpu": [], "gpu": []}
    for s in searches:
        pools["cpu" if s["model"] in CPU_MODELS else "gpu"].extend(s["durations"])
    loads, measured, remaining_count = [0.0, 0.0, 0.0], 0, 0
    for s in searches:
        remaining = 12 - s["done"]
        if not remaining:
            continue
        remaining_count += remaining
        kind = "cpu" if s["model"] in CPU_MODELS else "gpu"
        samples = timings.get((s["model"],), [])
        if samples:
            measured += remaining
        samples = samples or pools[kind]
        if not samples:
            return None
        seconds = statistics.median(samples)
        lane = 2 if kind == "cpu" else (1 if (s["family"], s["model"]) in reserved and parallel_workers >= 2 else 0)
        loads[lane] += remaining * seconds
    hours = max(loads) / 3600
    return dict(low_hours=round(max(0.1, hours * .6), 1), high_hours=round(max(.2, hours * 2), 1),
                confidence="provisional", measured_fraction=round(measured / max(1, remaining_count), 2),
                note="Active computing hours; model/class timing extrapolation. Assumes the laptop stays awake. Unseen models can take longer.")


class Collector:
    def __init__(self, root, telemetry):
        self.root, self.telemetry, self.files = Path(root), telemetry, Files()
        self.plan_signature, self.plan = None, None
        self.snapshot_cache, self.snapshot_at = None, 0
        self.lock = threading.Lock()

    def refresh_plan(self):
        names = ("src/plan.py", "src/stages.py", "src/models_dl.py", "src/train.py", "src/data.py",
                 "experiments/runner/stageA_gpu2.cmd")
        signature = tuple((self.root / p).stat().st_mtime_ns if (self.root / p).exists() else 0 for p in names)
        if signature != self.plan_signature:
            self.plan = load_plan(self.root)
            self.plan_signature = signature

    def result(self, protocol, model, seed, tag=None, outputs=False):
        folder = self.root / "experiments/results_v5" / protocol / model / (f"seed{seed}" + (f"@{tag}" if tag else ""))
        value = self.files.json(folder / "metrics.json", compact=True)
        if not metric_valid(value, protocol, model, seed, self.plan["train_version"], self.plan["data_version"], tag):
            return None
        if outputs and not (folder / "outputs.npz").is_file():
            return None
        return value

    def search_progress(self, entries):
        rows = []
        for entry in entries:
            chosen = self.files.json(self.root / "experiments/search_v5" / entry["family"] / f"{entry['key']}.json")
            chosen_protocol = (chosen.get("protocol", PROTOCOL.get(chosen.get("family"))) if chosen else None)
            chosen_ok = bool(chosen and chosen.get("model") == entry["model"] and chosen_protocol == entry["protocol"]
                             and chosen.get("search_seed") == entry["seed"] and len(chosen.get("rows", [])) == 12)
            completed, durations, latest = [], [], None
            for i in range(12):
                metric = self.result(entry["protocol"], entry["model"], entry["seed"], f"c{i}")
                if metric:
                    completed.append(i)
                    if metric.get("seconds", 0) > 1:
                        durations.append(metric["seconds"])
                    latest = max(latest or 0, metric["mtime"])
            # Keep selection and candidate completion separate. A stale selection alone is not proof of current work.
            complete = chosen_ok and len(completed) == 12
            rows.append(dict(entry, done=len(completed), total=12, candidates=completed, complete=complete,
                             selected=chosen.get("selected_index") if complete else None, durations=durations,
                             latest=latest, status="complete" if complete else ("partial" if completed else "queued")))
        return rows

    def selected_hybrid(self, searches):
        frozen = self.files.json(self.root / "experiments/plans/stageC_best_hybrid.json")
        if frozen and frozen.get("best_hybrid") in self.plan["hybrids"]:
            return frozen["best_hybrid"]
        available = {s["model"] for s in searches if s["family"] == "unsw_random" and s["complete"]}
        if not all(h in available for h in self.plan["hybrids"]):
            return None
        values = []
        for model in self.plan["hybrids"]:
            record = self.files.json(self.root / "experiments/search_v5/unsw_random" / f"{model}.json")
            values.append((record["rows"][record["selected_index"]]["val_mf1_sup_adj"], model))
        # Match training driver's strict-greater tie rule (first hybrid wins).
        return max(values, key=lambda item: item[0])[1]

    def batch_progress(self, jobs):
        done, durations = 0, []
        for job in jobs:
            tag = "paper" if job.get("paper") else ("asp" if job.get("cfg_key") else None)
            metric = self.result(job["protocol"], job["model"], job["seed"], tag, outputs=True)
            if not metric:
                continue
            # Selected-config results only count when their current search selection is available and matches.
            model, protocol = job["model"], job["protocol"]
            family = "cic_random" if protocol.startswith("cic_") else ("unsw_temporal" if
                     protocol.startswith("temporal_") or protocol.startswith("clean_temporal") else "unsw_random")
            if model not in UNTUNED and not job.get("paper"):
                search_family = "unsw_random" if family == "cic_random" and model in self.plan["parents"] else family
                key = job.get("cfg_key") or self.plan["parents"].get(model) or model
                selected = self.files.json(self.root / "experiments/search_v5" / search_family / f"{key}.json")
                if not selected:
                    continue
                import hashlib
                cfg = selected["candidates"][selected["selected_index"]]
                cfg_hash = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
                if metric.get("config_hash") != cfg_hash:
                    continue
            done += 1
            if metric.get("seconds", 0) > 1:
                durations.append(metric["seconds"])
        return dict(done=done, total=len(jobs), remaining=len(jobs) - done,
                    percent=round(100 * done / max(1, len(jobs)), 1), timing_samples=len(durations))

    def collect(self):
        self.refresh_plan()
        root, runner = self.root, self.root / "experiments/runner"
        telemetry = self.telemetry.snapshot()
        a, a2 = self.search_progress(self.plan["a"]), self.search_progress(self.plan["a2"])
        best = self.selected_hybrid(a)
        batches = {"B": self.batch_progress(self.plan["b"]), "B2": self.batch_progress(self.plan["b2"]),
                   "C": self.batch_progress(self.plan["c_builder"](best or "__pending_hybrid__"))}
        runner_log = read_text(runner / "runner.log", 12000)
        starts = re.findall(r"(\d{4}-\d\d-\d\dT[\d:]+) start ([^\r\n]+)", runner_log)
        current_cmd = starts[-1][1] if starts else None
        try:
            runner_pid = int(read_text(runner / "runner.lock").strip())
        except ValueError:
            runner_pid = None
        alive = pid_alive(runner_pid)
        stages, logs = [], [{"id": "runner", "name": "Runner", "text": runner_log}]
        for path in sorted((runner / "queue").glob("*.cmd")):
            stage_id, name, description = LABELS.get(path.stem, (path.stem, path.stem, "Queued experiment stage"))
            complete, failed = Path(str(path) + ".done").exists(), Path(str(path) + ".failed").exists()
            if complete:
                status = "complete"
            elif failed:
                status = "failed"
            elif path.name == current_cmd:
                status = "running" if alive else "stopped"
            else:
                status = "queued"
            progress = batches.get(stage_id)
            if stage_id in ("A", "A2"):
                searches = a if stage_id == "A" else a2
                done = sum(s["complete"] for s in searches)
                candidates = sum(s["done"] for s in searches)
                progress = dict(done=done, total=len(searches), remaining=len(searches) - done,
                                percent=round(100 * candidates / max(1, len(searches) * 12), 1),
                                candidates_done=candidates, candidates_total=len(searches) * 12)
            stages.append(dict(id=stage_id, name=name, description=description, status=status, progress=progress,
                               unit="searches" if stage_id in ("A", "A2") else "jobs", file=path.name))
            log_path = Path(str(path) + ".log")
            if log_path.exists():
                logs.append(dict(id=stage_id, name=f"Stage {stage_id}", text=read_text(log_path, 18000)))
        gpu2_log = root / "experiments/logs_v5/stageA_gpu2.log"
        if gpu2_log.exists():
            logs.append(dict(id="gpu2", name="GPU stream 2", text=read_text(gpu2_log, 18000)))
        active = []
        lookup = {(s["family"], s["key"]): s for s in a + a2}
        for worker in telemetry.get("workers", []):
            command = worker["command"]
            match = re.search(r"--family\s+(\S+)\s+--models\s+(.+?)(?=\s+--|$)", command)
            item = dict(pid=worker["pid"], priority=worker.get("priority"), model=None, family=None, done=None,
                        task="Evaluation worker" if "run_batch" in command else "Experiment worker")
            if match:
                family, models = match[1], match[2].split()
                protocol_match = re.search(r"--protocol\s+(\S+)", command)
                seeds_match = re.search(r"--seeds\s+([\d\s]+)", command)
                keys = []
                for seed in ([int(s) for s in seeds_match[1].split()] if seeds_match else [None]):
                    for model in models:
                        key = model + (f"__{protocol_match[1]}" if protocol_match else "") + (f"__s{seed}" if seed is not None else "")
                        keys.append((family, key))
                search = next((lookup[k] for k in keys if k in lookup and not lookup[k]["complete"]), None)
                if search:
                    item.update(model=search["model"], family=family, done=search["done"], task="Model tuning")
                    search["status"] = "running"
            active.append(item)
        errors = []
        records = []
        for line in read_text(root / "experiments/batch_log_v5.jsonl", 60000).splitlines():
            try:
                rec = json.loads(line)
                records.append(rec)
            except ValueError:
                pass
        # Latest attempt per job: retries do not multiply completed work or leave recovered errors flagged.
        latest_records = {}
        for record in records:
            latest_records[(record.get("protocol"), record.get("model"), record.get("seed"), record.get("paper", False))] = record
        errors = [r for r in latest_records.values() if str(r.get("status", "")).startswith("error")][-8:]
        eta = eta_searches(a, self.plan["reserved"], len([w for w in active if w["task"] == "Model tuning"]))
        if not alive and eta:
            eta["note"] = "Runner is stopped. Estimate is active computing time after resuming; there is no current finish-time prediction."
        current = next((s for s in stages if s["status"] in {"running", "stopped", "failed"}), None)
        deadline = read_text(runner / "DEADLINE").strip()
        last_activity = max([s["latest"] or 0 for s in a + a2] + [0])
        return dict(app="nids-progress", generated_at=time.time(), generated_ist=datetime.now(IST).isoformat(),
                    runner_alive=alive, runner_pid=runner_pid, stop_requested=(runner / "STOP").exists(),
                    current=current["id"] if current else None, stages=stages, searches=a, searches_a2=a2,
                    batches=batches, best_hybrid=best, telemetry=telemetry, active=active, logs=logs,
                    eta_a=eta, deadline=deadline, errors=errors, last_result_at=last_activity,
                    notice="Counts come from version-matched saved outputs. Stage B totals come from current plan code, not the older 1,720-job JSON. No time-weighted overall percentage is available.")

    def snapshot(self):
        with self.lock:
            if self.snapshot_cache is None or time.monotonic() - self.snapshot_at >= 5:
                self.snapshot_cache = self.collect()
                self.snapshot_at = time.monotonic()
            return self.snapshot_cache


def handler_for(collector):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host", "").split(":")[0] not in {"localhost", "127.0.0.1"}:
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            routes = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                      "/style.css": ("style.css", "text/css; charset=utf-8")}
            try:
                if path == "/api/status":
                    content = json.dumps(collector.snapshot(), allow_nan=False).encode()
                    kind = "application/json; charset=utf-8"
                elif path in routes:
                    filename, kind = routes[path]
                    content = (ASSETS / filename).read_bytes()
                elif path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
                self.end_headers()
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self.send_error(500, f"Snapshot unavailable: {type(e).__name__}")
                print(f"Dashboard snapshot error: {e!r}", flush=True)

        def log_message(self, *_):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--snapshot", action="store_true", help="Print one status snapshot and exit (no server)")
    args = parser.parse_args()
    telemetry = Telemetry()
    collector = Collector(ROOT, telemetry)
    if args.snapshot:
        telemetry.sample()
        print(json.dumps(collector.snapshot(), allow_nan=False))
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(collector))
    thread = threading.Thread(target=telemetry.run, daemon=True)
    thread.start()
    print(f"NIDS progress dashboard: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        telemetry.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
