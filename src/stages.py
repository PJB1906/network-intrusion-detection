"""Idempotent stage drivers for the unattended runner (experiments/runner/runner.ps1). Every stage skips finished
work, so a stage can be re-run any number of times.
  a   Stage A : equal-budget searches (seed 100) for unsw_random, unsw_temporal, cic_random (GPU and CPU in parallel)
  a2  Stage A2: P4(ii) searches (xgboost, lightgbm; clean_random seeds 0-4) + as-practised re-tuning (xgboost,
                lightgbm; seed 100) on every one-at-a-time pitfall protocol
  b   Stage B : the UNSW main matrix (experiments/plans/stageB_unsw.json; two queues)
  b2  Stage B2: as-practised pitfall runs (xgboost, lightgbm with their per-protocol configs; seeds 0-4)
  c   Stage C : NF-CICIDS2018-v3 replication; the best hybrid is chosen by the pre-registered rule (highest
                selected-candidate validation macro-F1 in the unsw_random seed-100 search) before any CIC run
Usage: python -m src.stages a|a2|b|b2|c
"""
import json, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = sys.executable
DL_GPU = ["xgboost", "logistic_regression", "mlp_tuned", "cnn_lstm_blocks_halbouni2022", "tree_cnn_arya2025",
          "dlnid_fu2022", "cnn_lstm_du2023", "cnn_bilstm_bensaid2023", "inception_akgun2022"]
CPU = ["lightgbm", "random_forest", "shallow_tree"]
PITFALLS = ["p1_duplicates", "p2_prefit", "p3_oversample_first", "p3b_oversample_train_only", "p5_identifiers",
            "all_leaky"]


def _par(*cmds):
    """Run several command lists in parallel; return the worst exit code."""
    procs = [subprocess.Popen(c, cwd=ROOT) for c in cmds]
    return max(p.wait() for p in procs)


def _seq(cmds):
    rc = 0
    for c in cmds:
        rc = max(rc, subprocess.call(c, cwd=ROOT))
    return rc


def search_cmd(family, models, extra=()):
    return [PY, "-m", "src.search", "--family", family, "--models", *models, *extra]


def stage_a():
    gpu = [search_cmd("unsw_random", DL_GPU), search_cmd("unsw_temporal", DL_GPU),
           search_cmd("cic_random", ["xgboost", "logistic_regression"])]
    cpu = [search_cmd("unsw_random", CPU), search_cmd("unsw_temporal", CPU), search_cmd("cic_random", CPU)]
    procs = [subprocess.Popen([PY, "-c", "import subprocess,sys,json;cmds=json.loads(sys.argv[1]);"
                                         "sys.exit(max(subprocess.call(c) for c in cmds))", json.dumps(q)], cwd=ROOT)
             for q in (gpu, cpu)]
    return max(p.wait() for p in procs)


def stage_a2():
    gpu = [search_cmd("unsw_random", ["xgboost"], ["--seeds", "0", "1", "2", "3", "4"])] + \
          [search_cmd("unsw_random", ["xgboost"], ["--protocol", p]) for p in PITFALLS]
    cpu = [search_cmd("unsw_random", ["lightgbm"], ["--seeds", "0", "1", "2", "3", "4"])] + \
          [search_cmd("unsw_random", ["lightgbm"], ["--protocol", p]) for p in PITFALLS]
    procs = [subprocess.Popen([PY, "-c", "import subprocess,sys,json;cmds=json.loads(sys.argv[1]);"
                                         "sys.exit(max(subprocess.call(c) for c in cmds))", json.dumps(q)], cwd=ROOT)
             for q in (gpu, cpu)]
    return max(p.wait() for p in procs)


def stage_b():
    subprocess.check_call([PY, "-m", "src.plan"], cwd=ROOT)
    return subprocess.call([PY, "-m", "src.run_batch", "--plan", str(ROOT / "experiments/plans/stageB_unsw.json")],
                           cwd=ROOT)


def stage_b2():
    jobs = [dict(protocol=p, model=m, seed=s, cfg_key=f"{m}__{p}") for s in range(5) for p in PITFALLS
            for m in ("xgboost", "lightgbm")]
    f = ROOT / "experiments/plans/stageB2_aspractised.json"
    json.dump(jobs, open(f, "w"), indent=0)
    return subprocess.call([PY, "-m", "src.run_batch", "--plan", str(f)], cwd=ROOT)


def best_hybrid():
    from .models_dl import HYBRIDS
    from .train import SEARCH_DIR
    best, name = -1.0, None
    for h in HYBRIDS:
        s = json.load(open(SEARCH_DIR / "unsw_random" / f"{h}.json"))
        v = s["rows"][s["selected_index"]]["val_mf1_sup_adj"]
        if v > best:
            best, name = v, h
    return name, best


def stage_c():
    name, v = best_hybrid()
    rec = ROOT / "experiments/plans/stageC_best_hybrid.json"
    if not rec.exists():                                   # record the pre-registered choice once
        json.dump(dict(best_hybrid=name, val_mf1_sup_adj=v, rule="highest selected-candidate validation macro-F1 "
                       "in the unsw_random seed-100 search (prereg s8)"), open(rec, "w"), indent=1)
    name = json.load(open(rec))["best_hybrid"]
    subprocess.check_call([PY, "-m", "src.plan", name], cwd=ROOT)
    # Memory-aware schedule (2026-12-16): the 3-worker layout used for UNSW ran out of memory on ~half the CIC jobs
    # (one cic_all_leaky job peaks at ~20.6 GB). One process per job; GPU+CPU lanes in parallel on the lighter
    # protocols. 2026-12-16 23:45 (user: "utilize the hardware to the full"): 2 GPU lanes + 1 CPU lane; the two
    # largest protocols run alongside other work under RAM/commit gates (<= 2 heavy at once; a split-building job
    # runs as the only heavy job); out-of-memory jobs are retried alone. Models, seeds and plan unchanged.
    # 2026-12-17 (user closed all apps, "utilize the hardware to the full"): only heavy jobs remain, so <= 3 heavy at
    # once (all three lanes busy); each start still needs >= --heavy-free-gb (16 GB) free.
    return subprocess.call([PY, "-m", "src.run_batch", "--plan", str(ROOT / "experiments/plans/stageC_cic.json"),
                            "--lowmem", "--heavy", "cic_all_leaky", "cic_p1_duplicates", "--min-free-gb", "6",
                            "--gpu-workers", "2", "--max-heavy", "3"], cwd=ROOT)


if __name__ == "__main__":
    sys.exit({"a": stage_a, "a2": stage_a2, "b": stage_b, "b2": stage_b2, "c": stage_c}[sys.argv[1]]() or 0)
