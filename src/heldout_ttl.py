"""CONFIRMATORY held-out TTL host-swap test (docs/CONFIRMATORY_TTL_HELDOUT.md; docs/DEVIATIONS.md D16).

Rules, thresholds and the title consequence are fixed in docs/CONFIRMATORY_TTL_HELDOUT.md and committed to git BEFORE
this script's `retrain` / `probe` steps are run. The exploratory probe (src/ttl_probe.py, experiments/ttl_probe/)
used seeds 0-4; this test uses seeds 5-9 of the 6 hybrids, which no TTL test has touched.

Steps (python -m src.heldout_ttl <step>):
  retrain   train.run('clean_temporal', hybrid, seed, tag='heldout', save_model=True) for seeds 5-9: identical config,
            data and seed to the canonical untagged runs (which saved no model files); no external / attribution.
  reproduce compare each re-run with the canonical seed<k> run (test macro-F1, per-row test scores).
  probe     src.ttl_probe check 2 on the re-runs (GPU, the original train.DLModel inference path), all perturbations,
            -> experiments/ttl_probe/perturbation_heldout.json
  evaluate  apply the pre-specified criteria -> experiments/ttl_heldout/summary.json (+ .md)
  all       the four steps in order.
`evaluate --source <json> --seeds ...` runs the same criteria on another perturbation file (code testing only).
"""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
HYBRIDS = ["cnn_lstm_blocks_halbouni2022", "cnn_bilstm_bensaid2023", "cnn_lstm_du2023", "dlnid_fu2022",
           "inception_akgun2022", "tree_cnn_arya2025"]
SEEDS = [5, 6, 7, 8, 9]
TAG = "heldout"
RES = ROOT / "experiments" / "results_v5" / "clean_temporal"
OUT = ROOT / "experiments" / "ttl_heldout"
PROBE_OUT = ROOT / "experiments" / "ttl_probe" / "perturbation_heldout.json"
# ---- pre-specified criteria (docs/CONFIRMATORY_TTL_HELDOUT.md) -------------------------------------------------
PERT, PART, RULE = "os_32_64", "test", "max_ba"
FPR_INCREASE_MIN = 0.10          # C1: one-sided 95% t lower bound of mean(FPR_swap - FPR_none) must exceed this
F1_DROP_MIN = 0.02               # C2: one-sided 95% t lower bound of mean(macroF1_none - macroF1_swap) must exceed this
MOST_BENIGN = 0.5                # wording: "flags most benign traffic" only if mean FPR_swap over seeds > 0.5
KEEP_TITLE_MIN = 5               # >= 5 of 6 hybrids confirmed -> keep the title; otherwise switch
T95 = {4: 2.131846786326649}


def _save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, path)


def retrain():
    from . import train as T
    import torch
    for h in HYBRIDS:
        for s in SEEDS:
            out = RES / h / f"seed{s}@{TAG}"
            if (out / "metrics.json").exists() and (out / "model.pt").exists():
                print("done:", out.name, h, flush=True); continue
            t0 = time.time()
            T.run("clean_temporal", h, s, tag=TAG, do_external=False, do_attrib=False, save_model=True)
            print(f"retrained {h} s{s} ({time.time() - t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()


def reproduce():
    rows = {}
    for h in HYBRIDS:
        for s in SEEDS:
            a, b = RES / h / f"seed{s}", RES / h / f"seed{s}@{TAG}"
            ma, mb = json.load(open(a / "metrics.json")), json.load(open(b / "metrics.json"))
            fa = ma["metrics"]["test"]["adj"]["macro_f1_supported"]
            fb = mb["metrics"]["test"]["adj"]["macro_f1_supported"]
            with np.load(a / "outputs.npz") as za, np.load(b / "outputs.npz") as zb:
                same_rows = bool(np.array_equal(za["test_row"], zb["test_row"]))
                d = float(np.max(np.abs(za["test_score"].astype(np.float64) - zb["test_score"].astype(np.float64))))
            rows[f"{h}|{s}"] = dict(test_macro_f1_canonical=fa, test_macro_f1_rerun=fb, abs_diff=abs(fa - fb),
                                    same_test_rows=same_rows, max_abs_test_score_diff=d,
                                    config_hash_equal=ma["config_hash"] == mb["config_hash"],
                                    rules_equal=ma["train_info"]["rules"] == mb["train_info"]["rules"])
    res = dict(rows=rows, max_macro_f1_diff=max(r["abs_diff"] for r in rows.values()),
               all_config_equal=all(r["config_hash_equal"] for r in rows.values()),
               all_rows_equal=all(r["same_test_rows"] for r in rows.values()),
               note="pre-specified: the test proceeds whatever the agreement; agreement is reported")
    _save(res, OUT / "reproduction.json")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    return res


def probe():
    env = dict(os.environ, TTL_PROBE_DEVICE="cuda")
    cmd = [sys.executable, "-m", "src.ttl_probe", "--check", "2", "--seeds", *map(str, SEEDS), "--models", *HYBRIDS,
           "--run-tag", TAG, "--out-name", PROBE_OUT.name]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=ROOT, env=env)


def _lb(v):
    v = np.asarray(v, np.float64)
    return float(v.mean() - T95[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v)))


def evaluate(source=PROBE_OUT, seeds=SEEDS, out=OUT / "summary.json"):
    runs = json.load(open(source))["runs"]
    res = dict(criteria=dict(perturbation=PERT, population="February-novel test", rule=RULE,
                             C1=f"one-sided 95% t LB of mean(FPR_swap - FPR_none) > {FPR_INCREASE_MIN}",
                             C2=f"one-sided 95% t LB of mean(macroF1_none - macroF1_swap) > {F1_DROP_MIN}",
                             confirmed="C1 and C2", title=f">= {KEEP_TITLE_MIN}/6 hybrids confirmed -> keep title",
                             wording=f"'most benign traffic' only if mean FPR_swap > {MOST_BENIGN}"),
               source=pathlib.Path(os.path.relpath(pathlib.Path(source).resolve(), ROOT)).as_posix(),
               seeds=list(seeds), hybrids={})
    for h in HYBRIDS:
        try:
            g = lambda p, s, k: runs[f"{h}|{s}|{p}"][PART]
            fpr_n = [g("none", s, 0)["rules"][RULE]["fpr"] for s in seeds]
            fpr_s = [g(PERT, s, 0)["rules"][RULE]["fpr"] for s in seeds]
            f1_n = [g("none", s, 0)["macro_f1_sup"] for s in seeds]
            f1_s = [g(PERT, s, 0)["macro_f1_sup"] for s in seeds]
        except KeyError as e:
            res["hybrids"][h] = dict(status=f"incomplete: {e}"); continue
        dfpr = np.subtract(fpr_s, fpr_n); df1 = np.subtract(f1_n, f1_s)
        c1, c2 = _lb(dfpr) > FPR_INCREASE_MIN, _lb(df1) > F1_DROP_MIN
        res["hybrids"][h] = dict(fpr_none=fpr_n, fpr_swap=fpr_s, fpr_increase_mean=float(dfpr.mean()),
                                 fpr_increase_lb95=_lb(dfpr), C1=bool(c1), macro_f1_none=f1_n, macro_f1_swap=f1_s,
                                 macro_f1_drop_mean=float(df1.mean()), macro_f1_drop_lb95=_lb(df1), C2=bool(c2),
                                 confirmed=bool(c1 and c2), fpr_swap_mean=float(np.mean(fpr_s)),
                                 may_say_most_benign=bool(np.mean(fpr_s) > MOST_BENIGN))
    st = [v.get("confirmed") for v in res["hybrids"].values()]
    res["n_confirmed"] = sum(x is True for x in st)
    res["complete"] = all(x is not None for x in st)
    res["title_consequence"] = (None if not res["complete"] else
                                "KEEP title" if res["n_confirmed"] >= KEEP_TITLE_MIN else "SWITCH title")
    _save(res, out)
    L = [f"# Held-out TTL host-swap test ({res['source']}, seeds {list(seeds)})", "",
         "| hybrid | FPR none | FPR swap (mean) | FPR increase LB95 | C1 | macro-F1 drop LB95 | C2 | confirmed | 'most' |",
         "|---|---|---|---|---|---|---|---|---|"]
    for h, v in res["hybrids"].items():
        if "confirmed" in v:
            L.append(f"| {h} | {np.mean(v['fpr_none']):.4f} | {v['fpr_swap_mean']:.3f} | {v['fpr_increase_lb95']:.3f} | "
                     f"{v['C1']} | {v['macro_f1_drop_lb95']:.3f} | {v['C2']} | **{v['confirmed']}** | "
                     f"{v['may_say_most_benign']} |")
        else:
            L.append(f"| {h} | {v['status']} |")
    L += ["", f"Confirmed: {res['n_confirmed']}/6 -> {res['title_consequence']}"]
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("retrain", "reproduce", "probe", "evaluate", "all"))
    ap.add_argument("--source", default=None, help="evaluate: other perturbation json (code testing only)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.step in ("retrain", "all"): retrain()
    if a.step in ("reproduce", "all"): reproduce()
    if a.step in ("probe", "all"): probe()
    if a.step in ("evaluate", "all"):
        if a.source:
            evaluate(pathlib.Path(a.source), a.seeds or SEEDS, pathlib.Path(a.out))
        else:
            evaluate()


if __name__ == "__main__":
    main()
