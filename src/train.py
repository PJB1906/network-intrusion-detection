"""Train/evaluate one (protocol, model, seed, config) - design v5.1.
Writes experiments/results_v5/<protocol>/<model>/seed<k>[@<tag>]/ :
  metrics.json (written LAST, atomically), outputs.npz (per-row float32 attack scores + float16 log-probs for
  val/test/in-period/February-natural), model.* (DL state_dict / boosters, for re-evaluation without retraining),
  external_<corpus>.npz (per-family histograms and per-15-min-block counts for every frozen rule).
Usage:
  python -m src.train --protocol clean_temporal --model xgboost --seed 0             # selected config
  python -m src.train --protocol clean_temporal --model xgboost --seed 100 --cand 3  # one search candidate
  python -m src.train --protocol clean_temporal --model cnn_lstm_du2023 --seed 0 --paper   # fidelity arm
Rules: test/in-period/February/external outputs are NEVER used for any decision. Per-epoch (DL) / per-iteration
(boosted trees) scores on ONE test set (random family: test; temporal: in-period) are logged only to emulate P4.
"""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, pathlib, platform, random, shutil, time, warnings
from itertools import combinations
from math import factorial
import numpy as np
import torch

from .data import prepare, apply_frozen_transform, DATA_VERSION, EVAL_PARTS, row_hash
from .decision import (smooth_logp, log_softmax, attack_logodds, fit_tau, predict_adjusted, fit_thresholds,
                       apply_threshold, supported_classes)
from .metrics import mc_metrics, bin_metrics
from .models_dl import REGISTRY as DL, build as build_dl, DEVIATIONS, COMMON_DEVIATIONS
from .protocol import PROTOCOLS, GROUPS, NEGCTL_COL
from .recipes import candidates, config_hash, class_weights, PAPER_EPOCHS, UNTUNED
from . import external as EXT
from . import store

warnings.filterwarnings("ignore", message=".*Falling back to prediction using DMatrix.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results_v5"
SEARCH_DIR = ROOT / "experiments" / "search_v5"
TRAIN_VERSION = 5
MAX_EPOCHS, PATIENCE, LR_PATIENCE, MIN_REL_DELTA = 100, 10, 4, 0.01   # stop: no >=1% rel. val-loss gain in 10 ep.
TAB = ["dummy", "ttl_rule", "shallow_tree", "logistic_regression", "knn1", "xgboost", "lightgbm", "random_forest"]
NEG_LOGP = -1e9                       # log-probability of a class absent from training (finite)
ATTRIB_SEEDS = {0, 1, 2, 3, 4}
EXTERNAL_SEEDS = {0, 1, 2, 3, 4}
ARTIFACT_GROUPS = {"ttl": GROUPS["ttl"], "sep": GROUPS["sep"]}      # pre-registered after the January stump scan
BLOCK_MS = 15 * 60 * 1000
# Amendment 3 (2026-12-11; user limit: total run <= 7-8 days). Deep models on the larger corpora get the SAME maximum
# number of training samples seen as on UNSW: MAX_EPOCHS x the UNSW clean_random training size (1,063,057 x 0.70).
# CPU threads for LightGBM / RF (user-approved 2026-12-11): 12 of 16 logical CPUs, leaving 4 for the two GPU workers
# and Windows. Fixed (not -1) so every reported LightGBM run uses the same thread count (recorded as train_info.n_jobs).
CPU_THREADS = 12
UNSW_RANDOM_N_TRAIN = 744_139
SAMPLE_BUDGET = MAX_EPOCHS * UNSW_RANDOM_N_TRAIN


def sample_budget_epochs(n_train):
    return max(1, int(np.ceil(SAMPLE_BUDGET / max(int(n_train), 1))))


def family_of(p):
    return "cic_random" if p.dataset == "cic2018" else ("unsw_temporal" if p.split == "temporal" else "unsw_random")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def _mf1_sup(y, pred, sup):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, labels=sup, average="macro", zero_division=0)) if sup else 0.0


# ======================================================================================== deep models
class DLModel:
    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def logits(self, x, bs=16384):
        self.net.eval()
        outs = []
        for i in range(0, len(x), bs):
            xb = x[i:i + bs] if torch.is_tensor(x) else torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = self.net(xb)
            outs.append(z.float())
        return torch.cat(outs) if outs else torch.zeros((0, 1), device="cuda")

    def logp(self, x):
        return log_softmax(self.logits(x).cpu().numpy())


def fit_dl(name, d, cfg, seed, n_classes, p4_part, max_epochs=MAX_EPOCHS):
    dev = "cuda"
    xt = torch.from_numpy(d["x_train"]).to(dev); yt = torch.from_numpy(d["y_train"]).to(dev)
    xv = torch.from_numpy(d["x_val"]).to(dev); yv = torch.from_numpy(d["y_val"]).to(dev)
    xs = torch.from_numpy(d[f"x_{p4_part}"]).to(dev)
    yv_np, ys_np = d["y_val"], d[f"y_{p4_part}"]
    net = build_dl(name, xt.shape[1], n_classes, cfg).to(dev)
    w = torch.tensor(class_weights(d["y_train"], n_classes, cfg.get("beta", 1.0)), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=LR_PATIENCE)
    if hasattr(net, "pretrain"):
        net.pretrain(xt, dev, seed)
    g = torch.Generator(device=dev).manual_seed(seed)
    sup_v, sup_s = supported_classes(yv_np, n_classes), supported_classes(ys_np, n_classes)
    M = DLModel(net)
    best_f1 = best_test = -1.0
    best_loss, bad = np.inf, 0
    best_state = best_test_state = None
    hist, bs = [], int(cfg.get("batch", 1024))
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(yt), generator=g, device=dev)
        tot = torch.zeros((), device=dev)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(xt[b])
            loss = torch.nn.functional.cross_entropy(z.float(), yt[b], weight=w)
            if hasattr(net, "penalty"):
                loss = loss + net.penalty()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.detach() * len(b)                      # stays on the GPU (one sync per epoch)
        zv = M.logits(xv)
        vloss = float(torch.nn.functional.cross_entropy(zv, yv, weight=w))
        vf1 = _mf1_sup(yv_np, zv.argmax(1).cpu().numpy(), sup_v)
        tf1 = _mf1_sup(ys_np, M.logits(xs).argmax(1).cpu().numpy(), sup_s)     # P4 emulation log only
        sched.step(vloss)
        hist.append(dict(epoch=ep + 1, train_loss=float(tot) / len(yt), val_loss=vloss, val_mf1_sup=vf1,
                         p4_mf1_sup=tf1, lr=opt.param_groups[0]["lr"]))
        if vf1 > best_f1:
            best_f1, best_state = vf1, {k: v.detach().clone() for k, v in net.state_dict().items()}
        if tf1 > best_test:
            best_test, best_test_state = tf1, {k: v.detach().clone() for k, v in net.state_dict().items()}
        if vloss < best_loss * (1 - MIN_REL_DELTA):
            best_loss, bad = vloss, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    info = dict(best_epoch=int(np.argmax([h["val_mf1_sup"] for h in hist])) + 1, epochs_run=len(hist), history=hist,
                p4_best_epoch=int(np.argmax([h["p4_mf1_sup"] for h in hist])) + 1, p4_part=p4_part,
                n_params=sum(p.numel() for p in net.parameters()), deviation=DEVIATIONS.get(name),
                common_deviations=COMMON_DEVIATIONS)
    p4 = DLModel(build_dl(name, xt.shape[1], n_classes, cfg).to(dev))
    p4.net.load_state_dict(best_test_state)
    del xt, yt, xv, yv, xs
    torch.cuda.empty_cache()
    return M, info, p4


# ======================================================================================== tabular models
class TorchLR:
    """Multinomial L2 logistic regression fitted full-batch with L-BFGS on the GPU. Objective (same minimiser as
    sklearn's sum_i w_i CE_i + ||W||^2/(2C), divided by sum_i w_i for conditioning):
        (1/sum w) * sum_i w_i * CE_i + ||W||^2 / (2 C sum w)     (intercept unpenalised).
    Convergence: max |gradient| of this normalised objective < tol."""

    def __init__(self, C, max_iter=3000, tol=1e-5):
        self.C, self.max_iter, self.tol = C, max_iter, tol

    def fit(self, x, y, sw, n_out):
        dev = "cuda"
        X = torch.from_numpy(x).to(dev, torch.float64); Y = torch.from_numpy(y).to(dev)
        Wt = torch.from_numpy(sw).to(dev, torch.float64)
        sumw = Wt.sum()
        W = torch.zeros((X.shape[1], n_out), dtype=torch.float64, device=dev, requires_grad=True)
        b = torch.zeros(n_out, dtype=torch.float64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=self.max_iter, tolerance_grad=self.tol,
                                tolerance_change=1e-15, history_size=30, line_search_fn="strong_wolfe")
        n_eval = [0]

        def closure():
            opt.zero_grad()
            z = X @ W + b
            loss = ((Wt * torch.nn.functional.cross_entropy(z, Y, reduction="none")).sum()
                    + (W * W).sum() / (2 * self.C)) / sumw
            loss.backward()
            n_eval[0] += 1
            return loss
        opt.step(closure)
        closure()                                              # gradient at the final point
        g = torch.cat([W.grad.flatten(), b.grad.flatten()]).abs().max().item()
        self.W, self.b = W.detach().cpu().numpy(), b.detach().cpu().numpy()
        self.n_iter_, self.grad_max_ = n_eval[0], g
        del X, Y, Wt
        torch.cuda.empty_cache()
        return self

    def decision_function(self, x):
        return np.asarray(x, np.float64) @ self.W + self.b


class TabModel:
    def __init__(self, kind, m, present, n_classes, extra=None):
        self.kind, self.m, self.present, self.C, self.extra = kind, m, present, n_classes, extra or {}

    def _pad(self, lp):
        out = np.full((len(lp), self.C), NEG_LOGP)
        out[:, self.present] = lp
        return out

    def logp(self, x, n_iter=None):
        k = self.kind
        if k == "dummy":
            return np.repeat(self.extra["logp"][None, :], len(x), 0)
        if k == "xgboost":
            kw = {} if n_iter is None else dict(iteration_range=(0, n_iter))
            return self._pad(log_softmax(self.m.predict(x, output_margin=True, **kw)))
        if k == "lightgbm":
            return self._pad(log_softmax(self.m.predict(x, raw_score=True, num_iteration=n_iter)))
        if k == "logistic_regression":
            return self._pad(log_softmax(self.m.decision_function(x)))
        if k in ("random_forest", "shallow_tree"):
            return self._pad(smooth_logp(self.m.predict_proba(x)))
        if k == "knn1":
            lab = knn1_predict(self.extra["xtr"], self.extra["ytr"], self.extra["htr"], x)
            return smooth_logp(np.eye(self.C)[lab])
        raise KeyError(k)


def knn1_predict(xtr, ytr, htr, xq, qchunk=4096, tchunk=65536):
    """Exact 1-NN memorisation probe. Exact copies are matched by hash first (label of the lowest-index training copy);
    remaining queries use chunked GPU distances (blocks <= 1 GB), ties broken by the lowest training index."""
    out = np.empty(len(xq), np.int64)
    hq = row_hash(xq)
    first = {}
    for i, h in enumerate(htr):
        first.setdefault(h, i)
    exact = np.array([first.get(h, -1) for h in hq])
    hit = exact >= 0
    out[hit] = ytr[exact[hit]]
    rest = np.where(~hit)[0]
    if len(rest):
        dev = "cuda"
        T = torch.from_numpy(xtr).to(dev)
        tn = (T * T).sum(1)
        for i in range(0, len(rest), qchunk):
            Q = torch.from_numpy(np.ascontiguousarray(xq[rest[i:i + qchunk]])).to(dev)
            qn = (Q * Q).sum(1, keepdim=True)
            bd = torch.full((len(Q),), float("inf"), device=dev)
            bi = torch.zeros(len(Q), dtype=torch.long, device=dev)
            for j in range(0, len(T), tchunk):
                v, a = (qn - 2 * Q @ T[j:j + tchunk].T + tn[j:j + tchunk][None, :]).min(1)
                upd = v < bd
                bd[upd], bi[upd] = v[upd], a[upd] + j
            out[rest[i:i + qchunk]] = ytr[bi.cpu().numpy()]
        del T
        torch.cuda.empty_cache()
    return out


def fit_tab(name, d, cfg, seed, n_classes):
    x, y, xv, yv = d["x_train"], d["y_train"], d["x_val"], d["y_val"]
    present = np.unique(y)
    remap = np.full(n_classes, -1); remap[present] = np.arange(len(present))
    w = class_weights(y, n_classes, cfg.get("beta", 1.0))
    cw = {int(remap[c]): float(w[c]) for c in present}
    keep = np.isin(yv, present)
    info = {}
    if name == "dummy":
        prior = np.bincount(y, minlength=n_classes) / len(y)
        return TabModel("dummy", None, present, n_classes, dict(logp=np.log(np.maximum(prior, 1e-12)))), info
    if name == "knn1":
        return TabModel("knn1", None, present, n_classes, dict(xtr=x, ytr=y, htr=row_hash(x))), info
    if name == "xgboost":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=3000, learning_rate=cfg["learning_rate"], max_depth=cfg["max_depth"],
                              min_child_weight=cfg["min_child_weight"], subsample=cfg["subsample"],
                              colsample_bytree=cfg["colsample_bytree"], tree_method="hist", device="cuda",
                              early_stopping_rounds=50, eval_metric="mlogloss", random_state=seed)
        m.fit(x, remap[y], sample_weight=w[y], eval_set=[(xv[keep], remap[yv[keep]])],
              sample_weight_eval_set=[w[yv[keep]]], verbose=False)
        info["n_trees"] = int(m.best_iteration) + 1
    elif name == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"],
                               min_child_samples=cfg["min_child_samples"], subsample=cfg["subsample"], subsample_freq=1,
                               colsample_bytree=cfg["colsample_bytree"], random_state=seed, verbose=-1,
                               n_jobs=CPU_THREADS, deterministic=True, force_row_wise=True)
        info["n_jobs"] = CPU_THREADS
        m.fit(x, remap[y], sample_weight=w[y], eval_set=[(xv[keep], remap[yv[keep]])],
              eval_sample_weight=[w[yv[keep]]],
              callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        info["n_trees"] = int(m.best_iteration_)
    elif name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=200, max_features=cfg["max_features"],
                                   min_samples_leaf=cfg["min_samples_leaf"], max_depth=cfg["max_depth"],
                                   class_weight=cw, n_jobs=CPU_THREADS, random_state=seed).fit(x, remap[y])
        info["n_jobs"] = CPU_THREADS
    elif name == "logistic_regression":
        m = TorchLR(cfg["C"]).fit(x, remap[y], w[y], len(present))
        info.update(lbfgs_evals=m.n_iter_, grad_max=m.grad_max_, converged=bool(m.grad_max_ < 1e-4))
    elif name == "shallow_tree":
        from sklearn.tree import DecisionTreeClassifier
        m = DecisionTreeClassifier(max_depth=cfg["max_depth"], min_samples_leaf=cfg["min_samples_leaf"],
                                   class_weight=cw, random_state=seed).fit(x, remap[y])
    else:
        raise KeyError(name)
    return TabModel(name, m, present, n_classes), info


# ======================================================================================== evaluation
def evaluate(logp, y, log_prior, tau, rules, n_classes, rng, masks=None):
    score = attack_logodds(logp)
    pr_raw, pr_adj = logp.argmax(1), predict_adjusted(logp, log_prior, tau)
    out = dict(raw=mc_metrics(y, pr_raw, n_classes), adj=mc_metrics(y, pr_adj, n_classes),
               bin={k: bin_metrics(y, score, apply_threshold(score, r, rng)) for k, r in rules.items()})
    for mname, m in (masks or {}).items():
        if m is not None and m.any() and (~m).any():
            out[f"sub_{mname}"] = dict(adj=mc_metrics(y[m], pr_adj[m], n_classes),
                                       bin_max_ba=bin_metrics(y[m], score[m],
                                                              apply_threshold(score[m], rules["max_ba"], rng)),
                                       n=int(m.sum()))
    return out, score


def _weighted_rank_metrics(score, pos_w, neg_w):
    """Exact AUROC and average precision from (possibly repeated) scores with integer positive/negative weights."""
    order = np.argsort(-score, kind="mergesort")
    s, p, n = score[order], pos_w[order].astype(np.float64), neg_w[order].astype(np.float64)
    brk = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]              # last index of each distinct score value
    tp, fp = np.cumsum(p)[brk], np.cumsum(n)[brk]
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return None, None
    tpr, fpr = np.r_[0, tp / P], np.r_[0, fp / N]
    auroc = float(np.trapezoid(tpr, fpr))
    prec = tp / np.maximum(tp + fp, 1e-12)
    ap = float(np.sum(np.diff(np.r_[0, tp / P]) * prec))
    return auroc, ap


MATCHED = {"ton_iot": {"DoS": ["dos", "ddos"], "Reconnaissance": ["scanning"], "Backdoor": ["Backdoor"]},
           "cicids2018": {"DoS": ["DoS_attacks-GoldenEye", "DoS_attacks-Slowloris", "DoS_attacks-SlowHTTPTest",
                                  "DoS_attacks-Hulk", "DDoS_attacks-LOIC-HTTP", "DDOS_attack-LOIC-UDP",
                                  "DDOS_attack-HOIC"]}}
HIST_EDGES = np.concatenate([[-np.inf], np.linspace(-40, 40, 2001), [np.inf]])


def _auc_sorted(p, n, brk):
    """AUROC from weights already in descending-score order (same formula as _weighted_rank_metrics)."""
    tp, fp = np.cumsum(p)[brk], np.cumsum(n)[brk]
    if tp[-1] == 0 or fp[-1] == 0:
        return None
    return float(np.trapezoid(np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]))


def _distinct_view(s_u, fam, inv, families, rules):
    """Amendment 2 (2026-12-11): every (family, distinct feature vector) pair counts ONCE. In NF-CICIDS2018-v3,
    FTP-BruteForce (386,720 flows) and DoS-SlowHTTPTest (105,550) are each a single distinct vector, so raw-flow
    rates over them are 0 or 1 by construction. A family is 'supported' when it has >= 30 distinct vectors.
    Decisions are the EXPECTED value of the randomised rule per vector: 1[s > t] + gamma * 1[s == t]."""
    n_u, F = len(s_u), len(families)
    key = np.unique(fam * n_u + inv)                                    # sorted unique (family, vector) pairs
    pf, pu = key // n_u, key % n_u
    nd = np.bincount(pf, minlength=F)
    sup = [f for f in range(1, F) if nd[f] >= 30]
    out = dict(family_distinct_counts=nd.tolist(), supported_families=[families[f] for f in sup], rules={})
    for k, r in rules.items():
        e = (s_u > r["t"]).astype(np.float64) + r["gamma"] * (s_u == r["t"])
        dp = np.bincount(pf, weights=e[pu], minlength=F)
        dr = {families[f]: float(dp[f] / nd[f]) for f in range(1, F) if nd[f] > 0}
        out["rules"][k] = dict(benign_fpr=float(dp[0] / max(nd[0], 1)), dr_by_family=dr,
                               macro_dr=float(np.mean([dr[families[f]] for f in sup])) if sup else None,
                               dr_all_attacks=float(dp[1:].sum() / max(nd[1:].sum(), 1)))
    order = np.argsort(-s_u, kind="mergesort")
    brk = np.r_[np.nonzero(np.diff(s_u[order]))[0], n_u - 1]
    rank = np.empty(n_u, np.int64)
    rank[order] = np.arange(n_u)
    w = lambda m: np.bincount(rank[pu[m]], minlength=n_u).astype(np.float64)   # pair weights in sorted order
    neg = w(pf == 0)
    out["auroc"] = _auc_sorted(w(pf != 0), neg, brk)
    out["auroc_by_family"] = {families[f]: _auc_sorted(w(pf == f), neg, brk) for f in sup}
    return out


def external_transfer(score_unique_fn, d, rules, rng, out_dir):
    """Frozen model on EVERY flow of each external corpus, computed once per distinct feature vector."""
    res = {}
    cols = d["meta"]["cols"]
    for name in EXT.SOURCES:
        fam_all, t_all, families = EXT.build_family(name)
        _, inv = EXT.build_unique(name)
        inv = np.asarray(inv)
        s_u = np.concatenate([score_unique_fn(xc) for xc in EXT.iter_unique(name, cols)]).astype(np.float64)
        s = s_u[inv]                                               # score of every flow
        fam = np.asarray(fam_all).astype(np.int64)
        tmin = int(np.min(t_all))
        blk = ((np.asarray(t_all) - tmin) // BLOCK_MS).astype(np.int64)
        F, nblk = len(families), int(blk.max()) + 1
        key = fam * nblk + blk
        tot = np.bincount(key, minlength=F * nblk).reshape(F, nblk)
        hist = np.zeros((F, len(HIST_EDGES) - 1), np.int64)
        for f in range(F):
            hist[f] = np.histogram(s[fam == f], bins=HIST_EDGES)[0]
        pos, r_rules = {}, {}
        n_f = tot.sum(1)
        for k, r in rules.items():
            pr = apply_threshold(s, r, rng).astype(bool)
            pos[k] = np.bincount(key[pr], minlength=F * nblk).reshape(F, nblk)
            p_f = pos[k].sum(1)
            dr = {families[f]: float(p_f[f] / n_f[f]) for f in range(1, F) if n_f[f] > 0}
            big = [families[f] for f in range(1, F) if n_f[f] >= 30]
            r_rules[k] = dict(benign_fpr=float(p_f[0] / max(n_f[0], 1)), dr_by_family=dr,
                              macro_dr=float(np.mean([dr[f] for f in big])) if big else None,
                              dr_all_attacks=float(p_f[1:].sum() / max(n_f[1:].sum(), 1)),
                              matched_dr={u: float(sum(p_f[families.index(f)] for f in fs if f in families) /
                                                   max(sum(n_f[families.index(f)] for f in fs if f in families), 1))
                                          for u, fs in MATCHED.get(name, {}).items()})
        yb = (fam != 0).astype(np.int64)
        pos_u = np.bincount(inv, weights=yb, minlength=len(s_u))
        neg_u = np.bincount(inv, weights=1 - yb, minlength=len(s_u))
        auroc, ap = _weighted_rank_metrics(s_u, pos_u, neg_u)
        fam_auroc = {}
        for f in range(1, F):
            if n_f[f] >= 30:
                pf = np.bincount(inv, weights=(fam == f).astype(np.float64), minlength=len(s_u))
                fam_auroc[families[f]] = _weighted_rank_metrics(s_u, pf, neg_u)[0]
        np.savez_compressed(out_dir / f"external_{name}.npz", hist=hist, edges=HIST_EDGES, tot=tot,
                            **{f"pos_{k}": v for k, v in pos.items()}, families=np.array(families))
        res[name] = dict(n_flows=int(len(s)), n_distinct=int(len(s_u)), families=families,
                         family_counts=n_f.tolist(), auroc=auroc, pr_auc=ap, auroc_by_family=fam_auroc,
                         rules=r_rules, distinct=_distinct_view(s_u, fam, inv, families, rules))
    return res


# ======================================================================================== attribution
def group_shapley(prob_attack_fn, x_explain, bg, groups):
    """Exact group-level interventional Shapley of P(attack). v(S) = mean_b f(x_S, bg_{-S})."""
    names = [g for g in groups if groups[g]]
    G, n, B = len(names), len(x_explain), len(bg)
    v = {}
    for r in range(G + 1):
        for S in combinations(range(G), r):
            cols = [c for gi in S for c in groups[names[gi]]]
            z = np.repeat(bg[None, :, :], n, 0)
            if cols:
                z[:, :, cols] = x_explain[:, None, cols]
            v[S] = prob_attack_fn(z.reshape(n * B, -1)).reshape(n, B).mean(1)
    phi = np.zeros((n, G))
    for gi in range(G):
        others = [j for j in range(G) if j != gi]
        for r in range(G):
            for S in combinations(others, r):
                wgt = factorial(r) * factorial(G - r - 1) / factorial(G)
                phi[:, gi] += wgt * (v[tuple(sorted(S + (gi,)))] - v[S])
    return phi, names


def attribution(model_logp, d, seed, n_backgrounds=3):
    feats = d["meta"]["features"]
    id_cols = set(store.ID_ENC)
    gmap = {g: [] for g in ("identifiers", "ttl", "sep", "negctl", "behavioural")}
    for j, f in enumerate(feats):
        if f in id_cols: gmap["identifiers"].append(j)
        elif f in ARTIFACT_GROUPS["ttl"]: gmap["ttl"].append(j)
        elif f in ARTIFACT_GROUPS["sep"]: gmap["sep"].append(j)
        elif f == NEGCTL_COL: gmap["negctl"].append(j)
        else: gmap["behavioural"].append(j)
    part = "inperiod" if "x_inperiod" in d else "test"          # temporal: predictor measured on in-period flows
    x, y, syn = d[f"x_{part}"], d[f"y_{part}"], d[f"synthetic_{part}"]
    rng = np.random.default_rng(1000 + seed)
    ben, att = np.where((y == 0) & ~syn)[0], np.where((y != 0) & ~syn)[0]
    idx = np.concatenate([rng.choice(ben, min(250, len(ben)), replace=False),
                          rng.choice(att, min(250, len(att)), replace=False)])
    xe, a = x[idx], y[idx] != 0
    tr_ben = np.where((d["y_train"] == 0) & ~d["synthetic_train"])[0]
    pa = lambda z: -np.expm1(model_logp(z)[:, 0])                # P(attack) = 1 - P(benign)
    shares, signed = [], []
    for _ in range(n_backgrounds):
        bg = d["x_train"][rng.choice(tr_ben, 200, replace=False)]
        phi, names = group_shapley(pa, xe, bg, gmap)
        tot = np.abs(phi[a]).sum()
        shares.append({g: float(np.abs(phi[a, i]).sum() / tot) if tot > 0 else None for i, g in enumerate(names)})
        signed.append({g: dict(attack=float(phi[a, i].mean()), benign=float(phi[~a, i].mean()))
                       for i, g in enumerate(names)})
    present = {g: [feats[j] for j in c] for g, c in gmap.items() if c}
    vals = {g: [s[g] for s in shares if s.get(g) is not None] for g in present}
    return dict(explained_part=part, value="P(attack)", background="benign-only real training flows (3 x 200)",
                groups=present, share_attack_mean={g: float(np.mean(v)) for g, v in vals.items() if v},
                share_attack_sd_backgrounds={g: float(np.std(v)) for g, v in vals.items() if v},
                per_background=shares, signed=signed, n_explained=int(len(idx)))


# ======================================================================================== run
def selected_config(family, model):
    f = SEARCH_DIR / family / f"{model}.json"
    if not f.exists():
        raise FileNotFoundError(f"no search result for {family}/{model}; run src.search first")
    s = json.load(open(f))
    return s["selected_index"], s["candidates"][s["selected_index"]]


def _save_model(M, model, tmp):
    try:
        if model in DL:
            torch.save(M.net.state_dict(), tmp / "model.pt")
        elif model == "xgboost":
            M.m.get_booster().save_model(str(tmp / "model.xgb.json"))
        elif model == "lightgbm":
            M.m.booster_.save_model(str(tmp / "model.lgb.txt"))
        elif model == "logistic_regression":
            np.savez(tmp / "model.lr.npz", W=M.m.W, b=M.m.b, present=M.present)
    except Exception as e:                       # saving is a convenience for re-evaluation, never fatal
        (tmp / "model_save_error.txt").write_text(repr(e))


def run(protocol, model, seed, cand=None, paper=False, do_external=None, do_attrib=None, tag=None, force=False,
        save_outputs=True, cfg_key=None, save_model=None):
    p = PROTOCOLS[protocol]
    fam = family_of(p)
    parent = DL[model]["parent"] if model in DL else None
    if paper:
        cfg, cfg_src = dict(candidates(model)[0]), "paper"
    elif cand is not None:
        cfg, cfg_src = dict(candidates(model, parent)[cand]), f"candidate{cand}"
    elif model in UNTUNED:
        cfg, cfg_src = {}, "none"
    elif cfg_key is not None:                # as-practised: config re-tuned on this protocol's own validation split
        i, cfg = selected_config(fam, cfg_key)
        cfg_src = f"selected{i}-{cfg_key}"
    else:                                    # components inherit their parent's selected config (pre-registered)
        sel_fam = "unsw_random" if (fam == "cic_random" and model in DL) else fam   # prereg s8: CIC DL reuse UNSW
        i, cfg = selected_config(sel_fam, parent or model)
        cfg_src = f"selected{i}" + (f"-inherited-from-{parent}" if parent else "") +             ("-from-unsw_random" if sel_fam != fam else "")
    tag = tag or ("paper" if paper else (f"c{cand}" if cand is not None else ("asp" if cfg_key else None)))
    out = RESULTS / protocol / model / (f"seed{seed}" + (f"@{tag}" if tag else ""))
    chash = config_hash(cfg)
    if not force and (out / "metrics.json").exists():
        try:
            old = json.load(open(out / "metrics.json"))
            if (old.get("train_version") == TRAIN_VERSION and old["data"].get("version") == DATA_VERSION
                    and old["data"]["protocol"] == p.to_dict() and old.get("config_hash") == chash
                    and ((out / "outputs.npz").exists() or not save_outputs)):
                return old
        except Exception:
            pass                                            # unreadable/partial -> re-run
    set_seed(seed)
    d = prepare(p, seed)
    C = len(d["meta"]["classes"])
    log_prior = np.log(np.maximum(np.bincount(d["y_train"], minlength=C) / len(d["y_train"]), 1e-12))
    rng = np.random.default_rng(10_000 + seed)
    p4_part = "inperiod" if "x_inperiod" in d else "test"
    t0 = time.time()
    info = dict(config=cfg, config_source=cfg_src)
    is_rule = model == "ttl_rule"
    M = M_p4 = None
    if is_rule:
        if "MIN_TTL" not in d["meta"]["cols"]:
            return None
        sv = d["ttl_val"]
        rp, rn = fit_thresholds(sv, d["y_val"]), fit_thresholds(-sv, d["y_val"])
        sign = 1.0 if rp["max_ba"]["val_ba"] >= rn["max_ba"]["val_ba"] else -1.0
        rules = rp if sign > 0 else rn
        info.update(direction="attack if MIN_TTL >= t" if sign > 0 else "attack if MIN_TTL <= t", rules=rules)
    elif model in DL:
        max_ep = min(PAPER_EPOCHS.get(model, MAX_EPOCHS), MAX_EPOCHS) if paper else MAX_EPOCHS
        if p.dataset == "cic2018":                   # Amendment 3: equal training budget in samples seen
            max_ep = min(max_ep, sample_budget_epochs(len(d["y_train"])))
            info["max_epochs_sample_budget"] = max_ep
        M, dinfo, M_p4 = fit_dl(model, d, cfg, seed, C, p4_part, max_epochs=max_ep)
        info.update(dinfo)
    else:
        M, tinfo = fit_tab(model, d, cfg, seed, C)
        info.update(tinfo)
    info["fit_seconds"] = time.time() - t0
    metrics, outputs = {}, {}
    parts = [k for k in ("val",) + EVAL_PARTS if f"x_{k}" in d]
    if is_rule:
        for part in parts:
            sc = sign * d[f"ttl_{part}"]
            metrics[part] = dict(bin={k: bin_metrics(d[f"y_{part}"], sc, apply_threshold(sc, r, rng))
                                      for k, r in rules.items()})
            outputs[part] = (None, sc)
    else:
        lp_val = M.logp(d["x_val"])
        tau_fit = fit_tau(lp_val, d["y_val"], log_prior)
        rules = fit_thresholds(attack_logodds(lp_val), d["y_val"])
        info.update(tau=tau_fit, rules=rules)
        for part in parts:
            lp = lp_val if part == "val" else M.logp(d[f"x_{part}"])
            syn = d[f"synthetic_{part}"]
            masks = dict(real=~syn if syn.any() else None, novel_input=d.get(f"novel_{part}"),
                         raw_unseen=None if f"rawseen_{part}" not in d else ~d[f"rawseen_{part}"])
            metrics[part], sc = evaluate(lp, d[f"y_{part}"], log_prior, tau_fit["tau"], rules, C, rng, masks)
            outputs[part] = (lp, sc)
        # ---- P4 emulation on ONE test set (random family: test; temporal: in-period); logged, never used
        lp_t, y_t = outputs[p4_part][0], d[f"y_{p4_part}"]
        tau_t = fit_tau(lp_t, y_t, log_prior)
        p4 = dict(part=p4_part, tau_on_test=tau_t,
                  rule_on_test=evaluate(lp_t, y_t, log_prior, tau_t["tau"], fit_thresholds(attack_logodds(lp_t), y_t),
                                        C, rng)[0])
        if M_p4 is not None:
            lp_b = M_p4.logp(d[f"x_{p4_part}"])
            p4["ckpt_on_test"] = evaluate(lp_b, y_t, log_prior, tau_fit["tau"], rules, C, rng)[0]
            tb = fit_tau(lp_b, y_t, log_prior)
            p4["ckpt_and_rule_on_test"] = evaluate(lp_b, y_t, log_prior, tb["tau"],
                                                   fit_thresholds(attack_logodds(lp_b), y_t), C, rng)[0]
        elif model in ("xgboost", "lightgbm"):
            nt = info["n_trees"]
            grid = sorted({max(1, int(round(nt * f))) for f in np.linspace(0.1, 1.0, 10)})
            sup = supported_classes(y_t, C)
            curve = [dict(n_iter=k, p4_mf1_sup=_mf1_sup(y_t, M.logp(d[f"x_{p4_part}"], n_iter=k).argmax(1), sup))
                     for k in grid]
            kb = max(curve, key=lambda c: c["p4_mf1_sup"])["n_iter"]
            p4.update(iteration_curve=curve, ckpt_on_test=evaluate(M.logp(d[f"x_{p4_part}"], n_iter=kb), y_t,
                                                                   log_prior, tau_fit["tau"], rules, C, rng)[0])
        metrics["p4"] = p4
    # ---- outputs to a temporary directory, then moved into place atomically (metrics.json last)
    tmp = out.parent / (out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    if do_external is None:
        do_external = (p.split == "temporal" and p.drop_ids and seed in EXTERNAL_SEEDS and model not in ("knn1",)
                       and p.n_features == 20 and tag in (None,) and not p.negctl)
    if do_external:
        t_e = time.time()
        if is_rule:
            j = d["meta"]["cols"].index("MIN_TTL")
            fn = lambda xs: sign * np.rint(np.expm1(np.abs(xs[:, j])) * np.sign(xs[:, j]))
        else:
            fn = lambda xs: attack_logodds(M.logp(apply_frozen_transform(xs, d)))
        metrics["external"] = external_transfer(fn, d, rules, rng, tmp)
        info["external_seconds"] = time.time() - t_e
    if do_attrib is None:
        do_attrib = seed in ATTRIB_SEEDS and not is_rule and model not in ("knn1", "dummy") and tag is None
    if do_attrib:
        t_a = time.time()
        try:
            metrics["attribution"] = attribution(M.logp, d, seed)
        except Exception as e:
            metrics["attribution"] = dict(error=repr(e))
        info["attribution_seconds"] = time.time() - t_a
    info["total_seconds"] = time.time() - t0
    if save_outputs:
        np.savez_compressed(tmp / "outputs.npz", **{f"{k}_row": d[f"row_{k}"] for k in outputs},
                            **{f"{k}_y": d[f"y_{k}"].astype(np.int8) for k in outputs},
                            **{f"{k}_score": v[1].astype(np.float32) for k, v in outputs.items()},
                            **{f"{k}_logp": v[0].astype(np.float16) for k, v in outputs.items() if v[0] is not None})
        if save_model is None:        # default rule unchanged; save_model=True only for tagged confirmatory re-runs
            save_model = (seed in EXTERNAL_SEEDS or seed in ATTRIB_SEEDS) and tag is None
        if M is not None and save_model:
            _save_model(M, model, tmp)
    env = dict(python=platform.python_version(), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    res = dict(train_version=TRAIN_VERSION, config_hash=chash, protocol=protocol, model=model, seed=seed, tag=tag,
               family=fam, metrics=metrics, train_info=info, data=d["meta"], env=env)
    with open(tmp / "metrics.json", "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(tmp.iterdir(), key=lambda q: q.name == "metrics.json"):   # metrics.json moved last
        os.replace(f, out / f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=PROTOCOLS)
    ap.add_argument("--model", required=True, choices=list(DL) + TAB)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cand", type=int, default=None)
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--no-external", action="store_true")
    ap.add_argument("--no-attrib", action="store_true")
    a = ap.parse_args(argv)
    r = run(a.protocol, a.model, a.seed, cand=a.cand, paper=a.paper,
            do_external=False if a.no_external else None, do_attrib=False if a.no_attrib else None)
    if r:
        t = r["metrics"].get("test", {})
        print(f"{a.protocol} {a.model} s{a.seed}: test macroF1_sup(adj)={t.get('adj', {}).get('macro_f1_supported')} "
              f"binF1(max_ba)={t.get('bin', {}).get('max_ba', {}).get('f1')} ({r['train_info']['total_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
