"""Plausibility of the os_32_64 TTL host swap (results-auditor finding 7, 2026-12-19).

The swap (src/ttl_probe.py `_swap`) maps MIN_TTL and MAX_TTL independently, so a flow whose MIN and MAX lie in
different initial-TTL families can end with MIN_TTL > MAX_TTL, which no real flow has. This counts such rows on the
February-novel test set (and in-period set) for every clean_temporal seed, by class, before and after the swap.
Descriptive only; it does not change the pre-registered test. Output: experiments/ttl_heldout/swap_validity.json
"""
from __future__ import annotations
import json, pathlib
import numpy as np
from . import store
from .ttl_probe import load_seed_data, raw_ttl, perturb, perturbations, ttl_family

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "ttl_heldout" / "swap_validity.json"
SEEDS = list(range(10))


def count(D, part, kind):
    mn, mx = raw_ttl(D, part)
    nm, nx = perturb(kind, mn, mx, {})
    y = D[f"y_{part}"]
    changed = (nm != mn) | (nx != mx)
    r = {}
    for name, sel in (("all", np.ones_like(y, bool)), ("benign", y == 0), ("attack", y != 0)):
        n = int(sel.sum())
        inv0 = int(((mn > mx) & sel).sum())
        inv1 = int(((nm > nx) & sel).sum())
        mixed = int(((ttl_family(mn) != ttl_family(mx)) & sel).sum())
        r[name] = dict(n=n, changed=int((changed & sel).sum()), min_gt_max_before=inv0, min_gt_max_after=inv1,
                       min_gt_max_after_frac=inv1 / n if n else None, mixed_family_rows=mixed)
    return r


def main():
    S = store.load("unsw")
    kind = perturbations()["os_32_64"]
    res = dict(perturbation="os_32_64", note=__doc__.strip().splitlines()[0], seeds={})
    for s in SEEDS:
        D = load_seed_data(s, S)
        res["seeds"][s] = {p: count(D, p, kind) for p in ("test", "inperiod")}
        t = res["seeds"][s]["test"]
        print(f"seed {s}: test n={t['all']['n']} MIN>MAX after swap: all {t['all']['min_gt_max_after']} "
              f"benign {t['benign']['min_gt_max_after']} attack {t['attack']['min_gt_max_after']} "
              f"(before {t['all']['min_gt_max_before']})", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
