"""Equal-budget hyper-parameter search (design v5.1; review C3).

For each family and tunable model, train all B = 12 candidates (recipes.candidates; candidate 0 = paper/default
anchor) on SEARCH_SEED (100, never a reported seed) and select the candidate with the best VALIDATION macro-F1 over
supported classes after the validation-fitted logit adjustment (ties -> lowest index). Test scores of every candidate
are recorded ONLY for the post-hoc P4(ii) emulation ("selection on test").
Writes experiments/search_v5/<family>/<model>.json.

Components policy (pre-registered): ablation components and [13]'s baselines INHERIT their parent's selected config
(a conservative choice for the claim "hybrids do not beat their components"). If any hybrid beats one of its
components on the confirmatory February-novel test, the equal-budget component search (`--components`) is run as the
pre-registered robustness check.
Usage: python -m src.search --family unsw_temporal --models xgboost lightgbm ...
"""
import argparse, json, time
import numpy as np

from .models_dl import REGISTRY as DL
from .recipes import candidates, SEARCH_SEED, UNTUNED, config_hash
from .train import run, SEARCH_DIR

FAMILY_PROTOCOL = {"unsw_random": "clean_random", "unsw_temporal": "clean_temporal", "cic_random": "cic_clean_random"}


def search_key(model, protocol=None, seed=None):
    """File key: '<model>' for the primary selection; suffixes for P4(ii) seeds and as-practised re-tuning."""
    return model + (f"__{protocol}" if protocol else "") + (f"__s{seed}" if seed is not None else "")


def search(family, model, components=False, protocol=None, seed=None):
    out = SEARCH_DIR / family / f"{search_key(model, protocol, seed)}.json"
    prot = protocol or FAMILY_PROTOCOL[family]
    sd = SEARCH_SEED if seed is None else seed
    parent = DL[model]["parent"] if model in DL else None
    if parent and not components:
        raise ValueError(f"{model} inherits {parent}'s config; use --components for the robustness search")
    cands = candidates(model, parent)
    rows = []
    for i, cfg in enumerate(cands):
        t = time.time()
        r = run(prot, model, sd, cand=i, do_external=False, do_attrib=False, save_outputs=False)
        m = r["metrics"]
        rows.append(dict(index=i, config=cfg, config_hash=config_hash(cfg),
                         val_mf1_sup_adj=m["val"]["adj"]["macro_f1_supported"],
                         val_mf1_sup_raw=m["val"]["raw"]["macro_f1_supported"],
                         p4_test_mf1_sup_adj=m["test"]["adj"]["macro_f1_supported"],     # P4(ii) emulation only
                         fit_seconds=r["train_info"]["fit_seconds"], seconds=time.time() - t,
                         epochs_run=r["train_info"].get("epochs_run"), n_trees=r["train_info"].get("n_trees")))
        print(f"  {family} {model} cand {i}: val={rows[-1]['val_mf1_sup_adj']:.4f} ({rows[-1]['seconds']:.0f}s)",
              flush=True)
    vals = np.array([r_["val_mf1_sup_adj"] for r_ in rows])
    sel = int(np.flatnonzero(vals == vals.max())[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(family=family, model=model, protocol=prot, search_seed=sd, selected_index=sel, candidates=cands,
                   rows=rows, selection="validation macro-F1 over supported classes after logit adjustment"),
              open(out, "w"), indent=1, default=str)
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=FAMILY_PROTOCOL)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--components", action="store_true")
    ap.add_argument("--protocol", default=None, help="as-practised re-tuning on this protocol's own validation")
    ap.add_argument("--seeds", nargs="+", type=int, default=[None], help="P4(ii): searches on reported seeds")
    a = ap.parse_args()
    for sd in a.seeds:
        for m in a.models:
            if m in UNTUNED:
                continue
            if (SEARCH_DIR / a.family / f"{search_key(m, a.protocol, sd)}.json").exists():
                print("done already:", a.family, search_key(m, a.protocol, sd)); continue
            print("selected", a.family, search_key(m, a.protocol, sd), "->",
                  search(a.family, m, a.components, a.protocol, sd), flush=True)


if __name__ == "__main__":
    main()
