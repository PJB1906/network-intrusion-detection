"""Evaluation protocols (design v5, docs/DESIGN_v5.md).

Random-split family (per source dataset): CLEAN_RANDOM is the reference; one-at-a-time pitfalls P1, P2, P3, P5 (+ P3b
sensitivity), ALL_LEAKY (P1+P2+P3+P5) and the remaining factorial cells. P4 (selection on test) is NOT a protocol: it is
emulated post hoc for every run from logged validation/test curves (review M1).
Temporal family (NF-UNSW-NB15-v3 only; CIC-IDS2018 attacks are scheduled per day, so a day split tests unseen attack
types, not drift): January de-duplicated -> train/val/in-period test (70/15/15); February-novel = out-of-period test
(review C1); artifact ladder L0..L3 removes pre-registered artifact groups (review C5).
Clean protocols use only real records: no synthetic samples, no subsampling; class imbalance is handled in training
(class-weight power is a tuned hyper-parameter). SMOTE appears only in P3 (the measured mistake) and P3b (sensitivity).
"""
from dataclasses import dataclass, asdict, replace
from itertools import combinations

# Shortcut groups (pre-registered 2026-12-10 from the January-only stump scan, experiments/stump_scan/pass1.json;
# DECISIONS.md amendment): "ttl" = the OS/path-determined TTL fields (a-priori testbed artifact, also passes the
# rule); "sep" = every other feature whose single-threshold rule reaches January-validation BA >= 0.95
# ("single-feature separators"; not claimed to be artifacts).
GROUPS = {
    "ttl": ["MIN_TTL", "MAX_TTL"],
    "sep": ["MIN_IP_PKT_LEN", "SERVER_TCP_FLAGS", "SHORTEST_FLOW_PKT"],
}
NEGCTL_COL = "NEGCTL_PERM_MIN_TTL"
ARTIFACT_COLS = GROUPS["ttl"]          # kept for backward compatibility of older reports


@dataclass(frozen=True)
class Protocol:
    name: str
    dataset: str = "unsw"              # source dataset (store name)
    split: str = "random"              # "random" (stratified 70/15/15 of the pool) | "temporal" (UNSW Jan -> Feb)
    dedup: bool = True                 # P1 when False: duplicates kept (dedup = first occurrence of features+label)
    fit_scope: str = "train"           # P2 when "all": scaler + feature selection fitted on the whole pool
    oversample: str = "none"           # P3 "all" (SMOTE before split) | P3b "train" (SMOTE on train only) | "none"
    drop_ids: bool = True              # P5 when False: identifiers (correctly encoded) are inputs
    drop_groups: tuple = ()            # artifact ladder: groups removed from the inputs
    n_features: int = 20               # top-k by XGBoost gain on the fit rows (review M5 sensitivity varies this)
    ladder_base: str = ""              # ladder rungs: inputs = the base protocol's per-seed selected set (FIXED) ...
    random_drop: int = 0               # ... minus drop_groups, or minus this many random behavioural features
    negctl: bool = False               # ... plus a permuted copy of MIN_TTL (attribution negative control)
    smote_target: int = 0              # P3 sensitivity: 0 = default (20k); -1 = balance to the largest attack class
    order_seed: int = 0                # feature-order sensitivity: permute the fixed L0 input order (1-D conv models)

    def to_dict(self):
        d = asdict(self)
        d["drop_groups"] = list(self.drop_groups)
        for k, default in (("smote_target", 0), ("order_seed", 0)):    # omitted at default -> existing dicts unchanged
            if d[k] == default:
                d.pop(k)
        return d

    @property
    def pitfalls(self):
        return tuple(k for k, on in (("P1", not self.dedup), ("P2", self.fit_scope == "all"),
                                     ("P3", self.oversample == "all"), ("P5", not self.drop_ids)) if on)


def _with_pitfalls(base, name, pits):
    kw = {}
    if "P1" in pits: kw["dedup"] = False
    if "P2" in pits: kw["fit_scope"] = "all"
    if "P3" in pits: kw["oversample"] = "all"
    if "P5" in pits: kw["drop_ids"] = False
    return replace(base, name=name, **kw)


def _random_family(ds, prefix):
    clean = Protocol(f"{prefix}clean_random", dataset=ds)
    out = {clean.name: clean}
    for pk, nm in (("P1", "p1_duplicates"), ("P2", "p2_prefit"), ("P3", "p3_oversample_first"),
                   ("P5", "p5_identifiers")):
        out[f"{prefix}{nm}"] = _with_pitfalls(clean, f"{prefix}{nm}", (pk,))
    out[f"{prefix}p3b_oversample_train_only"] = replace(clean, name=f"{prefix}p3b_oversample_train_only",
                                                        oversample="train")
    out[f"{prefix}all_leaky"] = _with_pitfalls(clean, f"{prefix}all_leaky", ("P1", "P2", "P3", "P5"))
    for r in (2, 3):                                   # remaining factorial cells (review M1)
        for combo in combinations(("P1", "P2", "P3", "P5"), r):
            nm = f"{prefix}fx_" + "_".join(c.lower() for c in combo)
            out[nm] = _with_pitfalls(clean, nm, combo)
    return out


PROTOCOLS = {}
PROTOCOLS.update(_random_family("unsw", ""))
PROTOCOLS.update(_random_family("cic2018", "cic_"))
_temporal = Protocol("clean_temporal", split="temporal")
PROTOCOLS.update({
    "clean_temporal": _temporal,                                                    # ladder L0
    "temporal_L1_no_ttl": replace(_temporal, name="temporal_L1_no_ttl", ladder_base="clean_temporal",
                                  drop_groups=("ttl",)),                                # L1 = L0 inputs - TTL
    "temporal_L2_no_ttl_sep": replace(_temporal, name="temporal_L2_no_ttl_sep", ladder_base="clean_temporal",
                                      drop_groups=("ttl", "sep")),                      # L2 = L1 - separators
    "temporal_ctrl_rand2": replace(_temporal, name="temporal_ctrl_rand2", ladder_base="clean_temporal",
                                   random_drop=2),                                      # size-matched control (L1)
    "temporal_ctrl_rand5": replace(_temporal, name="temporal_ctrl_rand5", ladder_base="clean_temporal",
                                   random_drop=5),                                      # size-matched control (L2)
    "clean_temporal_negctl": replace(_temporal, name="clean_temporal_negctl", ladder_base="clean_temporal",
                                     negctl=True),                                      # attribution negative ctrl
    "feb_forward": Protocol("feb_forward", split="feb_forward"),                  # 2nd temporal replicate
    "temporal_order_r1": replace(_temporal, name="temporal_order_r1", ladder_base="clean_temporal", order_seed=1),
    "temporal_order_r2": replace(_temporal, name="temporal_order_r2", ladder_base="clean_temporal", order_seed=2),
    "temporal_order_r3": replace(_temporal, name="temporal_order_r3", ladder_base="clean_temporal", order_seed=3),
    "temporal_p5": replace(_temporal, name="temporal_p5", drop_ids=False),          # leaky models under shift
    "clean_temporal_k10": replace(_temporal, name="clean_temporal_k10", n_features=10),   # M5 sensitivity
    "clean_temporal_all46": replace(_temporal, name="clean_temporal_all46", n_features=46),
})

# P3 SMOTE-amount sensitivity (fast models): 5k and balance-to-largest-attack-class (default 20k = p3_oversample_first)
PROTOCOLS["p3_smote5k"] = replace(PROTOCOLS["p3_oversample_first"], name="p3_smote5k", smote_target=5000)
PROTOCOLS["p3_smote_max"] = replace(PROTOCOLS["p3_oversample_first"], name="p3_smote_max", smote_target=-1)
