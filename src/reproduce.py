"""Reproduction-fidelity check (pre-registration s7; review M6): re-implementations on the PAPERS' OWN data and protocol,
compared with the published numbers. Clearly separate from the main study (uses the papers' oversampling).

[8] DLNID (Fu et al. 2022) on NSL-KDD: official KDDTrain+ -> KDDTest+; one-hot of protocol_type/service/flag
(122 inputs); ADASYN on the training set only; min-max scaling (fitted on training data; the paper's text is
ambiguous); our DLNID re-implementation (src/models_dl.py) with the paper's lr 5e-4; 10% of KDDTrain+ held out as
validation for early stopping (the paper selected on KDDTest+, which we do not). Published: binary accuracy 90.73%,
F1 89.65% (Table 6; F1 with Normal as the positive class).
NSL-KDD source: Zenodo mirror 10.5281/zenodo.17424143 (KDDTest+ labels binarised by the mirror; see DECISIONS.md).
Usage: python -m src.reproduce nslkdd_dlnid
Second check (UNSW-NB15 partition CSVs; see the UNSW-NB15 section at the end of this file):
       python -m src.reproduce unsw15_du2023 | unsw15_halbouni2022
"""
import json, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "reproduction"
NSL = ROOT / "data" / "raw" / "nsl_kdd"


def load_nslkdd():
    import pandas as pd
    tr = pd.read_csv(NSL / "KDDTrain+.txt", sep="\t", header=None)
    te = pd.read_csv(NSL / "KDDTest+.txt", sep="\t", header=None)
    assert len(tr) == 125973 and len(te) == 22544, (len(tr), len(te))
    y_tr = (tr[41].astype(str) != "normal").astype(int).to_numpy()
    y_te = (te[41].astype(str) != "Normal").astype(int).to_numpy()
    X_tr, X_te = tr.iloc[:, :41].copy(), te.iloc[:, :41].copy()
    cat = [1, 2, 3]
    oh_tr = pd.get_dummies(X_tr[cat].astype(str), columns=cat)
    oh_te = pd.get_dummies(X_te[cat].astype(str), columns=cat).reindex(columns=oh_tr.columns, fill_value=0)
    num = [c for c in range(41) if c not in cat]
    A_tr = np.concatenate([X_tr[num].to_numpy(np.float64), oh_tr.to_numpy(np.float64)], 1)
    A_te = np.concatenate([X_te[num].to_numpy(np.float64), oh_te.to_numpy(np.float64)], 1)
    return A_tr, y_tr, A_te, y_te


def nslkdd_dlnid_encoder(seeds=(0, 1, 2, 3, 4)):
    """Sensitivity to [8]'s UNREPORTED encoder size on its own data: (hidden, code) in {(16,12), (64,32), (96,64)};
    the configuration is chosen by mean VALIDATION accuracy (never KDDTest+); all test accuracies are reported."""
    import torch
    from imblearn.over_sampling import ADASYN
    from sklearn.model_selection import train_test_split
    from .train import fit_dl, set_seed
    A_tr, y_tr, A_te, y_te = load_nslkdd()
    res = {}
    for hid, code in ((16, 12), (64, 32), (96, 64)):
        runs = []
        for seed in seeds:
            set_seed(seed)
            itr, iva = train_test_split(np.arange(len(y_tr)), test_size=0.10, stratify=y_tr, random_state=seed)
            xa, ya = ADASYN(random_state=seed).fit_resample(A_tr[itr], y_tr[itr])
            lo, hi = xa.min(0), xa.max(0)
            sc = lambda x: ((x - lo) / np.where(hi - lo > 0, hi - lo, 1.0)).astype(np.float32)
            d = dict(x_train=sc(xa), y_train=ya.astype(np.int64), x_val=sc(A_tr[iva]),
                     y_val=y_tr[iva].astype(np.int64), x_test=sc(A_te), y_test=y_te.astype(np.int64))
            cfg = dict(lr=5e-4, batch=1024, wd=0.0, beta=0.0, enc_hidden=hid, code=code)
            M, info, _ = fit_dl("dlnid_fu2022", d, cfg, seed, 2, "test")
            runs.append(dict(seed=seed, val_acc=float((M.logp(d["x_val"]).argmax(1) == d["y_val"]).mean()),
                             test_acc=float((M.logp(d["x_test"]).argmax(1) == y_te).mean())))
            print(hid, code, runs[-1], flush=True)
            torch.cuda.empty_cache()
        res[f"{hid}-{code}"] = dict(runs=runs, val_mean=float(np.mean([r["val_acc"] for r in runs])),
                                    test_mean=float(np.mean([r["test_acc"] for r in runs])),
                                    test_sd=float(np.std([r["test_acc"] for r in runs], ddof=1)))
    sel = max(res, key=lambda k: res[k]["val_mean"])
    out = dict(selected_by_validation=sel, configs=res, published_accuracy=0.9073)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "nslkdd_dlnid_encoder.json", "w"), indent=1)
    print("selected (validation):", sel, {k: (round(v["val_mean"], 4), round(v["test_mean"], 4)) for k, v in res.items()})
    return out


def nslkdd_dlnid(seeds=(0, 1, 2, 3, 4)):
    import torch
    from imblearn.over_sampling import ADASYN
    from sklearn.model_selection import train_test_split
    from .train import fit_dl, set_seed
    A_tr, y_tr, A_te, y_te = load_nslkdd()
    rows = []
    for seed in seeds:
        set_seed(seed)
        itr, iva = train_test_split(np.arange(len(y_tr)), test_size=0.10, stratify=y_tr, random_state=seed)
        xa, ya = ADASYN(random_state=seed).fit_resample(A_tr[itr], y_tr[itr])          # training split only
        lo, hi = xa.min(0), xa.max(0)
        sc = lambda x: ((x - lo) / np.where(hi - lo > 0, hi - lo, 1.0)).astype(np.float32)
        d = dict(x_train=sc(xa), y_train=ya.astype(np.int64), x_val=sc(A_tr[iva]), y_val=y_tr[iva].astype(np.int64),
                 x_test=sc(A_te), y_test=y_te.astype(np.int64))
        cfg = dict(lr=5e-4, batch=1024, wd=0.0, beta=0.0)          # ADASYN already balances -> unweighted loss
        t0 = time.time()
        M, info, M_test = fit_dl("dlnid_fu2022", d, cfg, seed, 2, "test")
        pred = M.logp(d["x_test"]).argmax(1)
        acc = float((pred == y_te).mean())
        # emulation of the paper's own protocol (Algorithm 1): KDDTest+ used inside training, and each set
        # normalised with its own min/max. Reported ONLY to explain the gap to the published number.
        lo_t, hi_t = A_te.min(0), A_te.max(0)
        x_te_own = ((A_te - lo_t) / np.where(hi_t - lo_t > 0, hi_t - lo_t, 1.0)).astype(np.float32)
        emul = dict(
            ckpt_on_test=float((M_test.logp(d["x_test"]).argmax(1) == y_te).mean()),
            own_test_norm=float((M.logp(x_te_own).argmax(1) == y_te).mean()),
            ckpt_on_test_and_own_norm=float((M_test.logp(x_te_own).argmax(1) == y_te).mean()),
            best_test_epoch=info["p4_best_epoch"])
        tp, fp = int(((pred == 1) & (y_te == 1)).sum()), int(((pred == 1) & (y_te == 0)).sum())
        fn, tn = int(((pred == 0) & (y_te == 1)).sum()), int(((pred == 0) & (y_te == 0)).sum())
        f1_attack = 2 * tp / max(2 * tp + fp + fn, 1)
        f1_normal = 2 * tn / max(2 * tn + fn + fp, 1)
        rows.append(dict(seed=seed, accuracy=acc, f1_attack_pos=f1_attack, f1_normal_pos=f1_normal,
                         dr=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), epochs=info["epochs_run"],
                         best_epoch=info["best_epoch"], seconds=round(time.time() - t0), paper_protocol_emulation=emul))
        print(rows[-1], flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(OUT / "nslkdd_dlnid_partial.json", "w"), indent=1)      # never lose finished seeds
        torch.cuda.empty_cache()
    acc = np.array([r["accuracy"] for r in rows])
    res = dict(paper="[8] Fu et al. 2022 DLNID", data="NSL-KDD KDDTrain+ -> KDDTest+ (Zenodo mirror)",
               published=dict(accuracy=0.9073, f1_normal_pos=0.8965), runs=rows,
               accuracy_mean=float(acc.mean()), accuracy_sd=float(acc.std(ddof=1)) if len(acc) > 1 else None,
               gap_to_published_pp=float(100 * (acc.mean() - 0.9073)),
               emulation_mean={k: float(np.mean([r["paper_protocol_emulation"][k] for r in rows]))
                               for k in ("ckpt_on_test", "own_test_norm", "ckpt_on_test_and_own_norm")},
               protocol_notes=("ADASYN on training split only; min-max fitted on training data; 10 percent "
                               f"validation held out of KDDTrain+ (paper selected on KDDTest+); n_inputs={A_tr.shape[1]}"))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "nslkdd_dlnid.json", "w"), indent=1)
    print(f"DLNID on NSL-KDD: accuracy {acc.mean():.4f} +/- {res['accuracy_sd']:.4f} (published 0.9073; gap "
          f"{res['gap_to_published_pp']:+.2f} pp); paper-protocol emulation: {res['emulation_mean']}")
    return res


# ===================================================================================================================
# Second reproduction-fidelity check (M6): UNSW-NB15 training/testing partition CSVs.
#   [5] Du et al. 2023 (NIDS-CNNLSTM)        -> python -m src.reproduce unsw15_du2023
#   [3] Halbouni et al. 2022 (CNN-LSTM)       -> python -m src.reproduce unsw15_halbouni2022
#   [4] Ben Said et al. 2023 is NOT run: its UNSW protocol cannot be followed (evidence in UNSW15_SKIPPED).
# Every arm except the labelled emulations fits encoder/scaler on the TRAINING split only; validation is carved from
# the training part; the test part is never used for any decision (it is logged per epoch only to emulate the papers'
# test-as-validation step). Neither paper used oversampling, so none is applied. Outputs:
#   experiments/reproduction/unsw15_<paper>.json (written atomically at the end),
#   experiments/reproduction/unsw15_<paper>_partial.json (atomic, after every finished run; used to resume),
#   experiments/reproduction/unsw15_<paper>_runs/<arm>__<task>__seed<k>.npz (test-row predictions per run).
# ===================================================================================================================
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")          # same value as src/train.py (deterministic cuBLAS)

UNSW = ROOT / "data" / "raw" / "unsw_nb15"
UNSW_FILES = (("train", "UNSW_NB15_training-set.csv", 175341,
               "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"),
              ("test", "UNSW_NB15_testing-set.csv", 82332,
               "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"))       # SHA-256 as in DECISIONS.md
UNSW_CLASSES = ("Normal", "Fuzzers", "Analysis", "Backdoor", "DoS", "Exploits", "Generic", "Reconnaissance",
                "Shellcode", "Worms")                                  # [5] Table 1 order (p. 24812); 0 = Normal
UNSW_CAT = ("proto", "service", "state")
UNSW_REPRO_VERSION = 2                # 2: collapsed accuracy key renamed (run records of v1 are not resumed)
UNSW_AMP = False                     # fp32 training/inference (Keras default); bf16 is NOT used for raw z-scored inputs

# Confusion matrices transcribed from the PDFs (rows = true, columns = predicted); derived metrics are computed in code.
_CM_DU_MULTI = [  # [5] Fig. 13(c), p. 24818, classes in Table 1 order
    [8787, 0, 4, 425, 11, 11, 0, 65, 3, 0], [3, 16, 0, 46, 1, 2, 0, 150, 2, 0], [45, 0, 13, 39, 0, 0, 0, 163, 1, 0],
    [840, 0, 0, 1380, 3, 13, 2, 225, 2, 0], [13, 0, 0, 6, 71, 3, 1, 27, 5, 0], [3, 1, 0, 7, 4, 1082, 0, 276, 10, 0],
    [8, 1, 0, 4, 2, 1, 5710, 123, 4, 0], [106, 9, 1, 114, 19, 98, 19, 4137, 30, 0],
    [22, 7, 2, 66, 17, 6, 3, 1407, 76, 0], [0, 0, 0, 0, 2, 0, 0, 13, 0, 0]]
_CM_DU_BIN = [[8663, 643], [922, 15540]]          # [5] Fig. 10(c), p. 24817 ([Normal, Abnormal])
_CM_HAL_MULTI = [  # [3] Fig. 16, p. 99847 ("5 epoch and K=8"); class names not printed on the axes
    [69017, 3866, 161, 0, 21, 674, 117, 234, 112, 0], [5889, 10787, 4, 0, 128, 2171, 131, 212, 90, 0],
    [249, 84, 170, 0, 93, 1514, 0, 0, 0, 0], [13, 106, 0, 122, 134, 1446, 4, 22, 19, 0],
    [136, 187, 10, 8, 1507, 11001, 42, 80, 105, 0], [746, 534, 18, 15, 1120, 32422, 158, 432, 153, 5],
    [34, 46, 1, 7, 128, 726, 46121, 13, 27, 1], [102, 35, 0, 3, 183, 2455, 6, 8584, 18, 0],
    [89, 105, 0, 0, 16, 177, 12, 108, 722, 0], [8, 7, 0, 0, 1, 114, 1, 1, 0, 19]]

# Arm specifications. split: pooled = both CSVs pooled, random re-split (paper); official = training CSV -> testing CSV.
# fit: rows the integer encoder + StandardScaler are fitted on ("train" = training split only; "all" = every pooled row,
# i.e. before the split). dedup: drop rows duplicating another row on all columns except id BEFORE the split.
# val_k: validation = first fold of StratifiedKFold(val_k) of the training part; None = stratified 10 % hold-out.
_ARM_DOC = {
    "primary": "Documented protocol with test-free selection: pooled CSVs, random re-split, encoder/scaler fitted on "
               "the training split only, validation carved from the training part, checkpoint = best VALIDATION "
               "accuracy within the paper's epoch budget.",
    "emul_preproc_before_split": "EMULATION of a documented leaky step: integer encoder + StandardScaler fitted on "
                                 "ALL pooled rows (test part included) before the split; everything else as primary "
                                 "(same seed -> same split).",
    "sens_dedup_as_stated": "SENSITIVITY, not an emulation: the papers say duplicates were removed, but their test-set "
                            "sizes show none were; here rows duplicating another row (all columns except id) are "
                            "dropped before the random re-split.",
    "official_partition": "REFERENCE: training CSV -> testing CSV (official partition), same preprocessing fitted on "
                          "the training split only, validation carved from the training CSV.",
    "kfold": "EMULATION input for [3]'s K chosen on the test set: as primary but validation = 1/K of the training part "
             "(K in {2, 4, 6, 10}; K = 8 is the primary run). Best-of-K on TEST accuracy is computed in the summary.",
}


def _arm_spec(arm, cfg):
    if arm == "primary":
        return dict(split="pooled", fit="train", dedup=False, val_k=cfg["val_k"])
    if arm == "emul_preproc_before_split":
        return dict(split="pooled", fit="all", dedup=False, val_k=cfg["val_k"])
    if arm == "sens_dedup_as_stated":
        return dict(split="pooled", fit="train", dedup=True, val_k=cfg["val_k"])
    if arm == "official_partition":
        return dict(split="official", fit="train", dedup=False, val_k=cfg["val_k"])
    if arm.startswith("kfold_k"):
        return dict(split="pooled", fit="train", dedup=False, val_k=int(arm[len("kfold_k"):]))
    raise KeyError(arm)


UNSW15_PAPERS = {
    "du2023": dict(
        ref="[5]", model="cnn_lstm_du2023", tasks=("multi", "binary"),
        citation="Du, Yang, Hu, Jiang. NIDS-CNNLSTM: Network Intrusion Detection Classification Model Based on Deep "
                 "Learning. IEEE Access 11 (2023) 24808-24821. doi:10.1109/ACCESS.2023.3254915",
        cfg=dict(test_size=0.10, val_k=None, epochs=50, batch=1024, lr=1e-3),
        arms=("primary", "emul_preproc_before_split", "sens_dedup_as_stated", "official_partition"),
        protocol_record=dict(
            files="Not named in the paper. Inferred from the confusion matrices: both Fig. 10(c) (p. 24817) and Fig. "
                  "13(c) (p. 24818) total 25,768 = ceil(0.1 x 257,673), i.e. 10 % of UNSW_NB15_training-set.csv + "
                  "UNSW_NB15_testing-set.csv pooled; row totals of the classes whose labels are unambiguous (Normal, "
                  "Analysis, Generic, Worms) match 10 % of the pooled class totals (computed in published_cm_check).",
            cleaning="'all null and duplicate values are cleaned' (p. 24812, III-B-1). ceil(0.1 n) = 25,768 implies "
                     "257,671 <= n <= 257,680, i.e. at most 2 of the 257,673 rows were removed. A whole-row "
                     "drop_duplicates (id included) removes 0 rows from these files; ignoring id it would remove "
                     "94,928 (see data.duplicates).",
            identifier="Whether the 'id' column is an input is not stated; it is dropped here (42 inputs).",
            encoding="Label column integer-coded and one-hot encoded (p. 24812, III-B-2). Symbolic features are not "
                     "described; Table 2 (p. 24813) feeds 41 inputs for KDD Cup99 (41 features incl. 3 symbolic), "
                     "which implies integer codes rather than one-hot. Applied here to proto/service/state "
                     "(sorted-category codes = sklearn LabelEncoder order; categories unseen in the fitting rows get "
                     "code n_categories).",
            scaling="sklearn StandardScaler (p. 24812-24813, III-B-3), described as normalising the 'datasets' in "
                    "preprocessing before any split is mentioned (the split appears only in IV-C, p. 24816; Fig. 4, "
                    "p. 24811 shows Datasets -> Data Preprocessing -> model). Fitting before the split is therefore "
                    "IMPLIED, not stated.",
            feature_selection="None (the 'feature selection' of p. 24813 refers to the CNN's learned features).",
            oversampling="None. Imbalance handling is named as future work (p. 24820).",
            split="Training / validation / test with ratios not reported (p. 24816, IV-C); random ('different final "
                  "results due to the randomness of the training set and test set selection', p. 24819). 10 % test "
                  "inferred from the confusion-matrix totals; class totals are not exactly proportional (e.g. Normal "
                  "9,306 vs 9,300 expected) -> NOT stratified.",
            validation="Text: validation set used to 'optimize and adjust the parameters' (p. 24816). Evidence that "
                       "the TEST set served as validation: Fig. 8 (p. 24815) labels the validation loss curve 'test'; "
                       "the reported 'verification accuracy' equals the reported test accuracy (UNSW binary 0.94, "
                       "p. 24816; multi-class 0.829, p. 24817-24818), while the multi-class confusion matrix gives "
                       "0.8255 (best test epoch reported; confusion matrix from the final model).",
            task="Binary (Normal / Abnormal) and 10-class (Table 1, p. 24812: Normal, Fuzzers, Analysis, Backdoors, "
                 "DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms).",
            model="Table 2 (p. 24813): Conv1D(64,3) - Conv1D(128,3) - MaxPool1D(2) - Dropout - LSTM(128, sequences) "
                  "- LSTM(256) - Dense(64) - Dense(n_classes) softmax; categorical cross-entropy (Eq. 4, p. 24810). "
                  "Text also says 'activation function is set to sigmoid' (p. 24816). Re-implementation: "
                  "src/models_dl.py cnn_lstm_du2023 (see deviation).",
            training="Batch 1024, learning rate 0.001, Adam, 50 epochs (p. 24813; lr and epochs repeated p. 24816). "
                     "TensorFlow 2.2.0, CPU laptop (Table 3, p. 24815). No learning-rate schedule or early stopping "
                     "reported -> constant learning rate, full 50 epochs here.",
            metric_definitions="Eq. 11-15 (p. 24815-24816) with garbled TP/FN wording (p. 24815). The reported "
                               "values are reproduced from the paper's own confusion matrices by: PR = macro "
                               "precision, DR = macro recall, F1 = macro F1 (unweighted over all classes, 0 for a "
                               "class never predicted), and binary 'FPR' (Eq. 15) = FP/(TP+FP) with attack as "
                               "positive (= attack false-discovery rate). The multi-class 'FPR' 0.0014 could not be "
                               "reproduced from Fig. 13(c) and is not used as a target.",
            label_mismatch="Fig. 13(c) row totals do not match their axis labels for 6 classes (e.g. the row "
                           "labelled Fuzzers has 220 rows, 10 % of Backdoor; see published_cm_check); per-class "
                           "comparisons with the paper are therefore unreliable, macro metrics are unaffected."),
        published=dict(
            multi=dict(accuracy=0.829, macro_precision=0.631, macro_recall=0.49, macro_f1=0.495),
            binary=dict(accuracy=0.94, macro_precision=0.93, macro_recall=0.935, macro_f1=0.935, fdr_attack=0.0397)),
        published_other=dict(
            multi=dict(fpr_reported=0.0014, verification_accuracy=0.829),
            binary=dict(accuracy_table5=0.9443, dr_table5=0.935, fpr_table5=0.0397, verification_accuracy=0.94)),
        published_source=dict(
            multi="Text p. 24818 (ACC 0.829, PR 0.631, DR 0.49, F1 0.495, FPR 0.0014); verification accuracy 0.829 "
                  "p. 24817; confusion matrix Fig. 13(c) p. 24818.",
            binary="Text p. 24816 (ACC 0.94, PR 0.93, DR 0.935, F1 0.935, FPR 0.0397); confusion matrix Fig. 10(c) "
                   "p. 24817; Table 5 p. 24819 (ACC 0.9443, DR 0.935, FPR 0.0397)."),
        published_cm=dict(multi=_CM_DU_MULTI, binary=_CM_DU_BIN), cm_fraction=0.10),
    "halbouni2022": dict(
        ref="[3]", model="cnn_lstm_blocks_halbouni2022", tasks=("binary", "multi"),
        citation="Halbouni, Gunawan, Habaebi, Halbouni, Kartiwi, Ahmad. CNN-LSTM: Hybrid Deep Neural Network for "
                 "Network Intrusion Detection System. IEEE Access 10 (2022) 99837-99849. "
                 "doi:10.1109/ACCESS.2022.3206425",
        cfg=dict(test_size=0.20, val_k=8, epochs=5, batch=32, lr=1e-3),
        arms=("primary", "emul_preproc_before_split", "kfold_k2", "kfold_k4", "kfold_k6", "kfold_k10",
              "sens_dedup_as_stated", "official_partition"),
        protocol_record=dict(
            files="Not named. 'all 42 features from this dataset' (p. 99842; Table 7) = the 42 features of the "
                  "partition CSVs. The Fig. 16 confusion matrix (p. 99847) totals 206,139 = ceil(0.8 x 257,673) and "
                  "its row totals match 80 % of the POOLED partition class totals (Normal 74,202, Generic 47,104, "
                  "Exploits 35,603; see published_cm_check). This contradicts the inference in literature/notes/[3].md "
                  "that the 2.54M-record UNSW-NB15_1..4 CSVs were used (Normal would then be ~87 % of rows, not 36 %).",
            cleaning="'cleaned of any null and duplicate values' (p. 99839, III-B-1). The Fig. 16 total implies no "
                     "row was removed (a whole-row drop with id removes 0; ignoring id would remove 94,928).",
            identifier="'id' not mentioned; 42 features = all columns except id and the two labels.",
            encoding="Label column one-hot encoded (p. 99839, III-B-2). Symbolic features not described; 42 inputs "
                     "imply integer codes for proto/service/state (one-hot would give ~194 columns).",
            scaling="sklearn StandardScaler (p. 99839, III-B-3) fitted BEFORE the split: Fig. 1 (p. 99839) orders "
                    "Data Encoding -> Data Normalization -> Feature Selection -> Data Splitting.",
            feature_selection="SelectKBest (score function not named, p. 99839, III-B-4), before the split (Fig. 1). "
                              "For UNSW-NB15 k = 42 = all features (p. 99842; Table 7), so the selection is a no-op "
                              "and its leak cannot act on UNSW-NB15 (no emulation arm).",
            oversampling="None. Imbalance named as future work (p. 99848).",
            split="80 % training / 20 % testing (p. 99839, III-B-5), random; stratification of this split not "
                  "stated -> not stratified. Training part split into training/validation by Stratified K-Fold "
                  "(p. 99839), 'the size of both sets was determined based on the factor K'; headline K = 8 "
                  "(Table 16, p. 99845; Fig. 16 / Table 18, p. 99847) -> validation = 1/8 of the training part "
                  "(first stratified fold). K itself was chosen after inspecting test results ('Based on the "
                  "previous values, we decided to continue testing with K = 8', p. 99845).",
            model="Fig. 2 (p. 99840) and III-C (p. 99839): 3 x [Conv (16/32/64 filters; 1x1/3x3/5x5) -> MaxPool(2x2) "
                  "+ BatchNorm -> LSTM (16/32/64) -> Dropout 0.2 (p. 99841)] -> fully connected softmax; 3 layers, "
                  "dropout 0.2, 1 FC selected for UNSW-NB15 (Tables 11-12, p. 99843). Re-implementation: "
                  "src/models_dl.py cnn_lstm_blocks_halbouni2022 (see deviation).",
            training="Adam (p. 99842); 5 epochs for the headline ('5 epoch and K=8', Fig. 16 caption and text, "
                     "p. 99847; p. 99848). Learning rate, batch size and loss NOT reported; Keras/TensorFlow used "
                     "(p. 99841) -> Keras defaults: Adam lr 0.001, batch_size 32; categorical cross-entropy implied "
                     "by one-hot labels + softmax.",
            metric_definitions="Eq. 5-8 (p. 99841): ACC; DR = TP/(TP+FN); FAR = FP/(FP+TN); Pr = TP/(TP+FP); the "
                               "TP/FP/TN/FN wording is garbled (p. 99841) but FAR is 'the ratio of normal traffic "
                               "misclassifications' -> attack = positive. Binary F1 94.77 (K = 8) lies outside "
                               "[Pr 94.69, DR 94.53] and is arithmetically impossible; it is kept as a target only "
                               "for completeness. Multi-class PR/DR/F1/FAR averaging is not stated (macro assumed; "
                               "flagged); multi-class accuracy is the only unambiguous multi-class target.",
            model_selection_on_test="Feature count (Tables 6-8), structure (Tables 9-14), K (Tables 15-17) and "
                                    "epochs (Figs 11-14) were all chosen on test metrics; the Discussion reports "
                                    "best-of-K values (binary 93.95 at K = 6, multi-class 82.20 at K = 4, p. 99848)."),
        published=dict(
            binary=dict(accuracy=0.9378, precision_attack=0.9469, dr=0.9453, f1_attack=0.9477, far=0.060),
            multi=dict(accuracy=0.8183, macro_precision=0.8159, macro_recall=0.8241, macro_f1=0.8087)),
        published_other=dict(
            binary=dict(best_of_k_accuracy=0.9395, best_of_k=6, f1_note="F1 outside [P, DR]: impossible"),
            multi=dict(best_of_k_accuracy=0.8220, best_of_k=4, far_reported=0.023,
                       averaging_note="PR/DR/F1 averaging not stated; macro assumed")),
        published_source=dict(
            binary="Table 16 (p. 99845), K = 8: ACC 93.78, PR 94.69, DR 94.53, F1 94.77, FAR 6.0; Table 18 "
                   "(p. 99847): ACC 93.78, FAR 6.0, DR 94.53. Best-of-K 93.95 (K = 6), p. 99848.",
            multi="Table 16 (p. 99845), K = 8: ACC 81.83, PR 81.59, DR 82.41, F1 80.87, FAR 2.3; best-of-K 82.20 "
                  "(K = 4), p. 99848; confusion matrix Fig. 16 (p. 99847)."),
        published_cm=dict(multi=_CM_HAL_MULTI), cm_fraction=0.80),
}

UNSW15_SKIPPED = {
    "bensaid2023": dict(
        ref="[4]", model="cnn_bilstm_bensaid2023",
        citation="Ben Said, Sabir, Askerzade. CNN-BiLSTM: A Hybrid Deep Learning Approach for Network Intrusion "
                 "Detection System in Software-Defined Networking With Hybrid Feature Selection. IEEE Access 11 (2023) "
                 "138732-138747. doi:10.1109/ACCESS.2023.3340142",
        data_available="Yes: the paper describes exactly these partition files (82,337 test / 175,343 train records, "
                       "42 characteristics; p. 138737). Timestamp / ports / Dst IP are InSDN inputs (Table 2, "
                       "p. 138739; Fig. 4, p. 138738), not UNSW-NB15 ones.",
        reasons=[
            "Class set of the target unknown: Table 8 (p. 138745) and Fig. 11 (p. 138744) report 9 classes (Backdoor, "
            "Analysis, Fuzzers, Shellcode, Reconnaissance, Exploits, DoS, Worms, Normal); Generic, 22.8 % of the pooled "
            "rows, is absent and its removal is never stated, while p. 138737 describes all categories.",
            "Evaluation protocol contradictory: 70/30 split of 'each of the three datasets' (p. 138736) vs 'k-fold "
            "cross-validation with 2-fold and 20 epochs for each fold' (p. 138741); which one produced Table 8 is not "
            "stated (for NSL-KDD a third protocol, the official KDDTrain/KDDTest, is claimed on p. 138737).",
            "Reported numbers are internally impossible, so no metric definition can be matched: several per-class F1 "
            "values lie below both P and R (e.g. Backdoor P 49, R 49.29, F1 44.35; Table 8); the binary UNSW row "
            "(Table 5: Acc 93.51, P 72.3, R 80.63) would require an attack prevalence of about 13 %, whereas attacks "
            "are 64 % of the pooled files (50 % after the stated oversampling).",
            "Unreported: the 10 RF-RFE features selected for UNSW-NB15, the RF/RFE settings, the input reshape (10 "
            "features vs '100 feature vectors ... 10 x 10 matrix', p. 138738), the BiLSTM size (70 / 122 / '10 "
            "neurons', p. 138740 and Table 4) and the output (sigmoid with categorical cross-entropy, p. 138740)."]),
}


# ------------------------------------------------------------------------------------------------------- helpers
def _jsonable(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _atomic_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jsonable)
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def _repro_env():
    import platform
    import pandas, scipy, sklearn, torch
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pandas.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, torch=torch.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), amp_bf16=UNSW_AMP,
                git="not a git repository", timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"))


def load_unsw15(verify=True):
    """Both UNSW-NB15 partition CSVs, read as data with pandas and pooled (training file first). Returns the 42 input
    columns (proto/service/state as strings), 10-class labels in UNSW_CLASSES order, binary labels, the file of origin,
    and row hashes used for duplicate / cross-split-copy accounting."""
    import hashlib
    import pandas as pd
    frames, sha = [], {}
    for part, fn, n_rows, digest in UNSW_FILES:
        path = UNSW / fn
        if verify:
            sha[fn] = hashlib.sha256(path.read_bytes()).hexdigest()
            assert sha[fn] == digest, (fn, sha[fn])
        df = pd.read_csv(path)
        assert df.shape == (n_rows, 45), (fn, df.shape)
        df["_file"] = part
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    feats = [c for c in df.columns if c not in ("id", "attack_cat", "label", "_file")]
    assert len(feats) == 42 and all(c in feats for c in UNSW_CAT)
    cat = df["attack_cat"].astype(str).str.strip()
    y_multi = cat.map({c: i for i, c in enumerate(UNSW_CLASSES)})
    assert y_multi.notna().all(), sorted(set(cat) - set(UNSW_CLASSES))
    y_multi = y_multi.to_numpy(np.int64)
    y_bin = df["label"].to_numpy(np.int64)
    assert ((y_multi != 0) == (y_bin == 1)).all()
    X = df[feats].copy()
    for c in UNSW_CAT:
        X[c] = X[c].astype(str)
    hx = pd.util.hash_pandas_object(X, index=False).to_numpy()
    hxy = pd.util.hash_pandas_object(pd.concat([X, cat.rename("attack_cat"), df["label"]], axis=1),
                                     index=False).to_numpy()
    keep_dedup = ~pd.Series(hxy).duplicated().to_numpy()          # first occurrence of (features, attack_cat, label)
    return dict(X=X, feats=feats, y_multi=y_multi, y_bin=y_bin, is_test_file=(df["_file"] == "test").to_numpy(),
                hash_x=hx, hash_xy=hxy, keep_dedup=keep_dedup, sha256=sha,
                n_full_row_duplicates_incl_id=int(df.drop(columns="_file").duplicated().sum()))


def _unsw15_subsample(D, n, seed):
    """SMOKE ONLY: a uniform random subset of n rows (same fraction from each file)."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(D["y_multi"]), size=min(n, len(D["y_multi"])), replace=False))
    out = {k: (v.iloc[rows].reset_index(drop=True) if k == "X" else v[rows])
           for k, v in D.items() if k in ("X", "y_multi", "y_bin", "is_test_file", "hash_x", "hash_xy")}
    import pandas as pd
    out["keep_dedup"] = ~pd.Series(out["hash_xy"]).duplicated().to_numpy()
    out.update(feats=D["feats"], sha256=D["sha256"], n_full_row_duplicates_incl_id=None, subsample_rows=len(rows))
    return out


def _unsw15_encode(X, fit_rows):
    """Integer codes for proto/service/state from the sorted categories of the FITTING rows (sklearn LabelEncoder
    order); categories unseen there get code n_categories. Numeric columns unchanged. Returns float64 for ALL rows."""
    A = np.empty((len(X), X.shape[1]), np.float64)
    for j, c in enumerate(X.columns):
        if c in UNSW_CAT:
            v = X[c].to_numpy(dtype=str)
            cats = np.unique(v[fit_rows])
            pos = np.searchsorted(cats, v)
            hit = (pos < len(cats)) & (cats[np.minimum(pos, len(cats) - 1)] == v)
            A[:, j] = np.where(hit, pos, len(cats))
        else:
            A[:, j] = X[c].to_numpy(np.float64)
    return A


def _unsw15_split(D, spec, cfg, seed):
    """Returns (pool, train, val, test) row indices. The test split is NOT stratified (papers' class totals are not
    proportional); the validation carve-out is stratified by the 10-class label so both tasks share identical rows."""
    from sklearn.model_selection import StratifiedKFold, train_test_split
    y = D["y_multi"]
    if spec["split"] == "official":
        pool = np.arange(len(y))
        trall, te = np.where(~D["is_test_file"])[0], np.where(D["is_test_file"])[0]
    else:
        pool = np.where(D["keep_dedup"])[0] if spec["dedup"] else np.arange(len(y))
        trall, te = train_test_split(pool, test_size=cfg["test_size"], random_state=seed, shuffle=True)
        trall, te = np.sort(trall), np.sort(te)
    if spec["val_k"]:
        a, b = next(StratifiedKFold(n_splits=spec["val_k"], shuffle=True, random_state=seed).split(trall, y[trall]))
        tr, va = trall[a], trall[b]
    else:
        tr, va = train_test_split(trall, test_size=0.10, random_state=seed, stratify=y[trall])
    return pool, np.sort(tr), np.sort(va), te


def _repro_logits(net, x, bs=8192):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=UNSW_AMP):
                out.append(net(x[i:i + bs]).float())
    return torch.cat(out)


def _repro_train(model, x_tr, y_tr, x_va, y_va, x_te, y_te, n_classes, lr, batch, epochs, seed):
    """Paper-style training: Adam at a constant learning rate, unweighted cross-entropy, a fixed epoch budget (no
    scheduler, no truncation). Keeps three checkpoints: best VALIDATION accuracy (test-free selection), the final
    epoch (no selection), and best TEST accuracy (emulation of test-as-validation only; never used for a decision)."""
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score
    from .train import set_seed
    from .models_dl import build
    set_seed(seed)
    dev = "cuda"
    net = build(model, x_tr.shape[1], n_classes, {}).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    xt, yt = torch.from_numpy(x_tr).to(dev), torch.from_numpy(y_tr).to(dev)
    xv, xs = torch.from_numpy(x_va).to(dev), torch.from_numpy(x_te).to(dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    labels = list(range(n_classes))
    snap = lambda: {k: v.detach().clone() for k, v in net.state_dict().items()}
    hist, best, states, t_train, t_eval = [], {"val": -1.0, "test": -1.0}, {}, 0.0, 0.0
    for ep in range(epochs):
        torch.cuda.synchronize(); t0 = time.time()
        net.train()
        perm = torch.randperm(len(yt), generator=g, device=dev)
        tot = torch.zeros((), device=dev)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=UNSW_AMP):
                z = net(xt[b])
            loss = F.cross_entropy(z.float(), yt[b])
            if hasattr(net, "penalty"):
                loss = loss + net.penalty()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += loss.detach() * len(b)
        torch.cuda.synchronize(); t1 = time.time(); t_train += t1 - t0
        pv = _repro_logits(net, xv).argmax(1).cpu().numpy()
        ps = _repro_logits(net, xs).argmax(1).cpu().numpy()
        rec = dict(epoch=ep + 1, train_loss=float(tot) / len(yt), val_accuracy=float((pv == y_va).mean()),
                   val_macro_f1=float(f1_score(y_va, pv, labels=labels, average="macro", zero_division=0)),
                   test_accuracy=float((ps == y_te).mean()),
                   test_macro_f1=float(f1_score(y_te, ps, labels=labels, average="macro", zero_division=0)))
        hist.append(rec)
        for part in ("val", "test"):
            if rec[f"{part}_accuracy"] > best[part]:                  # ties -> earliest epoch
                best[part], states[part] = rec[f"{part}_accuracy"], (ep + 1, snap())
        t_eval += time.time() - t1
    states["final"] = (epochs, snap())
    n_params = int(sum(p.numel() for p in net.parameters()))
    del xt, yt, xv
    return net, xs, states, hist, dict(train_seconds=t_train, per_epoch_eval_seconds=t_eval, n_params=n_params)


def _repro_metrics(y, pred, prob, class_names):
    """Paper-comparable metrics. Macro averages are unweighted over ALL classes of the task (0 for a class never
    predicted), which is how [5]'s PR/DR/F1 are reproduced from its own confusion matrices. Attack = class != 0."""
    from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix, matthews_corrcoef,
                                 roc_auc_score, average_precision_score, f1_score)
    y, pred = np.asarray(y), np.asarray(pred)
    C = len(class_names)
    labels = list(range(C))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    yb, pb = y != 0, pred != 0
    tp, fp = int((pb & yb).sum()), int((pb & ~yb).sum())
    fn, tn = int((~pb & yb).sum()), int((~pb & ~yb).sum())
    score = 1.0 - prob[:, 0]                                       # P(attack) = 1 - P(Normal)
    both = yb.any() and (~yb).any()
    return dict(
        n=int(len(y)), accuracy=float((y == pred).mean()), macro_precision=float(p.mean()),
        macro_recall=float(r.mean()), macro_f1=float(f.mean()),
        weighted_f1=float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        mcc=float(matthews_corrcoef(y, pred)),
        per_class={n: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(s[i]))
                   for i, n in enumerate(class_names)},
        confusion_matrix=confusion_matrix(y, pred, labels=labels).tolist(),
        attack_vs_normal=dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy_attack_vs_normal=(tp + tn) / max(len(y), 1),
                              dr=tp / max(tp + fn, 1), far=fp / max(fp + tn, 1),
                              precision_attack=tp / max(tp + fp, 1), f1_attack=2 * tp / max(2 * tp + fp + fn, 1),
                              f1_normal=2 * tn / max(2 * tn + fn + fp, 1), fdr_attack=fp / max(tp + fp, 1)),
        roc_auc_attack=float(roc_auc_score(yb, score)) if both else None,
        pr_auc_attack=float(average_precision_score(yb, score)) if both else None)


_FLAT_KEYS = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1", "mcc", "roc_auc_attack",
              "pr_auc_attack", "dr", "far", "precision_attack", "f1_attack", "f1_normal", "fdr_attack",
              "accuracy_attack_vs_normal")


def _flat(m):
    out = {k: m[k] for k in _FLAT_KEYS if k in m}
    for k, v in m["attack_vs_normal"].items():
        if k in _FLAT_KEYS:
            assert k not in out, k                                  # never let the collapsed view overwrite a key
            out[k] = v
    return out


def _msd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.asarray(v, np.float64)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else None, n=int(len(a)))


def _cm_metrics(cm):
    cm = np.asarray(cm, np.int64)
    tp, P, R = np.diag(cm), cm.sum(0), cm.sum(1)
    prec = np.where(P > 0, tp / np.maximum(P, 1), 0.0)
    rec = tp / np.maximum(R, 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    out = dict(n=int(cm.sum()), accuracy=float(tp.sum() / cm.sum()), macro_precision=float(prec.mean()),
               macro_recall=float(rec.mean()), macro_f1=float(f1.mean()), row_totals=R.tolist(),
               per_row_recall=rec.round(4).tolist())
    if cm.shape == (2, 2):
        out["fdr_attack"] = float(cm[0, 1] / max(cm[0, 1] + cm[1, 1], 1))
        out["far"] = float(cm[0, 1] / max(cm[0].sum(), 1))
        out["dr"] = float(cm[1, 1] / max(cm[1].sum(), 1))
    return out


def _published_cm_check(P, D):
    """Metrics recomputed from the transcribed confusion matrices, and their row totals against the stated / inferred
    fraction of the POOLED class totals (evidence for which files and split the paper used)."""
    import math
    n = len(D["y_multi"])
    pooled = np.bincount(D["y_multi"], minlength=len(UNSW_CLASSES))
    frac = P["cm_fraction"]
    out = dict(pooled_rows=int(n), ceil_fraction_n=int(math.ceil(frac * n)))
    for task, cm in P["published_cm"].items():
        m = _cm_metrics(cm)
        if task == "multi":
            m["expected_row_totals_at_fraction_of_pooled"] = {c: round(frac * int(pooled[i]), 1)
                                                              for i, c in enumerate(UNSW_CLASSES)}
        else:
            m["expected_row_totals_at_fraction_of_pooled"] = dict(Normal=round(frac * int(pooled[0]), 1),
                                                                  Attack=round(frac * int(pooled[1:].sum()), 1))
        out[task] = m
    return out


def _recipe_crosscheck(P):
    from .models_dl import DEVIATIONS, REGISTRY
    from .recipes import DL_PAPER, PAPER_EPOCHS
    m, cfg = P["model"], P["cfg"]
    rec = dict(DL_PAPER=DL_PAPER.get(m), PAPER_EPOCHS=PAPER_EPOCHS.get(m), REGISTRY_lr=REGISTRY[m]["lr"],
               DEVIATIONS=DEVIATIONS.get(m), used=dict(lr=cfg["lr"], batch=cfg["batch"], epochs=cfg["epochs"]))
    conflicts = []
    if DL_PAPER.get(m, {}).get("lr") != cfg["lr"]:
        conflicts.append(f"lr: recipes.DL_PAPER {DL_PAPER.get(m, {}).get('lr')} vs reproduction {cfg['lr']}")
    if DL_PAPER.get(m, {}).get("batch") != cfg["batch"]:
        conflicts.append(f"batch: recipes.DL_PAPER {DL_PAPER.get(m, {}).get('batch')} vs reproduction {cfg['batch']}")
    if PAPER_EPOCHS.get(m) != cfg["epochs"]:
        conflicts.append(f"epochs: recipes.PAPER_EPOCHS {PAPER_EPOCHS.get(m)} vs reproduction {cfg['epochs']}")
    rec["conflicts"] = conflicts
    return rec


def _unsw15_one(P, D, arm, task, seed, epochs, runs_dir):
    from sklearn.preprocessing import StandardScaler
    cfg, spec = P["cfg"], _arm_spec(arm, P["cfg"])
    pool, tr, va, te = _unsw15_split(D, spec, cfg, seed)
    fit_rows = tr if spec["fit"] == "train" else pool
    A = _unsw15_encode(D["X"], fit_rows)
    Z = StandardScaler().fit(A[fit_rows]).transform(A).astype(np.float32)
    names = UNSW_CLASSES if task == "multi" else ("Normal", "Attack")
    y = (D["y_multi"] if task == "multi" else D["y_bin"]).astype(np.int64)
    net, xs, states, hist, info = _repro_train(P["model"], Z[tr], y[tr], Z[va], y[va], Z[te], y[te], len(names),
                                               cfg["lr"], cfg["batch"], epochs, seed)
    import torch
    copy_any = np.isin(D["hash_x"][te], D["hash_x"][tr])                 # feature vector also in the training split
    copy_same = np.isin(D["hash_xy"][te], D["hash_xy"][tr])              # ... with the same labels
    ckpts, preds = {}, {}
    for key, name in (("val", "val_selected"), ("final", "final_epoch"), ("test", "test_selected")):
        ep, st = states[key]
        net.load_state_dict(st)
        torch.cuda.synchronize(); t0 = time.time()
        logits = _repro_logits(net, xs)
        torch.cuda.synchronize(); dt = time.time() - t0
        prob = torch.softmax(logits.double(), 1).cpu().numpy()
        pred = prob.argmax(1)
        ckpts[name] = dict(epoch=int(ep), metrics=_repro_metrics(y[te], pred, prob, names))
        preds[name] = (pred, prob)
        if key == "val":
            nov = ~copy_any
            ckpts[name]["metrics_test_rows_without_copy_in_train"] = (
                _repro_metrics(y[te][nov], pred[nov], prob[nov], names) if nov.any() else None)
            ckpts[name]["metrics_test_rows_with_copy_in_train"] = (
                _repro_metrics(y[te][~nov], pred[~nov], prob[~nov], names) if (~nov).any() else None)
            info["inference_seconds_test"] = dt
            info["inference_ms_per_1k_rows"] = dt * 1e6 / max(len(te), 1)            # (dt s * 1000 ms) / (n / 1000)
    _atomic_npz(runs_dir / f"{arm}__{task}__seed{seed}.npz", test_row=te.astype(np.int32),
                y=y[te].astype(np.int8), pred_val_selected=preds["val_selected"][0].astype(np.int8),
                prob_val_selected=preds["val_selected"][1].astype(np.float16),
                pred_final_epoch=preds["final_epoch"][0].astype(np.int8),
                pred_test_selected=preds["test_selected"][0].astype(np.int8))
    del net, xs
    torch.cuda.empty_cache()
    return dict(arm=arm, task=task, seed=seed, spec=spec, n_pool=int(len(pool)), n_train=int(len(tr)),
                n_val=int(len(va)), n_test=int(len(te)), n_preproc_fit_rows=int(len(fit_rows)),
                test_class_counts=np.bincount(D["y_multi"][te], minlength=len(UNSW_CLASSES)).tolist(),
                cross_split_copies=dict(test_rows_with_feature_copy_in_train=int(copy_any.sum()),
                                        test_rows_with_feature_and_label_copy_in_train=int(copy_same.sum()),
                                        frac_test_rows_with_feature_copy=float(copy_any.mean())),
                checkpoints=ckpts, history=hist, **info)


def _unsw15_summary(P, runs, arms, tasks, seeds):
    out = {}
    for arm in arms:
        for task in tasks:
            rs = [runs[k] for k in (f"{arm}|{task}|{s}" for s in seeds) if k in runs]
            if not rs:
                continue
            cell = dict(n_seeds=len(rs), seeds=[r["seed"] for r in rs])
            for ck in ("val_selected", "final_epoch", "test_selected"):
                fl = [_flat(r["checkpoints"][ck]["metrics"]) for r in rs]
                cell[ck] = {k: _msd([f.get(k) for f in fl]) for k in _FLAT_KEYS if any(k in f for f in fl)}
                cell[ck]["epoch"] = _msd([r["checkpoints"][ck]["epoch"] for r in rs])
                cell[ck]["per_class_recall_mean"] = {
                    c: float(np.mean([r["checkpoints"][ck]["metrics"]["per_class"][c]["recall"] for r in rs]))
                    for c in rs[0]["checkpoints"][ck]["metrics"]["per_class"]}
                cell[ck]["per_class_f1_mean"] = {
                    c: float(np.mean([r["checkpoints"][ck]["metrics"]["per_class"][c]["f1"] for r in rs]))
                    for c in rs[0]["checkpoints"][ck]["metrics"]["per_class"]}
                cell[ck]["gap_to_published_pp"] = {
                    k: 100.0 * (cell[ck][k]["mean"] - v) for k, v in P["published"][task].items()
                    if cell[ck].get(k)}
            nov = [r["checkpoints"]["val_selected"]["metrics_test_rows_without_copy_in_train"] for r in rs]
            if all(nov):
                cell["val_selected_test_rows_without_copy_in_train"] = {
                    k: _msd([_flat(m).get(k) for m in nov]) for k in ("accuracy", "macro_f1", "dr", "far")}
            cell["cross_split_copies"] = {k: _msd([r["cross_split_copies"][k] for r in rs])
                                          for k in rs[0]["cross_split_copies"]}
            cell["train_seconds"] = _msd([r["train_seconds"] for r in rs])
            cell["inference_ms_per_1k_rows"] = _msd([r["inference_ms_per_1k_rows"] for r in rs])
            cell["n_params"] = rs[0]["n_params"]
            if arm != "primary":                                     # paired differences vs the primary arm
                prim = {r["seed"]: r for r in (runs.get(f"primary|{task}|{s}") for s in seeds) if r}
                pairs = [(r, prim[r["seed"]]) for r in rs if r["seed"] in prim]
                cell["paired_delta_vs_primary_pp"] = {
                    k: _msd([100 * (_flat(a["checkpoints"]["val_selected"]["metrics"])[k]
                                    - _flat(b["checkpoints"]["val_selected"]["metrics"])[k]) for a, b in pairs])
                    for k in P["published"][task]} if pairs else None
            out[f"{arm}|{task}"] = cell
    # [5]/[3] test-as-validation emulation = test-selected checkpoint of the primary run (paired, same training run)
    for task in tasks:
        c = out.get(f"primary|{task}")
        if c:
            c["emul_test_as_validation"] = dict(
                definition="checkpoint = epoch with the best TEST accuracy (the papers' reported validation metric "
                           "computed on the test set); same training run as primary",
                **{k: c["test_selected"][k] for k in P["published"][task] if k in c["test_selected"]},
                gap_to_published_pp=c["test_selected"]["gap_to_published_pp"])
    # [3] K chosen on the test set: per seed, the K in {2, 4, 6, 8, 10} with the best TEST accuracy
    kf = [a for a in arms if a.startswith("kfold_k")]
    if kf:
        for task in tasks:
            chosen = []
            for s in seeds:
                cands = {8: runs.get(f"primary|{task}|{s}")}
                cands.update({int(a[len("kfold_k"):]): runs.get(f"{a}|{task}|{s}") for a in kf})
                if not all(cands.values()):
                    continue
                kb = max(sorted(cands), key=lambda k: cands[k]["checkpoints"]["val_selected"]["metrics"]["accuracy"])
                chosen.append((s, kb, _flat(cands[kb]["checkpoints"]["val_selected"]["metrics"])))
            if chosen:
                cell = dict(definition="per seed, the K in {2,4,6,8,10} whose val-selected model has the best TEST "
                                       "accuracy (the paper chose K after seeing test results)",
                            chosen_k={s: k for s, k, _ in chosen},
                            **{k: _msd([f[k] for _, _, f in chosen]) for k in P["published"][task]})
                cell["gap_to_published_pp"] = {k: 100.0 * (cell[k]["mean"] - v)
                                               for k, v in P["published"][task].items() if cell.get(k)}
                out[f"emul_best_k_on_test|{task}"] = cell
    return out


def _unsw15_run(paper, seeds=(0, 1, 2, 3, 4), out_dir=None, arms=None, tasks=None, epochs=None, subsample=None):
    """Runs (or resumes) every arm x task x seed of one paper. epochs/subsample overrides are for SMOKE tests only and
    are refused when writing to experiments/reproduction/."""
    P = UNSW15_PAPERS[paper]
    out_dir = pathlib.Path(out_dir) if out_dir is not None else OUT
    smoke = epochs is not None or subsample is not None
    if smoke and out_dir.resolve() == OUT.resolve():
        raise ValueError("smoke settings (epochs/subsample) must not write to experiments/reproduction/")
    arms, tasks = tuple(arms or P["arms"]), tuple(tasks or P["tasks"])
    ep = int(epochs if epochs is not None else P["cfg"]["epochs"])
    stem = f"unsw15_{paper}"
    runs_dir = out_dir / f"{stem}_runs"
    fp_obj = dict(version=UNSW_REPRO_VERSION, cfg=P["cfg"], model=P["model"], epochs=ep, subsample=subsample,
                  amp=UNSW_AMP, specs={a: _arm_spec(a, P["cfg"]) for a in arms})
    fingerprint = __import__("hashlib").sha1(json.dumps(fp_obj, sort_keys=True).encode()).hexdigest()[:12]
    partial_path = out_dir / f"{stem}_partial.json"
    runs = {}
    if partial_path.exists():
        try:
            old = json.load(open(partial_path))
            if old.get("fingerprint") == fingerprint:
                runs = {k: v for k, v in old["runs"].items()
                        if (runs_dir / "{}__{}__seed{}.npz".format(*k.split("|"))).exists()}
                print(f"resuming {len(runs)} finished runs from {partial_path.name}", flush=True)
        except Exception as e:                                       # unreadable partial -> start again
            print("ignoring unreadable partial file:", repr(e), flush=True)
    D = load_unsw15()
    data_info = dict(
        files={fn: dict(rows=n, sha256=D["sha256"].get(fn)) for _, fn, n, _ in UNSW_FILES},
        pooled_rows=int(len(D["y_multi"])),
        pooled_class_counts={c: int(v) for c, v in zip(UNSW_CLASSES, np.bincount(D["y_multi"], minlength=10))},
        duplicates=dict(full_rows_incl_id=D["n_full_row_duplicates_incl_id"],
                        rows_duplicating_another_on_all_columns_except_id=int((~D["keep_dedup"]).sum()),
                        rows_duplicating_another_feature_vector=int(len(D["hash_x"]) - len(np.unique(D["hash_x"]))),
                        testing_file_rows_with_feature_copy_in_training_file=int(
                            np.isin(D["hash_x"][D["is_test_file"]], D["hash_x"][~D["is_test_file"]]).sum())),
        n_inputs=len(D["feats"]), inputs=D["feats"], classes=list(UNSW_CLASSES))
    cm_check = _published_cm_check(P, D)
    if subsample:
        D = _unsw15_subsample(D, subsample, 12345)
        data_info["SMOKE_subsample_rows"] = D["subsample_rows"]
    head = dict(paper=f"{P['ref']} {P['citation']}", model=P["model"], label="REPRODUCTION on the paper's own data "
                "and protocol (M6); separate from the main study", fingerprint=fingerprint, smoke=smoke, seeds=list(seeds),
                arms={a: dict(spec=_arm_spec(a, P["cfg"]), doc=_ARM_DOC["kfold" if a.startswith("kfold_k") else a])
                      for a in arms},
                tasks=list(tasks), training=dict(P["cfg"], epochs_run=ep, optimizer="Adam (PyTorch defaults)",
                                                 loss="cross-entropy, unweighted", lr_schedule="none",
                                                 checkpoint_primary="best validation accuracy (ties: earliest)",
                                                 precision="bf16 autocast" if UNSW_AMP else "fp32"),
                protocol_record=P["protocol_record"], published=P["published"],
                published_other=P["published_other"], published_source=P["published_source"],
                published_cm_check=cm_check, recipes_crosscheck=_recipe_crosscheck(P), data=data_info,
                skipped_papers=UNSW15_SKIPPED, env=_repro_env())
    for arm in arms:
        for task in tasks:
            for seed in seeds:
                key = f"{arm}|{task}|{seed}"
                if key in runs:
                    continue
                t0 = time.time()
                r = _unsw15_one(P, D, arm, task, seed, ep, runs_dir)
                r["wall_seconds"] = time.time() - t0
                runs[key] = r
                v = r["checkpoints"]["val_selected"]["metrics"]
                print(f"[{paper}] {arm:26s} {task:6s} seed {seed}: acc {v['accuracy']:.4f} macroF1 "
                      f"{v['macro_f1']:.4f} (val-ckpt ep {r['checkpoints']['val_selected']['epoch']}; test-ckpt acc "
                      f"{r['checkpoints']['test_selected']['metrics']['accuracy']:.4f}); train "
                      f"{r['train_seconds']:.0f}s wall {r['wall_seconds']:.0f}s", flush=True)
                _atomic_json(partial_path, dict(head, runs=runs))   # never lose finished runs
    res = dict(head, summary=_unsw15_summary(P, runs, arms, tasks, seeds), runs=runs)
    _atomic_json(out_dir / f"{stem}.json", res)
    for task in tasks:
        c = res["summary"].get(f"primary|{task}")
        if c:
            print(f"[{paper}] primary {task}: " + ", ".join(
                f"{k} {c['val_selected'][k]['mean']:.4f} (published {v}; gap "
                f"{c['val_selected']['gap_to_published_pp'][k]:+.2f} pp)"
                for k, v in P["published"][task].items() if c["val_selected"].get(k)), flush=True)
    return res


def unsw15_du2023(**kw):
    """[5] Du et al. 2023 NIDS-CNNLSTM on UNSW-NB15 (multi-class + binary). Full run: 5 seeds, all arms."""
    return _unsw15_run("du2023", **kw)


def unsw15_halbouni2022(**kw):
    """[3] Halbouni et al. 2022 CNN-LSTM on UNSW-NB15 (binary headline + multi-class). Full run: 5 seeds, all arms."""
    return _unsw15_run("halbouni2022", **kw)


if __name__ == "__main__":
    {"nslkdd_dlnid": nslkdd_dlnid, "nslkdd_dlnid_encoder": nslkdd_dlnid_encoder,
     "unsw15_du2023": unsw15_du2023, "unsw15_halbouni2022": unsw15_halbouni2022}[sys.argv[1]]()
