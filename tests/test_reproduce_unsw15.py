"""CPU-only checks of the UNSW-NB15 reproduction helpers in src/reproduce.py (no training)."""
import math
import numpy as np
import pytest

from src import reproduce as R


def test_published_cm_metrics_match_paper_text():
    m = R._cm_metrics(R._CM_DU_MULTI)                      # [5] p. 24818: PR 0.631, DR 0.49, F1 0.495
    assert m["n"] == 25768 and round(m["macro_precision"], 3) == 0.631
    assert round(m["macro_recall"], 2) == 0.49 and round(m["macro_f1"], 3) == 0.495
    b = R._cm_metrics(R._CM_DU_BIN)                        # [5] p. 24816: F1 0.935, PR 0.93, FPR 0.0397
    assert b["n"] == 25768 and round(b["macro_f1"], 3) == 0.935 and round(b["macro_precision"], 2) == 0.93
    assert round(b["fdr_attack"], 4) == 0.0397
    h = R._cm_metrics(R._CM_HAL_MULTI)
    assert h["n"] == math.ceil(0.8 * 257673) == 206139


def test_encode_unseen_and_sorted_codes():
    import pandas as pd
    X = pd.DataFrame({"proto": ["tcp", "udp", "arp", "zzz"], "service": ["-"] * 4, "state": ["FIN"] * 4,
                      "dur": [0.1, 0.2, 0.3, 0.4]})
    A = R._unsw15_encode(X, np.array([0, 1, 2]))
    assert A[:, 0].tolist() == [1, 2, 0, 3]                # sorted (arp, tcp, udp); unseen 'zzz' -> 3
    assert A[:, 3].tolist() == [0.1, 0.2, 0.3, 0.4]


def test_repro_metrics_binary_definitions():
    y = np.array([0, 0, 0, 1, 1, 1, 1])
    pred = np.array([0, 1, 0, 1, 1, 0, 1])
    prob = np.c_[1 - pred * 0.9, pred * 0.9]
    m = R._repro_metrics(y, pred, prob, ("Normal", "Attack"))["attack_vs_normal"]
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 1, 2)
    assert m["far"] == pytest.approx(1 / 3) and m["dr"] == pytest.approx(3 / 4)
    assert m["fdr_attack"] == pytest.approx(1 / 4)


def test_flat_keeps_multiclass_accuracy():
    y = np.array([0, 1, 2, 3, 0, 5])
    pred = np.array([0, 2, 2, 3, 0, 0])                    # multi-class acc 4/6; attack-vs-normal acc 5/6
    prob = np.eye(10)[pred]
    f = R._flat(R._repro_metrics(y, pred, prob, R.UNSW_CLASSES))
    assert f["accuracy"] == pytest.approx(4 / 6) and f["accuracy_attack_vs_normal"] == pytest.approx(5 / 6)


@pytest.fixture(scope="module")
def D():
    return R.load_unsw15()


def test_data_facts(D):
    assert len(D["y_multi"]) == 257673 and len(D["feats"]) == 42
    assert D["n_full_row_duplicates_incl_id"] == 0
    assert int((~D["keep_dedup"]).sum()) == 94928
    assert np.bincount(D["y_multi"]).tolist()[0] == 93000


@pytest.mark.parametrize("paper", ["du2023", "halbouni2022"])
def test_splits(D, paper):
    cfg = R.UNSW15_PAPERS[paper]["cfg"]
    n = len(D["y_multi"])
    for arm in R.UNSW15_PAPERS[paper]["arms"]:
        spec = R._arm_spec(arm, cfg)
        pool, tr, va, te = R._unsw15_split(D, spec, cfg, 0)
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        assert len(tr) + len(va) + len(te) == (len(pool) if spec["split"] == "pooled" else n)
        if spec["split"] == "official":
            assert not D["is_test_file"][tr].any() and D["is_test_file"][te].all()
        else:
            assert len(te) == math.ceil(cfg["test_size"] * len(pool))
            k = spec["val_k"]
            assert abs(len(va) / (len(tr) + len(va)) - (1 / k if k else 0.10)) < 0.01
        if spec["dedup"]:
            assert not np.isin(D["hash_xy"][te], D["hash_xy"][tr]).any()
        _, tr2, va2, te2 = R._unsw15_split(D, spec, cfg, 0)
        assert np.array_equal(tr, tr2) and np.array_equal(te, te2)       # deterministic per seed
    # primary and the preprocessing emulation share the split (paired)
    a = R._unsw15_split(D, R._arm_spec("primary", cfg), cfg, 3)
    b = R._unsw15_split(D, R._arm_spec("emul_preproc_before_split", cfg), cfg, 3)
    assert all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))


def test_smoke_guard():
    with pytest.raises(ValueError):
        R._unsw15_run("du2023", epochs=1, out_dir=R.OUT)
