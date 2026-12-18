# TTL shortcut probe (EXPLORATORY, NOT pre-registered; 2026-12-16)

Code: `src/ttl_probe.py` (new file; no existing module edited). Every number lives in the JSON files below and is
produced by that script. Tables are printed by `python -m src.ttl_probe --check 1` (Check 1) and `--check 3` (Check 2).

| File | Content |
|---|---|
| `attribution_summary.json` | Check 1: group-Shapley shares (per model, per family, negative control), artifact-ladder macro-F1 |
| `perturbation.json` | Check 2: per model x seed x perturbation x set metrics (`runs`), sanity check (`sanity`), `summary` |
| `sanity_seed0.json` | Seed-0 sanity check for ALL 11 models incl. the 7 DL models (CPU fp32): the DL mismatch evidence |
| `log.txt`, `*.out` | run logs (`run_trees_lr.out`: CPU tree/LR run; `gpu_dl.out`: GPU DL run of 2026-12-16) |

## Check 1: attribution (no new computation)
Source: `metrics.attribution` in `experiments/results_v5/clean_temporal/<model>/seed{0..4}/metrics.json`, written by
`train.attribution`. Exact group-level interventional Shapley of P(attack). Explained flows: 250 benign + 250 attack
in-period (January held-out) flows. Backgrounds: 3 x 200 benign training flows. Share = sum |phi_g| over attack flows
divided by the sum over all groups. Groups: `ttl` = MIN_TTL, MAX_TTL; `sep` = MIN_IP_PKT_LEN, SERVER_TCP_FLAGS,
SHORTEST_FLOW_PKT; `behavioural` = the remaining selected inputs. Identifiers are not inputs under `clean_temporal`, so
no identifier share exists. The negative control (`clean_temporal_negctl`, 3 models) adds a permuted MIN_TTL copy.
Per model: mean and sample sd (ddof = 1) over seeds. Family: mean of the per-model means, sd across models.
Ladder (same files): `metrics.test.adj.macro_f1_supported` (February-novel) for L0 = clean_temporal,
L1 = temporal_L1_no_ttl (L0 inputs minus TTL), L2 = L1 minus separators, and the size-matched random-drop controls
ctrl_rand2 / ctrl_rand5.

## Check 2: test-time TTL perturbation of the saved models (no retraining)
* **Models:** saved clean_temporal models, seeds 0-4. XGBoost (`iteration_range=(0, train_info.n_trees)`), LightGBM
  (`num_iteration=n_trees`) and LR (`model.lr.npz`) are loaded from file. Random Forest is not saved by `train.py`,
  so it is re-trained with `train.fit_tab` from its saved config and seed on the cached split (about 10 s; it
  reproduces the saved metrics exactly). DL models: `models_dl.build` + `model.pt`.
* **Data:** split cache `data/processed/splits_v5/clean_temporal_s{seed}.npz` (the same row indices the models were
  evaluated on; checked against `outputs.npz` rows) and the frozen transform `data.apply_frozen_transform`.
* **TTL encoding:** `store.py` stores sign-log1p(v) computed in float64 and cast to float32.
  Raw TTL = rint(expm1(slog)). This reproduces `ttl.npy` exactly and re-encodes bit-exactly (asserted at run time).
  Perturbations act on raw (MIN_TTL, MAX_TTL) together. The result is re-encoded and then passed through each model's
  own frozen transform.
* **Observed TTL distribution** (seed-0 split; initial-TTL family = smallest of 32/64/128/255 that is >= the value):
  * Benign: about 99.9 % in the 32 family (MIN 31 / MAX 32).
  * Attacks: about 67 % in the 255 family (254/255) and about 33 % in the 64 family (62/63).
  * No traffic sits in the 128 family. The value 0 occurs in < 0.02 % of flows.
* **Perturbations** (TTL 0 = no IP TTL observed; shifts and swaps leave it unchanged):
  * `shift_d`, d in {-8,-4,-2,-1,+1,+2,+4,+8}: v + d clipped to [1, 255]. Different path length. Positive
    shifts saturate the 255 family at 255.
  * `resample_benign`: each flow's (MIN, MAX) pair is replaced by a pair drawn uniformly, with replacement, from the
    benign January training flows of the same seed, using `numpy.random.default_rng(424242 + 1000*seed + {0 test,
    1 in-period})`. Every model gets the same draws. This removes the TTL information at test time.
  * `os_64_128` (as specified): initial-TTL swap 64 <-> 128, keeping hops ([33,64] -> +64, [65,128] -> -64). Given
    the distribution above, it moves only the 64-family attacks (62/63 -> 126/127, about 5 % of February-novel rows)
    and leaves benign traffic and 255-family attacks untouched.
  * `os_32_64` (added, documented deviation): initial-TTL swap 32 <-> 64, keeping hops. Benign hosts appear as
    initial-64 hosts (31/32 -> 63/64), and 64-family attackers appear as initial-32 hosts (62/63 -> 30/31). This is
    the OS change that actually touches the benign traffic.
* **Metrics** (February-novel = primary, in-period = reference):
  * Macro-F1 over supported classes after Menon logit adjustment, using the saved tau and the saved training priors
    (`metrics.mc_metrics`).
  * Binary decisions at the saved frozen validation thresholds (`max_ba`, `fpr_0.001`, `fpr_0.0001`). Each decision
    is the expected value of the randomised rule, 1[s>t] + gamma 1[s==t].
  * DR, benign FPR, DR per attack initial-TTL family, and AUROC.
  * Drops are taken against the unperturbed recomputation, paired per seed.
* **Sanity check:** the unperturbed metrics are recomputed and compared with `metrics.json`. Compared quantities:
  * test and in-period macro-F1 (adjusted and raw);
  * the adjusted confusion matrix;
  * binary tp/fp/tn/fn, replaying the original rng sequence (`default_rng(10000 + seed)` over val -> test ->
    in-period);
  * AUROC;
  * per-row scores against `outputs.npz`.
* **Runtime environment:**
  * CPU only (`CUDA_VISIBLE_DEVICES=""`) at BelowNormal priority, 6 torch / XGBoost / LightGBM threads.
  * `torch.set_flush_denormal(True)`: the trained conv weights produce subnormal floats, which made CPU inference
    about 5x slower. Outputs were identical with and without flushing on a 20k-row check.
  * DL inference in fp32: CPU bf16 autocast is emulated on this CPU and is 4-60x slower.
* **DL models:** the saved DL scores came from GPU bf16 autocast, and CPU fp32 cannot reproduce them exactly
  (`sanity_seed0.json`). Following the instruction to stop on a sanity mismatch, no DL perturbation results were
  produced on the CPU.
* **DL models, GPU run (done 2026-12-16, 15:35-15:47; DECISIONS.md ~15:50):** run with the original GPU inference path
  (`train.DLModel`, bf16 autocast, batch 16384) alongside Stage C:
  `set TTL_PROBE_DEVICE=cuda` then
  `python -m src.ttl_probe --check 2 --models cnn_lstm_blocks_halbouni2022 cnn_bilstm_bensaid2023 cnn_lstm_du2023 dlnid_fu2022 inception_akgun2022 tree_cnn_arya2025 mlp_tuned`
  * The results were merged into `perturbation.json` (the CPU tree/LR results are kept) and the summary was
    recomputed. Log: `gpu_dl.out`. Every DL sanity record carries `scorer.device = cuda` and
    `scorer.dl_mode = "cuda bf16 autocast (train.DLModel)"`. (The `dl_mode=fp32` in the log's start line is the
    CPU-path command-line default; on `cuda` the scorer replaces it, as the sanity records show.)
  * Wall time 714 s; peak working set 2.62 GB, peak commit 5.43 GB (from `gpu_dl.out`).

## Sanity outcome (from `perturbation.json -> sanity` and `sanity_seed0.json`)
* **XGBoost, LightGBM, LR, seeds 0-4:** exact. Macro-F1 difference 0, all confusion counts equal, scores equal.
* **Re-trained Random Forest:** exact for 4 of 5 seeds. In seed 2 (February-novel, max_ba), one attack flow sits
  exactly at the threshold and lands on the other side. Its float32 score is identical and macro-F1 is identical.
  Most likely cause: multithreaded vote accumulation changes the last bits of the float64 score.
* **DL, GPU bf16 path (`train.DLModel`), seeds 0-4 (all 7 models, 35 model-seed pairs):** exact. For every pair,
  test and in-period macro-F1 difference 0, confusion-count difference 0 and maximum per-row score difference 0
  (`gpu_dl.out`: 35 lines `exact=True`, none `exact=False`; `perturbation.json -> sanity`).
* **DL, CPU fp32, seed 0 (all 7 models):** not exact (this is why the DL run used the GPU path).
  * |dF1| up to 2.5e-3; max_ba counts within 2 flows.
  * fpr_0.001: `tree_cnn_arya2025` February-novel FP 1702 vs 265 saved, because its threshold sits on a bf16 tie
    cluster.
  * As instructed (stop on mismatch), no DL perturbation results were produced on the CPU.
* **Summary flag:** `perturbation.json -> summary.sanity_all_exact` is False only because of the single Random Forest
  tie flow above (`summary.sanity_worst`: macro-F1 difference 0, count difference 1).
* **Run cost** (Check 2, CPU run: 4 models x 5 seeds x 12 conditions x 2 sets): 1816 s wall time. Peak working set 2.09 GB,
  peak private commit 3.05 GB (most of the commit is torch DLL mappings).

## Library versions (this run)
Python 3.14.7, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, torch 2.11.0+cu128
(CPU for trees/LR; CUDA for the DL run), Windows 11 (10.0.26340), git 6cbe668c7ee5d566ad6ac093755b4476508fa1a3 (src/ttl_probe.py uncommitted).
Full environment: `perturbation.json -> env` (after the GPU merge it records `probe_device = cuda`).
The GPU DL run used the same library versions with torch 2.11.0+cu128 on CUDA.
