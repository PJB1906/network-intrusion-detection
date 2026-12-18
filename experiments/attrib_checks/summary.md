# Attribution sanity checks (D15 rules; D15a corrected computation governs)

## corrected (fp32, fixed-rounds XGBoost)

| model | kind | trained TTL | randomised TTL | rho | rule a | TTL drop LB95 | rule b | PASS |
|---|---|---|---|---|---|---|---|---|
| cnn_lstm_blocks_halbouni2022 | weight_randomised | 0.735 | 0.344 | -0.50 | True | 0.258 | True | **True** |
| cnn_bilstm_bensaid2023 | weight_randomised | 0.743 | 0.470 | 1.00 | False | 0.126 | True | **False** |
| cnn_lstm_du2023 | weight_randomised | 0.836 | 0.309 | -0.50 | True | 0.464 | True | **True** |
| dlnid_fu2022 | weight_randomised | 0.547 | 0.362 | 1.00 | False | 0.077 | False | **False** |
| inception_akgun2022 | weight_randomised | 0.549 | 0.388 | 0.50 | True | 0.031 | False | **False** |
| tree_cnn_arya2025 | weight_randomised | 0.812 | 0.487 | 1.00 | False | 0.270 | True | **False** |
| mlp_tuned | weight_randomised | 0.611 | 0.422 | 0.50 | True | 0.068 | False | **False** |
| xgboost | label_shuffled | 0.924 | 0.168 | -1.00 | True | 0.672 | True | **True** |

Hybrids passed: 2/6 -> title not supported: switch to re-evaluation-first title

## registered (bf16, early-stopping XGBoost)

| model | kind | trained TTL | randomised TTL | rho | rule a | TTL drop LB95 | rule b | PASS |
|---|---|---|---|---|---|---|---|---|
| cnn_lstm_blocks_halbouni2022 | weight_randomised | 0.734 | 0.396 | 0.50 | True | 0.195 | True | **True** |
| cnn_bilstm_bensaid2023 | weight_randomised | 0.742 | 0.477 | 1.00 | False | 0.131 | True | **False** |
| cnn_lstm_du2023 | weight_randomised | 0.835 | 0.309 | -0.50 | True | 0.465 | True | **True** |
| dlnid_fu2022 | weight_randomised | 0.547 | 0.365 | 1.00 | False | 0.085 | False | **False** |
| inception_akgun2022 | weight_randomised | 0.549 | 0.387 | 0.50 | True | 0.032 | False | **False** |
| tree_cnn_arya2025 | weight_randomised | 0.812 | 0.487 | 1.00 | False | 0.271 | True | **False** |
| mlp_tuned | weight_randomised | 0.611 | 0.422 | 0.50 | True | 0.069 | False | **False** |
| xgboost | label_shuffled | 0.924 | 0.085 | -1.00 | True | 0.788 | True | **True** |

Hybrids passed: 2/6 -> title not supported: switch to re-evaluation-first title

Trees 'same shortcut' claim (fixed-rounds arm governs): supported
Background robust (TTL largest, benign and stratified, every model): True
Models with TTL largest under the class-balanced background: 10/10
