# Attribution sanity checks (D15)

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
Trees 'same shortcut' claim: supported
Background robust (TTL largest with stratified background for every model): True
