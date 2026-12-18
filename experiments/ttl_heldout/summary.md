# Held-out TTL host-swap test (experiments/ttl_probe/perturbation_heldout.json, seeds [5, 6, 7, 8, 9])

| hybrid | FPR none | FPR swap (mean) | FPR increase LB95 | C1 | macro-F1 drop LB95 | C2 | confirmed | 'most' |
|---|---|---|---|---|---|---|---|---|
| cnn_lstm_blocks_halbouni2022 | 0.0004 | 0.235 | 0.149 | True | 0.087 | True | **True** | False |
| cnn_bilstm_bensaid2023 | 0.0004 | 1.000 | 0.999 | True | 0.196 | True | **True** | True |
| cnn_lstm_du2023 | 0.0004 | 0.872 | 0.745 | True | 0.196 | True | **True** | True |
| dlnid_fu2022 | 0.0005 | 1.000 | 0.999 | True | 0.180 | True | **True** | True |
| inception_akgun2022 | 0.0003 | 1.000 | 0.999 | True | 0.255 | True | **True** | True |
| tree_cnn_arya2025 | 0.0005 | 1.000 | 0.999 | True | 0.246 | True | **True** | True |

Confirmed: 6/6 -> KEEP title
