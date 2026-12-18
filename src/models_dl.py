"""PyTorch re-implementations of the published hybrid NIDS models, their MATCHED ablations (review C2) and a tuned MLP.

Input: x of shape (B, k) standardized features, treated as a length-k sequence with 1 channel.
Every hybrid class takes a `variant`:
  full      the published architecture
  convonly  recurrent block removed; conv output flattened into the SAME head
  reconly   conv stack removed; the SAME recurrent block runs on the raw k-step input, SAME head
  nocbam    ([8] only) channel attention removed
  noenc     ([8] only) auto-encoder encoder removed (conv runs on the raw input; no pre-training)
Ablations inherit the parent's selected training configuration (matched recipe). Deviations from the papers are
recorded in DEVIATIONS / COMMON_DEVIATIONS and reported in the paper.
"""
import torch
import torch.nn as nn

COMMON_DEVIATIONS = (
    "Shared across all re-implementations (identical for every model, so comparisons are fair): input = the same top-k "
    "XGBoost-gain-selected NetFlow features after sign-log1p + standardisation fitted on the training split (instead of "
    "each paper's own feature set and MinMax scaling); softmax + class-weighted cross-entropy with a tuned class-weight "
    "power (instead of each paper's ROS/SMOTE/ADASYN/undersampling); equal-budget random search over lr, batch size, "
    "weight decay and class-weight power with the paper's own settings always included as one candidate; early stopping "
    "on weighted validation loss (patience 10, max 100 epochs) with ReduceLROnPlateau; validation-fitted decision rules."
)
DEVIATIONS = {
    "cnn_lstm_du2023": "Dropout rate not reported -> 0.2. Hidden activations ReLU (text says 'sigmoid', Table 2 "
                       "silent). The 'global average pooling' improvement is omitted because Table 2 (the implemented "
                       "model) has none. Paper: batch 1024, 50 epochs, lr 1e-3.",
    "cnn_bilstm_bensaid2023": "1-D convolutions with 'same' padding so three pool-2 stages fit k=20 (paper: 2-D "
                              "'grayscale image'); L2(0.1) on conv kernels added to every batch loss (Keras semantics) "
                              "with a searched multiplier {1 (paper), 0.01, 0}; max-norm 'weight restriction 2' omitted "
                              "(unexplained); BiLSTM 2x61=122 using the final forward and backward states (Keras "
                              "Bidirectional); FC(10)+dropout 0.5 before the output as in Fig. 5; softmax instead of "
                              "sigmoid output. Paper: batch 128, 20 epochs per fold, lr 1e-3.",
    "dlnid_fu2022": "Stacked dropout auto-encoder k->16->12 (sizes not reported; bottleneck < k so it reduces "
                    "dimensionality as claimed), pre-trained 3 epochs (MSE) on the training split, then fine-tuned; "
                    "Conv1d(64, k=5, pad 2) -> BN -> MaxPool1d(3) -> Conv1d(64, k=1) -> CBAM channel attention "
                    "(r=16) -> BiLSTM(64) with directions summed per step (Eq. 13), flattened (Alg. 1) -> Dropout "
                    "0.3 -> FC32 LeakyReLU -> Dropout 0.2 -> FC16 -> output. Paper lr 5e-4; epochs/batch not reported.",
    "inception_akgun2022": "Stride=kernel with concatenation is not realisable as described -> stride 1, 'same' "
                           "padding; byte-decomposition of inputs omitted. Paper: batch 32, 500 epochs, lr 3e-4.",
    "cnn_akgun2022": "[13]'s own component baseline, Fig. 7(c); inherits inception_akgun2022's selected config.",
    "lstm_akgun2022": "[13]'s own component baseline, Fig. 7(b); inherits inception_akgun2022's selected config.",
    "mlp_akgun2022": "[13]'s own component baseline, Fig. 7(a); inherits inception_akgun2022's selected config.",
    "cnn_lstm_blocks_halbouni2022": "Kernel sizes 1/3/5 with 'same' padding on a 1-D sequence (paper: 1x1/3x3/5x5); "
                                    "loss, batch size and lr not reported -> CE, searched. Paper: 5 epochs.",
    "tree_cnn_arya2025": "Our shared XGBoost top-k selection plays the role of the paper's tree-importance step "
                         "(its own tree component is XGBoost); kernel size, dense width, epochs, batch size and lr not "
                         "reported -> 3, one dense layer of 128, searched; PCA and Borderline-SMOTE not used.",
    "mlp_tuned": "Generic MLP baseline (not from a paper): depth/width/dropout searched with the same budget.",
}


class MLP(nn.Module):                       # [13] DNN baseline
    def __init__(self, k, c, variant="full"):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, c))

    def forward(self, x):
        return self.net(x)


class MLPTuned(nn.Module):                  # generic tuned MLP (review M8)
    def __init__(self, k, c, variant="full", layers=3, width=128, dropout=0.1):
        super().__init__()
        mods, d = [], k
        for _ in range(layers):
            mods += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.net = nn.Sequential(*mods, nn.Linear(d, c))

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):                       # [13] CNN baseline
    def __init__(self, k, c, variant="full"):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 64, 3), nn.ReLU(), nn.Conv1d(64, 64, 3), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * (k - 4), 128), nn.ReLU(), nn.Linear(128, c))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)))


class LSTMNet(nn.Module):                   # [13] LSTM baseline
    def __init__(self, k, c, variant="full"):
        super().__init__()
        self.l1 = nn.LSTM(1, 64, batch_first=True)
        self.l2 = nn.LSTM(64, 64, batch_first=True)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, c))

    def forward(self, x):
        h, _ = self.l1(x.unsqueeze(-1))
        h, _ = self.l2(torch.relu(h))
        return self.head(h[:, -1])


class CNNLSTM(nn.Module):                   # [5] Du et al. 2023, Table 2
    def __init__(self, k, c, variant="full"):
        super().__init__()
        self.v = variant
        if variant != "reconly":
            self.conv = nn.Sequential(nn.Conv1d(1, 64, 3), nn.ReLU(), nn.Conv1d(64, 128, 3), nn.ReLU(),
                                      nn.MaxPool1d(2), nn.Dropout(0.2))
        if variant != "convonly":
            self.l1 = nn.LSTM(128 if variant == "full" else 1, 128, batch_first=True)
            self.l2 = nn.LSTM(128, 256, batch_first=True)
        d_in = 256 if variant != "convonly" else 128 * ((k - 4) // 2)
        self.head = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, c))

    def forward(self, x):
        if self.v == "convonly":
            return self.head(self.conv(x.unsqueeze(1)).flatten(1))
        h = x.unsqueeze(-1) if self.v == "reconly" else self.conv(x.unsqueeze(1)).transpose(1, 2)
        h, _ = self.l1(h)
        h, _ = self.l2(h)
        return self.head(h[:, -1])


class CNNBiLSTM(nn.Module):                 # [4] Ben Said et al. 2023, Table 4 / Fig. 5
    l2_conv = 0.1

    def __init__(self, k, c, variant="full", l2mult=1.0):
        super().__init__()
        self.v, self.l2mult = variant, l2mult
        if variant != "reconly":
            blocks, ch = [], 1
            for f, ks in zip((128, 64, 32), (5, 3, 5)):
                blocks += [nn.Conv1d(ch, f, ks, padding="same"), nn.ReLU(), nn.MaxPool1d(2), nn.BatchNorm1d(f)]
                ch = f
            self.conv = nn.Sequential(*blocks, nn.Dropout(0.5))
        if variant != "convonly":
            self.bilstm = nn.LSTM(32 if variant == "full" else 1, 61, batch_first=True, bidirectional=True)
        d_in = 122 if variant != "convonly" else 32 * (k // 8)
        self.head = nn.Sequential(nn.Linear(d_in, 10), nn.ReLU(), nn.Dropout(0.5), nn.Linear(10, c))

    def forward(self, x):
        if self.v == "convonly":
            return self.head(self.conv(x.unsqueeze(1)).flatten(1))
        h = x.unsqueeze(-1) if self.v == "reconly" else self.conv(x.unsqueeze(1)).transpose(1, 2)
        _, (hn, _) = self.bilstm(h)
        return self.head(torch.cat([hn[-2], hn[-1]], 1))       # final forward + final backward state

    def penalty(self):
        if self.v == "reconly" or self.l2mult == 0:
            return 0.0
        return self.l2mult * self.l2_conv * sum((m.weight ** 2).sum() for m in self.conv if isinstance(m, nn.Conv1d))


class ChannelAttention(nn.Module):          # CBAM channel attention, [8] Fig. 3
    def __init__(self, ch, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(ch, ch // r), nn.ReLU(), nn.Linear(ch // r, ch))

    def forward(self, h):                    # h: (B, C, L)
        w = torch.sigmoid(self.mlp(h.mean(-1)) + self.mlp(h.amax(-1)))
        return h * w.unsqueeze(-1)


class DLNID(nn.Module):                     # [8] Fu et al. 2022, Table 2 / Fig. 5 / Alg. 1
    CODE = 12                                # defaults (enc_hidden=16, code=12) are the main-study setting

    def __init__(self, k, c, variant="full", enc_hidden=16, code=None):
        super().__init__()
        self.v = variant
        self.CODE = code or DLNID.CODE
        self.use_enc = variant != "noenc"
        self.use_conv = variant != "reconly"
        self.use_att = variant not in ("nocbam", "reconly")
        self.use_rec = variant != "convonly"
        if self.use_enc:
            self.encoder = nn.Sequential(nn.Dropout(0.2), nn.Linear(k, enc_hidden), nn.ReLU(), nn.Dropout(0.2),
                                         nn.Linear(enc_hidden, self.CODE), nn.ReLU())
            self.decoder = nn.Sequential(nn.Linear(self.CODE, enc_hidden), nn.ReLU(),
                                         nn.Linear(enc_hidden, k))                 # pre-training only
        length = self.CODE if self.use_enc else k
        if self.use_conv:
            self.conv = nn.Sequential(nn.Conv1d(1, 64, 5, padding=2), nn.BatchNorm1d(64), nn.MaxPool1d(3),
                                      nn.Conv1d(64, 64, 1))
            length //= 3
        if self.use_att:
            self.att = ChannelAttention(64)
        if self.use_rec:
            self.bilstm = nn.LSTM(64 if self.use_conv else 1, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * length, 32), nn.LeakyReLU(),
                                  nn.Dropout(0.2), nn.Linear(32, 16), nn.Linear(16, c))

    def pretrain(self, xt, dev, seed, epochs=3, batch=1024, lr=5e-4):
        """Dropout auto-encoder pre-training of the encoder on the training split only (MSE reconstruction)."""
        if not self.use_enc:
            return
        g = torch.Generator(device=xt.device).manual_seed(seed)
        opt = torch.optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr)
        self.train()
        for _ in range(epochs):
            perm = torch.randperm(len(xt), generator=g, device=xt.device)
            for i in range(0, len(perm), batch):
                xb = xt[perm[i:i + batch]].to(dev)
                loss = nn.functional.mse_loss(self.decoder(self.encoder(xb)), xb)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

    def forward(self, x):
        h = self.encoder(x) if self.use_enc else x
        h = h.unsqueeze(1)                                      # (B, 1, L)
        if self.use_conv:
            h = self.conv(h)                                    # (B, 64, L')
        if self.use_att:
            h = self.att(h)
        if self.use_rec:
            h, _ = self.bilstm(h.transpose(1, 2))
            h = h[..., :64] + h[..., 64:]                       # per-step sum of directions (Eq. 13)
        else:
            h = h.transpose(1, 2)
        return self.head(h)


class Inception1D(nn.Module):               # [13] Akgun et al. 2022, Fig. 8
    def __init__(self, k, c, variant="full"):
        super().__init__()

        def block(cin):
            return nn.ModuleList([nn.Sequential(nn.Conv1d(cin, 64, ks, padding="same"), nn.ReLU()) for ks in (1, 3, 5)])
        self.b1, self.b2 = block(1), block(192)
        self.conv = nn.Sequential(nn.Conv1d(192, 64, 7, padding="same"), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * k, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                  nn.Linear(128, c))

    def forward(self, x):
        h = x.unsqueeze(1)
        h = torch.cat([b(h) for b in self.b1], 1)
        h = torch.cat([b(h) for b in self.b2], 1)
        return self.head(self.conv(h))


class CNNLSTMBlocks(nn.Module):             # [3] Halbouni et al. 2022: 3 x [Conv -> MaxPool+BN -> LSTM -> Dropout 0.2]
    def __init__(self, k, c, variant="full"):
        super().__init__()
        self.v = variant
        self.convs, self.bns, self.lstms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        cin = 1
        for f, ks in zip((16, 32, 64), (1, 3, 5)):
            if variant != "reconly":
                self.convs.append(nn.Conv1d(cin, f, ks, padding="same"))
            if variant != "convonly":
                self.lstms.append(nn.LSTM(f if variant == "full" else cin, f, batch_first=True))
            self.bns.append(nn.BatchNorm1d(f))
            cin = f
        self.pool, self.drop = nn.MaxPool1d(2, ceil_mode=True), nn.Dropout(0.2)
        length = k
        for _ in range(3):
            length = -(-length // 2)
        self.head = nn.Linear(64 * length if variant == "convonly" else 64, c)

    def forward(self, x):
        if self.v == "reconly":
            h = x.unsqueeze(-1)                                 # (B, L, 1)
            for bn, lstm in zip(self.bns, self.lstms):
                h, _ = lstm(h)
                h = self.drop(bn(self.pool(h.transpose(1, 2)))).transpose(1, 2)
            return self.head(h[:, -1])
        h = x.unsqueeze(1)
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h = bn(self.pool(torch.relu(conv(h))))
            if self.v == "full":
                h, _ = self.lstms[i](h.transpose(1, 2))
                h = h.transpose(1, 2)
            h = self.drop(h)
        return self.head(h.flatten(1) if self.v == "convonly" else h[:, :, -1])


class TreeGuidedCNN(nn.Module):             # [16] Arya et al. 2025: tree-importance-selected features -> 1D-CNN
    def __init__(self, k, c, variant="full"):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 128, 3, padding="same"), nn.ReLU(),
                                  nn.Conv1d(128, 64, 3, padding="same"), nn.ReLU(),
                                  nn.Conv1d(64, 32, 3, padding="same"), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * k, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, c))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)))


# name -> dict(cls, paper lr, parent whose selected config is inherited (None = searched itself), variant)
REGISTRY = {
    "cnn_lstm_blocks_halbouni2022": dict(cls=CNNLSTMBlocks, lr=1e-3, parent=None, variant="full"),
    "cnn_bilstm_bensaid2023": dict(cls=CNNBiLSTM, lr=1e-3, parent=None, variant="full"),
    "cnn_lstm_du2023": dict(cls=CNNLSTM, lr=1e-3, parent=None, variant="full"),
    "dlnid_fu2022": dict(cls=DLNID, lr=5e-4, parent=None, variant="full"),
    "inception_akgun2022": dict(cls=Inception1D, lr=3e-4, parent=None, variant="full"),
    "tree_cnn_arya2025": dict(cls=TreeGuidedCNN, lr=1e-3, parent=None, variant="full"),
    "mlp_tuned": dict(cls=MLPTuned, lr=1e-3, parent=None, variant="full"),
    # [13]'s own components
    "cnn_akgun2022": dict(cls=CNN, lr=3e-4, parent="inception_akgun2022", variant="full"),
    "lstm_akgun2022": dict(cls=LSTMNet, lr=3e-4, parent="inception_akgun2022", variant="full"),
    "mlp_akgun2022": dict(cls=MLP, lr=3e-4, parent="inception_akgun2022", variant="full"),
}
for _parent, _variants in (("cnn_lstm_blocks_halbouni2022", ("convonly", "reconly")),
                           ("cnn_bilstm_bensaid2023", ("convonly", "reconly")),
                           ("cnn_lstm_du2023", ("convonly", "reconly")),
                           ("dlnid_fu2022", ("convonly", "reconly", "nocbam", "noenc"))):
    for _v in _variants:
        REGISTRY[f"{_parent}__{_v}"] = dict(REGISTRY[_parent], parent=_parent, variant=_v)
        DEVIATIONS[f"{_parent}__{_v}"] = (f"Matched ablation of {_parent} ({_v}): same head, optimiser and selected "
                                          f"training configuration as the parent.")
HYBRIDS = ["cnn_lstm_blocks_halbouni2022", "cnn_bilstm_bensaid2023", "cnn_lstm_du2023", "dlnid_fu2022",
           "inception_akgun2022", "tree_cnn_arya2025"]
COMPONENTS = {h: [m for m, r in REGISTRY.items() if r["parent"] == h] for h in HYBRIDS}
COMPONENTS["tree_cnn_arya2025"] = ["xgboost"]           # [16]'s own component is its tree model


def build(name, k, c, cfg):
    r = REGISTRY[name]
    kw = dict(variant=r["variant"])
    if r["cls"] is CNNBiLSTM:
        kw["l2mult"] = cfg.get("l2mult", 1.0)
    if r["cls"] is DLNID and ("enc_hidden" in cfg or "code" in cfg):      # reproduction sensitivity only
        kw.update(enc_hidden=cfg.get("enc_hidden", 16), code=cfg.get("code"))
    if r["cls"] is MLPTuned:
        kw.update(layers=cfg.get("layers", 3), width=cfg.get("width", 128), dropout=cfg.get("dropout", 0.1))
    return r["cls"](k, c, **kw)
