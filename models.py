"""PyTorch models for FRAOPE-D-25-01168 (revised manuscript, Sections 2.3-2.4, Table 2).

All four models take a batch of 10-s epochs shaped (batch, 2560, channels) and return one logit
per epoch (apply a sigmoid for P(epileptic)). The architectures and trainable-parameter counts are
identical to the TensorFlow/Keras models in the manuscript:
    19 channels: LSTM 35,009 | GRU 26,817 | 1D-CNN-LSTM 29,441 | 1D-CNN-GRU 23,425
    18 channels: LSTM 34,753 | GRU 26,625 | 1D-CNN-LSTM 29,393 | 1D-CNN-GRU 23,377

Equivalence notes
- GRU: torch.nn.GRU applies the reset gate after the recurrent product, r * (W_hn h + b_hn),
  with separate input and recurrent biases -- the same as Keras GRU(reset_after=True).
- LSTM: torch.nn.LSTM has two bias vectors (b_ih, b_hh) whereas Keras has one. The recurrent bias
  b_hh is fixed at zero and excluded from training, which gives exactly the Keras LSTM
  (Eqs. 1-6) and the same parameter count.
- Initialisation follows Keras: Glorot-uniform input kernels, orthogonal recurrent kernels, zero
  biases, LSTM forget-gate bias 1.
- The sigmoid is folded into the loss (BCEWithLogitsLoss) for numerical stability; the network is
  the same as Conv1D -> ... -> Dense(1, sigmoid).

ACTIVATIONS: Conv1D and FC1 use ReLU (CONV_ACT/FC_ACT). The manuscript does not state them; change
them here if the original code differed (parameter counts and FLOPs do not change).
"""
import torch
import torch.nn as nn

N_SAMPLES = 2560   # 10 s x 256 Hz
CONV_ACT = nn.ReLU
FC_ACT = nn.ReLU
MODEL_NAMES = ["LSTM", "GRU", "1D-CNN-LSTM", "1D-CNN-GRU"]


def _init_recurrent(rnn):
    for name, p in rnn.named_parameters():
        if name.startswith("weight_ih"):
            nn.init.xavier_uniform_(p)
        elif name.startswith("weight_hh"):
            nn.init.orthogonal_(p)
        elif name.startswith("bias"):
            nn.init.zeros_(p)
    if isinstance(rnn, nn.LSTM):
        h = rnn.hidden_size
        for name, p in rnn.named_parameters():
            if name.startswith("bias_ih"):
                with torch.no_grad():
                    p[h:2 * h].fill_(1.0)                 # forget gate (gate order i, f, g, o)
            if name.startswith("bias_hh"):
                p.requires_grad_(False)                   # single-bias LSTM, as in Keras / Eqs. 1-6


class Head(nn.Module):
    """FC1 (32 units) -> FC2 (1 unit, logit), with optional dropout before each."""
    def __init__(self, n_in, dropout=0.0):
        super().__init__()
        self.drop1 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc1 = nn.Linear(n_in, 32)
        self.act = FC_ACT()
        self.drop2 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(32, 1)
        for lin in (self.fc1, self.fc2):
            nn.init.xavier_uniform_(lin.weight); nn.init.zeros_(lin.bias)

    def forward(self, x):
        return self.fc2(self.drop2(self.act(self.fc1(self.drop1(x))))).squeeze(-1)


class ConvFrontEnd(nn.Module):
    """Conv1D(16,3) -> MaxPool(2) -> Conv1D(32,3) -> MaxPool(2): (B, 2560, C) -> (B, 638, 32)."""
    def __init__(self, n_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 16, kernel_size=3), CONV_ACT(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3), CONV_ACT(), nn.MaxPool1d(2))
        for m in self.net:
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):                      # x: (B, T, C)
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class HybridNet(nn.Module):
    """1D-CNN-LSTM or 1D-CNN-GRU (Figs. 3 and 5)."""
    def __init__(self, cell, n_channels, dropout=0.0):
        super().__init__()
        self.front = ConvFrontEnd(n_channels)
        self.rnn = (nn.LSTM if cell == "LSTM" else nn.GRU)(32, 64, batch_first=True)
        _init_recurrent(self.rnn)
        self.head = Head(64, dropout)

    def forward(self, x):
        _, h = self.rnn(self.front(x))
        h = h[0] if isinstance(h, tuple) else h            # LSTM returns (h_n, c_n)
        return self.head(h[-1])


class StackedRNN(nn.Module):
    """Standalone baselines: two stacked recurrent layers (64 and 32 units) on the raw input."""
    def __init__(self, cell, n_channels, dropout=0.0):
        super().__init__()
        R = nn.LSTM if cell == "LSTM" else nn.GRU
        self.rnn1 = R(n_channels, 64, batch_first=True)
        self.rnn2 = R(64, 32, batch_first=True)
        _init_recurrent(self.rnn1); _init_recurrent(self.rnn2)
        self.head = Head(32, dropout)

    def forward(self, x):
        seq, _ = self.rnn1(x)
        _, h = self.rnn2(seq)
        h = h[0] if isinstance(h, tuple) else h
        return self.head(h[-1])


def build_model(name, n_channels=19, dropout=0.0):
    if name == "LSTM":
        return StackedRNN("LSTM", n_channels, dropout)
    if name == "GRU":
        return StackedRNN("GRU", n_channels, dropout)
    if name == "1D-CNN-LSTM":
        return HybridNet("LSTM", n_channels, dropout)
    if name == "1D-CNN-GRU":
        return HybridNet("GRU", n_channels, dropout)
    raise ValueError(name)


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


EXPECTED_PARAMS = {19: {"LSTM": 35009, "GRU": 26817, "1D-CNN-LSTM": 29441, "1D-CNN-GRU": 23425},
                   18: {"LSTM": 34753, "GRU": 26625, "1D-CNN-LSTM": 29393, "1D-CNN-GRU": 23377}}

if __name__ == "__main__":
    for ch in (19, 18):
        for n in MODEL_NAMES:
            m = build_model(n, ch); c = count_trainable(m)
            out = m(torch.randn(2, N_SAMPLES, ch))
            print(f"{ch} ch  {n:12s} {c:6,d} params  expected {EXPECTED_PARAMS[ch][n]:6,d}  "
                  f"{'OK' if c == EXPECTED_PARAMS[ch][n] else 'MISMATCH'}  output {tuple(out.shape)}")
