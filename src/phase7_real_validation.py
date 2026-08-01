import numpy as np
import torch
import torch.nn as nn

bases = ['A', 'C', 'G', 'T']

def one_hot_encode(seq):
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1],
               'N': [0,0,0,0]}
    return np.array([mapping.get(base.upper(), [0,0,0,0]) for base in seq])

sequences = []
with open("data/ctcf_real_sequences.fa") as f:
    seq = ""
    for line in f:
        line = line.strip()
        if line.startswith(">"):
            if seq:
                sequences.append(seq)
            seq = ""
        else:
            seq += line
    if seq:
        sequences.append(seq)

print("Total real sequences loaded:", len(sequences))
print("Example lengths:", [len(s) for s in sequences[:5]])

fixed_length = 100
processed_seqs = []
for s in sequences:
    if len(s) >= fixed_length:
        start = (len(s) - fixed_length) // 2
        processed_seqs.append(s[start:start+fixed_length])
    else:
        pad = fixed_length - len(s)
        processed_seqs.append(s + "N" * pad)

X_real = np.array([one_hot_encode(s) for s in processed_seqs])
print("Real data shape:", X_real.shape)

X_real_t = torch.tensor(X_real, dtype=torch.float32).permute(0, 2, 1)
print("Real tensor shape:", X_real_t.shape)

class CTCFNet(nn.Module):
    def __init__(self, filter_length=19):
        super().__init__()
        self.conv = nn.Conv1d(in_channels=4, out_channels=1, kernel_size=filter_length)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.sigmoid(x)

X_synth = np.load("data/ctcf_synthetic_X.npy")
y_synth = np.load("data/ctcf_synthetic_y.npy")

np.random.seed(42)
indices = np.random.permutation(len(X_synth))
split = int(0.8 * len(X_synth))
train_idx = indices[:split]

X_train = X_synth[train_idx]
y_train = y_synth[train_idx]
X_train_t = torch.tensor(X_train, dtype=torch.float32).permute(0, 2, 1)
y_train_t = torch.tensor(y_train, dtype=torch.float32)

torch.manual_seed(13)
model = CTCFNet(filter_length=19)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
criterion = nn.BCELoss()

print("Retraining seed=13 model (best from Phase 5)...")
for epoch in range(800):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_t).squeeze()
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()

print("Retraining complete, final loss:", loss.item())

model.eval()
with torch.no_grad():
    real_outputs = model(X_real_t).squeeze()
    real_preds = (real_outputs >= 0.5).float()

detection_rate = real_preds.mean().item()
print()
print(f"Out of {len(real_preds)} real CTCF ChIP-seq binding sites:")
print(f"Model detected {int(real_preds.sum().item())} as positive ({detection_rate*100:.2f}%)")
print(f"Mean prediction confidence: {real_outputs.mean().item():.4f}")

print()
print("Scanning full-length real sequences for best motif match...")

def full_sequence_scan(seq, model, filter_length=19):
    seq = seq.upper()
    if len(seq) < filter_length:
        return 0.0
    windows = []
    for i in range(len(seq) - filter_length + 1):
        window = seq[i:i+filter_length]
        windows.append(one_hot_encode(window))
    X_windows = np.array(windows)
    X_windows_t = torch.tensor(X_windows, dtype=torch.float32).permute(0, 2, 1)
    with torch.no_grad():
        conv_out = model.conv(X_windows_t)
        scores = conv_out.squeeze()
    best_score = scores.max().item()
    return best_score

conv_weight = model.conv.weight.detach()
conv_bias = model.conv.bias.detach()

def fast_scan(seq, filter_length=19):
    seq = seq.upper()
    if len(seq) < filter_length:
        return -999
    onehot = one_hot_encode(seq)
    onehot_t = torch.tensor(onehot, dtype=torch.float32).T.unsqueeze(0)
    with torch.no_grad():
        conv_out = model.conv(onehot_t)
    return conv_out.max().item()

best_scores = [fast_scan(s) for s in sequences]
best_scores = np.array(best_scores)

sigmoid_scores = 1 / (1 + np.exp(-best_scores))
detected = (sigmoid_scores >= 0.5).sum()

print(f"Out of {len(sequences)} real CTCF sites, full-sequence scan:")
print(f"Detected: {detected} ({detected/len(sequences)*100:.2f}%)")
print(f"Mean max activation score: {best_scores.mean():.4f}")
print(f"Mean confidence (sigmoid): {sigmoid_scores.mean():.4f}")
