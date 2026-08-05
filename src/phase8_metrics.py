import numpy as np
import torch
import torch.nn as nn

bases = ['A', 'C', 'G', 'T']

def one_hot_encode(seq):
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1],
               'N': [0,0,0,0]}
    return np.array([mapping.get(base.upper(), [0,0,0,0]) for base in seq])

def load_fasta(path):
    sequences = []
    seq = ""
    with open(path) as f:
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
    return sequences

positive_seqs = load_fasta("data/ctcf_real_sequences.fa")
negative_seqs = load_fasta("data/negative_control_sequences.fa")

print("Positive sequences:", len(positive_seqs))
print("Negative sequences:", len(negative_seqs))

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

print("Retraining seed=13 model...")
for epoch in range(800):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train_t).squeeze()
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()

print("Retraining complete, final loss:", loss.item())

def fast_scan(seq, filter_length=19):
    seq = seq.upper()
    if len(seq) < filter_length:
        return -999
    onehot = one_hot_encode(seq)
    onehot_t = torch.tensor(onehot, dtype=torch.float32).T.unsqueeze(0)
    with torch.no_grad():
        conv_out = model.conv(onehot_t)
    return conv_out.max().item()

print("Scanning positive sequences...")
positive_scores = np.array([fast_scan(s) for s in positive_seqs])
print("Scanning negative sequences...")
negative_scores = np.array([fast_scan(s) for s in negative_seqs])

np.save("data/phase8_positive_scores.npy", positive_scores)
np.save("data/phase8_negative_scores.npy", negative_scores)
print("Scores saved.")

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve

positive_scores = np.load("data/phase8_positive_scores.npy")
negative_scores = np.load("data/phase8_negative_scores.npy")

all_scores = np.concatenate([positive_scores, negative_scores])
all_labels = np.concatenate([np.ones(len(positive_scores)), np.zeros(len(negative_scores))])

sigmoid_scores = 1 / (1 + np.exp(-all_scores))
predictions = (sigmoid_scores >= 0.5).astype(int)

precision = precision_score(all_labels, predictions)
recall = recall_score(all_labels, predictions)
f1 = f1_score(all_labels, predictions)
auc = roc_auc_score(all_labels, sigmoid_scores)

print()
print("=== Phase 8 Metrics ===")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"AUC:       {auc:.4f}")

tp = np.sum((predictions == 1) & (all_labels == 1))
fp = np.sum((predictions == 1) & (all_labels == 0))
tn = np.sum((predictions == 0) & (all_labels == 0))
fn = np.sum((predictions == 0) & (all_labels == 1))

print()
print(f"True Positives:  {tp}")
print(f"False Positives: {fp}")
print(f"True Negatives:  {tn}")
print(f"False Negatives: {fn}")
