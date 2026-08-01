import numpy as np

X = np.load("data/ctcf_synthetic_X.npy")
y = np.load("data/ctcf_synthetic_y.npy")

np.random.seed(42)
n_samples = X.shape[0]
indices = np.random.permutation(n_samples)
split = int(0.8 * n_samples)
train_idx, test_idx = indices[:split], indices[split:]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("Train set:", X_train.shape, y_train.shape)
print("Test set:", X_test.shape, y_test.shape)

filter_length = 19
n_bases = 4

np.random.seed(42)
filt = np.random.randn(filter_length, n_bases) * 0.1
bias = 0.0

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def conv_forward(seq_onehot, filt):
    seq_len = seq_onehot.shape[0]
    filt_len = filt.shape[0]
    n_positions = seq_len - filt_len + 1
    activations = np.zeros(n_positions)
    for i in range(n_positions):
        window = seq_onehot[i:i+filt_len, :]
        activations[i] = np.sum(window * filt)
    return activations

def forward_batch(X_batch, filt, bias):
    batch_size = X_batch.shape[0]
    max_activations = np.zeros(batch_size)
    max_positions = np.zeros(batch_size, dtype=int)
    for i in range(batch_size):
        acts = conv_forward(X_batch[i], filt)
        max_positions[i] = np.argmax(acts)
        max_activations[i] = acts[max_positions[i]]
    z = max_activations + bias
    return sigmoid(z), max_positions

def compute_loss(y_true, y_pred):
    epsilon = 1e-8
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

y_pred_initial, _ = forward_batch(X_train, filt, bias)
initial_loss = compute_loss(y_train, y_pred_initial)
print("Initial loss (before training):", initial_loss)

def compute_gradients(X_batch, y_true, y_pred, max_positions, filt):
    batch_size = X_batch.shape[0]
    filt_len = filt.shape[0]
    error = y_pred - y_true

    d_filt = np.zeros_like(filt)
    for i in range(batch_size):
        pos = max_positions[i]
        window = X_batch[i][pos:pos+filt_len, :]
        d_filt += error[i] * window

    d_filt /= batch_size
    d_bias = np.mean(error)
    return d_filt, d_bias

learning_rate = 0.5
n_epochs = 200

print()
print("Starting training...")
for epoch in range(n_epochs):
    y_pred, max_positions = forward_batch(X_train, filt, bias)
    loss = compute_loss(y_train, y_pred)
    d_filt, d_bias = compute_gradients(X_train, y_train, y_pred, max_positions, filt)
    filt -= learning_rate * d_filt
    bias -= learning_rate * d_bias

    if epoch % 20 == 0:
        print(f"Epoch {epoch}: loss = {loss:.4f}")

final_pred, _ = forward_batch(X_train, filt, bias)
final_loss = compute_loss(y_train, final_pred)
print()
print("Final training loss:", final_loss)

test_pred, _ = forward_batch(X_test, filt, bias)
test_pred_labels = (test_pred >= 0.5).astype(int)
test_accuracy = np.mean(test_pred_labels == y_test)
print("Test accuracy:", round(test_accuracy * 100, 2), "%")

import matplotlib.pyplot as plt

bases = ['A', 'C', 'G', 'T']

learned_consensus = ""
for pos in range(filt.shape[0]):
    best_base_idx = np.argmax(filt[pos])
    learned_consensus += bases[best_base_idx]

print()
print("Learned filter consensus:", learned_consensus)

real_consensus = open("data/ctcf_consensus.txt").read().strip().upper()
print("Real JASPAR consensus:  ", real_consensus)

matches = sum(1 for a, b in zip(learned_consensus, real_consensus) if a == b)
print(f"Position match: {matches}/{len(real_consensus)}")

fig, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(filt.T, cmap='RdBu_r', aspect='auto')
ax.set_yticks(range(4))
ax.set_yticklabels(bases)
ax.set_xlabel("Position")
ax.set_title("Learned Convolutional Filter Weights (Phase 4)")
plt.colorbar(im, ax=ax, label="Weight")
plt.tight_layout()
plt.savefig("results/phase4_learned_filter.png", dpi=150)
print("Saved plot to results/phase4_learned_filter.png")
