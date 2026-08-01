import numpy as np

X = np.load("data/ctcf_synthetic_X.npy")
y = np.load("data/ctcf_synthetic_y.npy")

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)

X_flat = X.reshape(X.shape[0], -1)
print("Flattened X shape:", X_flat.shape)

np.random.seed(42)
n_samples = X_flat.shape[0]
indices = np.random.permutation(n_samples)

split = int(0.8 * n_samples)
train_idx, test_idx = indices[:split], indices[split:]

X_train, y_train = X_flat[train_idx], y[train_idx]
X_test, y_test = X_flat[test_idx], y[test_idx]

print("Train set:", X_train.shape, y_train.shape)
print("Test set:", X_test.shape, y_test.shape)

n_features = X_train.shape[1]
weights = np.random.randn(n_features) * 0.01
bias = 0.0

print("Weights shape:", weights.shape)
print("Initial bias:", bias)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def forward_pass(X, weights, bias):
    z = np.dot(X, weights) + bias
    return sigmoid(z)

def compute_loss(y_true, y_pred):
    epsilon = 1e-8
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return loss

def compute_gradients(X, y_true, y_pred):
    n = X.shape[0]
    error = y_pred - y_true
    dw = np.dot(X.T, error) / n
    db = np.mean(error)
    return dw, db

y_pred_initial = forward_pass(X_train, weights, bias)
initial_loss = compute_loss(y_train, y_pred_initial)
print("Initial loss (before training):", initial_loss)

learning_rate = 0.1
n_epochs = 500

print()
print("Starting training...")
for epoch in range(n_epochs):
    y_pred = forward_pass(X_train, weights, bias)
    loss = compute_loss(y_train, y_pred)
    dw, db = compute_gradients(X_train, y_train, y_pred)
    weights -= learning_rate * dw
    bias -= learning_rate * db

    if epoch % 50 == 0:
        print(f"Epoch {epoch}: loss = {loss:.4f}")

final_train_pred = forward_pass(X_train, weights, bias)
final_train_loss = compute_loss(y_train, final_train_pred)
print()
print("Final training loss:", final_train_loss)

test_pred = forward_pass(X_test, weights, bias)
test_pred_labels = (test_pred >= 0.5).astype(int)
test_accuracy = np.mean(test_pred_labels == y_test)

print("Test accuracy:", round(test_accuracy * 100, 2), "%")

print()
print("Trying longer training with tuned learning rate...")

np.random.seed(42)
weights2 = np.random.randn(n_features) * 0.01
bias2 = 0.0

learning_rate2 = 0.5
n_epochs2 = 3000

for epoch in range(n_epochs2):
    y_pred2 = forward_pass(X_train, weights2, bias2)
    loss2 = compute_loss(y_train, y_pred2)
    dw2, db2 = compute_gradients(X_train, y_train, y_pred2)
    weights2 -= learning_rate2 * dw2
    bias2 -= learning_rate2 * db2

    if epoch % 300 == 0:
        print(f"Epoch {epoch}: loss = {loss2:.4f}")

final_loss2 = compute_loss(y_train, forward_pass(X_train, weights2, bias2))
print("Final training loss:", final_loss2)

test_pred2 = forward_pass(X_test, weights2, bias2)
test_pred_labels2 = (test_pred2 >= 0.5).astype(int)
test_accuracy2 = np.mean(test_pred_labels2 == y_test)
print("Test accuracy (tuned):", round(test_accuracy2 * 100, 2), "%")
