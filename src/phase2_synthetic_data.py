import numpy as np

ppm = np.load("data/ctcf_ppm.npy")
bases = ['A', 'C', 'G', 'T']
motif_length = ppm.shape[1]

print("Loaded PPM shape:", ppm.shape)
print("Motif length:", motif_length)

def sample_motif_instance(ppm):
    seq = ""
    for pos in range(ppm.shape[1]):
        probs = ppm[:, pos]
        base = np.random.choice(bases, p=probs)
        seq += base
    return seq

def random_background(length):
    return "".join(np.random.choice(bases, size=length))

def generate_positive_sequence(total_length, ppm):
    motif_len = ppm.shape[1]
    motif_instance = sample_motif_instance(ppm)
    insert_pos = np.random.randint(0, total_length - motif_len + 1)
    left = random_background(insert_pos)
    right = random_background(total_length - insert_pos - motif_len)
    return left + motif_instance + right

def generate_negative_sequence(total_length):
    return random_background(total_length)

np.random.seed(42)
n_samples = 2000
seq_length = 100

positive_seqs = [generate_positive_sequence(seq_length, ppm) for _ in range(n_samples)]
negative_seqs = [generate_negative_sequence(seq_length) for _ in range(n_samples)]

print("Example positive sequence:", positive_seqs[0])
print("Example negative sequence:", negative_seqs[0])

def one_hot_encode(seq):
    mapping = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1]}
    return np.array([mapping[base] for base in seq])

X_positive = np.array([one_hot_encode(s) for s in positive_seqs])
X_negative = np.array([one_hot_encode(s) for s in negative_seqs])

print("One-hot encoded shape (positive):", X_positive.shape)
print("One-hot encoded shape (negative):", X_negative.shape)

def gc_content(seq):
    return (seq.count('G') + seq.count('C')) / len(seq)

gc_positive = np.mean([gc_content(s) for s in positive_seqs])
gc_negative = np.mean([gc_content(s) for s in negative_seqs])

print()
print("Average GC content (positive):", round(gc_positive, 4))
print("Average GC content (negative):", round(gc_negative, 4))
print("Difference:", round(abs(gc_positive - gc_negative), 4))

X = np.concatenate([X_positive, X_negative], axis=0)
y = np.concatenate([np.ones(len(X_positive)), np.zeros(len(X_negative))])

shuffle_idx = np.random.permutation(len(X))
X = X[shuffle_idx]
y = y[shuffle_idx]

print()
print("Final dataset shape:", X.shape)
print("Labels shape:", y.shape)

np.save("data/ctcf_synthetic_X.npy", X)
np.save("data/ctcf_synthetic_y.npy", y)
print("Saved dataset to data/ctcf_synthetic_X.npy and data/ctcf_synthetic_y.npy")
