from pyjaspar import jaspardb

jdb = jaspardb(release='JASPAR2024')
motif = jdb.fetch_motif_by_id('MA0139.1')

print("Motif name:", motif.name)
print("Motif ID:", motif.matrix_id)
print("Motif length:", motif.length)
print()

print("Position Frequency Matrix (counts):")
print(motif.counts)
print()

ppm = motif.counts.normalize(pseudocounts=0.5)
print("Position Probability Matrix (PPM):")
print(ppm)
print()

consensus = motif.counts.calculate_consensus()
print("Consensus sequence:", consensus)

import matplotlib.pyplot as plt
import numpy as np

bases = ['A', 'C', 'G', 'T']
colors = {'A': 'green', 'C': 'blue', 'G': 'orange', 'T': 'red'}
positions = range(len(consensus))

fig, ax = plt.subplots(figsize=(12, 4))
bottom = np.zeros(len(consensus))
for base in bases:
    values = np.array(ppm[base])
    ax.bar(positions, values, bottom=bottom, color=colors[base], label=base)
    bottom += values

ax.set_xlabel("Position")
ax.set_ylabel("Frequency")
ax.set_title("CTCF Motif (JASPAR MA0139.1) - Position Frequency Logo")
ax.legend()
plt.tight_layout()
plt.savefig("results/ctcf_motif_logo.png", dpi=150)
print("Saved plot to results/ctcf_motif_logo.png")

np.save("data/ctcf_pfm.npy", np.array([motif.counts[b] for b in bases]))
np.save("data/ctcf_ppm.npy", np.array([ppm[b] for b in bases]))
with open("data/ctcf_consensus.txt", "w") as f:
    f.write(str(consensus))
print("Saved PFM, PPM, and consensus to data/")
