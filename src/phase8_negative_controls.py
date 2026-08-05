import subprocess
import os

chr9_fai = "data/chr9.fa.fai"
if not os.path.exists(chr9_fai):
    print("chr9.fa.fai not found — need to index chr9.fa first")
else:
    print("Found chr9.fa.fai, proceeding")

cmd = [
    "bedtools", "shuffle",
    "-i", "data/ctcf_top500_peaks.bed",
    "-g", "data/chr9.fa.fai",
    "-excl", "data/ctcf_top500_peaks.bed",
    "-noOverlapping",
    "-chrom"
]

with open("data/negative_control_regions.bed", "w") as out:
    result = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE, text=True)

if result.returncode != 0:
    print("Error:", result.stderr)
else:
    print("Negative control regions saved to data/negative_control_regions.bed")
