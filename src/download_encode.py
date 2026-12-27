"""Download the real-validation inputs for phases 7-8.

Positives: top 500 chr9 peaks by signal value from ENCODE experiment
ENCSR000DWE (CTCF TF ChIP-seq, K562), optimal IDR thresholded peaks
file ENCFF843VHC (GRCh38). Each positive sequence is the 100 bp window
centred on the peak summit. Negatives: 500 seeded random 100 bp chr9
windows that do not overlap any chr9 peak in that file and contain no N.
Genome: UCSC hg38 chr9.
"""
import gzip, os, urllib.request
import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
PEAKS_URL = "https://www.encodeproject.org/files/ENCFF843VHC/@@download/ENCFF843VHC.bed.gz"
CHR9_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr9.fa.gz"

def fetch(url, name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path

def main():
    os.makedirs(DATA, exist_ok=True)
    peaks_path = fetch(PEAKS_URL, "ENCFF843VHC.bed.gz")
    chr9_path = fetch(CHR9_URL, "chr9.fa.gz")
    seq = []
    with gzip.open(chr9_path, "rt") as fh:
        for line in fh:
            if not line.startswith(">"):
                seq.append(line.strip().upper())
    chr9 = "".join(seq)
    peaks = []
    with gzip.open(peaks_path, "rt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if p[0] == "chr9":
                peaks.append((int(p[1]), int(p[2]), float(p[6]), int(p[9])))
    top = sorted(peaks, key=lambda x: -x[2])[:500]
    positives = [chr9[s + off - 50:s + off + 50] for s, e, sig, off in top]
    starts = np.array(sorted(s for s, e, _, _ in peaks))
    ends = np.array([e for s, e in sorted((s, e) for s, e, _, _ in peaks)])
    rng = np.random.RandomState(42)
    negatives, coords = [], []
    while len(negatives) < 500:
        centre = rng.randint(1000, len(chr9) - 1000)
        a, b = centre - 50, centre + 50
        i = np.searchsorted(starts, b)
        if i > 0 and ends[i - 1] > a:
            continue
        window = chr9[a:b]
        if "N" in window:
            continue
        negatives.append(window); coords.append((a, b))
    with open(os.path.join(DATA, "ctcf_real_sequences.fa"), "w") as fh:
        for i, s in enumerate(positives):
            fh.write(f">peak_{i}\n{s}\n")
    with open(os.path.join(DATA, "negative_control_sequences.fa"), "w") as fh:
        for i, s in enumerate(negatives):
            fh.write(f">neg_{i}\n{s}\n")
    with open(os.path.join(DATA, "ctcf_top500_peaks.bed"), "w") as fh:
        for s, e, sig, off in top:
            fh.write(f"chr9\t{s}\t{e}\t.\t{sig}\t.\t{off}\n")
    with open(os.path.join(DATA, "negative_control_regions.bed"), "w") as fh:
        for a, b in coords:
            fh.write(f"chr9\t{a}\t{b}\n")
    print(f"Wrote {len(positives)} positive and {len(negatives)} negative 100 bp sequences")

if __name__ == "__main__":
    main()
