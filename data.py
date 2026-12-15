"""CUK-IMHANS loading and preprocessing, as described in Section 2.2 of the revised manuscript.

Pipeline per recording:
    read EDF -> (optional) drop ECG -> resample to 256 Hz if needed
    -> 50 Hz notch (zero-phase FIR) -> 1-70 Hz band-pass (zero-phase FIR)
    -> non-overlapping 10-s epochs (2560 samples)
    -> channel-wise z-score within each epoch
Each epoch inherits its subject's label (0 = IED-free/control, 1 = epileptic/patient).

Subject/label assignment comes from a CSV (default: <data_dir>/labels.csv):
    file,subject,label
    patient/P01.edf,P01,1
    normal/N01.edf,N01,0
Paths are relative to data_dir. Several files may share one subject id.
Run `python data.py --make-template <data_dir>` to list every EDF and pre-fill a
template; then check and correct the subject and label columns by hand.
"""
import argparse, csv, glob, os, re
import numpy as np

FS = 256
EPOCH_S = 10
ECG_PATTERN = re.compile(r"(ECG|EKG|BP3REF)", re.I)   # CUK-IMHANS stores ECG as "BP3REF"


def preprocess_file(path, eeg_only=False, notch=True, l_freq=1.0, h_freq=70.0, epoch_s=EPOCH_S):
    import mne
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if eeg_only:
        drop = [c for c in raw.ch_names if ECG_PATTERN.search(c)]
        if drop:
            raw.drop_channels(drop)
    if abs(raw.info["sfreq"] - FS) > 1e-6:
        raw.resample(FS, verbose="ERROR")
    if notch:
        raw.notch_filter(50.0, phase="zero", verbose="ERROR")
    raw.filter(l_freq, h_freq, method="fir", phase="zero", verbose="ERROR")
    data = raw.get_data().astype(np.float32)                 # (channels, samples)
    n = epoch_s * FS
    n_ep = data.shape[1] // n                                  # drop incomplete tail
    if n_ep == 0:
        return np.empty((0, n, data.shape[0]), np.float32), raw.ch_names
    ep = data[:, : n_ep * n].reshape(data.shape[0], n_ep, n).transpose(1, 2, 0)  # (epochs, time, channels)
    mu = ep.mean(axis=1, keepdims=True)
    sd = ep.std(axis=1, keepdims=True) + 1e-8
    return ((ep - mu) / sd).astype(np.float32), raw.ch_names


def load_dataset(data_dir, labels_csv=None, eeg_only=False, notch=True, cache=True):
    """Return X (N, 2560, C), y (N,), groups (N,) subject ids, and a per-subject summary."""
    labels_csv = labels_csv or os.path.join(data_dir, "labels.csv")
    tag = f"{'eeg' if eeg_only else 'all'}_{'notch' if notch else 'nonotch'}"
    cache_path = os.path.join(data_dir, f"_cache_{tag}.npz")
    if cache and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        return z["X"], z["y"], z["groups"], z["summary"].item()
    rows = list(csv.DictReader(open(labels_csv)))
    Xs, ys, gs, summary, n_ch = [], [], [], {}, None
    for r in rows:
        ep, chs = preprocess_file(os.path.join(data_dir, r["file"]), eeg_only, notch)
        if n_ch is None:
            n_ch = ep.shape[2]
        if ep.shape[2] != n_ch:
            raise ValueError(f"{r['file']}: {ep.shape[2]} channels, expected {n_ch} ({chs})")
        lab = int(r["label"])
        Xs.append(ep); ys.append(np.full(len(ep), lab, np.int8)); gs.append(np.full(len(ep), r["subject"]))
        s = summary.setdefault(r["subject"], {"label": lab, "epochs": 0, "minutes": 0.0})
        s["epochs"] += len(ep); s["minutes"] += len(ep) * EPOCH_S / 60
        print(f"{r['file']}: {len(ep)} epochs, {ep.shape[2]} channels")
    X, y, groups = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
    if cache:
        np.savez(cache_path, X=X, y=y, groups=groups, summary=np.array(summary, dtype=object))
    return X, y, groups, summary


def make_template(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.edf"), recursive=True)
                   + glob.glob(os.path.join(data_dir, "**", "*.EDF"), recursive=True))
    out = os.path.join(data_dir, "labels_template.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "subject", "label"])
        for p in files:
            rel = os.path.relpath(p, data_dir)
            low = rel.lower()
            guess = "1" if re.search(r"epilep|patient|ied|abnormal", low) else (
                    "0" if re.search(r"healthy|normal|control|non", low) else "?")
            w.writerow([rel, os.path.splitext(os.path.basename(p))[0], guess])
    print(f"Wrote {out} with {len(files)} files. Check every subject id and label, then save it as labels.csv.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-template", metavar="DATA_DIR")
    ap.add_argument("--summary", metavar="DATA_DIR", help="preprocess and print the Table 1 numbers")
    ap.add_argument("--eeg-only", action="store_true")
    a = ap.parse_args()
    if a.make_template:
        make_template(a.make_template)
    if a.summary:
        X, y, g, s = load_dataset(a.summary, eeg_only=a.eeg_only)
        print(f"\nSubjects: {len(s)} ({sum(v['label'] for v in s.values())} epileptic / "
              f"{sum(1 - v['label'] for v in s.values())} IED-free)")
        print(f"Total duration: {sum(v['minutes'] for v in s.values()):.1f} min")
        print(f"Epochs N = {len(y)} (control {int((y == 0).sum())} / patient {int((y == 1).sum())})")
        print(f"Tensor X: {X.shape}, {X.nbytes / 1e9:.2f} GB float32")
        for k, v in sorted(s.items()):
            print(f"  {k}: label {v['label']}, {v['epochs']} epochs, {v['minutes']:.1f} min")
