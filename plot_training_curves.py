"""Re-plot Figure 6 (training/validation accuracy and loss) as vector PDF.

Run this on the Keras History of the SAME training runs whose confusion matrices
and Table 3 values are reported. Accepts a CSV (from tf.keras.callbacks.CSVLogger),
a JSON dump of history.history, or a pickle of history.history.

Usage:
    python plot_training_curves.py cnnlstm_history.csv fig6a_cnnlstm_curves.pdf
    python plot_training_curves.py cnngru_history.json fig6b_cnngru_curves.pdf
Put the two PDFs next to the .tex file; the manuscript picks them up automatically.
"""
import sys, json, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(path):
    if path.endswith(".csv"):
        import csv
        rows = list(csv.DictReader(open(path)))
        return {k: [float(r[k]) for r in rows] for k in rows[0] if k != "epoch"}
    if path.endswith(".json"):
        return json.load(open(path))
    return pickle.load(open(path, "rb"))

h = load(sys.argv[1]); out = sys.argv[2]
acc = h.get("accuracy", h.get("acc")); vacc = h.get("val_accuracy", h.get("val_acc"))
ep = range(len(acc))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
a1.plot(ep, acc, color="#1f77b4", lw=1.4, label="Training")
a1.plot(ep, vacc, color="#ff7f0e", lw=1.4, label="Validation")
a1.set(xlabel="Training epoch", ylabel="Accuracy (fraction correct)", title="Accuracy")
a2.plot(ep, h["loss"], color="#1f77b4", lw=1.4, label="Training")
a2.plot(ep, h["val_loss"], color="#ff7f0e", lw=1.4, label="Validation")
a2.set(xlabel="Training epoch", ylabel="Binary cross-entropy loss", title="Loss")
for a in (a1, a2):
    a.grid(alpha=0.3, lw=0.5); a.legend(frameon=False)
fig.tight_layout(); fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=600)
print("saved", out)
