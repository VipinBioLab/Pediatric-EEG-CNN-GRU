"""Collect all experiment outputs into manuscript-ready tables, figures and a numbers sheet.

Usage:  python make_report.py --results results --out report
Reads whatever runs exist under --results (holdout*, gkfold*, loso*, complexity_*), so it can
be run at any time, also while later stages are still pending.

Writes to --out:
  MANUSCRIPT_NUMBERS.md                every number the manuscript needs, by table/section
  table3_holdout.tex / .csv            segment-level hold-out results (Table 3)
  table4_subjectwise_<run>.tex / .csv  LOSO / 5-fold results (Table 4), one per configuration
  table5_complexity.tex / .csv         parameters, FLOPs, latency, throughput (Table 5)
  fig6a_cnnlstm_curves.pdf, fig6b_cnngru_curves.pdf   training curves (Figure 6)
  fig7a_cm_cnnlstm.pdf, fig7b_cm_cnngru.pdf           confusion matrices (Figure 7)
  cv_summary_<run>_<model>.png/.pdf    confusion matrix + per-child votes + fold curves
  roc_<run>.pdf                        ROC curves of all models for each run
"""
import argparse, csv, glob, json, os, subprocess, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["LSTM", "GRU", "1D-CNN-LSTM", "1D-CNN-GRU"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def load_runs(root):
    runs = {}
    for p in sorted(glob.glob(os.path.join(root, "*", "results.json"))):
        runs[os.path.basename(os.path.dirname(p))] = (os.path.dirname(p), json.load(open(p)))
    return runs


def f1(x):
    return "--" if x is None else f"{x:.1f}"


def write_table(path, header, rows):
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    cols = "l" + "c" * (len(header) - 1)
    esc = lambda v: str(v).replace("%", "\\%")
    tex = ["\\begin{tabular}{" + cols + "}", "\\toprule", " & ".join(map(esc, header)) + " \\\\", "\\midrule"]
    tex += [" & ".join(map(esc, r)) + " \\\\" for r in rows] + ["\\bottomrule", "\\end{tabular}"]
    open(path + ".tex", "w").write("\n".join(tex) + "\n")


def confusion_pdf(cm, title, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Control (0)", "Patient (1)"])
    ax.set_yticks([0, 1], ["Control (0)", "Patient (1)"], rotation=90, va="center")
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title(f"{title} (n = {cm.sum():,} segments)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Number of segments")
    fig.tight_layout(); fig.savefig(path); fig.savefig(path.replace(".pdf", ".png"), dpi=300); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.results)
    md = ["# Numbers for the revised manuscript (FRAOPE-D-25-01168)", "",
          f"Generated from `{a.results}`. Runs found: {', '.join(runs) or 'none'}.", ""]

    # ---- data summary (Table 1)
    for name, (d, js) in runs.items():
        s = js.get("data_summary")
        if s:
            n0 = sum(v["epochs"] for v in s.values() if v["label"] == 0)
            n1 = sum(v["epochs"] for v in s.values() if v["label"] == 1)
            mins = sum(v["minutes"] for v in s.values())
            md += ["## Table 1 / Section 2.1 (data)", "",
                   f"- Children used: {len(s)} ({sum(v['label'] for v in s.values())} epileptic / "
                   f"{sum(1 - v['label'] for v in s.values())} IED-free)",
                   f"- Total duration analysed: {mins:.1f} min ({mins / 60:.1f} h)",
                   f"- Epochs N = {n0 + n1:,} (control {n0:,} / patient {n1:,})", ""]
            break

    # ---- Table 3: holdout
    for name, (d, js) in runs.items():
        if not name.startswith("holdout"):
            continue
        R = js["results"]; rows = []
        for m in [m for m in ORDER if m in R]:
            r = R[m]
            rows.append([m, f1(r["accuracy"]), f1(r["precision_macro"]), f1(r["recall_macro"]), f1(r["f1_macro"]),
                         f1(r["auc"]), f1(r["sensitivity"]), f1(r["specificity"]),
                         "{:.1f}--{:.1f}".format(*r["accuracy_95ci_epoch_bootstrap"])])
        write_table(os.path.join(a.out, f"table3_{name}"),
                    ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "Sensitivity", "Specificity", "Acc. 95% CI"], rows)
        md += [f"## Table 3: segment-level hold-out (`{name}`)", "",
               "| Model | Acc | P | R | F1 | AUC | Sens | Spec | TN/FP/FN/TP | children in both sets |", "|---|---|---|---|---|---|---|---|---|---|"]
        for m in [m for m in ORDER if m in R]:
            r = R[m]
            md.append(f"| {m} | {f1(r['accuracy'])} | {f1(r['precision_macro'])} | {f1(r['recall_macro'])} | "
                      f"{f1(r['f1_macro'])} | {f1(r['auc'])} | {f1(r['sensitivity'])} | {f1(r['specificity'])} | "
                      f"{r['tn']}/{r['fp']}/{r['fn']}/{r['tp']} | {r['children_in_both_sets']} |")
        md.append("")
        # Figures 6 and 7 from the holdout run of the main channel setting
        for m, tag in [("1D-CNN-LSTM", "a_cnnlstm"), ("1D-CNN-GRU", "b_cnngru")]:
            h = os.path.join(d, f"history_{m}.csv")
            if os.path.exists(h):
                subprocess.run([sys.executable, os.path.join(HERE, "plot_training_curves.py"), h,
                                os.path.join(a.out, f"fig6{tag}_curves_{name}.pdf")], check=False)
            if m in R:
                r = R[m]
                confusion_pdf(np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]]), m,
                              os.path.join(a.out, f"fig7{tag[0]}_cm_{tag[2:]}_{name}.pdf"))

    # ---- Table 4: subject-wise runs
    for name, (d, js) in runs.items():
        if not (name.startswith("loso") or name.startswith("gkfold") or name.startswith("nested")):
            continue
        R = js["results"]; rows = []
        md += [f"## Table 4: subject-wise `{name}`", "",
               "| Model | Acc | P | R | F1 | AUC | Sens | Spec | children correct | fold acc mean±SD | acc 95% CI (child bootstrap) |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in [m for m in ORDER if m in R]:
            r = R[m]
            ci = "{:.1f}--{:.1f}".format(*r["accuracy_95ci_child_bootstrap"])
            rows.append([m, f1(r["accuracy"]), f1(r["precision_macro"]), f1(r["recall_macro"]), f1(r["f1_macro"]),
                         f1(r["auc"]), f1(r["sensitivity"]), f1(r["specificity"]),
                         f"{r['subjects_correct']}/{r['n_subjects']}", ci])
            md.append(f"| {m} | {f1(r['accuracy'])} | {f1(r['precision_macro'])} | {f1(r['recall_macro'])} | {f1(r['f1_macro'])} | "
                      f"{f1(r['auc'])} | {f1(r['sensitivity'])} | {f1(r['specificity'])} | {r['subjects_correct']}/{r['n_subjects']} | "
                      f"{r['fold_accuracy_mean']:.1f} ± {r['fold_accuracy_sd']:.1f} | {ci} |")
            subprocess.run([sys.executable, os.path.join(HERE, "plot_cv_summary.py"), d, m,
                            os.path.join(a.out, f"cv_summary_{name}_{m}.png")], check=False)
        write_table(os.path.join(a.out, f"table4_{name}"),
                    ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "Sensitivity", "Specificity", "Children correct", "Acc. 95% CI"], rows)
        wrong = {m: sorted([s for s, v in R[m]["per_subject"].items() if v["pred_vote"] != v["label"]])
                 for m in R if "per_subject" in R[m]}
        md += ["", "Misclassified children: " + "; ".join(f"{m}: {', '.join(w) or 'none'}" for m, w in wrong.items()), ""]
        for m in [m for m in ORDER if m in R and "chosen_hyperparameters" in R[m]]:
            md += [f"Hyperparameters chosen by nested Optuna for {m} (one row per outer fold):", "",
                   "| Outer fold | Test children | Best inner AUC | Learning rate | Batch | Dropout | Weight decay |",
                   "|---|---|---|---|---|---|---|"]
            md += [f"| {c['fold']} | {', '.join(c['test_children'])} | {c['best_inner_auc']:.3f} | {c['lr']:.2e} | "
                   f"{c['batch']} | {c['dropout']:.2f} | {c['weight_decay']:.1e} |" for c in R[m]["chosen_hyperparameters"]]
            md.append("")

    # ---- ROC curves per run
    for name, (d, js) in runs.items():
        files = {m: os.path.join(d, f"predictions_{m}.npz") for m in ORDER}
        files = {m: f for m, f in files.items() if os.path.exists(f)}
        if not files:
            continue
        fig, ax = plt.subplots(figsize=(4.2, 4))
        for m, f in files.items():
            z = np.load(f); fpr, tpr, _ = roc_curve(z["y"], z["prob"])
            ax.plot(fpr, tpr, lw=1.6, label=f"{m} (AUC {js['results'][m]['auc']:.1f})")
        ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
        ax.set(xlabel="False-positive rate (1 - specificity)", ylabel="True-positive rate (sensitivity)", title=name)
        ax.legend(fontsize=8, frameon=False, loc="lower right"); fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"roc_{name}.pdf")); fig.savefig(os.path.join(a.out, f"roc_{name}.png"), dpi=200); plt.close(fig)

    # ---- Table 5: complexity
    for p in sorted(glob.glob(os.path.join(a.results, "complexity_*_results.json"))):
        js = json.load(open(p)); tag = os.path.basename(p).replace("_results.json", "")
        rows = []
        for r in js["results"]:
            row = [r["model"], f"{r['params']:,}", f"{r['MACs_M']:.2f}", f"{r['FLOPs_M']:.2f}"]
            for dev in ("gpu", "cpu"):
                if f"{dev}_latency_ms" in r:
                    row += [f"{r[dev + '_latency_ms']:.2f}", f"{r[dev + '_throughput_epochs_per_s']:,.0f}"]
            rows.append(row)
        head = ["Model", "Parameters", "MACs (M)", "FLOPs (M)"]
        for dev in ("gpu", "cpu"):
            if f"{dev}_latency_ms" in js["results"][0]:
                head += [f"{dev.upper()} latency (ms)", f"{dev.upper()} throughput (segments/s)"]
        write_table(os.path.join(a.out, f"table5_{tag}"), head, rows)
        env = js["environment"]
        md += [f"## Table 5: computational complexity (`{tag}`)", "",
               f"Hardware: CPU {env['cpu']} ({env.get('cpu_threads_used', env['cpu_count'])} threads used); "
               f"GPUs {env.get('gpu_details') or env['gpus'] or 'none'}; "
               f"{env.get('framework') or 'TensorFlow ' + env.get('tensorflow', '?')}; CUDA {env.get('cuda')}; "
               f"runs {js['settings']['runs']}, warm-up {js['settings']['warmup']}, batch {js['settings']['batch']}", "",
               "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        md += ["| " + " | ".join(r) + " |" for r in rows] + [""]

    open(os.path.join(a.out, "MANUSCRIPT_NUMBERS.md"), "w").write("\n".join(md) + "\n")
    print(f"Report written to {a.out}/ (see MANUSCRIPT_NUMBERS.md)")


if __name__ == "__main__":
    main()
