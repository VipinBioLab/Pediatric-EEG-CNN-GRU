"""Training and evaluation (PyTorch) for the revised manuscript (Sections 2.5-2.6, Tables 3-4, Figs. 6-7).

Modes
  holdout : stratified random 80:20 split of epochs (segment-level, as in the original
            submission). The 20% subset is used for validation monitoring and for reporting,
            exactly as described in Section 2.2. -> Table 3, Fig. 6 histories, Fig. 7.
  gkfold  : subject-wise stratified k-fold (default 5). Every child is tested once by a model
            that never saw them. Two training children per fold (one per class) form the
            early-stopping validation set.
  loso    : leave-one-subject-out (21 folds), same inner validation scheme. -> Table 4.

Every run writes to <out>/<mode>_<tag>/ :
  results.json            metrics per model (+ per-child results for gkfold/loso)
  predictions_<model>.npz y, prob, groups for every test epoch (ROC, re-analysis)
  history_<model>*.csv    training histories: epoch, accuracy, loss, val_accuracy, val_loss
  folds_<model>/foldNN.npz  per-fold checkpoints (an interrupted job resumes at the next fold)

Parallel workers: start N processes with --shard 0..N-1 --nshards N (each trains its share of the
fold jobs, e.g. 4 at once on one GPU), then run the same command once without --nshards to combine
the checkpoints. run_experiments.sh does this automatically (WORKERS=4).
  table_rows.tex          LaTeX rows for the manuscript tables

Examples
  python train_eval.py --data-dir data/CUK-IMHANS --mode holdout --epochs 100 --patience 0
  python train_eval.py --data-dir data/CUK-IMHANS --mode loso --eeg-only
"""
import argparse, copy, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit, train_test_split
from data import load_dataset
from models import build_model, count_trainable, MODEL_NAMES


# ----------------------------------------------------------------------------- metrics
def metrics(y, prob, thr=0.5):
    p = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    out = {"accuracy": accuracy_score(y, p) * 100,
           "precision_macro": precision_score(y, p, average="macro", zero_division=0) * 100,
           "recall_macro": recall_score(y, p, average="macro", zero_division=0) * 100,
           "f1_macro": f1_score(y, p, average="macro", zero_division=0) * 100,
           "sensitivity": tp / max(tp + fn, 1) * 100, "specificity": tn / max(tn + fp, 1) * 100,
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["auc"] = float(roc_auc_score(y, prob) * 100) if len(np.unique(y)) == 2 else None
    return out


def bootstrap_ci(y, prob, groups=None, n=2000, seed=0):
    """95% CI of accuracy; resamples children (cluster bootstrap) when groups is given."""
    rng = np.random.default_rng(seed)
    p = (prob >= 0.5).astype(int); acc = []
    if groups is None:
        for _ in range(n):
            i = rng.integers(0, len(y), len(y)); acc.append((y[i] == p[i]).mean())
    else:
        subs = np.unique(groups); idx = {s: np.where(groups == s)[0] for s in subs}
        for _ in range(n):
            i = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))]); acc.append((y[i] == p[i]).mean())
    return [float(np.percentile(acc, 2.5) * 100), float(np.percentile(acc, 97.5) * 100)]


# ----------------------------------------------------------------------------- training
class Data:
    """Holds the epochs as one tensor, on the GPU when it fits (about 1.1 GB), else on the CPU."""
    def __init__(self, X, y, device):
        self.device = device
        self.X = torch.from_numpy(X); self.y = torch.from_numpy(y.astype(np.float32))
        if device.type == "cuda":
            try:
                free, _ = torch.cuda.mem_get_info()
                if free > 3 * self.X.numel() * 4:
                    self.X, self.y = self.X.to(device), self.y.to(device)
            except Exception:
                pass

    def batch(self, idx):
        i = torch.as_tensor(idx, device=self.X.device)
        return self.X[i].to(self.device, non_blocking=True), self.y[i].to(self.device, non_blocking=True)


def seed_all(seed, deterministic=False):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def evaluate(model, D, idx, batch, loss_fn=None):
    model.eval(); probs, loss_sum = [], 0.0
    amp = D.device.type == "cuda" and getattr(D, "amp", False)
    with torch.no_grad(), torch.autocast(device_type=D.device.type, dtype=torch.float16, enabled=amp):
        for s in range(0, len(idx), batch):
            xb, yb = D.batch(idx[s:s + batch]); logit = model(xb).float()
            if loss_fn is not None:
                loss_sum += loss_fn(logit, yb).sum().item()
            probs.append(torch.sigmoid(logit).float().cpu().numpy())
    prob = np.concatenate(probs) if probs else np.zeros(0, np.float32)
    return prob, loss_sum / max(len(idx), 1)


def fit(name, D, y, tr_idx, va_idx, a, log_path, balanced):
    seed_all(a.seed, a.deterministic)
    model = build_model(name, n_channels=D.X.shape[2], dropout=a.dropout).to(D.device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = (torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay) if a.weight_decay > 0
           else torch.optim.Adam(params, lr=a.lr))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    w = torch.ones(2, device=D.device)
    if balanced:
        n0, n1 = (y[tr_idx] == 0).sum(), (y[tr_idx] == 1).sum()
        w = torch.tensor([len(tr_idx) / (2 * max(n0, 1)), len(tr_idx) / (2 * max(n1, 1))],
                         dtype=torch.float32, device=D.device)
    rng = np.random.default_rng(a.seed)
    amp = D.device.type == "cuda" and getattr(a, "amp", False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") \
        else torch.cuda.amp.GradScaler(enabled=amp)
    best, best_state, wait, t0 = np.inf, None, 0, time.time()
    with open(log_path, "w", newline="") as f:
        log = csv.writer(f); log.writerow(["epoch", "accuracy", "loss", "val_accuracy", "val_loss"])
        for ep in range(a.epochs):
            model.train(); order = rng.permutation(tr_idx); tl, tc = 0.0, 0
            for s in range(0, len(order), a.batch):
                xb, yb = D.batch(order[s:s + a.batch])
                with torch.autocast(device_type=D.device.type, dtype=torch.float16, enabled=amp):
                    logit = model(xb).float()
                loss = (bce(logit, yb) * w[yb.long()]).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                tl += loss.item() * len(yb); tc += ((logit.detach() >= 0) == (yb >= 0.5)).sum().item()
            vprob, vloss = evaluate(model, D, va_idx, a.eval_batch, bce)
            vacc = float(((vprob >= 0.5) == y[va_idx]).mean())
            log.writerow([ep, tc / len(order), tl / len(order), vacc, vloss]); f.flush()
            if a.verbose:
                print(f"    epoch {ep + 1}: loss {tl / len(order):.4f} acc {tc / len(order):.4f} "
                      f"val_loss {vloss:.4f} val_acc {vacc:.4f}", flush=True)
            if a.patience > 0:
                if vloss < best - 1e-6:
                    best, wait, best_state = vloss, 0, copy.deepcopy(model.state_dict())
                else:
                    wait += 1
                    if wait >= a.patience:
                        break
    if best_state is not None:
        model.load_state_dict(best_state)                       # restore best weights
    return model, time.time() - t0


def use_balanced(a):
    return a.class_weight == "balanced" or (a.class_weight == "auto" and a.mode != "holdout")


# ----------------------------------------------------------------------------- jobs
def _inner_split(rest, sub_label, seed):
    """Two training children (one per class) for early stopping; the rest for training."""
    rest_y = np.array([sub_label[t] for t in rest])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=2, random_state=seed)
    tr_i, va_i = next(sss.split(rest, rest_y))
    return rest[tr_i], rest[va_i]


def make_splits(a, y, groups):
    """List of (train_indices, test_indices); one split for holdout."""
    if a.mode == "holdout":
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=a.seed)
        return [(tr, te)]
    subs = np.unique(groups)
    if a.mode == "loso":
        return [(np.where(groups != s)[0], np.where(groups == s)[0]) for s in subs]
    sgkf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def ckpt_path(out, name, k):
    return os.path.join(out, f"folds_{name}", f"fold{k:02d}.npz")


def run_job(name, k, tr_all, te_idx, D, y, groups, a, out):
    """Train and test one fold (k = 1..K); result saved as a checkpoint."""
    os.makedirs(os.path.join(out, f"folds_{name}"), exist_ok=True)
    if a.mode == "holdout":                       # original protocol: the 20% set monitors training
        tr, va = tr_all, te_idx
        hist = os.path.join(out, f"history_{name}.csv")
    else:
        sub_label = {s: int(y[groups == s][0]) for s in np.unique(groups)}
        tr_s, va_s = _inner_split(np.unique(groups[tr_all]), sub_label, a.seed + k - 1)
        tr, va = np.where(np.isin(groups, tr_s))[0], np.where(np.isin(groups, va_s))[0]
        hist = os.path.join(out, f"history_{name}_fold{k:02d}.csv")
    m, secs = fit(name, D, y, tr, va, a, hist, use_balanced(a))
    prob, _ = evaluate(m, D, te_idx, a.eval_batch)
    np.savez(ckpt_path(out, name, k), prob=prob, te_idx=te_idx, tr_idx=tr_all, seconds=secs,
             params=count_trainable(m))
    if a.save_models and a.mode == "holdout":
        torch.save(m.state_dict(), os.path.join(out, f"model_{name}.pt"))
    print(f"  [{name}] fold {k} done in {secs / 60:.1f} min: test acc "
          f"{((prob >= 0.5) == y[te_idx]).mean() * 100:.1f}%", flush=True)


def aggregate(name, splits, y, groups, a, out):
    """Combine the fold checkpoints of one model into its result entry."""
    zs = [np.load(ckpt_path(out, name, k)) for k in range(1, len(splits) + 1)]
    if a.mode == "holdout":
        z = zs[0]; te, tr = z["te_idx"], z["tr_idx"]; prob = z["prob"]
        np.savez(os.path.join(out, f"predictions_{name}.npz"), y=y[te], prob=prob, groups=groups[te])
        return metrics(y[te], prob) | {
            "train_seconds": float(z["seconds"]), "n_train": int(len(tr)), "n_test": int(len(te)),
            "trainable_parameters": int(z["params"]),
            "accuracy_95ci_epoch_bootstrap": bootstrap_ci(y[te], prob),
            "children_in_both_sets": int(len(set(groups[tr]) & set(groups[te])))}
    subs = np.unique(groups); sub_label = {s: int(y[groups == s][0]) for s in subs}
    ys, probs, gs, per_subject, fold_acc, secs = [], [], [], {}, [], 0.0
    for k, z in enumerate(zs, start=1):
        te, prob = z["te_idx"], z["prob"]; gte = groups[te]; secs += float(z["seconds"])
        fold_acc.append(float(((prob >= 0.5) == y[te]).mean() * 100))
        for s in np.unique(gte):
            ps = prob[gte == s]
            per_subject[str(s)] = {"label": sub_label[s], "fold": k, "n_epochs": int(len(ps)),
                                   "frac_pred_epileptic": float((ps >= 0.5).mean()),
                                   "mean_prob": float(ps.mean()),
                                   "pred_vote": int((ps >= 0.5).mean() >= 0.5),
                                   "epoch_accuracy": float(((ps >= 0.5) == sub_label[s]).mean() * 100)}
        ys.append(y[te]); probs.append(prob); gs.append(gte)
    yy, pp, gg = map(np.concatenate, (ys, probs, gs))
    np.savez(os.path.join(out, f"predictions_{name}.npz"), y=yy, prob=pp, groups=gg)
    correct = sum(v["label"] == v["pred_vote"] for v in per_subject.values())
    return metrics(yy, pp) | {
        "subjects_correct": int(correct), "n_subjects": len(subs), "n_folds": len(splits),
        "fold_accuracy_mean": float(np.mean(fold_acc)),
        "fold_accuracy_sd": float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else 0.0,
        "accuracy_95ci_child_bootstrap": bootstrap_ci(yy, pp, gg),
        "train_seconds_total": secs, "per_subject": per_subject}


# ----------------------------------------------------------------------------- main
def run_tag(a):
    t = "eeg18" if a.eeg_only else "all19"
    if a.dropout > 0: t += f"_do{a.dropout:g}"
    if a.weight_decay > 0: t += f"_wd{a.weight_decay:g}"
    if a.seed != 42: t += f"_s{a.seed}"
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--labels-csv")
    ap.add_argument("--mode", choices=["holdout", "gkfold", "loso"], required=True)
    ap.add_argument("--folds", type=int, default=5, help="number of folds for --mode gkfold")
    ap.add_argument("--models", nargs="+", default=MODEL_NAMES)
    ap.add_argument("--eeg-only", action="store_true", help="drop the ECG channel (BP3REF) -> 18 inputs")
    ap.add_argument("--no-notch", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25, help="early stopping on val_loss; 0 disables")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.0, help=">0 switches Adam to AdamW")
    ap.add_argument("--class-weight", choices=["auto", "balanced", "none"], default="auto",
                    help="auto = balanced for subject-wise modes, none for holdout")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on the GPU")
    ap.add_argument("--deterministic", action="store_true", help="deterministic cuDNN (slower)")
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is present")
    ap.add_argument("--shard", type=int, default=0, help="worker index (with --nshards)")
    ap.add_argument("--nshards", type=int, default=1,
                    help=">1: this process only trains its share of the folds and saves checkpoints; "
                         "run once more without --nshards to combine them")
    ap.add_argument("--out", default="results")
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    a.amp = device.type == "cuda" and not a.no_amp
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    torch.set_num_threads(max(1, cpus // max(a.nshards, 1)))

    out = os.path.join(a.out, f"{a.mode}{a.folds if a.mode == 'gkfold' else ''}_{run_tag(a)}")
    os.makedirs(out, exist_ok=True)
    res_path = os.path.join(out, "results.json")
    saved = json.load(open(res_path)) if os.path.exists(res_path) and not a.overwrite else {}
    results = saved.get("results", {})
    names = [m for m in a.models if m not in results]
    if not names:
        print(f"All requested models already in {res_path}; nothing to do."); return

    X, y, groups, summary = load_dataset(a.data_dir, a.labels_csv, a.eeg_only, not a.no_notch)
    splits = make_splits(a, y, groups)
    jobs = [(n, k) for n in names for k in range(1, len(splits) + 1)]
    todo = [(n, k) for i, (n, k) in enumerate(jobs)
            if (a.nshards == 1 or i % a.nshards == a.shard)
            and (a.overwrite or not os.path.exists(ckpt_path(out, n, k)))]
    tag = f"worker {a.shard + 1}/{a.nshards}" if a.nshards > 1 else "single process"
    print(f"PyTorch {torch.__version__}; {device}"
          + (f" ({torch.cuda.get_device_name(0)}, AMP {'on' if a.amp else 'off'})" if device.type == "cuda" else "")
          + f"; {tag}; {len(todo)} of {len(jobs)} fold jobs to train", flush=True)
    if todo:
        D = Data(X, y, device); D.amp = a.amp
        if D.X.device.type == "cuda":
            del X                                   # data now lives on the GPU
        for n, k in todo:
            run_job(n, k, *splits[k - 1], D, y, groups, a, out)
    if a.nshards > 1:
        return                                      # the combining pass writes results.json

    for name in names:
        results[name] = r = aggregate(name, splits, y, groups, a, out)
        print(f"== {name} ({a.mode}, {run_tag(a)}): acc {r['accuracy']:.2f}  P {r['precision_macro']:.2f}  "
              f"R {r['recall_macro']:.2f}  F1 {r['f1_macro']:.2f}  AUC {r['auc']:.2f}  sens {r['sensitivity']:.2f}  "
              f"spec {r['specificity']:.2f}"
              + (f"  children {r['subjects_correct']}/{r['n_subjects']}" if a.mode != "holdout" else ""), flush=True)
    json.dump({"settings": vars(a) | {"framework": f"PyTorch {torch.__version__}", "device": str(device)},
               "data_summary": summary, "results": results}, open(res_path, "w"), indent=2, default=str)
    rows = []
    for name, r in results.items():
        row = (f"{name} & {r['accuracy']:.1f} & {r['precision_macro']:.1f} & {r['recall_macro']:.1f} & "
               f"{r['f1_macro']:.1f} & {r['auc']:.1f}")
        row += (f" & {r['subjects_correct']}/{r['n_subjects']} \\\\" if a.mode != "holdout" else " \\\\")
        rows.append(row)
    open(os.path.join(out, "table_rows.tex"), "w").write("\n".join(rows) + "\n")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
