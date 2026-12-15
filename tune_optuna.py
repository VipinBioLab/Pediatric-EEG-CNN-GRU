"""Nested, subject-wise hyperparameter tuning with Optuna (PyTorch).

Why nested: if hyperparameters were tuned on all 21 children and then evaluated by cross-
validation on the same children, the test children would influence the choice (information
leak). Here every outer test fold is held out from its own tuning:

  outer loop  (subject-wise 5-fold, or LOSO with --outer loso)
    |-- Optuna study on the OUTER-TRAINING children only
    |     each trial = inner subject-wise k-fold CV (default 3) over those children;
    |     objective  = mean inner-fold AUC (higher is better); median pruning after each inner fold
    |-- retrain with the best trial's hyperparameters on the outer-training children
    |     (early stopping on two of them, as in train_eval.py)
    `-- test once on the outer test children
The reported metrics pool the outer test predictions (same format as train_eval.py, so
make_report.py includes them as Table 4 rows).

Tuned (architecture fixed as in the paper, so parameter counts stay as in Table 2):
  learning rate   log-uniform 1e-4 .. 3e-3
  batch size      {16, 32, 64}
  dropout         0.0 .. 0.5 (after the recurrent layer and after FC1)
  weight decay    log-uniform 1e-6 .. 1e-2 (AdamW)
Training in every trial and in the final fits: up to 100 epochs, early stopping after 25 epochs
without improvement of the validation loss (best weights restored), class-balanced loss.

Parallel: --shard i --nshards N gives each of N worker processes a share of the outer folds
(run_experiments.sh starts them together on one GPU and then combines the results).

Resumable: each outer fold has its own SQLite study (results/<run>/optuna_fold<k>.db); trials
interrupted by a job time limit are marked failed and the study continues until --trials
trials are complete or pruned (default 20 per outer fold). Finished outer folds are checkpointed.

Examples
  python tune_optuna.py --data-dir data/CUK-IMHANS --eeg-only --models 1D-CNN-GRU --trials 30
  python tune_optuna.py --data-dir data/CUK-IMHANS --eeg-only --models 1D-CNN-GRU 1D-CNN-LSTM
"""
import argparse, json, os, time, types, warnings
import numpy as np
import optuna
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from data import load_dataset
from models import MODEL_NAMES
from train_eval import Data, fit, evaluate, metrics, bootstrap_ci, _inner_split

SPACE = {"lr": (1e-4, 3e-3), "batch": [16, 32, 64], "dropout": (0.0, 0.5), "weight_decay": (1e-6, 1e-2)}


def suggest(trial):
    return {"lr": trial.suggest_float("lr", *SPACE["lr"], log=True),
            "batch": trial.suggest_categorical("batch", SPACE["batch"]),
            "dropout": trial.suggest_float("dropout", *SPACE["dropout"]),
            "weight_decay": trial.suggest_float("weight_decay", *SPACE["weight_decay"], log=True)}


def train_args(a, hp, seed):
    """Namespace understood by train_eval.fit()."""
    return types.SimpleNamespace(lr=hp["lr"], batch=hp["batch"], dropout=hp["dropout"],
                                 weight_decay=hp["weight_decay"], epochs=a.epochs, patience=a.patience,
                                 seed=seed, deterministic=False, eval_batch=a.eval_batch,
                                 mode="gkfold", class_weight="balanced", verbose=False, amp=a.amp)


def outer_splits(y, groups, a):
    subs = np.unique(groups)
    if a.outer == "loso":
        return [(np.where(groups != s)[0], np.where(groups == s)[0]) for s in subs]
    sgkf = StratifiedGroupKFold(n_splits=a.outer_folds, shuffle=True, random_state=a.seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def tune_fold(name, D, y, groups, tr_idx, a, run_dir, k):
    """Optuna study using only the outer-training children (tr_idx)."""
    g_tr = groups[tr_idx]; y_tr = y[tr_idx]
    sgkf = StratifiedGroupKFold(n_splits=a.inner_folds, shuffle=True, random_state=a.seed + 100 + k)
    inner = [(tr_idx[i], tr_idx[j]) for i, j in sgkf.split(np.zeros(len(tr_idx)), y_tr, g_tr)]
    log_dir = os.path.join(run_dir, f"trial_histories_{name}"); os.makedirs(log_dir, exist_ok=True)

    def objective(trial):
        hp = suggest(trial); aucs = []
        for j, (itr, iva) in enumerate(inner):
            m, _ = fit(name, D, y, itr, iva, train_args(a, hp, a.seed + j),
                       os.path.join(log_dir, f"fold{k:02d}_trial{trial.number:03d}_inner{j + 1}.csv"), True)
            prob, _ = evaluate(m, D, iva, a.eval_batch)
            aucs.append(roc_auc_score(y[iva], prob) if len(np.unique(y[iva])) == 2 else 0.5)
            trial.report(float(np.mean(aucs)), j)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(aucs))

    db = os.path.join(run_dir, f"optuna_{name}_fold{k:02d}.db")
    storage = optuna.storages.RDBStorage(f"sqlite:///{db}", heartbeat_interval=60, grace_period=180)
    study = optuna.create_study(study_name=f"{name}_fold{k}", storage=storage, load_if_exists=True,
                                direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=a.seed + k, n_startup_trials=8),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    optuna.storages.fail_stale_trials(study)
    done = lambda: sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
                       for t in study.trials)
    while done() < a.trials:
        study.optimize(objective, n_trials=a.trials - done(), catch=(RuntimeError,))
    return study


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--labels-csv")
    ap.add_argument("--models", nargs="+", default=["1D-CNN-GRU", "1D-CNN-LSTM"], choices=MODEL_NAMES)
    ap.add_argument("--eeg-only", action="store_true")
    ap.add_argument("--outer", choices=["gkfold", "loso"], default="gkfold")
    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--trials", type=int, default=20, help="Optuna trials per outer fold")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on the GPU")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1,
                    help=">1: this process only handles its share of the outer folds (checkpoints only); "
                         "run once more without --nshards to combine them")
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    a.amp = device.type == "cuda" and not a.no_amp
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    torch.set_num_threads(max(1, cpus // max(a.nshards, 1)))
    print(f"PyTorch {torch.__version__}, Optuna {optuna.__version__}; device {device}", flush=True)
    tag = ("eeg18" if a.eeg_only else "all19")
    outer_name = f"{a.outer}{a.outer_folds if a.outer == 'gkfold' else ''}"
    run_dir = os.path.join(a.out, f"nested-optuna-{outer_name}_{tag}")
    os.makedirs(run_dir, exist_ok=True)
    res_path = os.path.join(run_dir, "results.json")
    results = json.load(open(res_path))["results"] if os.path.exists(res_path) else {}

    X, y, groups, summary = load_dataset(a.data_dir, a.labels_csv, a.eeg_only, True)
    D = Data(X, y, device); D.amp = a.amp
    subs = np.unique(groups); sub_label = {s: int(y[groups == s][0]) for s in subs}
    splits = outer_splits(y, groups, a)
    jobs = [(n, k) for n in a.models if n not in results for k in range(1, len(splits) + 1)]
    mine = {j for i, j in enumerate(jobs) if a.nshards == 1 or i % a.nshards == a.shard}
    print(f"X {X.shape}; {len(splits)} outer folds x {a.trials} trials x {a.inner_folds} inner folds", flush=True)

    for name in a.models:
        if name in results:
            print(f"== {name}: done already, skipping"); continue
        print(f"== {name}: nested Optuna tuning ({outer_name}, {tag}) ==", flush=True)
        ys, probs, gs, per_subject, fold_acc, chosen = [], [], [], {}, [], []
        ck_dir = os.path.join(run_dir, f"folds_{name}"); os.makedirs(ck_dir, exist_ok=True)
        for k, (tr_idx, te_idx) in enumerate(splits, start=1):
            ck = os.path.join(ck_dir, f"fold{k:02d}.npz")
            if a.nshards > 1 and ((name, k) not in mine or os.path.exists(ck)):
                continue                      # another worker's fold, or already finished
            if os.path.exists(ck):
                z = np.load(ck, allow_pickle=True); prob = z["prob"]; hp = z["hp"].item(); best_auc = float(z["inner_auc"])
                print(f"  outer fold {k}: loaded from checkpoint", flush=True)
            else:
                t0 = time.time()
                study = tune_fold(name, D, y, groups, tr_idx, a, run_dir, k)
                hp, best_auc = study.best_params, study.best_value
                tr_s, va_s = _inner_split(np.unique(groups[tr_idx]), sub_label, a.seed + k)
                tr = np.where(np.isin(groups, tr_s))[0]; va = np.where(np.isin(groups, va_s))[0]
                m, _ = fit(name, D, y, tr, va, train_args(a, hp, a.seed),
                           os.path.join(run_dir, f"history_{name}_fold{k:02d}.csv"), True)
                prob, _ = evaluate(m, D, te_idx, a.eval_batch)
                np.savez(ck, prob=prob, te_idx=te_idx, hp=np.array(hp, dtype=object), inner_auc=best_auc)
                print(f"  outer fold {k}: tuned in {(time.time() - t0) / 60:.1f} min", flush=True)
            if a.nshards > 1:
                print(f"  outer fold {k} saved (worker {a.shard + 1}/{a.nshards})", flush=True)
                continue
            gte = groups[te_idx]
            fold_acc.append(float(((prob >= 0.5) == y[te_idx]).mean() * 100))
            chosen.append({"fold": k, "best_inner_auc": best_auc, **hp,
                           "test_children": sorted(map(str, np.unique(gte)))})
            for s in np.unique(gte):
                ps = prob[gte == s]
                per_subject[str(s)] = {"label": sub_label[s], "fold": k, "n_epochs": int(len(ps)),
                                       "frac_pred_epileptic": float((ps >= 0.5).mean()), "mean_prob": float(ps.mean()),
                                       "pred_vote": int((ps >= 0.5).mean() >= 0.5),
                                       "epoch_accuracy": float(((ps >= 0.5) == sub_label[s]).mean() * 100)}
            ys.append(y[te_idx]); probs.append(prob); gs.append(gte)
            print(f"  outer fold {k}/{len(splits)}: best inner AUC {best_auc:.3f}, params "
                  f"lr={hp['lr']:.2e} batch={hp['batch']} dropout={hp['dropout']:.2f} wd={hp['weight_decay']:.1e} "
                  f"-> test acc {fold_acc[-1]:.1f}%", flush=True)
        if a.nshards > 1:
            continue                          # the combining pass writes results.json
        yy, pp, gg = map(np.concatenate, (ys, probs, gs))
        np.savez(os.path.join(run_dir, f"predictions_{name}.npz"), y=yy, prob=pp, groups=gg)
        correct = sum(v["label"] == v["pred_vote"] for v in per_subject.values())
        results[name] = metrics(yy, pp) | {
            "subjects_correct": int(correct), "n_subjects": len(subs), "n_folds": len(splits),
            "fold_accuracy_mean": float(np.mean(fold_acc)),
            "fold_accuracy_sd": float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else 0.0,
            "accuracy_95ci_child_bootstrap": bootstrap_ci(yy, pp, gg),
            "chosen_hyperparameters": chosen, "per_subject": per_subject}
        r = results[name]
        print(f"   {name}: acc {r['accuracy']:.2f}  AUC {r['auc']:.2f}  sens {r['sensitivity']:.2f}  "
              f"spec {r['specificity']:.2f}  children {r['subjects_correct']}/{r['n_subjects']}", flush=True)
        json.dump({"settings": vars(a) | {"search_space": {k: list(v) if isinstance(v, tuple) else v for k, v in SPACE.items()},
                                          "framework": f"PyTorch {torch.__version__}, Optuna {optuna.__version__}"},
                   "data_summary": summary, "results": results}, open(res_path, "w"), indent=2, default=str)
    print(f"Saved to {run_dir}/")


if __name__ == "__main__":
    main()
