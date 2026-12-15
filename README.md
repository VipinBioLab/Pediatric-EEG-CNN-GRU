# Compact 1D-CNN-GRU for pediatric routine EEG: segment-level and subject-independent evaluation

PyTorch code to reproduce all experiments of the revised manuscript

> K. Kavitha, V. Venugopal, M. K. Kar, V. Sowmya, *Epileptic Seizure Classification in Children Using Hybrid Deep Learning Model*, Franklin Open (manuscript FRAOPE-D-25-01168, under revision).

The task is to classify 10-s segments of routine scalp EEG as coming from a child with epilepsy (interictal epileptiform discharges, IEDs, present) or from a child whose routine EEG is IED-free. The repository contains:

- preprocessing of the raw EDF files (50 Hz notch, 1–70 Hz zero-phase FIR band-pass, 10-s segments, per-segment channel z-score);
- the four compared models: two-layer **LSTM**, two-layer **GRU**, **1D-CNN-LSTM** and the proposed **1D-CNN-GRU**;
- a **segment-level** 80:20 hold-out (the protocol of the original submission);
- **subject-independent** evaluation: leave-one-subject-out (LOSO) and subject-wise stratified 5-fold cross-validation, with child-level majority vote and cluster-bootstrap confidence intervals;
- an ECG ablation, seed repeats and **nested Optuna** hyperparameter tuning;
- **complexity** measurement: trainable parameters, MACs/FLOPs per segment, GPU and CPU latency and throughput;
- a report script that writes all tables and figures of the paper.

Terminology: a **segment** is a 10-s window of EEG (2,560 samples at 256 Hz); a **training epoch** is one pass of the optimiser over the training set.

## Dataset

CUK-IMHANS pediatric scalp EEG dataset: 21 children aged 1–17 years (11 with IEDs, 10 IED-free), 18 bipolar EEG derivations + 1 ECG channel (`BP3REF`), 256 Hz, EDF format.

> F. Ok, R. Rajesh, R. K. Ravindren, *Scalp EEG recordings of pediatric epilepsy patients: A dataset for automatic detection of interictal epileptiform discharges from routine EEG*, Data in Brief 39 (2021) 107680. https://doi.org/10.1016/j.dib.2021.107680

The data are **not** redistributed here. Download them from the data repository linked in the article, so that you have a folder `DataSet/RawData/` containing `Epileptic.zip` (P1–P11) and `Healthy.zip` (H1–H10). The subject labels are in `labels_CUK-IMHANS.csv`.

| | |
|---|---|
| Children (epileptic / IED-free) | 21 (11 / 10) |
| Total duration | 935.8 min (15.6 h) |
| 10-s segments (control / patient) | 5,615 (2,260 / 3,355) |
| Segment-level hold-out set | 1,123 segments (452 / 671) |

## Installation

Python ≥ 3.9 and a CUDA GPU are recommended (CPU works, but slowly).

```bash
git clone https://github.com/VipinBioLab/Pediatric-EEG-CNN-GRU.git
cd Pediatric-EEG-CNN-GRU
bash setup_env.sh                        # creates .venv, or: VENV=/path/to/venv bash setup_env.sh
bash prepare_data.sh /path/to/DataSet    # unzips the EDF files to data/CUK-IMHANS and checks counts
```

`prepare_data.sh` also preprocesses the recordings once and caches them next to the EDF files.

## Running the experiments

```bash
python models.py               # checks the parameter counts of all eight model variants
QUICK=1 bash run_experiments.sh   # end-to-end check in a few minutes (2 training epochs)
bash run_experiments.sh           # full experiment
```

On a SLURM cluster: `QUICK=1 sbatch slurm_job.sh`, then `sbatch slurm_job.sh` (edit the partition first). Every stage is checkpointed per fold; a job that hits its time limit continues where it stopped when it is submitted again.

| Stage | What it runs | Paper |
|---|---|---|
| 0 | data summary | Table 1 |
| 1 | parameters, FLOPs, GPU/CPU latency and throughput (18 and 19 channels) | Table 6 |
| 2 | segment-level 80:20 hold-out, 19 channels, 100 training epochs, no early stopping | Table 3, Figs. 6–7 |
| 3 | subject-wise 5-fold CV, 18 EEG channels | Table 5 |
| 4 | LOSO (21 folds), 18 EEG channels | Table 4 |
| 5 | ECG ablation: subject-wise 5-fold CV with all 19 channels | Table 5 |
| 6 | LOSO seed repeats (seeds 1, 2, 3) of the two hybrids | Table 4 |
| 8 | nested Optuna tuning (outer subject-wise 5-fold, inner 3-fold, 20 trials) | Table 5 |
| R | report: tables (`.tex`, `.csv`), figures and `MANUSCRIPT_NUMBERS.md` in `report/` | all |

Select stages with `STAGES="2 4" bash run_experiments.sh`. Other settings are environment variables: `EPOCHS` (100), `PATIENCE` (25), `LR` (1e-3), `BATCH` (32), `TRIALS` (20), `WORKERS` (parallel training processes on one GPU, default 4). The report can be rebuilt at any time with `python make_report.py --results results --out report`.

Individual scripts can also be run directly, for example:

```bash
python train_eval.py --data-dir data/CUK-IMHANS --mode holdout --epochs 100 --patience 0
python train_eval.py --data-dir data/CUK-IMHANS --mode loso --eeg-only --models 1D-CNN-GRU
python tune_optuna.py --data-dir data/CUK-IMHANS --eeg-only --models 1D-CNN-GRU
python complexity.py --channels 19 --runs 200
```

## Models

All models take a segment of shape (2560, channels) and output one logit (sigmoid → probability of epilepsy). Conv1D and FC1 use ReLU; weights follow the Keras initialisation (Glorot-uniform input kernels, orthogonal recurrent kernels, zero biases, forget-gate bias 1). The PyTorch GRU uses the same reset-after formulation as Keras, and the LSTM recurrent bias is fixed at zero, so the models are identical to the original TensorFlow/Keras models.

| Model | Architecture | Parameters (19 / 18 ch) | FLOPs per segment (19 ch) |
|---|---|---|---|
| LSTM | LSTM(64, sequence) → LSTM(32) → FC(32) → FC(1) | 35,009 / 34,753 | 174.9 M |
| GRU | GRU(64, sequence) → GRU(32) → FC(32) → FC(1) | 26,817 / 26,625 | 132.2 M |
| 1D-CNN-LSTM | Conv1D(16,3) → MaxPool(2) → Conv1D(32,3) → MaxPool(2) → LSTM(64) → FC(32) → FC(1) | 29,441 / 29,393 | 40.7 M |
| **1D-CNN-GRU** | same front end → GRU(64) → FC(32) → FC(1) | **23,425 / 23,377** | **32.9 M** |

## Training configuration

Adam, learning rate 1e-3, batch size 32, binary cross-entropy, no dropout or weight decay, seed 42, automatic mixed precision on the GPU.

- **Segment-level hold-out:** stratified random 80:20 split of the segments (seed 42); 100 training epochs, no early stopping; the weights after the last training epoch are evaluated. Segments of the same child occur in both subsets.
- **Subject-independent (LOSO, 5-fold):** 18 EEG channels; in each fold two training children (one per class) form the validation set; up to 100 training epochs with early stopping (patience 25, best weights restored); class-balanced loss. A child is classified by majority vote over its segments. 95% CIs use a cluster bootstrap over children (2,000 resamples).

## Results reported in the paper

Obtained with this code on one NVIDIA A100 80 GB GPU (PyTorch 2.13, CUDA 13.0). All values are in `paper_results/`.

**Segment-level hold-out (1,123 segments, 19 channels)**

| Model | Acc. % | F1 % | AUC % |
|---|---|---|---|
| LSTM | 87.2 | 86.9 | 94.6 |
| GRU | 96.1 | 95.9 | 98.7 |
| 1D-CNN-LSTM | 95.8 | 95.7 | 99.2 |
| 1D-CNN-GRU | **98.5** | **98.4** | **99.4** |

**Subject-independent LOSO (18 EEG channels, unseen children)**

| Model | Acc. % (seed 42) | Children correct | Acc. %, mean ± SD over 4 seeds |
|---|---|---|---|
| LSTM | 66.3 | 15/21 | – |
| GRU | 53.7 | 13/21 | – |
| 1D-CNN-LSTM | 69.3 | 15/21 | 70.2 ± 1.6 |
| 1D-CNN-GRU | 66.5 | 16/21 | 69.0 ± 2.4 |

Segment-level splitting overestimates accuracy on new children by about 30 percentage points; on unseen children the two hybrid models perform alike, and the 1D-CNN-GRU does so with the fewest parameters and FLOPs and the lowest GPU latency (0.59 ms per segment).

**Reproducibility note.** Results can differ slightly between runs and GPUs, because cuDNN recurrent kernels and mixed precision are not bit-wise deterministic. With only 21 children, run-to-run differences of a few percentage points in subject-independent accuracy are expected; this is why the paper reports four seeds.

## Repository layout

```
models.py              the four models and their parameter counts
data.py                EDF loading, filtering, segmentation, normalisation, caching
train_eval.py          hold-out, subject-wise k-fold and LOSO training and evaluation
tune_optuna.py         nested subject-wise Optuna tuning
complexity.py          parameters, MACs/FLOPs, latency and throughput
make_report.py         tables, figures and MANUSCRIPT_NUMBERS.md from the results
plot_training_curves.py, plot_cv_summary.py   figure helpers
run_experiments.sh     all stages; slurm_job.sh, setup_env.sh, prepare_data.sh
labels_CUK-IMHANS.csv  subject labels
paper_results/         tables reported in the paper (CSV)
```

## Citation

If you use this code, please cite the paper above (full reference will be added on publication) and the dataset article.

## Contact

Dr. Vipin Venugopal, Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham, Coimbatore, India — v_vipin@cb.amrita.edu
