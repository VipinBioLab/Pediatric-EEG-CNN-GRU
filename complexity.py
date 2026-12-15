"""Computational complexity of the four models (PyTorch): parameters, FLOPs and inference time.

FLOPs are counted analytically per layer from the shapes seen in a forward pass (profilers count
the body of a recurrent loop only once and under-report RNN cost). Convention (as in the manuscript):
    MAC   = one multiply-accumulate in a matrix/convolution product
    FLOPs = 2 x MACs + bias additions + element-wise operations
            (each activation, gate product or addition counts as 1 FLOP)
Inference time: one 10-s epoch (batch 1, latency) and a batch of 64 epochs (throughput), in eval
mode under torch.no_grad(), after warm-up, median of repeated runs (CUDA synchronised).

Usage:
    python complexity.py --channels 18 --out-prefix results/complexity_18ch
    python complexity.py --channels 19 --runs 200 --device GPU
Outputs: <prefix>_results.csv, <prefix>_results.json, <prefix>_table.tex
"""
import argparse, csv, json, os, platform, time
import numpy as np
import torch
import torch.nn as nn
from models import build_model, count_trainable, MODEL_NAMES, N_SAMPLES


def layer_flops(model, n_channels):
    """(MACs, FLOPs) from forward hooks on one input epoch."""
    tot = {"macs": 0, "flops": 0}

    def hook(mod, inp, out):
        x = inp[0]
        if isinstance(mod, nn.Conv1d):
            L_out, c_out = out.shape[2], out.shape[1]
            m = L_out * mod.kernel_size[0] * mod.in_channels * c_out
            tot["macs"] += m; tot["flops"] += 2 * m + L_out * c_out          # + bias
        elif isinstance(mod, nn.MaxPool1d):
            L_out, c = out.shape[2], out.shape[1]
            tot["flops"] += L_out * c * (mod.kernel_size - 1)                 # comparisons
        elif isinstance(mod, (nn.ReLU,)):
            tot["flops"] += out.numel()                                        # activation
        elif isinstance(mod, (nn.LSTM, nn.GRU)):
            T, n_in, u = x.shape[1], x.shape[2], mod.hidden_size
            if isinstance(mod, nn.LSTM):
                m = 4 * u * (n_in + u)
                pw = 4 * u + 3 * u + 2 * u + 3 * u + 1 * u   # bias, 3 sigmoid, 2 tanh, 3 mult, 1 add
            else:                                             # GRU (reset gate after recurrent product)
                m = 3 * u * n_in + 3 * u * u
                pw = 6 * u + 2 * u + 1 * u + 1 * u + 1 * u + 2 * u + 1 * u
            tot["macs"] += T * m; tot["flops"] += T * (2 * m + pw)
        elif isinstance(mod, nn.Linear):
            m = mod.in_features * mod.out_features
            tot["macs"] += m; tot["flops"] += 2 * m + mod.out_features        # + bias
            if mod.out_features == 1:
                tot["flops"] += 1                                              # output sigmoid

    hs = [mod.register_forward_hook(hook) for mod in model.modules()
          if isinstance(mod, (nn.Conv1d, nn.MaxPool1d, nn.ReLU, nn.LSTM, nn.GRU, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, N_SAMPLES, n_channels))
    for h in hs:
        h.remove()
    return tot["macs"], tot["flops"]


def time_model(model, device, n_channels, batch, runs, warmup):
    model = model.to(device).eval()
    x = torch.randn(batch, N_SAMPLES, n_channels, device=device)
    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None)
    ts = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x); sync()
        for _ in range(runs):
            t0 = time.perf_counter(); model(x); sync(); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return float(np.median(ts)), float(np.percentile(ts, 25)), float(np.percentile(ts, 75))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channels", type=int, default=18)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", choices=["CPU", "GPU", "all"], default="all")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--out-prefix", default="complexity")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    torch.backends.cudnn.benchmark = True
    devices = []
    if a.device in ("CPU", "all"): devices.append(torch.device("cpu"))
    if a.device in ("GPU", "all") and torch.cuda.is_available(): devices.append(torch.device("cuda"))

    cpu_name = platform.processor() or platform.machine()
    try:
        cpu_name = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    env = {"framework": f"PyTorch {torch.__version__}", "python": platform.python_version(),
           "cpu": cpu_name, "cpu_threads_used": torch.get_num_threads(), "cpu_count": os.cpu_count(),
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None}
    rows = []
    for name in MODEL_NAMES:
        torch.manual_seed(0)
        mdl = build_model(name, n_channels=a.channels)
        macs, flops = layer_flops(mdl, a.channels)
        row = {"model": name, "params": count_trainable(mdl), "MACs_M": macs / 1e6, "FLOPs_M": flops / 1e6}
        for dev in devices:
            tag = "gpu" if dev.type == "cuda" else "cpu"
            r1 = time_model(mdl, dev, a.channels, 1, a.runs, a.warmup)
            rb = time_model(mdl, dev, a.channels, a.batch, max(5, a.runs // 5), max(2, a.warmup // 2))
            row[f"{tag}_latency_ms"] = r1[0]; row[f"{tag}_latency_iqr_ms"] = [r1[1], r1[2]]
            row[f"{tag}_batch{a.batch}_ms"] = rb[0]
            row[f"{tag}_throughput_epochs_per_s"] = a.batch / (rb[0] / 1e3)
            mdl = mdl.cpu()
        rows.append(row); print(json.dumps(row), flush=True)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{a.out_prefix}_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    json.dump({"environment": env, "settings": vars(a), "results": rows},
              open(f"{a.out_prefix}_results.json", "w"), indent=2)
    tags = ["gpu" if d.type == "cuda" else "cpu" for d in devices]
    tex = ["\\begin{tabular}{lrrr" + "rr" * len(tags) + "}", "\\toprule",
           "Model & Parameters & MACs (M) & FLOPs (M)" +
           "".join(f" & {t.upper()} latency (ms) & {t.upper()} throughput (epochs/s)" for t in tags) + " \\\\", "\\midrule"]
    for r in rows:
        line = f"{r['model']} & {r['params']:,} & {r['MACs_M']:.2f} & {r['FLOPs_M']:.2f}"
        for t in tags:
            line += f" & {r[t + '_latency_ms']:.2f} & {r[t + '_throughput_epochs_per_s']:,.0f}"
        tex.append(line + " \\\\")
    open(f"{a.out_prefix}_table.tex", "w").write("\n".join(tex + ["\\bottomrule", "\\end{tabular}"]) + "\n")
    print("environment:", env)


if __name__ == "__main__":
    main()
