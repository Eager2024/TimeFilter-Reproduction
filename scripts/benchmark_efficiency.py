"""
Controlled efficiency benchmark on ETTh1 (L=96, T=96, batch_size=32):
Measures parameter count, training step time (ms/iter), inference time (ms/batch),
and peak GPU VRAM (MB) under identical hardware and batch settings.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models import TimeFilter, DLinear


class DummyArgs:
    def __init__(self, model, seq_len=96, pred_len=96, patch_len=2, filter_mode="psf", disable_filter=False):
        self.task_name = "long_term_forecast"
        self.model = model
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = 7
        self.dec_in = 7
        self.c_out = 7
        self.d_model = 128
        self.n_heads = 4
        self.e_layers = 2
        self.d_layers = 1
        self.d_ff = 256
        self.dropout = 0.8
        self.patch_len = patch_len
        self.pos = 0
        self.alpha = 0.1
        self.top_p = 0.5
        self.moving_avg = 25
        self.dlinear_individual = False
        self.filter_mode = filter_mode
        self.disable_filter = disable_filter


def build_masks(seq_len, c_out, patch_len, device):
    dtype = torch.float32
    L = seq_len * c_out // patch_len
    N = seq_len // patch_len
    masks = []
    idx = torch.arange(L)
    for k in range(L):
        S = ((idx % N == k % N) & (idx != k)).to(dtype).to(device)
        T = ((idx >= k // N * N) & (idx < k // N * N + N) & (idx != k)).to(dtype).to(device)
        ST = torch.ones(L, dtype=dtype, device=device) - S - T
        ST[k] = 0.0
        masks.append(torch.stack([S, T, ST], dim=0))
    return torch.stack(masks, dim=0)


def bench_config(name, model_name, device, batch_size=32, seq_len=96, pred_len=96,
                 patch_len=2, filter_mode="psf", disable_filter=False, warmup=15, iters=60):
    args = DummyArgs(model_name, seq_len, pred_len, patch_len, filter_mode, disable_filter)
    model = (TimeFilter.Model(args) if model_name == "TimeFilter" else DLinear.Model(args)).float().to(device)
    masks = build_masks(seq_len, 7, patch_len, device) if model_name == "TimeFilter" else None

    total_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(batch_size, seq_len, 7, device=device)
    y = torch.randn(batch_size, pred_len, 7, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.MSELoss()

    # Training benchmark
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        opt.zero_grad()
        out, moe_loss = model(x, masks, is_training=True)
        loss = crit(out, y) + 0.05 * moe_loss
        loss.backward()
        opt.step()
    torch.cuda.synchronize(device)

    train_times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        opt.zero_grad()
        out, moe_loss = model(x, masks, is_training=True)
        loss = crit(out, y) + 0.05 * moe_loss
        loss.backward()
        opt.step()
        torch.cuda.synchronize(device)
        train_times.append((time.perf_counter() - t0) * 1000.0)
    train_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # Inference benchmark
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x, masks, is_training=False)
        torch.cuda.synchronize(device)
        infer_times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x, masks, is_training=False)
            torch.cuda.synchronize(device)
            infer_times.append((time.perf_counter() - t0) * 1000.0)
    infer_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return {
        "name": name,
        "model": model_name,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "patch_len": patch_len if model_name == "TimeFilter" else None,
        "filter_mode": filter_mode if model_name == "TimeFilter" else "N/A",
        "batch_size": batch_size,
        "total_params": int(total_params),
        "train_ms_per_iter_mean": round(float(np.mean(train_times)), 3),
        "train_ms_per_iter_std": round(float(np.std(train_times)), 3),
        "infer_ms_per_batch_mean": round(float(np.mean(infer_times)), 3),
        "infer_ms_per_batch_std": round(float(np.std(infer_times)), 3),
        "train_peak_vram_mb": round(float(train_peak_mb), 2),
        "infer_peak_vram_mb": round(float(infer_peak_mb), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(REPO_ROOT.parent.parent / "04_实验记录" / "efficiency_benchmark.json"))
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    configs = [
        ("TimeFilter (L=96, P=2)", "TimeFilter", 96, 96, 2, "psf", False),
        ("TimeFilter w/o Filter (L=96, P=2)", "TimeFilter", 96, 96, 2, "none", True),
        ("TimeFilter Static Routing (L=96, P=2)", "TimeFilter", 96, 96, 2, "static", False),
        ("DLinear (L=96)", "DLinear", 96, 96, 2, "none", False),
        # Look-back scaling check (matches paper Fig. 5 claim)
        ("TimeFilter (L=192, P=4)", "TimeFilter", 192, 96, 4, "psf", False),
        ("TimeFilter (L=336, P=7)", "TimeFilter", 336, 96, 7, "psf", False),
        ("TimeFilter (L=512, P=16)", "TimeFilter", 512, 96, 16, "psf", False),
    ]
    results = []
    for cfg in configs:
        res = bench_config(*cfg[:1], cfg[1], device, seq_len=cfg[2], pred_len=cfg[3],
                           patch_len=cfg[4], filter_mode=cfg[5], disable_filter=cfg[6])
        results.append(res)
        print(f"{res['name']:40s} | params={res['total_params']:8d} | train={res['train_ms_per_iter_mean']:6.2f} ms | infer={res['infer_ms_per_batch_mean']:5.2f} ms | vram={res['train_peak_vram_mb']:6.2f} MB")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "batch_size": 32,
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved efficiency benchmark to {out_path}")


if __name__ == "__main__":
    main()
