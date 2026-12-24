"""Collect TimeFilter reproduction logs, aggregate per-horizon metrics and compare with the paper."""
import json
import os
import re

PAPER = {
    "ETTh1": {"horizons": [96, 192, 336, 720],
              "mse": [0.370, 0.413, 0.450, 0.448], "mae": [0.394, 0.420, 0.440, 0.457],
              "avg": (0.420, 0.428)},
    "ETTh2": {"horizons": [96, 192, 336, 720],
              "mse": [0.283, 0.362, 0.404, 0.407], "mae": [0.337, 0.392, 0.424, 0.433],
              "avg": (0.364, 0.397)},
    "ETTm1": {"horizons": [96, 192, 336, 720],
              "mse": [0.313, 0.356, 0.386, 0.452], "mae": [0.354, 0.380, 0.402, 0.437],
              "avg": (0.377, 0.393)},
    "ETTm2": {"horizons": [96, 192, 336, 720],
              "mse": [0.169, 0.235, 0.293, 0.390], "mae": [0.255, 0.299, 0.336, 0.393],
              "avg": (0.272, 0.321)},
    "Weather": {"horizons": [96, 192, 336, 720],
                "mse": [0.153, 0.202, 0.260, 0.342], "mae": [0.199, 0.246, 0.289, 0.341],
                "avg": (0.239, 0.269)},
    "PEMS08": {"horizons": [12, 24, 48],
               "mse": [0.064, 0.079, 0.105], "mae": [0.162, 0.182, 0.214],
               "avg": (0.083, 0.186)},
    "PEMS03": {"horizons": [12, 24, 48],
               "mse": [0.063, 0.079, 0.110], "mae": [0.165, 0.185, 0.222],
               "avg": (0.084, 0.191)},
    "PEMS04": {"horizons": [12, 24, 48],
               "mse": [0.068, 0.080, 0.101], "mae": [0.167, 0.183, 0.209],
               "avg": (0.083, 0.186)},
    "Electricity": {"horizons": [96, 192, 336, 720],
                    "mse": [0.133, 0.154, 0.162, 0.184], "mae": [0.230, 0.248, 0.261, 0.284],
                    "avg": (0.158, 0.256)},
}

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
SETTING_RE = re.compile(r"testing : (\S+?)<<<")
SL_RE = re.compile(r"_sl(\d+)_")
PL_RE = re.compile(r"_pl(\d+)_")
METRIC_RE = re.compile(r"mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)")


def parse_log(path):
    """Return {(seq_len, pred_len): (mse, mae)} for every completed test."""
    runs = {}
    setting = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = SETTING_RE.search(line)
            if m:
                setting = m.group(1)
                continue
            m = METRIC_RE.search(line)
            if m and setting:
                sl = SL_RE.search(setting)
                pl = PL_RE.search(setting)
                if sl and pl:
                    runs[(int(sl.group(1)), int(pl.group(1)))] = (float(m.group(1)), float(m.group(2)))
                setting = None
    return runs


def main():
    out = {}
    for ds, ref in PAPER.items():
        path = os.path.join(LOG_DIR, ds + ".log")
        if not os.path.exists(path):
            print(f"[missing] {ds}: {path}")
            continue
        all_runs = parse_log(path)
        runs = {pl: v for (sl, pl), v in all_runs.items() if sl == 96}
        if not runs:
            print(f"[empty] {ds}: no test metrics found")
            continue
        hs = ref["horizons"]
        if not all(h in runs for h in hs):
            print(f"[incomplete] {ds}: found {sorted(runs)} expected {hs}")
            continue
        mse_avg = sum(runs[h][0] for h in hs) / len(hs)
        mae_avg = sum(runs[h][1] for h in hs) / len(hs)
        out[ds] = {
            "runs": {f"L{sl}_T{pl}": {"mse": v[0], "mae": v[1]} for (sl, pl), v in sorted(all_runs.items())},
            "avg_L96": {"mse": mse_avg, "mae": mae_avg},
            "paper": ref,
        }
        print(f"\n== {ds} (L=96) ==")
        print(f"{'T':>4} | {'MSE(ours)':>9} {'MSE(paper)':>10} {'diff':>7} | {'MAE(ours)':>9} {'MAE(paper)':>10} {'diff':>7}")
        for i, h in enumerate(hs):
            dm = 100 * (runs[h][0] - ref["mse"][i]) / ref["mse"][i]
            da = 100 * (runs[h][1] - ref["mae"][i]) / ref["mae"][i]
            print(f"{h:>4} | {runs[h][0]:>9.4f} {ref['mse'][i]:>10.3f} {dm:>+6.2f}% | "
                  f"{runs[h][1]:>9.4f} {ref['mae'][i]:>10.3f} {da:>+6.2f}%")
        dm = 100 * (mse_avg - ref["avg"][0]) / ref["avg"][0]
        da = 100 * (mae_avg - ref["avg"][1]) / ref["avg"][1]
        print(f"{'Avg':>4} | {mse_avg:>9.4f} {ref['avg'][0]:>10.3f} {dm:>+6.2f}% | "
              f"{mae_avg:>9.4f} {ref['avg'][1]:>10.3f} {da:>+6.2f}%")

    etts = ["ETTm1", "ETTm2", "ETTh1", "ETTh2"]
    if all(e in out for e in etts):
        mse = sum(out[e]["avg_L96"]["mse"] for e in etts) / 4
        mae = sum(out[e]["avg_L96"]["mae"] for e in etts) / 4
        ref = (0.358, 0.385)
        print(f"\n== ETT (Avg.) ==\nours MSE {mse:.4f} MAE {mae:.4f} | paper MSE {ref[0]:.3f} MAE {ref[1]:.3f}")
        out["ETT_avg"] = {"mse": mse, "mae": mae, "paper": ref}

    os.makedirs(os.path.join(os.path.dirname(LOG_DIR), "repro_output"), exist_ok=True)
    with open(os.path.join(os.path.dirname(LOG_DIR), "repro_output", "repro_results.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
