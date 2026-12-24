"""Plot reproduced vs. reported metrics (average over horizons)."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "repro_output", "repro_results.json")) as f:
    res = json.load(f)

order = [("ETTh1", "ETTh1", (0.420, 0.428)),
         ("ETTh2", "ETTh2", (0.364, 0.397)),
         ("ETTm1", "ETTm1", (0.377, 0.393)),
         ("ETTm2", "ETTm2", (0.272, 0.321)),
         ("Weather", "Weather", (0.239, 0.269)),
         ("Electricity", "Electricity", (0.158, 0.256)),
         ("PEMS08", "PEMS08", (0.083, 0.186)),
         ("PEMS03", "PEMS03", (0.084, 0.191)),
         ("PEMS04", "PEMS04", (0.083, 0.186))]

names, ours_mse, paper_mse, ours_mae, paper_mae = [], [], [], [], []
for key, label, paper in order:
    if key in res:
        names.append(label)
        ours_mse.append(res[key]["avg_L96"]["mse"])
        paper_mse.append(paper[0])
        ours_mae.append(res[key]["avg_L96"]["mae"])
        paper_mae.append(paper[1])

etts = ["ETTm1", "ETTm2", "ETTh1", "ETTh2"]
if all(e in res for e in etts):
    names.insert(4, "ETT avg")
    ours_mse.insert(4, sum(res[e]["avg_L96"]["mse"] for e in etts) / 4)
    paper_mse.insert(4, 0.358)
    ours_mae.insert(4, sum(res[e]["avg_L96"]["mae"] for e in etts) / 4)
    paper_mae.insert(4, 0.385)

x = np.arange(len(names))
w = 0.36
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)
for ax, a, b, title in [(axes[0], ours_mse, paper_mse, "MSE (average over horizons)"),
                        (axes[1], ours_mae, paper_mae, "MAE (average over horizons)")]:
    ax.bar(x - w / 2, a, w, label="Reproduced", color="#4C72B0")
    ax.bar(x + w / 2, b, w, label="Paper", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    for i in range(len(x)):
        ax.text(x[i] - w / 2, a[i] + 0.005, f"{a[i]:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(x[i] + w / 2, b[i] + 0.005, f"{b[i]:.3f}", ha="center", va="bottom", fontsize=7)

fig.suptitle("TimeFilter reproduction vs. paper (ICML 2025), input length L=96", fontsize=12)
fig.tight_layout()
out = os.path.join(BASE, "repro_output", "comparison_avg.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)
