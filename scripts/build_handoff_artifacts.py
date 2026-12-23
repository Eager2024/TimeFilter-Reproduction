#!/usr/bin/env python
"""Build the member-C handoff summary, run metadata and comparison figure.

Inputs are the raw records already kept in the repository:
  * seed_results.csv (18 formal runs, exported from the training result file)
  * result_long_term_forecast.txt (raw test output appended by run.py)
  * EXPERIMENT_LOG.md (documented run windows and wall-clock durations)

No training result is recomputed or rounded in the source tables.  The summary
uses sample standard deviation (ddof=1) over seeds 2021, 2022 and 2023.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_DIR = ROOT / "results_summary"
FIGURE_DIR = ROOT / "figures"

SETTING_ORDER = [
    ("TimeFilter", 96),
    ("TimeFilter", 192),
    ("w/o Filter", 96),
    ("w/o Filter", 192),
    ("DLinear", 96),
    ("DLinear", 192),
]
PLOT_ORDER = [
    ("TimeFilter", 96),
    ("w/o Filter", 96),
    ("DLinear", 96),
    ("TimeFilter", 192),
    ("w/o Filter", 192),
    ("DLinear", 192),
]
SEEDS = [2021, 2022, 2023]

# Local log name, local start time (UTC+08:00), elapsed seconds documented in
# EXPERIMENT_LOG.md.  The original log filename is kept unchanged and is mapped
# to the group's standardized handoff name by the packaging step.
RUN_INFO = {
    ("TimeFilter", 96, 2021): ("timefilter_etth1_96_20261220_182305.log", "2026-12-20T18:23:05+08:00", 204.6),
    ("TimeFilter", 192, 2021): ("timefilter_etth1_192_20261220_182630.log", "2026-12-20T18:26:30+08:00", 212.7),
    ("w/o Filter", 96, 2021): ("wofilter_etth1_96_20261220_183008.log", "2026-12-20T18:30:08+08:00", 149.9),
    ("w/o Filter", 192, 2021): ("wofilter_etth1_192_20261220_183238.log", "2026-12-20T18:32:38+08:00", 148.4),
    ("DLinear", 96, 2021): ("dlinear_etth1_96_20261220_183510.log", "2026-12-20T18:35:10+08:00", 19.6),
    ("DLinear", 192, 2021): ("dlinear_etth1_192_20261220_183529.log", "2026-12-20T18:35:29+08:00", 20.7),
    ("TimeFilter", 96, 2022): ("timefilter_etth1_96_s2022_20261223_154932.log", "2026-12-23T15:49:32+08:00", 213.6),
    ("TimeFilter", 192, 2022): ("timefilter_etth1_192_s2022_20261223_155306.log", "2026-12-23T15:53:06+08:00", 206.9),
    ("w/o Filter", 96, 2022): ("wofilter_etth1_96_s2022_20261223_155633.log", "2026-12-23T15:56:33+08:00", 141.4),
    ("w/o Filter", 192, 2022): ("wofilter_etth1_192_s2022_20261223_155854.log", "2026-12-23T15:58:54+08:00", 150.7),
    ("DLinear", 96, 2022): ("dlinear_etth1_96_s2022_20261223_160125.log", "2026-12-23T16:01:25+08:00", 23.8),
    ("DLinear", 192, 2022): ("dlinear_etth1_192_s2022_20261223_160149.log", "2026-12-23T16:01:49+08:00", 25.1),
    ("TimeFilter", 96, 2023): ("timefilter_etth1_96_s2023_20261223_160214.log", "2026-12-23T16:02:14+08:00", 182.7),
    ("TimeFilter", 192, 2023): ("timefilter_etth1_192_s2023_20261223_160516.log", "2026-12-23T16:05:16+08:00", 195.8),
    ("w/o Filter", 96, 2023): ("wofilter_etth1_96_s2023_20261223_160832.log", "2026-12-23T16:08:32+08:00", 156.8),
    ("w/o Filter", 192, 2023): ("wofilter_etth1_192_s2023_20261223_161109.log", "2026-12-23T16:11:09+08:00", 157.7),
    ("DLinear", 96, 2023): ("dlinear_etth1_96_s2023_20261223_161347.log", "2026-12-23T16:13:47+08:00", 20.9),
    ("DLinear", 192, 2023): ("dlinear_etth1_192_s2023_20261223_161408.log", "2026-12-23T16:14:08+08:00", 21.2),
}
SMOKE_LOG = "smoke_etth1_96.log"
SMOKE_START = "2026-12-20T18:21:36+08:00"
SMOKE_ELAPSED = 32.0

SETTING_KEY = {"TimeFilter": "main", "w/o Filter": "ablation_wofilter", "DLinear": "baseline_dlinear"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_raw_result_file() -> dict[tuple[str, int, int], tuple[float, float]]:
    """Read the exact floats appended by run.py and verify CSV values against them."""
    lines = [line.strip() for line in (ROOT / "result_long_term_forecast.txt").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    raw: dict[tuple[str, int, int], tuple[float, float]] = {}
    for header, metric_line in zip(lines[::2], lines[1::2]):
        metrics = dict(part.strip().split(":") for part in metric_line.split(","))
        mse, mae = float(metrics["mse"]), float(metrics["mae"])
        if "smoke" in header.lower():
            raw[("smoke", 96, 2021)] = (mse, mae)
            continue
        if "_woFilter_" in header:
            setting = "w/o Filter"
        elif "_DLinear_" in header:
            setting = "DLinear"
        else:
            setting = "TimeFilter"
        pred_len = 96 if "_pl96_" in header else 192
        if "_Exp_s2022_" in header:
            seed = 2022
        elif "_Exp_s2023_" in header:
            seed = 2023
        else:
            seed = 2021
        key = (setting, pred_len, seed)
        if key in raw:
            raise ValueError(f"duplicate raw result: {key}")
        raw[key] = (mse, mae)
    return raw


def load_seed_rows() -> list[dict]:
    with (ROOT / "seed_results.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: (SETTING_ORDER.index((row["setting"], int(row["pred_len"]))), int(row["seed"])))
    for row in rows:
        row["pred_len"] = int(row["pred_len"])
        row["seed"] = int(row["seed"])
        row["mse"] = float(row["mse"])
        row["mae"] = float(row["mae"])
        row["paper_mse"] = float(row["paper_mse"])
        row["paper_mae"] = float(row["paper_mae"])
    return rows


def build_summary(rows: list[dict], raw: dict) -> list[dict]:
    summary: list[dict] = []
    for setting, pred_len in SETTING_ORDER:
        chosen = [row for row in rows if row["setting"] == setting and row["pred_len"] == pred_len]
        if [row["seed"] for row in chosen] != SEEDS:
            raise ValueError(f"seed mismatch for {setting} T={pred_len}")
        for row in chosen:
            expected_raw = raw[(setting, pred_len, row["seed"])]
            if not math.isclose(row["mse"], expected_raw[0], rel_tol=1e-10) or not math.isclose(row["mae"], expected_raw[1], rel_tol=1e-10):
                raise ValueError(f"CSV/raw result mismatch: {setting} T={pred_len} seed={row['seed']}")
        mse_mean = statistics.mean(row["mse"] for row in chosen)
        mae_mean = statistics.mean(row["mae"] for row in chosen)
        mse_sd = statistics.stdev(row["mse"] for row in chosen)
        mae_sd = statistics.stdev(row["mae"] for row in chosen)
        paper_mse, paper_mae = chosen[0]["paper_mse"], chosen[0]["paper_mae"]
        summary.append(
            {
                "setting": setting,
                "pred_len": pred_len,
                "n": len(chosen),
                "seeds": "2021|2022|2023",
                "mse_mean": mse_mean,
                "mse_sd": mse_sd,
                "mae_mean": mae_mean,
                "mae_sd": mae_sd,
                "paper_mse": paper_mse,
                "paper_mae": paper_mae,
                "delta_mse": mse_mean - paper_mse,
                "delta_mae": mae_mean - paper_mae,
                "relative_mse_pct": 100.0 * (mse_mean - paper_mse) / paper_mse,
                "relative_mae_pct": 100.0 * (mae_mean - paper_mae) / paper_mae,
            }
        )
    return summary


def write_summary_csv(summary: list[dict]) -> None:
    path = SUMMARY_DIR / "etth1_three_seed_summary.csv"
    fields = [
        "setting", "pred_len", "n", "seeds", "mse_mean", "mse_sd", "mae_mean", "mae_sd",
        "paper_mse", "paper_mae", "delta_mse", "delta_mae", "relative_mse_pct", "relative_mae_pct",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in summary:
            writer.writerow(
                {
                    **{key: item[key] for key in ("setting", "pred_len", "n", "seeds")},
                    **{key: f"{item[key]:.12g}" for key in fields[4:]},
                }
            )


def write_run_meta(rows: list[dict], summary: list[dict], raw: dict) -> None:
    runs = []
    smoke_mse, smoke_mae = raw[("smoke", 96, 2021)]
    runs.append(
        {
            "run_id": "smoke_TimeFilter_T96_s2021",
            "formal": False,
            "purpose": "1-epoch smoke test; not used in comparisons",
            "setting": "TimeFilter",
            "setting_key": "main",
            "pred_len": 96,
            "seed": 2021,
            "epochs": 1,
            "log_file": SMOKE_LOG,
            "start_time_local": SMOKE_START,
            "elapsed_sec": SMOKE_ELAPSED,
            "test_mse": smoke_mse,
            "test_mae": smoke_mae,
            "status": "completed",
        }
    )
    for row in rows:
        setting, pred_len, seed = row["setting"], row["pred_len"], row["seed"]
        log_file, start, elapsed = RUN_INFO[(setting, pred_len, seed)]
        runs.append(
            {
                "run_id": f"{SETTING_KEY[setting]}_{'TimeFilter' if setting == 'w/o Filter' else setting}_T{pred_len}_s{seed}",
                "formal": True,
                "setting": setting,
                "setting_key": SETTING_KEY[setting],
                "pred_len": pred_len,
                "seed": seed,
                "epochs": 10,
                "log_file": f"logs/{log_file}",
                "start_time_local": start,
                "elapsed_sec": elapsed,
                "test_mse": row["mse"],
                "test_mae": row["mae"],
                "paper_mse": row["paper_mse"],
                "paper_mae": row["paper_mae"],
                "status": "completed",
            }
        )

    meta = {
        "schema": "timefilter-handoff-run-meta-v1",
        "created_date_local": "2026-12-23",
        "member": {"id": "C", "name": "张铭伦", "pinyin": "zhangminglun", "expected_branch": "member/c-zhangminglun-full"},
        "repository": "https://github.com/Eager2024/TimeFilter-Reproduction",
        "base_branch": "main",
        "base_commit": "bd57d33aa88b9f00eb053a7da62ef228d0172c3f",
        "project": "TimeFilter-Reproduction",
        "dataset": {
            "name": "ETTh1",
            "path": "data/ETTh1.csv",
            "bytes": 2607078,
            "sha256": "AAF53BECAD03AD8A7E93CF96452244F423480DF960D769E12D66D4A5C570DDB0",
            "local_only": True,
        },
        "protocol": {
            "seq_len": 96,
            "label_len": 48,
            "pred_len": [96, 192],
            "e_layers": 2,
            "d_model": 128,
            "d_ff": 256,
            "batch_size": 32,
            "train_epochs": 10,
            "smoke_epochs": 1,
            "learning_rate": 0.0001,
            "patch_len": 2,
            "dropout": 0.8,
            "pos": 0,
            "itr": 1,
            "num_workers": 0,
            "seeds": SEEDS,
            "checkpoint_used_for_test": "last epoch (official EarlyStopping patience check is commented out)",
        },
        "environment": {
            "os": "Windows-10-10.0.26100-SP0 (Windows 11 kernel version string)",
            "gpu": "NVIDIA GeForce RTX 5060 Laptop GPU",
            "gpu_memory_total_bytes": 8518041600,
            "gpu_memory_total_mib_approx": 8151,
            "gpu_compute_capability": "12.0",
            "driver_version": "616.56",
            "python": "3.10.22",
            "torch": "2.11.0+cu128",
            "torch_cuda": "12.8",
            "cudnn": 91900,
            "numpy": "1.26.4",
            "pandas": "2.2.3",
            "scikit_learn": "1.5.2",
            "conda_env": "timefilter",
        },
        "paper": {
            "url": "https://arxiv.org/abs/2501.13041v2",
            "tables": {"TimeFilter": 8, "w/o Filter": 11, "DLinear": 8},
            "note": "Paper values are point estimates for the comparable ETTh1 settings; paper std is reported only over the four-horizon average in Table 7.",
        },
        "raw_inputs": {
            "result_long_term_forecast.txt_sha256": sha256(ROOT / "result_long_term_forecast.txt"),
            "seed_results.csv_sha256": sha256(ROOT / "seed_results.csv"),
            "result_metric_rows_including_smoke": 19,
            "formal_runs": 18,
            "smoke_runs": 1,
        },
        "runs": runs,
        "summary": [
            {
                "setting": item["setting"],
                "pred_len": item["pred_len"],
                "seeds": SEEDS,
                "n": item["n"],
                "test_mse_mean": item["mse_mean"],
                "test_mse_sample_sd": item["mse_sd"],
                "test_mae_mean": item["mae_mean"],
                "test_mae_sample_sd": item["mae_sd"],
                "paper_mse": item["paper_mse"],
                "paper_mae": item["paper_mae"],
            }
            for item in summary
        ],
        "notes": [
            "All 18 formal runs were trained locally; seed 2021 on 2026-12-20 and seeds 2022/2023 on 2026-12-23.",
            "Times start_time_local and elapsed_sec are transcribed from EXPERIMENT_LOG.md; original log filenames are unchanged.",
            "Sample SD (ddof=1) is over three seeds at one forecast length; it is not directly comparable with the paper's four-horizon average std.",
            "DLinear here uses the repository training loop (10 epochs) and is lower than the paper baseline by a systematic margin.",
            "The group-standardized log copies and this metadata's log_file paths differ in the handoff ZIP; see the ZIP README mapping.",
        ],
    }
    (SUMMARY_DIR / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def plot_summary(summary: list[dict], rows: list[dict]) -> None:
    lookup = {(item["setting"], item["pred_len"]): item for item in summary}
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 13, "axes.labelsize": 11})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=180)
    x = list(range(len(PLOT_ORDER)))
    colors = {"ours": "#1D4ED8", "seed": "#60A5FA", "paper": "#C53030"}
    for ax, metric, label in [(axes[0], "mse", "Test MSE"), (axes[1], "mae", "Test MAE")]:
        means = [lookup[key][f"{metric}_mean"] for key in PLOT_ORDER]
        sds = [lookup[key][f"{metric}_sd"] for key in PLOT_ORDER]
        papers = [lookup[key][f"paper_{metric}"] for key in PLOT_ORDER]
        seedvalues = []
        for key in PLOT_ORDER:
            values = [row[metric] for row in rows if (row["setting"], row["pred_len"]) == key]
            seedvalues.append(sorted(values))
        ax.errorbar(x, means, yerr=sds, fmt="o", color=colors["ours"], markersize=6.8, capsize=5, linewidth=1.7, label="Ours: mean $\\pm$ sample SD (n=3)", zorder=4)
        for i, vals in enumerate(seedvalues):
            for offset, value in zip((-0.12, 0.0, 0.12), vals):
                ax.scatter(i + offset, value, s=30, color=colors["seed"], edgecolors="white", linewidths=0.45, zorder=3, label="Ours: individual seed" if i == 0 and offset == -0.12 else None)
        ax.scatter(x, papers, marker="D", s=62, facecolors="white", edgecolors=colors["paper"], linewidths=1.8, zorder=5, label="Paper point estimate")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{name}\nT={horizon}" for name, horizon in PLOT_ORDER], fontsize=9)
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axvline(2.5, color="#94A3B8", linewidth=0.9, linestyle="--")
        all_values = means + [m - s for m, s in zip(means, sds)] + [m + s for m, s in zip(means, sds)] + papers
        for vals in seedvalues:
            all_values += vals
        low, high = min(all_values), max(all_values)
        margin = max((high - low) * 0.18, 0.002)
        ax.set_ylim(low - margin, high + margin * 1.6)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        for tick in ax.get_yticklabels():
            tick.set_fontsize(8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.07, 0.905), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("ETTh1, input length 96: three-seed reproduction vs paper (10 epochs)", fontsize=15, y=0.975)
    fig.text(0.5, 0.018, "Test MSE / MAE, lower is better. Seed values and mean $\\pm$ sample SD are shown; axis is zoomed to make differences visible.", ha="center", fontsize=8.5, color="#475569")
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.13, wspace=0.19)
    fig.savefig(FIGURE_DIR / "etth1_three_seed_mean_sd_vs_paper.png", dpi=180)
    fig.savefig(FIGURE_DIR / "etth1_three_seed_mean_sd_vs_paper.pdf")
    plt.close(fig)


def main() -> int:
    SUMMARY_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)
    raw = read_raw_result_file()
    rows = load_seed_rows()
    summary = build_summary(rows, raw)
    write_summary_csv(summary)
    write_run_meta(rows, summary, raw)
    plot_summary(summary, rows)
    print(f"raw result rows={len(raw)} (formal {len(rows)} + smoke {len(raw) - len(rows)})")
    for item in summary:
        print(
            f"{item['setting']:10s} T={item['pred_len']:3d} "
            f"MSE={item['mse_mean']:.6f}±{item['mse_sd']:.6f} MAE={item['mae_mean']:.6f}±{item['mae_sd']:.6f} "
            f"(paper {item['paper_mse']:.3f}/{item['paper_mae']:.3f})"
        )
    print("wrote results_summary/etth1_three_seed_summary.csv")
    print("wrote results_summary/run_meta.json")
    print("wrote figures/etth1_three_seed_mean_sd_vs_paper.png and .pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
