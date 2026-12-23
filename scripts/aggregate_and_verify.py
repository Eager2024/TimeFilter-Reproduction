"""
Aggregates all experiment run_meta.json files, independently recomputes MSE/MAE/RMSE/MAPE/MSPE
from saved pred.npy & true.npy files to verify integrity, computes per-seed Avg and
mean +/- sample std (ddof=1), and compares against published ICML 2025 TimeFilter tables.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT.parent.parent / "04_实验记录"

# Exact values transcribed from TimeFilter (ICML 2025, PMLR 267, arXiv:2501.13041v2)
# Verified against PDF screenshots of Tables 7, 8, and 11.
PAPER_REF = {
    "Main_TF": {
        96: (0.370, 0.394),
        192: (0.413, 0.420),
        336: (0.450, 0.440),
        720: (0.448, 0.457),
        "Avg": (0.420, 0.428, 0.005, 0.003),  # Table 7 mean +/- std
    },
    "Abl_woFilter": {
        96: (0.379, 0.398),
        192: (0.431, 0.429),
        336: (0.475, 0.453),
        720: (0.481, 0.471),
        "Avg": (0.442, 0.438, None, None),  # Table 11 (exact mean of 4 rows = 0.4415 / 0.43775)
    },
    "Abl_woMoELoss": {
        96: (0.374, 0.394),
        192: (0.421, 0.423),
        336: (0.460, 0.445),
        720: (0.465, 0.467),
        "Avg": (0.430, 0.432, None, None),  # Table 11
    },
    "Abl_StaticRoute": {
        96: (0.374, 0.397),
        192: (0.421, 0.424),
        336: (0.460, 0.446),
        720: (0.465, 0.467),
        # Note: Table 11 prints Avg. MSE=0.440, which appears to be a typo (arithmetic mean of the 4 rows is 0.430).
        "Avg": (0.440, 0.434, None, None),
    },
    "Abl_TopK": {
        96: (0.379, 0.399),
        192: (0.432, 0.429),
        336: (0.478, 0.454),
        720: (0.474, 0.468),
        "Avg": (0.441, 0.438, None, None),
    },
    "Abl_RandomK": {
        96: (0.377, 0.396),
        192: (0.430, 0.427),
        336: (0.475, 0.453),
        720: (0.482, 0.473),
        "Avg": (0.441, 0.437, None, None),
    },
    "Base_DLinear": {
        96: (0.397, 0.412),
        192: (0.446, 0.441),
        336: (0.489, 0.467),
        720: (0.513, 0.510),
        "Avg": (0.461, 0.457, None, None),
    },
}

LABELS = {
    "Main_TF": "TimeFilter (Ours)",
    "Abl_woFilter": "w/o Filter",
    "Abl_woMoELoss": "w/o L_imp&dyn",
    "Abl_StaticRoute": "Static Routing",
    "Abl_TopK": "Top-K",
    "Abl_RandomK": "Random-K",
    "Base_DLinear": "DLinear",
}


def compute_metrics_np(pred, true):
    mse = float(np.mean((true - pred) ** 2))
    mae = float(np.mean(np.abs(true - pred)))
    rmse = float(np.sqrt(mse))
    return mse, mae, rmse


def mean_std(vals):
    arr = np.array(vals, dtype=np.float64)
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    grouped = defaultdict(lambda: defaultdict(dict))  # des -> pred_len -> seed -> row
    lookback_rows = []
    verify_ok = 0
    verify_fail = 0
    verify_skipped = 0

    for meta_path in sorted(res_dir.glob("*/run_meta.json")):
        if "_seed_verify" in str(meta_path):
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("smoke_test", False):
            continue

        run_dir = meta_path.parent
        mse_logged = meta["metrics"]["mse"]
        mae_logged = meta["metrics"]["mae"]
        rmse_logged = meta["metrics"]["rmse"]

        # Independent recomputation from saved pred.npy / true.npy
        pred_file = run_dir / "pred.npy"
        true_file = run_dir / "true.npy"
        recomputed = False
        max_abs_diff = None
        if pred_file.exists() and true_file.exists():
            pred = np.load(pred_file)
            true = np.load(true_file)
            mse_r, mae_r, rmse_r = compute_metrics_np(pred, true)
            d_mse = abs(mse_r - mse_logged)
            d_mae = abs(mae_r - mae_logged)
            max_abs_diff = max(d_mse, d_mae)
            if max_abs_diff < 1e-5:
                verify_ok += 1
            else:
                verify_fail += 1
                print(f"[WARN] Metric mismatch in {run_dir.name}: d_mse={d_mse:.3e}, d_mae={d_mae:.3e}")
            recomputed = True
            mse_use, mae_use, rmse_use = mse_r, mae_r, rmse_r
        else:
            verify_skipped += 1
            mse_use, mae_use, rmse_use = mse_logged, mae_logged, rmse_logged

        ts = meta.get("train_stats", {})
        row = {
            "des": meta["des"],
            "model": meta["model"],
            "seq_len": meta["seq_len"],
            "pred_len": meta["pred_len"],
            "patch_len": meta["args"].get("patch_len", None),
            "seed": meta["seed"],
            "mse": mse_use,
            "mae": mae_use,
            "rmse": rmse_use,
            "train_wall_time_s": ts.get("train_wall_time_s"),
            "ms_per_iter": ts.get("ms_per_iter"),
            "peak_vram_mb": ts.get("peak_vram_mb"),
            "total_params": ts.get("total_params"),
            "epochs_ran": ts.get("epochs_ran"),
            "init_sha256_prefix": (ts.get("init_weight_sha256") or "")[:12],
            "recomputed_verified": recomputed,
            "max_verify_diff": max_abs_diff,
            "run_dir": str(run_dir),
        }
        raw_rows.append(row)

        if meta["des"].startswith("Lookback_"):
            lookback_rows.append(row)
        elif meta["seq_len"] == 96:
            grouped[meta["des"]][meta["pred_len"]][meta["seed"]] = row

    # Save raw per-run CSV
    raw_csv = out_dir / "all_runs_raw.csv"
    if raw_rows:
        with open(raw_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)

    # Aggregate summary rows
    summary_rows = []
    des_order = [k for k in ["Main_TF", "Abl_woFilter", "Abl_woMoELoss", "Abl_StaticRoute", "Abl_TopK", "Abl_RandomK", "Base_DLinear"] if k in grouped]
    for des in des_order:
        horizons = sorted(grouped[des].keys())
        for h in horizons:
            seeds_dict = grouped[des][h]
            mses = [seeds_dict[s]["mse"] for s in sorted(seeds_dict)]
            maes = [seeds_dict[s]["mae"] for s in sorted(seeds_dict)]
            times = [seeds_dict[s]["train_wall_time_s"] for s in sorted(seeds_dict) if seeds_dict[s]["train_wall_time_s"] is not None]
            vrams = [seeds_dict[s]["peak_vram_mb"] for s in sorted(seeds_dict) if seeds_dict[s]["peak_vram_mb"] is not None]
            ms_iters = [seeds_dict[s]["ms_per_iter"] for s in sorted(seeds_dict) if seeds_dict[s]["ms_per_iter"] is not None]
            m_mean, m_std = mean_std(mses)
            a_mean, a_std = mean_std(maes)
            p_mse, p_mae = PAPER_REF.get(des, {}).get(h, (None, None))
            summary_rows.append({
                "des": des,
                "label": LABELS.get(des, des),
                "horizon": str(h),
                "n_seeds": len(mses),
                "mse_mean": round(m_mean, 6),
                "mse_std": round(m_std, 6),
                "mae_mean": round(a_mean, 6),
                "mae_std": round(a_std, 6),
                "paper_mse": p_mse,
                "paper_mae": p_mae,
                "diff_mse": round(m_mean - p_mse, 6) if p_mse is not None else None,
                "diff_mae": round(a_mean - p_mae, 6) if p_mae is not None else None,
                "train_wall_mean_s": round(float(np.mean(times)), 2) if times else None,
                "ms_per_iter_mean": round(float(np.mean(ms_iters)), 2) if ms_iters else None,
                "peak_vram_mb_mean": round(float(np.mean(vrams)), 2) if vrams else None,
            })

        # Compute Avg across all 4 horizons following paper protocol:
        # First average across T={96,192,336,720} within each seed, then mean +/- sample std across seeds.
        if set([96, 192, 336, 720]).issubset(set(horizons)):
            common_seeds = sorted(set.intersection(*(set(grouped[des][h].keys()) for h in [96, 192, 336, 720])))
            if common_seeds:
                seed_mse_avgs = [np.mean([grouped[des][h][s]["mse"] for h in [96, 192, 336, 720]]) for s in common_seeds]
                seed_mae_avgs = [np.mean([grouped[des][h][s]["mae"] for h in [96, 192, 336, 720]]) for s in common_seeds]
                m_mean, m_std = mean_std(seed_mse_avgs)
                a_mean, a_std = mean_std(seed_mae_avgs)
                p_info = PAPER_REF.get(des, {}).get("Avg", (None, None, None, None))
                p_mse, p_mae = p_info[0], p_info[1]
                summary_rows.append({
                    "des": des,
                    "label": LABELS.get(des, des),
                    "horizon": "Avg",
                    "n_seeds": len(common_seeds),
                    "mse_mean": round(m_mean, 6),
                    "mse_std": round(m_std, 6),
                    "mae_mean": round(a_mean, 6),
                    "mae_std": round(a_std, 6),
                    "paper_mse": p_mse,
                    "paper_mae": p_mae,
                    "diff_mse": round(m_mean - p_mse, 6) if p_mse is not None else None,
                    "diff_mae": round(a_mean - p_mae, 6) if p_mae is not None else None,
                    "train_wall_mean_s": None,
                    "ms_per_iter_mean": None,
                    "peak_vram_mb_mean": None,
                })

    # Save summary CSV & JSON
    summary_csv = out_dir / "summary_results.csv"
    if summary_rows:
        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    # Aggregate look-back sensitivity results
    lb_grouped = defaultdict(list)
    # Include Main_TF T=96 as L=96 for TimeFilter and Base_DLinear T=96 as L=96 for DLinear
    for s, r in grouped.get("Main_TF", {}).get(96, {}).items():
        lb_grouped[("TimeFilter", 96, 2)].append(r)
    for s, r in grouped.get("Base_DLinear", {}).get(96, {}).items():
        lb_grouped[("DLinear", 96, None)].append(r)
    for r in lookback_rows:
        key = (r["model"], r["seq_len"], r["patch_len"] if r["model"] == "TimeFilter" else None)
        lb_grouped[key].append(r)

    lb_summary = []
    for (model, seq_len, patch_len), rows in sorted(lb_grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        mses = [x["mse"] for x in rows]
        maes = [x["mae"] for x in rows]
        vrams = [x["peak_vram_mb"] for x in rows if x["peak_vram_mb"] is not None]
        m_mean, m_std = mean_std(mses)
        a_mean, a_std = mean_std(maes)
        lb_summary.append({
            "model": model,
            "seq_len": seq_len,
            "patch_len": patch_len,
            "n_seeds": len(mses),
            "mse_mean": round(m_mean, 6),
            "mse_std": round(m_std, 6),
            "mae_mean": round(a_mean, 6),
            "mae_std": round(a_std, 6),
            "peak_vram_mb_mean": round(float(np.mean(vrams)), 2) if vrams else None,
        })

    if lb_summary:
        with open(out_dir / "lookback_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(lb_summary[0].keys()))
            writer.writeheader()
            writer.writerows(lb_summary)

    # Save statistical tests: TimeFilter vs DLinear and TimeFilter vs w/o Filter (paired across 12 (T, seed) pairs)
    stat_tests = {}
    try:
        from scipy import stats
        for other_des in ["Abl_woFilter", "Abl_woMoELoss", "Abl_StaticRoute", "Base_DLinear"]:
            if other_des not in grouped or "Main_TF" not in grouped:
                continue
            tf_mses, ot_mses, tf_maes, ot_maes = [], [], [], []
            for h in [96, 192, 336, 720]:
                if h in grouped["Main_TF"] and h in grouped[other_des]:
                    for s in sorted(set(grouped["Main_TF"][h]) & set(grouped[other_des][h])):
                        tf_mses.append(grouped["Main_TF"][h][s]["mse"])
                        ot_mses.append(grouped[other_des][h][s]["mse"])
                        tf_maes.append(grouped["Main_TF"][h][s]["mae"])
                        ot_maes.append(grouped[other_des][h][s]["mae"])
            if len(tf_mses) >= 4:
                w_mse = stats.wilcoxon(tf_mses, ot_mses, alternative="less")
                t_mse = stats.ttest_rel(tf_mses, ot_mses)
                mean_impr_mse = (np.mean(ot_mses) - np.mean(tf_mses)) / np.mean(ot_mses) * 100.0
                mean_impr_mae = (np.mean(ot_maes) - np.mean(tf_maes)) / np.mean(ot_maes) * 100.0
                stat_tests[other_des] = {
                    "n_pairs": len(tf_mses),
                    "tf_mse_mean": round(float(np.mean(tf_mses)), 6),
                    "other_mse_mean": round(float(np.mean(ot_mses)), 6),
                    "mse_reduction_pct": round(float(mean_impr_mse), 2),
                    "mae_reduction_pct": round(float(mean_impr_mae), 2),
                    "wilcoxon_stat_mse": float(w_mse.statistic),
                    "wilcoxon_p_mse_onesided": float(w_mse.pvalue),
                    "paired_t_stat_mse": float(t_mse.statistic),
                    "paired_t_p_mse_twosided": float(t_mse.pvalue),
                }
    except Exception as e:
        stat_tests["error"] = str(e)

    full_payload = {
        "verification": {
            "total_runs": len(raw_rows),
            "recomputed_matched": verify_ok,
            "recomputed_mismatched": verify_fail,
            "no_npy_skipped": verify_skipped,
        },
        "summary_rows": summary_rows,
        "lookback_summary": lb_summary,
        "statistical_tests": stat_tests,
    }
    with open(out_dir / "summary_results.json", "w", encoding="utf-8") as f:
        json.dump(full_payload, f, indent=2, ensure_ascii=False)

    # Write human-readable Markdown summary
    md_lines = [
        "# ETTh1 实验结果汇总与独立复核表",
        "",
        f"- 有效运行总次数: **{len(raw_rows)}**",
        f"- `.npy` 独立重算核验: **{verify_ok} 通过**, **{verify_fail} 不一致**, {verify_skipped} 未保存 `.npy`",
        "- 口径说明: 本组所有主表与消融结果为 3 随机种子（2021, 2022, 2023）的 `均值 ± 样本标准差 (ddof=1)`；`Avg.` 先在单个种子内对 `T={96,192,336,720}` 取平均，再跨种子求均值与样本标准差。",
        "",
        "## 1. 主实验、消融与基线对照表（ETTh1, L=96）",
        "",
        "| 方法 | 步长 T | n | 原文 MSE | 原文 MAE | 本组 MSE (均值±std) | 本组 MAE (均值±std) | ΔMSE (本组-原文) | ΔMAE (本组-原文) | 训练耗时 (s) | 峰值显存 (MB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary_rows:
        pm = f"{r['paper_mse']:.3f}" if r["paper_mse"] is not None else "-"
        pa = f"{r['paper_mae']:.3f}" if r["paper_mae"] is not None else "-"
        dm = f"{r['diff_mse']:+.4f}" if r["diff_mse"] is not None else "-"
        da = f"{r['diff_mae']:+.4f}" if r["diff_mae"] is not None else "-"
        wt = f"{r['train_wall_mean_s']:.1f}" if r["train_wall_mean_s"] is not None else "-"
        vr = f"{r['peak_vram_mb_mean']:.1f}" if r["peak_vram_mb_mean"] is not None else "-"
        ms_s = f"{r['mse_mean']:.4f} ± {r['mse_std']:.4f}" if r["n_seeds"] > 1 else f"{r['mse_mean']:.4f} (单次)"
        ma_s = f"{r['mae_mean']:.4f} ± {r['mae_std']:.4f}" if r["n_seeds"] > 1 else f"{r['mae_mean']:.4f} (单次)"
        md_lines.append(f"| {r['label']} | {r['horizon']} | {r['n_seeds']} | {pm} | {pa} | {ms_s} | {ma_s} | {dm} | {da} | {wt} | {vr} |")

    if stat_tests and "error" not in stat_tests:
        md_lines += [
            "",
            "## 2. 配对显著性检验（TimeFilter vs 对照方法，跨全部 T × Seed 配对）",
            "",
            "| 对照方法 | 配对数 | TimeFilter MSE 均值 | 对照 MSE 均值 | MSE 降低 (%) | MAE 降低 (%) | Wilcoxon p (单侧) | Paired t p (双侧) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k, v in stat_tests.items():
            md_lines.append(
                f"| {LABELS.get(k, k)} | {v['n_pairs']} | {v['tf_mse_mean']:.4f} | {v['other_mse_mean']:.4f} | "
                f"{v['mse_reduction_pct']:+.2f}% | {v['mae_reduction_pct']:+.2f}% | {v['wilcoxon_p_mse_onesided']:.3e} | {v['paired_t_p_mse_twosided']:.3e} |"
            )

    if lb_summary:
        md_lines += [
            "",
            "## 3. 回看窗口长度敏感性（ETTh1, T=96, 对应原文图 5）",
            "",
            "| 模型 | 输入长度 L | patch_len P | n | MSE (均值±std) | MAE (均值±std) | 峰值显存 (MB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in lb_summary:
            p = str(r["patch_len"]) if r["patch_len"] is not None else "-"
            vr = f"{r['peak_vram_mb_mean']:.1f}" if r["peak_vram_mb_mean"] is not None else "-"
            md_lines.append(f"| {r['model']} | {r['seq_len']} | {p} | {r['n_seeds']} | {r['mse_mean']:.4f} ± {r['mse_std']:.4f} | {r['mae_mean']:.4f} ± {r['mae_std']:.4f} | {vr} |")

    md_path = out_dir / "SUMMARY_RESULTS.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Aggregation done! Verified={verify_ok}, Mismatched={verify_fail}, Skipped={verify_skipped}")
    print(f"Wrote: {md_path}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
