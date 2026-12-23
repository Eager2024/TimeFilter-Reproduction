"""
Batch experiment runner for TimeFilter (ICML 2025) ETTh1 reproduction.
Runs official-hyperparameter main experiments, ablations, DLinear baseline,
and optional bonus look-back horizon experiments with real CLI seed control.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_DIR = REPO_ROOT.parent.parent / "04_实验记录"
SEEDS = [2021, 2022, 2023]
HORIZONS = [96, 192, 336, 720]


def d_ff_for_pred_len(pred_len: int) -> int:
    # Official scripts/ETTh1.sh: d_ff=256 for T in {96, 192, 336}, d_ff=128 for T=720
    return 128 if pred_len == 720 else 256


def build_timefilter_cmd(
    python_exe: str,
    pred_len: int,
    seed: int,
    des: str,
    output_dir: str,
    result_txt: str,
    seq_len: int = 96,
    patch_len: int = 2,
    filter_mode: str = "psf",
    disable_filter: bool = False,
    disable_moe_loss: bool = False,
    save_preds: bool = False,
    save_routing: bool = False,
    smoke_test: bool = False,
    deterministic: bool = False,
):
    cmd = [
        python_exe, "-u", str(REPO_ROOT / "run.py"),
        "--task_name", "long_term_forecast",
        "--is_training", "1",
        "--root_path", str(REPO_ROOT / "data"),
        "--data_path", "ETTh1.csv",
        "--model_id", f"ETTh1_{seq_len}_{pred_len}",
        "--model", "TimeFilter",
        "--data", "ETTh1",
        "--features", "M",
        "--seq_len", str(seq_len),
        "--label_len", "48",
        "--pred_len", str(pred_len),
        "--e_layers", "2",
        "--d_layers", "1",
        "--factor", "3",
        "--enc_in", "7",
        "--dec_in", "7",
        "--c_out", "7",
        "--dropout", "0.8",
        "--patch_len", str(patch_len),
        "--pos", "0",
        "--des", des,
        "--learning_rate", "0.0001",
        "--batch_size", "32",
        "--train_epochs", "10",
        "--d_model", "128",
        "--d_ff", str(d_ff_for_pred_len(pred_len)),
        "--n_heads", "4",
        "--alpha", "0.1",
        "--top_p", "0.5",
        "--lradj", "cosine",
        "--num_workers", "0",
        "--itr", "1",
        "--seed", str(seed),
        "--filter_mode", filter_mode,
        "--output_dir", output_dir,
        "--result_txt", result_txt,
    ]
    if disable_filter:
        cmd.append("--disable_filter")
    if disable_moe_loss:
        cmd.append("--disable_moe_loss")
    if save_preds:
        cmd.append("--save_preds")
    if save_routing:
        cmd.append("--save_routing")
    if smoke_test:
        cmd.append("--smoke_test")
    if deterministic:
        cmd.append("--deterministic")
    return cmd


def build_dlinear_cmd(
    python_exe: str,
    pred_len: int,
    seed: int,
    des: str,
    output_dir: str,
    result_txt: str,
    seq_len: int = 96,
    lr: float = 0.005,
    lradj: str = "type1",
    save_preds: bool = False,
    early_stop: bool = True,
):
    cmd = [
        python_exe, "-u", str(REPO_ROOT / "run.py"),
        "--task_name", "long_term_forecast",
        "--is_training", "1",
        "--root_path", str(REPO_ROOT / "data"),
        "--data_path", "ETTh1.csv",
        "--model_id", f"ETTh1_{seq_len}_{pred_len}",
        "--model", "DLinear",
        "--data", "ETTh1",
        "--features", "M",
        "--seq_len", str(seq_len),
        "--label_len", "48",
        "--pred_len", str(pred_len),
        "--moving_avg", "25",
        "--enc_in", "7",
        "--dec_in", "7",
        "--c_out", "7",
        "--des", des,
        "--learning_rate", str(lr),
        "--batch_size", "32",
        "--train_epochs", "10",
        "--patience", "3",
        "--lradj", lradj,
        "--num_workers", "0",
        "--itr", "1",
        "--seed", str(seed),
        "--output_dir", output_dir,
        "--result_txt", result_txt,
    ]
    if save_preds:
        cmd.append("--save_preds")
    if early_stop:
        cmd.append("--early_stop")
    return cmd


def find_existing_meta(output_dir: Path, model: str, seq_len: int, pred_len: int, des: str, seed: int):
    for meta_path in output_dir.glob(f"*{model}_ETTh1*sl{seq_len}*pl{pred_len}*_{des}_s{seed}_0/run_meta.json"):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if not meta.get("smoke_test", False):
                return meta_path, meta
        except Exception:
            pass
    return None, None


def run_job(job_name: str, cmd: list, log_dir: Path, skip_existing: bool = True, output_dir: Path = None, match_info=None):
    if skip_existing and output_dir is not None and match_info is not None:
        meta_path, meta = find_existing_meta(output_dir, **match_info)
        if meta is not None:
            print(f"[SKIP] {job_name} (already completed: mse={meta['metrics']['mse']:.4f}, mae={meta['metrics']['mae']:.4f})")
            return {"job": job_name, "status": "skipped", "meta_path": str(meta_path), "metrics": meta["metrics"]}

    log_dir.mkdir(parents=True, exist_ok=True)
    safe_name = job_name.replace(" ", "_").replace("/", "_")
    log_path = log_dir / f"{safe_name}.log"
    t0 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] >>> START {job_name}")
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"# Job: {job_name}\n")
        lf.write(f"# Time: {datetime.now().isoformat()}\n")
        lf.write(f"# Cmd: {' '.join(cmd)}\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in ("Random seed set to:", "Model params:", "Epoch: ", "mse:", "Error", "Traceback", "Early stopping")):
                print("  " + line.rstrip())
        ret = proc.wait()
    elapsed = time.time() - t0
    status = "ok" if ret == 0 else f"failed({ret})"
    print(f"[{datetime.now().strftime('%H:%M:%S')}] <<< END {job_name} | status={status} | wall={elapsed:.1f}s | log={log_path.name}")
    if ret != 0:
        raise RuntimeError(f"Job {job_name} failed with exit code {ret}. Check {log_path}")
    return {"job": job_name, "status": status, "wall_s": round(elapsed, 2), "log_path": str(log_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=str, required=True,
                        choices=["seed_verify", "main", "ablation", "baseline", "lookback", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--output_dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--log_dir", type=str, default=str(DEFAULT_LOG_DIR / "raw_logs"))
    parser.add_argument("--result_txt", type=str, default=str(REPO_ROOT / "result_long_term_forecast.txt"))
    parser.add_argument("--force", action="store_true", help="Re-run even if run_meta.json already exists")
    parser.add_argument("--ablations", type=str, nargs="+",
                        default=["Abl_woFilter", "Abl_woMoELoss", "Abl_StaticRoute", "Abl_TopK", "Abl_RandomK"],
                        help="Subset of ablations to run when --suite ablation")
    args = parser.parse_args()

    py = sys.executable
    out_dir = Path(args.output_dir)
    log_dir = Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    skip = not args.force

    records = []

    if args.suite == "seed_verify":
        smoke_out = out_dir / "_seed_verify"
        smoke_out.mkdir(parents=True, exist_ok=True)
        for label, seed in [("seed2021_run1", 2021), ("seed2021_run2", 2021), ("seed2022_run1", 2022)]:
            cmd = build_timefilter_cmd(
                py, pred_len=96, seed=seed, des=f"SeedVerify_{label}",
                output_dir=str(smoke_out), result_txt=str(smoke_out / "verify.txt"),
                smoke_test=True, deterministic=True,
            )
            records.append(run_job(f"seed_verify_{label}", cmd, log_dir / "seed_verify", skip_existing=False))

        # Parse and verify hashes & epoch-1 losses
        metas = {}
        for label in ["seed2021_run1", "seed2021_run2", "seed2022_run1"]:
            matches = list(smoke_out.glob(f"*SeedVerify_{label}*/run_meta.json"))
            assert len(matches) == 1, f"Expected 1 meta for {label}, got {len(matches)}"
            with open(matches[0], "r", encoding="utf-8") as f:
                metas[label] = json.load(f)

        h1 = metas["seed2021_run1"]["train_stats"]["init_weight_sha256"]
        h2 = metas["seed2021_run2"]["train_stats"]["init_weight_sha256"]
        h3 = metas["seed2022_run1"]["train_stats"]["init_weight_sha256"]
        l1 = metas["seed2021_run1"]["train_stats"]["epoch_logs"][0]["train_loss"]
        l2 = metas["seed2021_run2"]["train_stats"]["epoch_logs"][0]["train_loss"]
        l3 = metas["seed2022_run1"]["train_stats"]["epoch_logs"][0]["train_loss"]
        summary = {
            "seed2021_run1": {"init_sha256": h1, "epoch1_train_loss": l1, "epoch1_time_s": metas["seed2021_run1"]["train_stats"]["epoch_logs"][0]["epoch_time_s"]},
            "seed2021_run2": {"init_sha256": h2, "epoch1_train_loss": l2, "epoch1_time_s": metas["seed2021_run2"]["train_stats"]["epoch_logs"][0]["epoch_time_s"]},
            "seed2022_run1": {"init_sha256": h3, "epoch1_train_loss": l3, "epoch1_time_s": metas["seed2022_run1"]["train_stats"]["epoch_logs"][0]["epoch_time_s"]},
            "same_seed_reproducible_init": h1 == h2,
            "diff_seed_independent_init": h1 != h3,
            "diff_seed_different_loss": abs(l1 - l3) > 1e-6,
            "all_checks_passed": (h1 == h2) and (h1 != h3) and (abs(l1 - l3) > 1e-6),
        }
        verify_path = DEFAULT_LOG_DIR / "seed_verification.json"
        verify_path.parent.mkdir(parents=True, exist_ok=True)
        with open(verify_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print("\n=== SEED VERIFICATION SUMMARY ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if not summary["all_checks_passed"]:
            raise RuntimeError("Seed verification failed!")
        return

    if args.suite in ("main", "all"):
        for pred_len in args.horizons:
            for seed in args.seeds:
                des = "Main_TF"
                # Save full preds for all T=96/192/336/720 on seed 2021 (for OT curves & verification),
                # and save preds on all seeds so we can independently verify every metric!
                cmd = build_timefilter_cmd(
                    py, pred_len=pred_len, seed=seed, des=des,
                    output_dir=str(out_dir), result_txt=args.result_txt,
                    save_preds=True,
                    save_routing=(pred_len == 96 or seed == 2021),
                )
                records.append(run_job(
                    f"main_TF_T{pred_len}_s{seed}", cmd, log_dir / "main",
                    skip_existing=skip, output_dir=out_dir,
                    match_info={"model": "TimeFilter", "seq_len": 96, "pred_len": pred_len, "des": des, "seed": seed},
                ))

    if args.suite in ("ablation", "all"):
        ablations = [
            ("Abl_woFilter", {"disable_filter": True, "filter_mode": "none"}),
            ("Abl_woMoELoss", {"disable_moe_loss": True, "filter_mode": "psf"}),
            ("Abl_StaticRoute", {"filter_mode": "static"}),
            ("Abl_TopK", {"filter_mode": "topk"}),
            ("Abl_RandomK", {"filter_mode": "randomk"}),
        ]
        ablations = [(d, kw) for d, kw in ablations if d in args.ablations]
        for des, kwargs in ablations:
            for pred_len in args.horizons:
                for seed in args.seeds:
                    cmd = build_timefilter_cmd(
                        py, pred_len=pred_len, seed=seed, des=des,
                        output_dir=str(out_dir), result_txt=args.result_txt,
                        save_preds=(seed == 2021 or des in ("Abl_woFilter", "Abl_woMoELoss")),
                        save_routing=(des in ("Abl_woMoELoss", "Abl_StaticRoute") and pred_len == 96 and seed == 2021),
                        **kwargs,
                    )
                    records.append(run_job(
                        f"{des}_T{pred_len}_s{seed}", cmd, log_dir / "ablation",
                        skip_existing=skip, output_dir=out_dir,
                        match_info={"model": "TimeFilter", "seq_len": 96, "pred_len": pred_len, "des": des, "seed": seed},
                    ))

    if args.suite in ("baseline", "all"):
        for pred_len in args.horizons:
            for seed in args.seeds:
                des = "Base_DLinear"
                cmd = build_dlinear_cmd(
                    py, pred_len=pred_len, seed=seed, des=des,
                    output_dir=str(out_dir), result_txt=args.result_txt,
                    lr=0.005, lradj="type1", save_preds=True, early_stop=True,
                )
                records.append(run_job(
                    f"baseline_DLinear_T{pred_len}_s{seed}", cmd, log_dir / "baseline",
                    skip_existing=skip, output_dir=out_dir,
                    match_info={"model": "DLinear", "seq_len": 96, "pred_len": pred_len, "des": des, "seed": seed},
                ))

    if args.suite in ("lookback", "all"):
        # Paper Sec. 5.4 / Fig. 5: look-back horizon sensitivity with patch_len scaled proportionally
        # Keep num_patches ~ 48 (as in L=96, P=2 -> N=48) to test memory stability & noise robustness
        lookback_configs = [
            (48, 1),
            (96, 2),
            (192, 4),
            (336, 7),
            (512, 16),
        ]
        for seq_len, patch_len in lookback_configs:
            if seq_len == 96 and patch_len == 2:
                continue  # Already covered in main suite!
            for seed in args.seeds:
                des = f"Lookback_L{seq_len}_P{patch_len}"
                cmd = build_timefilter_cmd(
                    py, pred_len=96, seed=seed, des=des,
                    seq_len=seq_len, patch_len=patch_len,
                    output_dir=str(out_dir), result_txt=args.result_txt,
                    save_preds=False, save_routing=False,
                )
                records.append(run_job(
                    f"lookback_TF_L{seq_len}_P{patch_len}_T96_s{seed}", cmd, log_dir / "lookback",
                    skip_existing=skip, output_dir=out_dir,
                    match_info={"model": "TimeFilter", "seq_len": seq_len, "pred_len": 96, "des": des, "seed": seed},
                ))
            # Also DLinear for same look-back horizons (3 seeds)
            for seed in args.seeds:
                des = f"Lookback_DL_L{seq_len}"
                cmd = build_dlinear_cmd(
                    py, pred_len=96, seed=seed, des=des, seq_len=seq_len,
                    output_dir=str(out_dir), result_txt=args.result_txt,
                    lr=0.005, lradj="type1", save_preds=False, early_stop=True,
                )
                records.append(run_job(
                    f"lookback_DL_L{seq_len}_T96_s{seed}", cmd, log_dir / "lookback",
                    skip_existing=skip, output_dir=out_dir,
                    match_info={"model": "DLinear", "seq_len": seq_len, "pred_len": 96, "des": des, "seed": seed},
                ))

    status_path = DEFAULT_LOG_DIR / f"runner_status_{args.suite}.json"
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump({"suite": args.suite, "timestamp": datetime.now().isoformat(), "records": records}, f, indent=2, ensure_ascii=False)
    print(f"\nSuite '{args.suite}' complete! Status written to {status_path}")


if __name__ == "__main__":
    main()
