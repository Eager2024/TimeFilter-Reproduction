#!/usr/bin/env python
"""Recheck raw logs, raw result rows and exported summary tables.

This is a consistency check only: it does not have pred.npy/true.npy, so it
cannot recompute test MSE/MAE from predictions.  It verifies that every raw
log has the expected completed epochs and that its final `mse:..., mae:...`
line is exactly the corresponding line in result_long_term_forecast.txt.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from build_handoff_artifacts import ROOT, SEEDS, SETTING_ORDER, load_seed_rows, read_raw_result_file


def main() -> int:
    raw = read_raw_result_file()
    rows = load_seed_rows()
    raw_lines = [
        line.strip()
        for line in (ROOT / "result_long_term_forecast.txt").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(raw_lines) != 38:
        raise AssertionError(f"expected 38 non-empty raw result lines, got {len(raw_lines)}")
    if len(raw) != 19 or len(rows) != 18:
        raise AssertionError(f"expected 19 raw / 18 formal rows, got {len(raw)} / {len(rows)}")

    log_reports = []
    for result_index in range(0, len(raw_lines), 2):
        header, metric_line = raw_lines[result_index], raw_lines[result_index + 1]
        smoke = "smoke" in header.lower()
        if smoke:
            setting = "smoke"
        elif "_woFilter_" in header:
            setting = "w/o Filter"
        elif "_DLinear_" in header:
            setting = "DLinear"
        else:
            setting = "TimeFilter"
        pred_len = int(re.search(r"_pl(\d+)_", header).group(1))
        seed_match = re.search(r"_Exp_s(\d+)_0$", header)
        seed = int(seed_match.group(1)) if seed_match else 2021
        expected_epochs = 1 if smoke else 10
        if smoke:
            path = ROOT / "logs" / "smoke_etth1_96.log"
        else:
            prefix = {"TimeFilter": "timefilter", "w/o Filter": "wofilter", "DLinear": "dlinear"}[setting]
            candidates = [
                path
                for path in (ROOT / "logs").glob(prefix + "*.log")
                if f"_etth1_{pred_len}_" in path.name
                and (
                    (seed == 2021 and "_s2022" not in path.name and "_s2023" not in path.name)
                    or f"_s{seed}_" in path.name
                )
            ]
            if len(candidates) != 1:
                raise AssertionError(f"ambiguous/missing log for {setting},T={pred_len},seed={seed}: {candidates}")
            path = candidates[0]
        text = path.read_bytes().decode("utf-16")
        epoch_lines = re.findall(r"^Epoch: \d+, Steps:", text, flags=re.MULTILINE)
        final_metric_lines = [line.strip() for line in text.splitlines() if line.startswith("mse:")]
        if len(final_metric_lines) != 1:
            raise AssertionError(f"{path.name}: expected one final metric line, got {len(final_metric_lines)}")
        if final_metric_lines[-1] != metric_line:
            raise AssertionError(f"{path.name}: {final_metric_lines[-1]!r} != {metric_line!r}")
        if len(epoch_lines) != expected_epochs:
            raise AssertionError(f"{path.name}: expected {expected_epochs} epochs, got {len(epoch_lines)}")
        header_pred = int(re.search(r"_pl(\d+)_", header).group(1))
        if header_pred != pred_len:
            raise AssertionError(f"{path.name}: header predicts {header_pred}, expected {pred_len}")
        mse, mae = (float(x) for x in re.findall(r"(?:mse|mae):([0-9.eE+-]+)", metric_line))
        if (mse, mae) != raw[(setting, pred_len, seed)]:
            raise AssertionError(f"{path.name}: parsed metrics disagree with raw parser")
        log_reports.append(
            {
                "log": f"logs/{path.name}",
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "expected_epochs": expected_epochs,
                "observed_epochs": len(epoch_lines),
                "final_test_metrics_match_result_file": True,
                "test_mse": mse,
                "test_mae": mae,
            }
        )

    # Verify the summary CSV against the per-seed table and paper reference.
    with (ROOT / "results_summary" / "etth1_three_seed_summary.csv").open(newline="", encoding="utf-8-sig") as handle:
        summary_rows = list(csv.DictReader(handle))
    if len(summary_rows) != 6:
        raise AssertionError(f"expected 6 summary rows, got {len(summary_rows)}")
    for item in summary_rows:
        setting, pred_len = item["setting"], int(item["pred_len"])
        chosen = [row for row in rows if row["setting"] == setting and row["pred_len"] == pred_len]
        if [row["seed"] for row in chosen] != SEEDS or int(item["n"]) != 3:
            raise AssertionError(f"seed coverage invalid for {setting},T={pred_len}")
        checks = {
            "mse_mean": statistics.mean(r["mse"] for r in chosen),
            "mse_sd": statistics.stdev(r["mse"] for r in chosen),
            "mae_mean": statistics.mean(r["mae"] for r in chosen),
            "mae_sd": statistics.stdev(r["mae"] for r in chosen),
            "paper_mse": chosen[0]["paper_mse"],
            "paper_mae": chosen[0]["paper_mae"],
        }
        for key, value in checks.items():
            if not math.isclose(float(item[key]), value, rel_tol=1e-9, abs_tol=1e-12):
                raise AssertionError(f"summary mismatch {setting},T={pred_len},{key}: {item[key]} != {value}")

    report = {
        "schema": "timefilter-handoff-validation-v1",
        "all_passed": True,
        "checked_formal_logs": 18,
        "checked_smoke_logs": 1,
        "raw_result_metric_rows": 19,
        "formal_seed_rows": 18,
        "summary_rows": 6,
        "checks": [
            "all 19 logs decode as UTF-16 and contain expected epoch count (1 smoke, 10 each formal)",
            "every log has one final mse/mae line exactly equal to result_long_term_forecast.txt",
            "seed_results.csv 18 rows match raw result text within relative tolerance 1e-10",
            "summary CSV means/sample SDs (ddof=1) and paper references match per-seed rows",
        ],
        "limits": "No pred.npy/true.npy exists; MSE/MAE were not independently recomputed from predictions.",
        "logs": log_reports,
    }
    out = ROOT / "results_summary" / "validation_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: 19 logs, 18 formal runs, 6 summary rows; wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
