#!/usr/bin/env python
"""Parse the ETTh1 runs, verify 3 seeds per setting, and compare with the paper.

Paper values: TimeFilter / w/o Filter from Tables 8 and 11 of arXiv:2501.13041v2;
DLinear from the DLinear baseline row of Table 8. Values are test MSE / MAE.
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = [
    ("TimeFilter", 96),
    ("TimeFilter", 192),
    ("w/o Filter", 96),
    ("w/o Filter", 192),
    ("DLinear", 96),
    ("DLinear", 192),
]
PAPER = {
    ("TimeFilter", 96): (0.370, 0.394),
    ("TimeFilter", 192): (0.413, 0.420),
    ("w/o Filter", 96): (0.379, 0.398),
    ("w/o Filter", 192): (0.431, 0.429),
    ("DLinear", 96): (0.397, 0.412),
    ("DLinear", 192): (0.446, 0.441),
}
EXPECTED_SEEDS = {2021, 2022, 2023}


def parse_results(path: Path) -> list[dict]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(lines) % 2:
        raise ValueError("result file has an unexpected number of non-empty lines")
    records: list[dict] = []
    for header, metric_line in zip(lines[::2], lines[1::2]):
        if not metric_line.startswith("mse:"):
            raise ValueError(f"missing metric line after: {header}")
        metrics = dict(part.strip().split(":") for part in metric_line.split(","))
        if "smoke" in header.lower() or "_smoke_" in header:
            continue
        pred_match = re.search(r"_pl(\d+)_", header)
        if not pred_match:
            raise ValueError(f"cannot parse pred_len: {header}")
        pred_len = int(pred_match.group(1))
        if pred_len not in (96, 192):
            continue
        if "_woFilter_" in header:
            setting = "w/o Filter"
        elif "_DLinear_" in header:
            setting = "DLinear"
        elif "_TimeFilter_" in header:
            setting = "TimeFilter"
        else:
            raise ValueError(f"cannot parse setting: {header}")
        seed_match = re.search(r"_Exp_s(\d+)_0$", header)
        seed = int(seed_match.group(1)) if seed_match else 2021
        records.append(
            {
                "setting": setting,
                "pred_len": pred_len,
                "seed": seed,
                "mse": float(metrics["mse"]),
                "mae": float(metrics["mae"]),
                "header": header,
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=ROOT / "result_long_term_forecast.txt")
    parser.add_argument("--csv", type=Path, help="also write the raw per-seed rows to CSV")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    records = parse_results(args.result)
    by_key: dict[tuple[str, int], dict[int, dict]] = {}
    for record in records:
        key = (record["setting"], record["pred_len"])
        if record["seed"] in by_key.get(key, {}):
            raise ValueError(f"duplicate result for {key}, seed {record['seed']}")
        by_key.setdefault(key, {})[record["seed"]] = record

    missing = [
        f"{setting},T={pred_len},seed={seed}"
        for setting, pred_len in ORDER
        for seed in sorted(EXPECTED_SEEDS - set(by_key.get((setting, pred_len), {})))
    ]
    if missing:
        print("MISSING: " + "; ".join(missing), file=sys.stderr)
        return 1
    extra = set(by_key) - set(ORDER)
    if extra:
        print(f"UNEXPECTED SETTINGS: {sorted(extra)}", file=sys.stderr)
        return 1
    if any(set(v) != EXPECTED_SEEDS for v in by_key.values()):
        print("Seed sets differ across settings; expected exactly 2021/2022/2023", file=sys.stderr)
        return 1

    print("Raw per-seed test results (MSE / MAE):")
    print("| 设置 | T | seed | MSE | MAE |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for setting, pred_len in ORDER:
        for seed in sorted(EXPECTED_SEEDS):
            r = by_key[(setting, pred_len)][seed]
            print(f"| {setting} | {pred_len} | {seed} | {r['mse']:.6f} | {r['mae']:.6f} |")

    print("\nThree-seed summary vs paper (sample standard deviation, ddof=1):")
    print("| 设置 | T | 论文 MSE | 论文 MAE | 本组 MSE mean±std | 本组 MAE mean±std | ΔMSE | ΔMAE |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    csv_rows: list[dict] = []
    for setting, pred_len in ORDER:
        rows = [by_key[(setting, pred_len)][seed] for seed in sorted(EXPECTED_SEEDS)]
        mse_mean = statistics.mean(r["mse"] for r in rows)
        mae_mean = statistics.mean(r["mae"] for r in rows)
        mse_sd = statistics.stdev(r["mse"] for r in rows)
        mae_sd = statistics.stdev(r["mae"] for r in rows)
        paper_mse, paper_mae = PAPER[(setting, pred_len)]
        print(
            f"| {setting} | {pred_len} | {paper_mse:.3f} | {paper_mae:.3f} | "
            f"{mse_mean:.4f} ± {mse_sd:.4f} | {mae_mean:.4f} ± {mae_sd:.4f} | "
            f"{mse_mean - paper_mse:+.4f} | {mae_mean - paper_mae:+.4f} |"
        )
        for r in rows:
            csv_rows.append(
                {
                    "setting": setting,
                    "pred_len": pred_len,
                    "seed": r["seed"],
                    "mse": f"{r['mse']:.12g}",
                    "mae": f"{r['mae']:.12g}",
                    "paper_mse": f"{paper_mse:.3f}",
                    "paper_mae": f"{paper_mae:.3f}",
                }
            )

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nWrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
