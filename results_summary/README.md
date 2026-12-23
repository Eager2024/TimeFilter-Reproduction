# results_summary

本目录是成员 C（张铭伦）基于原始训练记录生成的交接汇总，不改动原始结果。

- `etth1_three_seed_summary.csv`：6 个设置×预测长度组合的三种子均值、样本标准差、论文参考与差值。
- `run_meta.json`：1 个 smoke 与 18 个正式 run 的配置、日志原始文件名、开始时刻、墙钟、MSE/MAE、环境与数据来源。
- `validation_report.json`：`scripts/verify_handoff.py` 的核验记录（原始日志 epoch 数、日志最终指标与结果文本一致性、逐种子 CSV 及聚合统计）。

重建命令（在项目根目录运行；先把训练环境里已有的日志放在 `logs/`）：

```powershell
python scripts/summarize_seeds.py --csv seed_results.csv
python scripts/build_handoff_artifacts.py
python scripts/verify_handoff.py
```

`seed_results.csv` 18 行是逐种子原始值（来自 `result_long_term_forecast.txt`），SD 为 `statistics.stdev` 的样本标准差（ddof=1）。仅能验证日志/结果文本/统计表一致，未保存预测数组，不能从 pred/true 独立重算。
