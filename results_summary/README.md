# results_summary

- `repro_results.json`：脚本 `collect_results.py` 解析 `logs/*.log` 生成的逐预测长度 MSE/MAE 与论文对照。
- `run_meta.json`：从日志 `Args in experiment:` 块解析的逐 run 元数据（数据集、预测长度、epoch、batch、学习率、模型维度、dropout、MSE/MAE 与状态）；共 25 个块：23 个主表训练 + 1 个 Weather L=720/T=96 附带实验完成 + 1 个 Weather L=720/T=192 附带实验中断未计。
- 原始日志位于 `logs/`，未做任何数值修改；汇总数值均来自日志中的 `mse:` / `mae:` 行。
