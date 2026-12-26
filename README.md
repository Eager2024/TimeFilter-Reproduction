# TimeFilter：ICML 2025 论文复现

本仓库复现 ICML 2025 论文 *TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting*（PMLR 267，arXiv:2501.13041v2）。工作包括 ETTh1 主实验、窗口长度扫描、消融与 DLinear 对照、四种模型的跨设备复核，以及多数据集扩展。

## 成员

| 成员 | 主要分工 |
| --- | --- |
| A 胡正一 | 环境与数据说明、种子验证、仓库文档，组长汇总 |
| B 侯德盛 | 训练入口、主实验与回看日志、六数据集扩展 |
| C 张铭伦 | 模型消融、DLinear 基线、效率基准、C 组实验记录 |
| D 贾佳腾 | 独立复跑、结果核验、统计检验、跨设备对照与可视化 |

## 快速入口

- [成果汇总](成果汇总.md)：核心指标、B 的多数据集结果及证据索引。
- [实验主表](04_实验记录/SUMMARY_RESULTS.md)：三种子均值与样本标准差、回看实验和三人共同覆盖的设置。
- [四台设备复核](04_实验记录/cross_machine_check.md)：同配置下的差异、版本与口径说明。
- [评估说明](evaluation/README.md) 与 [D 独立复跑说明](independent_D/README.md)。
- [提交材料与分工表](docs/附录A_分工核对.md)、[Git 记录快照](docs/git_history.txt)。

## 仓库状态

四名成员的个人完整存档分别保留在 `member/*-full` 分支。四个功能分支已按 A → B → C → D 的顺序通过 PR 合并：

- A：`feat/env-docs` → PR #1，合并提交 `e888364`
- B：`exp/main-etth1` → PR #2，合并提交 `1e5f8e4`
- C：`exp/ablation-baseline` → PR #3，合并提交 `f4e138f`
- D：`feat/eval-viz` → PR #4，合并提交 `cc54883`

## 环境与数据

A 的训练环境为 Windows、NVIDIA GeForce RTX 4060 Laptop GPU、Python 3.10.22、PyTorch 2.5.1+cu121、CUDA 12.1。完整依赖见 `environment.yml` 与 `requirements_repro.txt`；其他设备的环境记录在 `docs/env/` 下。

ETTh1 数据放置位置和来源见 [数据说明](data/README.md)。仓库不保存原始大数据集、checkpoint、预测数组和模型权重，相关记录已从 `.gitignore` 排除。

## 无需 GPU 的复核

在仓库根目录使用已安装依赖的 Python 执行：

```sh
python scripts/verify_b.py
python scripts/check_release.py
python evaluation/test_analysis.py
python scripts/plot_check.py
```

其中 `check_release.py` 核对 130 条正式运行记录，输出 `PASS 130`；`test_analysis.py` 包含 3 项单元测试。依赖主要包括 NumPy、Matplotlib；无需 GPU。

原始证据的深度核验需要 A、C 的原始 ZIP 与完整 `TimeFilter-Local` 目录并排存放。将环境变量 `TF_INPUT` 指向其共同父目录、`TF_OUTPUT` 指向新的输出目录后，可运行 `python audit_source/verify_acd.py`；B 的记录运行 `python scripts/verify_b.py`。分发包未附带预测数组，不能据此重算原始数组层面的误差。

## 主实验与效率测试

在主项目的 Python 环境（A：Python 3.10，RTX 4060，CUDA 12.1）中可执行：

```sh
python -m pip install -r requirements_repro.txt --extra-index-url https://download.pytorch.org/whl/cu121
python scripts/run_experiments.py --suite seed_verify
python scripts/run_experiments.py --suite all
python scripts/benchmark_efficiency.py
python scripts/aggregate_and_verify.py
python scripts/plot_figures.py
```

只运行单个配置时，可使用 `python scripts/run_experiments.py --suite main --seeds 2021 --horizons 96`。聚合与原始绘图脚本依赖新训练生成的 `results/`，单次运行不足以生成整套表格和图表。

## 扩展与独立验证

- **B 的六数据集扩展**：代码位于 `extension_B/`，在 Bash 下运行 `extension_B/repro_scripts/ETTh1.sh` 等六个脚本。B 的实验固定种子 2021，不适用主程序的多种子入口。B 的解释器、依赖和结果分别见 `docs/env/B/`、`04_实验记录/B/`。
- **D 的独立复核**：代码与输出位于 `independent_D/`，统计和绘图工具位于 `evaluation/`；历史元数据在 `04_实验记录/D/`。独立训练生成的权重、数组与日志保留在本地，不进入本仓库。

## 版本与材料来源

主项目采用 A 交接版本的统一接口和实验矩阵，并整合 B、C 的代码与日志。B 使用独立训练入口；D 的独立复跑、评估和路由分析单独报告。`docs/code_diff.csv` 保留各成员原始 Python 文件在统一换行后的哈希对照，空白表示该成员原包没有对应文件。各功能分支的提交记录和 PR 保留原作者信息。归档日志统一为 UTF-8，部分本机路径已替换为相对路径，原始交接包另存。

## AI 工具辅助范围

课程要求如实说明 AI 工具的使用范围，相关记录保留在各成员材料中：

- A：AI 编程助手参与源码排查、兼容性补丁、批处理/核验脚本和文档整理；实验在本机运行，主要指标由 `aggregate_and_verify.py` 重算。详见 `docs/A_个人日志.md`。
- B：使用 WorkBuddy 辅助环境与依赖检查、兼容性补丁、脚本及文档起草；模型结构、损失与训练评测逻辑未由 AI 改动。详见 `docs/B_个人日志.md`。
- C：使用 AI 编程助手辅助环境排查、脚本修改、统计分析、作图与文档定稿。详见 `docs/C_个人日志.md`。
- D：独立复跑代码、实验执行与分析、评估工具使用 Codex 辅助。详见 `independent_D/README.md`、`evaluation/README.md` 和 `docs/D_个人日志.md`。

最终报告中仍需结合各人的实际使用和核验情况说明 AI 辅助范围。
