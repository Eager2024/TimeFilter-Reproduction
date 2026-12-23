# 成员 A 个人复现快照（胡正一）

- 成员：A / 胡正一 / huzhengyi
- GitHub 账号：`Eager2024`
- 个人分支：`member/a-huzhengyi-full`
- 快照整理日期：2026-12-23
- 分支起点：`origin/main`（`bd57d33aa88b9f00eb053a7da62ef228d0172c3f`）
- 参考仓库：`Eager2024/TimeFilter-Reproduction`
- 性质：第一阶段个人完整快照分支，保留个人独立运行材料；不是功能分支，不合并到 `main`，也不替代课程最终提交包。

## 1. 分支内容

| 类别 | 位置 | 说明 |
| --- | --- | --- |
| 完整代码与脚本 | `run.py`、`exp/`、`layers/`、`models/`、`data_provider/`、`utils/`、`scripts/`、`assets/` | 实验所用源码、官方脚本、实验批处理、独立核验、效率测试与绘图脚本 |
| 原始训练日志 | `logs/` | 61 个未改名的原始 `.log`：主实验 12、消融 26、DLinear 基线 12、回看窗口 8、种子验证 3 |
| 汇总结果与运行元数据 | `results_summary/` | 汇总 CSV/JSON/Markdown、效率测试、运行状态、种子验证、`run_meta_all/` 61 份逐 run 元数据 |
| 结果图 | `figures/` | 7 组图，每组 300 DPI PNG 与矢量 PDF，共 14 个文件 |
| 环境与硬件 | `environment.yml`、`requirements.txt`、`requirements_repro.txt`、`A胡正一_requirements.txt`、`A胡正一_gpu_info.txt` | Python 依赖、GPU/驱动、PyTorch/CUDA/NumPy/Pandas 等版本 |
| 个人复现日志 | `附录C_复现日志_A胡正一_1223.md` | 按原交接包草稿补全成员、账号、分支和可核对路径；本人实际投入时段与签字仍留待本人确认 |
| 复现说明 | `README.md`、`README_official.md`、本文件 | 工程修改与运行方法、官方说明副本、分支材料索引 |

快照共 **206 个文件**（不含 `.git`），约 **4.82 MiB（5.06 MB）**。代码目录不含 `__pycache__`、`.pyc`、模型权重、数据或虚拟环境。

## 2. 实验材料摘要

- 设备与软件：NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)，Python 3.10.22，PyTorch `2.5.1+cu121`，CUDA 12.1，NumPy 2.2.5，Pandas 2.3.3。
- 随附结果记录：58 组正式训练、3 组种子验证、7 组同设备效率测试。
- 随附汇总记录中的独立重算状态：`Verified=50, Mismatched=0, Skipped=8`；8 组回看窗口扩展实验没有保存预测数组。
- 种子验证记录表明：同一 seed 的初始化哈希与首轮 loss 可复现，不同 seed 的初始化及训练轨迹不同。
- `TimeFilter` 官方默认 `seed=2021` 的四步长平均 MSE/MAE 为 `0.4187 / 0.4273`；修复 `--seed` 后的三个独立种子均值为 `0.4319 ± 0.0120 / 0.4334 ± 0.0053`。其余主实验、消融、DLinear 基线、回看窗口、效率与统计检验数据见 `results_summary/SUMMARY_RESULTS.md` 和 `results_summary/EXPERIMENT_SUMMARY_FOR_REPORT.md`。

以上为随附原始日志和汇总脚本输出所记录的结果；本快照仅归档这些材料，没有重训或重新计算预测数组。不同结果的适用范围、统计口径与限制以原始日志和汇总文件为准。

## 3. 按上传规范排除的内容

以下内容未进入 GitHub 分支，保留于原有本地工作目录或离线交接包：

- 模型权重 `checkpoints/`、`*.pth` / `*.pt` / `*.ckpt`；
- 虚拟环境、缓存、IDE 配置：`pytorch_env/`、`__pycache__/`、`*.pyc`、`.vscode/`、`.idea/`；
- 原始 `data/ETTh1.csv` 及其他大数据集；
- 全量预测、真值、指标与路由数组 `*.npy` / `*.npz`，包括离线交接包中的 `05_check_npy/` 和 `metrics_all/`；
- 该离线包中只用于打包的重复结果副本。`result_long_term_forecast.txt` 仅在仓库根目录保留一份。

根目录 `.gitignore` 已按小组规范显式忽略上述类型，避免后续误传。这样处理导致仅凭本分支不能直接重跑 `.npy` 独立核验；若需要重算，请从本地原始 `results/` 或线下交接包获取对应数组。

## 4. 对原始交接材料的只读整理

本快照以 2026-12-22 的成员 A 交接包为基础整理，未改写任何原始训练日志、图表或汇总表数字。为适应公开 Git 仓库，仅做了以下文本整理：

1. 将原为 UTF-16LE 的 `environment.yml` 与 `requirements_repro.txt` 转为 UTF-8，并去掉 `environment.yml` 中机器相关的 `prefix:` 行；`A胡正一_requirements.txt` 为同一依赖清单的规范命名副本。
2. `A胡正一_gpu_info.txt` 保留原始 NVIDIA-SMI 显卡/驱动表和 Python/PyTorch/CUDA 软件栈，省略原导出中与实验无关的本机进程列表。
3. `附录C_复现日志_A胡正一_1223.md` 由原草稿整理，成员、账号、分支、路径为据实填写；原草稿未提供的个人投入起止时间、总耗时及本人签字没有编造。

## 5. 使用建议

- 查阅源码与修改点：先读 `README.md`、`run.py`、`scripts/run_experiments.py`、`scripts/aggregate_and_verify.py`。
- 核对实验真实性：结合 `logs/` 与 `results_summary/run_meta_all/` 逐 run 对照。
- 查看图表与结论：`figures/` 与 `results_summary/SUMMARY_RESULTS.md`。
- 本分支不应被直接合并覆盖 `main`；第二阶段由各成员按分工从 `main` 切功能分支并提 PR。
