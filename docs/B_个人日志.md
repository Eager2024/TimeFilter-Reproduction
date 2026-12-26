# 附录 C · 个人复现日志（成员 B 侯德盛）

- 成员：B / 侯德盛（houdesheng）
- 学号：24331061
- GitHub 账号：`houd-bjtu`
- 个人分支：`member/b-houdesheng-full`
- 日期：2026-12-23
- 复现对象：TimeFilter（ICML 2025，PMLR 267），官方仓库 `TROUBADOUR000/TimeFilter`（commit `dffde87`）
- 设备：Windows 11，NVIDIA GeForce RTX 5070 Laptop GPU（8 GB 显存），Python 3.12.16，PyTorch `2.14.1+cu130`，CUDA 13.0

## 1. 工作时段与用时

> 起止时间依据本地日志文件写入时间、命令记录与汇总产物时间整理；如与本人记忆有出入，以本人确认为准。

| 阶段 | 内容 | 起止时间（2026-12-23） | 用时 |
| --- | --- | --- | ---: |
| 准备 | 阅读作业要求与论文；检查 `learn` 环境与 GPU；克隆官方仓库；经 HuggingFace 镜像下载 6 个数据集至 `TimeFilter/data/` | 约 01:40–01:47 | 约 7 min |
| 冒烟测试 | 修复 4 处新版本兼容问题；ETTh1 96→96 首次跑通 | 约 01:47–01:50 | 约 3 min |
| ETTh1 主实验 | T=96/192/336/720 | 01:50–02:10 | 约 19 min |
| ETTh2 主实验 | T=96/192/336/720 | 02:10–02:21 | 约 12 min |
| ETTm1 主实验 | T=96/192/336/720 | 02:21–02:44 | 约 23 min |
| ETTm2 主实验 | T=96/192/336/720 | 02:44–03:08 | 约 23 min |
| Weather 主实验 | L=96，T=96/192/336/720；附带完成 L=720、T=96 一次 | 03:08–03:57 | 约 49 min |
| PEMS08 主实验 | T=12/24/48 | 03:57–04:38 | 约 41 min |
| 汇总 | `collect_results.py` 汇总、`plot_results.py` 绘图、撰写 `复现说明.md` | 04:38–04:39 | 约 1 min |
| 交接整理 | 核对规范、整理个人分支、生成交接包 | 20:05–20:55 | 约 50 min |

训练与汇总合计约 **2 小时 50 分钟**（23 次主表训练 + 1 次附带实验 + 1 次冒烟；Weather 的 L=720、T=192 任务在完成约 2 个 epoch 后停止）。

## 2. 复现内容

- 环境：直接复用本机既有 `<conda-env>`，**未安装任何新依赖、未新建环境**；超参数完全沿用官方脚本（随机种子 2021，`--itr 1` 单次运行）。
- 数据：ETTh1、ETTh2、ETTm1、ETTm2、Weather、PEMS08，下载到工作空间 `TimeFilter/data/`（约 49 MB）；数据文件按规范不进入 Git 分支。
- 代码：克隆官方仓库到 `TimeFilter/`；在 `repro_scripts/` 生成适配本机的 6 个数据集脚本（官方原脚本副本保留在 `scripts/`）。
- 结果：ETT 四子集平均 MSE 0.3577 / MAE 0.3848（论文 0.358 / 0.385，偏差 -0.08% / -0.05%）；Weather 0.2402 / 0.2700（论文 0.239 / 0.269，+0.51% / +0.39%）；PEMS08 0.0817 / 0.1852（论文 0.083 / 0.186，-1.59% / -0.42%）。

## 3. 遇到的问题与解决方法

| # | 问题 | 原因 | 解决方法 |
| --- | --- | --- | --- |
| 1 | `AttributeError: module 'numpy' has no attribute 'Inf'` | 官方 requirements 固定旧版 NumPy；本机 NumPy 2.5.4 已移除 `np.Inf` | `utils/tools.py` 改为 `np.inf` |
| 2 | pandas 报 `fillna() got an unexpected keyword argument 'method'` | 本机 pandas 3.1.1 移除 `method` 参数 | `data_provider/data_loader.py` 改为 `df.ffill(limit=len(df)).bfill(limit=len(df)).values` |
| 3 | 导入 `data_loader.py` 时因 `patoolib` 缺失报错 | M4 数据集专用依赖，本次不训练 M4 | `data_provider/m4.py` 中将其改为 `try/except ImportError` 可选导入，不额外安装 |
| 4 | 导入 `data_loader.py` 时因 `sktime` 缺失报错 | UEA 分类任务专用依赖，本次不做分类 | `data_provider/data_loader.py` 中改为 `try/except ImportError` 可选导入，不额外安装 |
| 5 | 官方 `Weather.sh` 在 L=96 段之后还执行 L=720 段 | 该脚本同时覆盖论文表 1（L=96）与表 2/表 9（最优回看长度） | 主表只统计 L=96 的 4 次；L=720 仅保留已完成的 T=96 作为旁证（MSE 0.1423 / MAE 0.1938），其余 L=720 任务停止以节省时长 |
| 6 | 部分设置最终测试结果略偏离论文（最大为 ETTh2 T=336，MSE +2.16%） | 官方 `EarlyStopping` 最优模型判断逻辑被整体注释，实际每 epoch 覆盖保存、测试用最后一个 epoch 权重；且本次为单次运行，论文为 3 次均值 ± 标准差（约 ±0.003–0.006） | 保持官方实现不改动，差异归因写入 `复现说明.md` 第 6 节 |
| 7 | ETTm1/ETTm2 等设置未体现动态专家过滤 | 官方脚本对这些设置传 `--top_p 0.0`，`mask_moe.forward` 在该取值下直接关闭动态过滤 | 按官方配置忠实执行，作为代码审读发现记录，供报告讨论 |
| 8 | 未复现 Electricity/Traffic/Solar/Climate/PEMS03/04/07 | 单卡 8 GB 显存 vs 论文 A100 40 GB；这些数据集通道数 307–1763、训练 10–30 epoch，按实测速度单次需数小时且存在 OOM 风险；作业要求只需 1–2 个核心主结果 | 已在 `复现说明.md` 第 7 节逐项说明；本次覆盖 ETT 平均行、Weather 行与 PEMS08 行 |
| 9 | 未生成 `pred.npy` / `true.npy` 核验数组 | 官方 `exp_long_term_forecasting.py` 本次未启用预测数组保存 | 交接包不提供 `05_check_npy/`；指标由原始日志 `mse:`/`mae:` 行与解析脚本输出互相核对 |

## 4. 产出文件

- 个人分支：`member/b-houdesheng-full`（根目录下代码、`logs/`、`results_summary/`、`figures/`、环境文件与本日志）
- 离线交接包：`TimeFilter_全套_B侯德盛_1223_RTX5070Laptop.zip`
- 说明文档：`复现说明.md`、`README_member_B.md`

## 5. AI 工具使用声明

本次任务中，AI 编程助手（WorkBuddy）用于：环境与依赖检查、官方代码兼容性补丁排查、复现脚本批量生成、日志解析与汇总脚本/图表生成、说明文档起草。模型结构、损失函数、训练与评测逻辑及超参数未由 AI 改动；所有实验指标均来自本地真实训练的日志文件与脚本自动解析，未使用手算或编造数值。最终提交前由本人复核。

## 6. 本人确认

- 实际投入时段与总用时：______________________（如与第 1 节一致可写“与上述一致”）
- 本人签字：______________________
- 日期：2026-12-23
