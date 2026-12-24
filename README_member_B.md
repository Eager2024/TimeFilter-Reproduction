# 成员 B 个人复现快照（侯德盛）

- 成员：B / 侯德盛 / houdesheng
- GitHub 账号：`houd-bjtu`
- 个人分支：`member/b-houdesheng-full`
- 快照整理日期：2026-12-23（2026-12-24 补跑 PEMS03、PEMS04、Electricity 后更新）
- 分支起点：`origin/main`（`bd57d33aa88b9f00eb053a7da62ef228d0172c3f`）
- 参考仓库：`Eager2024/TimeFilter-Reproduction`
- 性质：第一阶段个人完整快照分支，保留个人独立运行材料；不是功能分支，不合并到 `main`，也不替代课程最终提交包。

## 1. 分支内容

| 类别 | 位置 | 说明 |
| --- | --- | --- |
| 完整代码与脚本 | `run.py`、`exp/`、`layers/`、`models/`、`utils/`、`data_provider/`、`scripts/`、`repro_scripts/`、`collect_results.py`、`plot_results.py`、`assets/` | 复现所用官方源码（含 4 处兼容性补丁）、官方脚本副本与本机复现脚本、结果汇总与绘图脚本 |
| 原始训练日志 | `logs/` | 10 个原始 `.log`：冒烟 1、ETTh1 1、ETTh2 1、ETTm1 1、ETTm2 1、Weather 1、PEMS08 1、PEMS03 1、PEMS04 1、Electricity 1（每个日志内含对应预测长度的全部 epoch 与测试输出） |
| 汇总结果 | `results_summary/` | `repro_results.json`（逐预测长度 MSE/MAE 与论文对照）、`run_meta.json`（逐 run 元数据）、`result_long_term_forecast.txt`（官方运行输出汇总） |
| 结果图 | `figures/` | `comparison_avg.png`（复现与论文按预测长度平均指标对比） |
| 环境与硬件 | `environment.yml`、`requirements.txt`、`requirements_repro.txt`、`B侯德盛_requirements.txt`、`B侯德盛_gpu_info.txt` | Python 依赖清单与 GPU/驱动/PyTorch/CUDA/NumPy/Pandas 版本 |
| 复现说明 | `复现说明.md`、`README_member_B.md`、`README_official.md` | 完整复现说明（环境、数据、补丁、命令、逐点对比与差异分析）、本文件、官方 README 副本 |
| 个人复现日志 | `附录C_复现日志_B侯德盛_1223.md` | 日期、起止时间、用时、遇到的问题与解决方法；本人签字处留待确认 |

快照不含 `__pycache__`、`.pyc`、模型权重、原始数据或虚拟环境。

## 2. 实验材料摘要

- 设备与软件：NVIDIA GeForce RTX 5070 Laptop GPU（8 GB 显存），Windows 11，Python 3.12.16，PyTorch `2.14.1+cu130`，CUDA 运行时 13.0，NumPy 2.5.4，Pandas 3.1.1，scikit-learn 1.9.1；直接复用本机既有 `learn` 环境，未安装新依赖、未新建环境。
- 数据：ETTh1/ETTh2/ETTm1/ETTm2、Weather、Electricity、PEMS08、PEMS03、PEMS04，经 HuggingFace 镜像下载并存放于本地 `TimeFilter/data/`；按规范不重复提交到 Git 分支。
- 正式训练：33 次主表实验（ETT×4 各 4 个预测长度、Weather 4 个、Electricity 4 个、PEMS08/PEMS03/PEMS04 各 3 个），随机种子 2021，单次运行；另加 Weather 表 2 的 L=720、T=96 附带实验 1 次，以及 1 次冒烟测试；全部使用官方超参数。
- 总训练耗时约 10 小时 54 分钟（其中 12 月 24 日补跑：PEMS04 1h11m、PEMS03 2h10m、Electricity 4h43m）。

### 2.1 主表汇总（L=96，按预测长度平均）

| 数据集 | 复现 MSE | 论文 MSE | MSE 偏差 | 复现 MAE | 论文 MAE | MAE 偏差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 0.4176 | 0.420 | -0.57% | 0.4269 | 0.428 | -0.27% |
| ETTh2 | 0.3663 | 0.364 | +0.63% | 0.3989 | 0.397 | +0.48% |
| ETTm1 | 0.3760 | 0.377 | -0.27% | 0.3932 | 0.393 | +0.05% |
| ETTm2 | 0.2710 | 0.272 | -0.37% | 0.3203 | 0.321 | -0.20% |
| **ETT (Avg.)** | **0.3577** | **0.358** | **-0.08%** | **0.3848** | **0.385** | **-0.05%** |
| **Weather** | **0.2402** | **0.239** | **+0.51%** | **0.2700** | **0.269** | **+0.39%** |
| **Electricity** | **0.1670** | **0.158** | **+5.70%** | **0.2635** | **0.256** | **+2.94%** |
| **PEMS08** | **0.0817** | **0.083** | **-1.59%** | **0.1852** | **0.186** | **-0.42%** |
| **PEMS03** | **0.0840** | **0.084** | **-0.01%** | **0.1906** | **0.191** | **-0.19%** |
| **PEMS04** | **0.0828** | **0.083** | **-0.24%** | **0.1863** | **0.186** | **+0.18%** |

除 Electricity T=720 外，所有设置与论文偏差均在 ±1.6% 以内；Electricity 平均偏差主要来自 T=720（MSE 0.2162 vs 0.184，+17.48%），其余三个预测长度偏差 ≤1.10%，已在 `复现说明.md` 第 6 节单独分析。逐预测长度明细见 `复现说明.md` 与 `results_summary/repro_results.json`。此外，Weather 表 2 的 L=720、T=96 附带实验得到 MSE 0.1423 / MAE 0.1938，与论文表 9 的 0.141 / 0.193 吻合。

## 3. 相对官方代码的修改

模型、损失、训练与评测逻辑均未改动；仅做 4 处非算法性兼容补丁：

1. `utils/tools.py`：`np.Inf` → `np.inf`（NumPy 2.x 移除 `np.Inf`）；
2. `data_provider/data_loader.py`：`df.fillna(method='ffill', ...)` → `df.ffill(...).bfill(...)`（pandas 3.x 移除 `method` 参数）；
3. `data_provider/m4.py`：`import patoolib` 改为 `try/except ImportError`（M4 专用依赖，本次不用）；
4. `data_provider/data_loader.py`：`from sktime.datasets import ...` 改为 `try/except ImportError`（UEA 分类专用依赖，本次不用）。

`repro_scripts/` 由官方 `scripts/` 逐字生成，仅将 `CUDA_VISIBLE_DEVICES` 统一为 `0`、将 `python` 改为本机 `E:/Miniconda/envs/learn/python.exe`，超参数未改动。

## 4. 代码审读发现（供汇总与报告引用）

1. **早停实际未启用**：官方 `utils/tools.py` 中 `EarlyStopping.__call__` 的最优模型判断逻辑被整体注释，`save_checkpoint` 每个 epoch 覆盖保存，最终测试使用最后一个 epoch 的权重，`patience` 实际无效。本次未修改，以保持忠实复现。
2. **`top_p == 0.0` 会关闭动态专家过滤**：`layers/TimeFilter_layers.py` 的 `mask_moe.forward` 在 `top_p == 0.0` 时直接返回仅含自环的掩码并令 MoE 损失为 0。官方脚本中 ETTm1、ETTm2 的全部设置、ETTh2 的 T=96/336/720 以及 Traffic 恰使用了 `--top_p 0.0`；这些配置下真正起作用的是 k-NN 构图 + 残差图卷积/FFN 主干，与论文强调的 patch-specific filtration 存在表述差异。
3. **Weather 脚本含两段实验**：`scripts/Weather.sh` 在 L=96 的四次实验后还附带 L=720 的最优回看长度实验（对应论文表 2/表 9）；本次主表只取 L=96 段，L=720 仅完成 T=96 一次作为旁证。

## 5. 未复现内容

受单卡 8 GB 显存与总时长限制，未复现：

- 表 1：Traffic（862 通道）、Solar-Energy（137 通道）；
- 表 3：PEMS07（883 节点，已复现 PEMS03、PEMS04、PEMS08）；
- 表 8 附录全量表：Climate（1763 通道）；
- 表 2 全部最优回看长度搜索、Table 4/11 消融、表 7 三次重复误差棒与效率分析。

原因与可行性评估见 `复现说明.md` 第 7 节。

## 6. 按上传规范排除的内容

以下内容未进入 GitHub 分支，保留于本地工作目录或离线交接包：

- 模型权重 `checkpoints/`、`*.pth` / `*.pt` / `*.ckpt`（约 279 MB）；
- 原始数据 `data/`（约 193 MB：ETT×4、weather、electricity、PEMS03/04/08.npz）；
- 虚拟环境、缓存与 IDE 配置：`pytorch_env/`、`__pycache__/`、`*.pyc`、`.vscode/`、`.idea/`；
- 官方运行生成的空 `results/` 目录与全量 `*.npy` / `*.npz`；本次官方实验代码未写出 `pred.npy` / `true.npy`，因此没有可附的核验数组；
- 离线交接包中仅用于打包的重复副本。

根目录 `.gitignore` 已按小组规范显式忽略上述类型，防止后续误传。

## 7. 使用建议

- 查阅复现过程与差异分析：先读 `复现说明.md`。
- 核对代码改动：`repro_scripts/` 与 4 处补丁文件（`utils/tools.py`、`data_provider/data_loader.py`、`data_provider/m4.py`）。
- 核对实验真实性：`logs/` 原始日志中的 `Args in experiment`、逐 epoch 输出与 `mse:`/`mae:` 行；`results_summary/` 为脚本解析汇总结果。
- 本分支不应被直接合并覆盖 `main`；第二阶段由各成员按分工从 `main` 切功能分支并提 PR。
