# TimeFilter-Reproduction

> ICML 2025 主会论文 **TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting**（PMLR 267, `arXiv:2501.13041v2`）的复现、消融、基线对照与深度分析代码仓库。  
> 官方代码仓库：<https://github.com/TROUBADOUR000/TimeFilter>  
> 本仓库基于官方开源代码进行最小化、可审计的工程修改（修复随机种子硬编码 bug、新增消融开关与 `DLinear` 基线、补齐预测值/路由统计保存与复现脚本）。

## 1. 环境配置

- 实际实验环境：Windows 11 / NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) / Python 3.10 / PyTorch `2.5.1+cu121` / NumPy `2.2.5` / Pandas `2.3.3` / SciPy `1.15.3` / scikit-learn `1.7.1` / Matplotlib `3.10.9`。
- 完整依赖已导出至本目录：
  - `environment.yml`（Conda 环境导出）
  - `requirements_repro.txt`（Pip 精确版本冻结）
  - `requirements.txt`（官方仓库原始依赖列表）

## 2. 数据准备

使用 Autoformer / iTransformer 标准版 `ETTh1.csv`（17,420 小时采样，7 变量 `HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`，来源：<https://github.com/zhouhaoyi/ETDataset>），放置于：

```text
data/ETTh1.csv
```

## 3. 相对官方代码的关键修改

1. **修复随机种子硬编码 bug（`run.py`）**：官方 `run.py` 在 `argparse` 之前硬编码 `fix_seed = 2021`，命令行 `--seed` 未作用于主训练路径。现已在解析参数后调用 `set_seed(args.seed, deterministic=args.deterministic)` 统一设置 `random`、`numpy`、`torch`、`torch.cuda`，并在 `setting` 字符串中加入 `_s{seed}` 防止多种子结果互相覆盖。
2. **新增消融与分析参数（`run.py`, `models/TimeFilter.py`, `layers/TimeFilter_layers.py`, `exp/exp_long_term_forecasting.py`）**：
   - `--disable_filter`：跳过 PSF 过滤模块（等价于 `--filter_mode none`），保留 STC 阶段 `k-NN` 建图，对齐原文表 11 的 `w/o Filter`。
   - `--disable_moe_loss`：将 MoE 辅助损失权重置为 `0.0`（官方默认 `0.05`），对齐原文表 11 的 `w/o L_imp&dyn`。
   - `--filter_mode {psf, none, static, topk, randomk}`：支持 `Static Routing`（Top-1）等对比实验。
   - `--save_preds`：取消注释并保存 `input.npy`, `pred.npy`, `true.npy`, `metrics.npy`，支持独立重算指标与画图。
   - `--save_routing`：在测试集推理阶段记录每层 MoE 路由概率、选中过滤器组合计数与首样本过滤前后邻接矩阵，用于补齐原文图 4 缺失的 ETTh1 过滤器热力图。
   - `--early_stop`：官方 `utils/tools.py` 中注释掉了早停判断（实际每个 epoch 都保存 checkpoint，等效使用最后一个 epoch）；默认保持官方行为以忠实复现 TimeFilter，仅在标准 `DLinear` 基线上显式开启早停。
3. **新增标准基线（`models/DLinear.py`, `exp/exp_basic.py`）**：按 LTSF-Linear / Time-Series-Library 实现标准 `DLinear`（`moving_avg=25`, `lr=0.005`, `lradj=type1`, `early_stop=True`），复用完全一致的 `ETTh1.csv` 数据划分与评价口径。
4. **兼容性微调**：`utils/tools.py` 中 `np.Inf` 改为 `np.inf`（适配 NumPy 2.x）；`data_provider/data_loader.py` 中 `drop(['date'], 1)` 改为 `drop(['date'], axis=1)`（适配 Pandas 2.x）；对非 ETTh1 所需的可选依赖（`sktime`, `patoolib`, `tqdm`）增加 `try/except ImportError` 保护。

## 4. 一键运行命令

在 `03_代码/TimeFilter-Reproduction` 目录下运行（以 `pytorch_env` 的 Python 为例）：

```bash
# 1. 随机种子独立性与可复现性冒烟验证（1 epoch）
python scripts/run_experiments.py --suite seed_verify

# 2. 受控效率基准测试（同设备 batch_size=32, 含回看窗口显存缩放测试）
python scripts/benchmark_efficiency.py

# 3. TimeFilter 主实验（ETTh1, L=96, T={96,192,336,720} x 3 seeds）
python scripts/run_experiments.py --suite main --horizons 96 192 336 720 --seeds 2021 2022 2023

# 4. 核心消融实验（w/o Filter & w/o L_imp&dyn, 全 4 步长 x 3 seeds）
python scripts/run_experiments.py --suite ablation --ablations Abl_woFilter Abl_woMoELoss --horizons 96 192 336 720 --seeds 2021 2022 2023

# 5. Static Routing 对照验证（Top-1, T={96,192}, seed=2021）
python scripts/run_experiments.py --suite ablation --ablations Abl_StaticRoute --horizons 96 192 --seeds 2021

# 6. DLinear 基线对照（全 4 步长 x 3 seeds）
python scripts/run_experiments.py --suite baseline --horizons 96 192 336 720 --seeds 2021 2022 2023

# 7. 回看窗口长度敏感性扩展实验（L={48,192,336,512}, T=96, seed=2021）
python scripts/run_experiments.py --suite lookback --seeds 2021

# 8. 独立重算核验、统计检验与汇总表导出
python scripts/aggregate_and_verify.py

# 9. 生成全套高清图表（300 DPI PNG + 矢量 PDF，输出至 ../../04_实验记录/figures/）
python scripts/plot_figures.py
```

## 5. 输出说明

- `results/<setting>/run_meta.json`：完整运行配置、软硬件环境、模型参数量、初始化权重 SHA-256、逐轮 loss、训练耗时、ms/iter、峰值显存（MB）与最终测试指标。
- `results/<setting>/{input,pred,true,metrics}.npy`：测试集原始数组，供独立重算指标与绘图。
- `results/<setting>/routing_stats.npz`：测试集 MoE 路由统计与首样本邻接矩阵稀疏化快照。
- `../../04_实验记录/`：汇总 CSV/JSON/Markdown、原始日志、效率基准 JSON、随机种子验证 JSON 与全部图表。
