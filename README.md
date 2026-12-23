# TimeFilter-Reproduction

ICML 2025 论文 [TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting](https://arxiv.org/abs/2501.13041) 的课程复现。官方代码：https://github.com/TROUBADOUR000/TimeFilter

本组只复现 ETTh1，输入长度 96，预测长度 96 和 192。Traffic、Electricity、PEMS 不做。

## 环境

本机实际环境（2026-12-20）：

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB |
| Driver | 616.56 |
| Python | 3.10.22，conda 环境 `timefilter` |
| PyTorch | 2.11.0+cu128 |
| CUDA（PyTorch 编译版本） | 12.8 |
| cuDNN | 91900 |
| numpy / pandas / scikit-learn | 1.26.4 / 2.2.3 / 1.5.2 |
| 随机种子 | 2021 / 2022 / 2023，通过 `--fix_seed` 设置（默认 2021） |
| DataLoader | `num_workers=0`（Windows） |

官方仓库写的是 `torch==2.3.1`。RTX 50 系列需要 CUDA 12.8 的 PyTorch，因此本机改用 `2.11.0+cu128`。其余训练超参按官方 `scripts/ETTh1.sh`：`seq_len=96`，`e_layers=2`，`d_model=128`，`d_ff=256`，`batch_size=32`，`train_epochs=10`，`learning_rate=1e-4`，`patch_len=2`，`dropout=0.8`，`pos=0`，`itr=1`。

```powershell
conda create -n timefilter python=3.10
conda activate timefilter
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install patool
```

## 数据

`data/ETTh1.csv`

- 来源：HuggingFace `thuml/Time-Series-Library` 的 `ETT-small/ETTh1.csv`
- 大小：2,607,078 字节
- SHA256：`AAF53BECAD03AD8A7E93CF96452244F423480DF960D769E12D66D4A5C570DDB0`

官方 README 给出的下载入口是 iTransformer 的 Google Drive 数据包。ETTh1 为小时级采样。

## 运行

先用 1 个 epoch 确认能写出 checkpoint 和指标，再跑完整实验：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_etth1.ps1 -Stage smoke
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_etth1.ps1 -Stage main
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_etth1.ps1 -Stage ablation
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_etth1.ps1 -Stage dlinear
```

脚本的 `-Seeds` 默认只跑 `@(2021)`。补跑三个种子时显式传入新的种子（2021 的结果沿用 2026-12-20 的记录）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "& './scripts/run_etth1.ps1' -Stage all -Seeds 2022,2023"
python scripts/summarize_seeds.py --csv seed_results.csv
```

追加种子用 setting `Exp_s2022` / `Exp_s2023` 标记，日志名也带 `_s2022` / `_s2023`，不会覆盖原有 2021 结果。`--fix_seed` 在建模前设置 Python / NumPy / PyTorch 随机种子。日志写到 `logs/`，测试集 MSE/MAE 同时追加到 `result_long_term_forecast.txt`；逐种子结果另存为 `seed_results.csv`。

w/o Filter 对应论文表 11：建图之后跳过分片过滤，命令行加 `--disable_filter 1`。DLinear 使用同一数据划分，训练循环与 TimeFilter 相同（10 epoch，学习率 `1e-4`，cosine 调度），`moving_avg=25`。

## 本组结果（三个种子）

ETTh1，输入长度 96，预测长度 96 / 192，10 epoch。每个设置都用种子 2021、2022、2023 各跑 1 次（共 18 次正式测试）。下表是 test MSE / MAE 的 3 种子均值 ± 样本标准差（ddof=1）；Δ = 本组均值 − 原文。原文来自论文 Table 8（TimeFilter、DLinear）和 Table 11（w/o Filter）。

| 设置 | T | 原文 MSE | 原文 MAE | 本组 MSE（mean ± SD） | 本组 MAE（mean ± SD） | ΔMSE | ΔMAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TimeFilter | 96 | 0.370 | 0.394 | 0.3740 ± 0.0059 | 0.3954 ± 0.0016 | +0.0040 | +0.0014 |
| TimeFilter | 192 | 0.413 | 0.420 | 0.4223 ± 0.0114 | 0.4240 ± 0.0035 | +0.0093 | +0.0040 |
| w/o Filter | 96 | 0.379 | 0.398 | 0.3792 ± 0.0017 | 0.3962 ± 0.0016 | +0.0002 | -0.0018 |
| w/o Filter | 192 | 0.431 | 0.429 | 0.4313 ± 0.0033 | 0.4274 ± 0.0025 | +0.0003 | -0.0016 |
| DLinear | 96 | 0.397 | 0.412 | 0.3881 ± 0.0001 | 0.4020 ± 0.0001 | -0.0089 | -0.0100 |
| DLinear | 192 | 0.446 | 0.441 | 0.4378 ± 0.0001 | 0.4326 ± 0.0002 | -0.0082 | -0.0084 |

- TimeFilter 的三种子均值略差于论文：T=96 的 MSE / MAE 高 1.09% / 0.35%，T=192 高 2.26% / 0.94%，整体仍在种子波动范围附近。
- T=96、T=192 的 MSE 和 MAE 四个均值排序都是 TimeFilter < w/o Filter < DLinear，与论文点估计的排序一致；但 TimeFilter 与 w/o Filter 在 T=96 的差距较小、种子间有重叠。
- w/o Filter 与原文最接近（四个指标相对差异 ≤0.45%）。
- DLinear 三种子均值比原文低 1.84%–2.42%，而种子间 SD 只有 0.0001–0.0002，是系统性差异而非随机波动。本复现的 DLinear 使用与 TimeFilter 相同的 10 epoch 训练循环，可能不等同于原文 baseline 的训练设置。
- 论文 Table 7 对 ETTh1 只报告 TimeFilter 在四个预测长度平均后的 std：MSE 0.420 ± 0.005、MAE 0.428 ± 0.003，没有单个预测长度的误差棒；上表是单个预测长度、3 个种子的样本 SD，不能直接逐格对齐，也不能把 n=3 的 SD 当作精确方差估计。

逐种子的 18 次结果、完整日志、超参和墙钟见 `EXPERIMENT_LOG.md` 与 `seed_results.csv`。报告正文请直接引用这些运行记录，不要改数字去贴原文。

## 交接入口

成员 C（张铭伦）的个人快照说明见 [`README_member_C.md`](README_member_C.md)，个人复现日志见 [`附录C_复现日志_C张铭伦_1223.md`](附录C_复现日志_C张铭伦_1223.md)。环境证据、`results_summary/`、`figures/`、核验脚本和已知缺口也都在该说明中列明。本分支是完整快照，不是已合并到 `main` 的功能分支；所有正式训练的结果以原始日志和 `result_long_term_forecast.txt` 为准。
