# 成员 C 个人复现快照（张铭伦）

- 成员：C / 张铭伦 / zhangminglun
- 分支：`member/c-zhangminglun-full`
- 快照日期：2026-12-23（Asia/Shanghai）
- 切分起点：`origin/main`，提交 `bd57d33aa88b9f00eb053a7da62ef228d0172c3f`
- 原始官方实现：`TROUBADOUR000/TimeFilter`，本地对照提交 `dffde87e4fff0fdeeebbacde03dc1e432e15b3a1`
- 提交身份：GitHub 账号 [`shoulike123`](https://github.com/shoulike123)，本地作者/提交者 `shoulike123 <zml202305@outlook.com>`；该邮箱见于该账号公开提交的作者字段，GitHub 已将对应提交关联到 `shoulike123`

## 1. 这个分支是什么

这是张铭伦（成员 C）从 `origin/main` 切出的独立个人快照分支，用于按要求提交**完整、可追溯的本地复现材料**，不是最终合并到 `main` 的功能分支，也不代表已通过 PR 合并。

快照包含：

| 类别 | 位置 |
| --- | --- |
| 源码、脚本、配置、官方脚本 | `run.py`、`exp/`、`layers/`、`models/`、`data_provider/`、`utils/`、`scripts/`、`assets/` |
| 原始训练日志 | `logs/`（19 个：1 个 smoke + 18 个正式 run） |
| 原始与派生结果 | `result_long_term_forecast.txt`、`seed_results.csv`、`results_summary/` |
| 对比图 | `figures/etth1_three_seed_mean_sd_vs_paper.png`、同名 `.pdf` |
| 环境证据 | `requirements.txt`、`requirements_repro.txt`、`environment.yml`、`C张铭伦_gpu_info.txt`、`C张铭伦_requirements.txt` |
| 记录与说明 | `README.md`、`EXPERIMENT_LOG.md`、`附录C_复现日志_C张铭伦_1223.md`、本文件、`OFFICIAL_README.md` |

`data/ETTh1.csv`、`checkpoints/`、`wheels/`、`results/`、`__pycache__/` 等已由 `.gitignore` 排除，不进入 Git 分支；完整交接包另附日志、结果和环境文件，不含大数据文件、权重和离线 wheel。

## 2. 我完成的实验

- 数据：ETTh1；输入长度 `seq_len=96`；预测长度 `pred_len ∈ {96, 192}`。
- 设置：TimeFilter 主模型、`w/o Filter` 消融、DLinear 基线。
- 种子：2021、2022、2023，每个设置每个预测长度各 1 次，共 `3 设置 × 2 步长 × 3 种子 = 18` 次正式训练。
- 另保留 1 次 1 epoch 的冒烟测试（只验证流程，不计入统计）。
- 指标：测试集 MSE / MAE；误差棒为同一设置 3 个种子的样本标准差（`ddof=1`）。原文对照来自论文 Table 8（TimeFilter、DLinear）和 Table 11（w/o Filter）。

| 设置 | T | 论文 MSE | 论文 MAE | 本机 MSE（均值 ± 样本 SD） | 本机 MAE（均值 ± 样本 SD） |
| --- | ---: | ---: | ---: | ---: | ---: |
| TimeFilter | 96 | 0.370 | 0.394 | 0.3740 ± 0.0059 | 0.3954 ± 0.0016 |
| TimeFilter | 192 | 0.413 | 0.420 | 0.4223 ± 0.0114 | 0.4240 ± 0.0035 |
| w/o Filter | 96 | 0.379 | 0.398 | 0.3792 ± 0.0017 | 0.3962 ± 0.0016 |
| w/o Filter | 192 | 0.431 | 0.429 | 0.4313 ± 0.0033 | 0.4274 ± 0.0025 |
| DLinear | 96 | 0.397 | 0.412 | 0.3881 ± 0.0001 | 0.4020 ± 0.0001 |
| DLinear | 192 | 0.446 | 0.441 | 0.4378 ± 0.0001 | 0.4326 ± 0.0002 |

结论（仅针对复现范围内的 ETTh1、输入 96、预测 96/192）：

- TimeFilter 主结果接近论文，略差于原文点估计：T=96 的 MSE/MAE 均值高 1.09%/0.35%，T=192 高 2.26%/0.94%，仍位于 3 种子波动范围附近。
- `w/o Filter` 与论文最接近，四项指标均值相对差异 ≤0.45%；与 TimeFilter 的差距较小，3 个种子的分布有重叠，不能据此声称显著。
- 两种预测长度、两项指标（4 组均值）的排序都是 `TimeFilter < w/o Filter < DLinear`，与论文点估计排序一致。
- 本机 DLinear 的均值比原文低 1.84%–2.42%，但种子间样本 SD 只有 0.0001–0.0002，属于系统性差异；它使用本仓库统一的 10 epoch 训练循环，不等同于论文 baseline 的原始训练设定，不能把这一偏差说成随机波动。
- 论文 Table 7 只给 TimeFilter 在四个预测长度平均后的 std（ETTh1：MSE 0.420 ± 0.005、MAE 0.428 ± 0.003），没有单个预测长度的 std；本表是个别预测长度、3 个种子的样本 SD，二者不能逐格比较。n=3 也不是精确方差估计。

详见 `EXPERIMENT_LOG.md`、`seed_results.csv`（18 行逐种子指标）、`results_summary/etth1_three_seed_summary.csv`（6 行聚合指标和相对差）与 `figures/` 的图。

## 3. 相对官方代码的修改

官方对照目录为本地 `_timefilter_official_tmp`（仅作差异核对，不提交），对应提交 `dffde87`。本快照不是原封不动的官方代码；改动均围绕复现、消融和基线的运行：

| 文件 | 修改 | 原因 |
| --- | --- | --- |
| `run.py` | 移除入口处写死的 `fix_seed=2021` 及其种子调用；新增 `--fix_seed`（默认 2021）与 `--disable_filter`（默认 0）。在 `parse_args()` 后、建模/训练前为 Python、NumPy、PyTorch 设置随机种子 | 允许 2022、2023 补种子而无需改源码；通过开关运行 w/o Filter 消融 |
| `models/TimeFilter.py` | 读取 `configs.disable_filter` 并传入 `TimeFilter_Backbone` | 将消融开关传到图学习模块 |
| `layers/TimeFilter_layers.py` | `disable_filter` 经 `TimeFilter_Backbone → GraphBlock → GraphFilter → GraphLearner` 传递；在 `GraphLearner.forward` 中建图、KNN 之后，若启用则直接返回该图与零 loss，跳过 `mask_moe` 的 PSF 过滤 | 对应论文 Table 11 的 w/o Filter（建图后去掉 Patch-Specific Filter） |
| `models/DLinear.py` | 新增 DLinear 基线实现（moving_avg=25） | 对照实验 |
| `models/__init__.py`、`exp/exp_basic.py` | 导出并注册 `DLinear` | 现有训练入口可选模型 |
| `utils/print_args.py` | 打印 `Fix Seed` | 日志可核对每个 run 的种子 |
| `requirements.txt` | 改为本机验证的依赖；不对官方 `torch==2.3.1` 等做强制钉版，注明 RTX 50 需 CUDA 12.8 wheel | 官方 pin 的 PyTorch 无法在本机 RTX 5060 上运行 |
| `scripts/run_etth1.ps1` | 本机使用的 ETTh1 批量入口，支持 `-Stage` 和 `-Seeds`；2022/2023 追加后用 `Exp_s2022` / `Exp_s2023` 标签，不覆盖 2021 结果 | 顺序补种子，便于日志审计 |
| `scripts/summarize_seeds.py` | 新增：从原始结果文本校验并提取 18 条记录，计算均值/样本 SD、与论文对照，导出逐种子 CSV | 避免手工抄数；要求 2021/2022/2023 恰好完整、无重复 |
| `scripts/verify_handoff.py` | 新增：逐日志核对编码、epoch 数、最终 mse/mae 行与原始结果文本，重算并核对聚合 CSV，写 `validation_report.json` | 让关键数字有脚本复核证据 |
| `scripts/build_handoff_artifacts.py` | 新增：只读汇总 CSV/原始结果，交叉核对后生成聚合 CSV、`run_meta.json` 和对比图 | 交接材料可重建 |
| `README.md`、`EXPERIMENT_LOG.md` | 记录环境、命令、逐次耗时、指标、原始对照与限制 | 复现证据与说明 |

`exp/exp_long_term_forecasting.py`、数据加载/划分和官方超参没有改动。`OFFICIAL_README.md` 是官方说明的副本。

## 4. 环境、数据与运行

- GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB（见 `C张铭伦_gpu_info.txt` 的实测输出），驱动 616.56。
- 训练解释器：`%USERPROFILE%\.conda\envs\timefilter\python.exe`，conda 环境 `timefilter`（本机实际使用此路径；交接文件中不记录本机账户名）。
- Python 3.10.22；PyTorch 2.11.0+cu128（编译 CUDA 12.8；`torch.cuda.is_available() == True`）；cuDNN 91900；numpy 1.26.4；pandas 2.2.3；scikit-learn 1.5.2。
- `environment.yml`：`conda env export -n timefilter --no-builds` 的导出，交接版去掉了含本机账户名的 `prefix`；`requirements_repro.txt` 与 `C张铭伦_requirements.txt` 是基于 `pip freeze` 的精确列表，其中两个本地路径项（torch、packaging）已规范化为版本号。`requirements.txt` 是安装用简表。
- 数据：`data/ETTh1.csv`，2,607,078 字节，SHA256 `AAF53BECAD03AD8A7E93CF96452244F423480DF960D769E12D66D4A5C570DDB0`。数据受忽略规则保护，不推 GitHub；在完整工作目录/交接包中按需附带或另行获取。
- 关键超参：`seq_len=96`、`label_len=48`、`e_layers=2`、`d_model=128`、`d_ff=256`、`batch_size=32`、`train_epochs=10`、`learning_rate=1e-4`、`patch_len=2`、`dropout=0.8`、`pos=0`、`itr=1`、`num_workers=0`。
- 官方代码里 EarlyStopping 的 patience 判断被注释掉，每个 epoch 都覆盖保存；本次按官方实现训练满 10 epoch，测试使用最后保存的权重，没有修改早停逻辑。

在项目根目录复现（本机备有数据后）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_etth1.ps1 -Stage smoke
powershell -NoProfile -ExecutionPolicy Bypass -Command "& './scripts/run_etth1.ps1' -Stage all -Seeds 2022,2023"
python scripts/summarize_seeds.py --csv seed_results.csv
python scripts/build_handoff_artifacts.py
python scripts/verify_handoff.py
```

2021 的 6 次正式运行在 2026-12-20；2022、2023 的 12 次在 2026-12-23 顺序运行（约 15:49:32–16:14:28），脚本退出码 0。`-Stage all -Seeds 2022,2023` 是追加那 12 次的命令；不要把脚本默认的 2021 记录重复追加。

## 5. 可核对产物

- `logs/`：19 个未改名的原始控制台日志（PowerShell Tee-Object 输出，UTF-16LE）。18 个正式日志各含 10 个 `Epoch: ..., Steps:` 训练轮，末条 `mse:... mae:...` 与 `result_long_term_forecast.txt` 的 18 条正式记录匹配；smoke 另计。
- `result_long_term_forecast.txt`：run.py 原始追加输出，共 19 条 mse/mae（含 smoke）。
- `seed_results.csv`：18 条正式逐种子结果，列 `setting,pred_len,seed,mse,mae,paper_mse,paper_mae`。
- `results_summary/etth1_three_seed_summary.csv`：6 个设置×步长组合的 n、均值、样本 SD、论文值、差值和相对差。
- `results_summary/run_meta.json`：从原始记录整理的 1 个 smoke + 18 个正式 run 的元数据、数据/环境/协议/论文来源与均值汇总；原始日志名与统一交付命名不同，映射见交接包说明。
- `results_summary/validation_report.json`：`scripts/verify_handoff.py` 的通过记录：19 个日志均能按 UTF-16 解码，1 个 smoke 为 1 epoch、18 个正式日志各 10 epoch，每条日志唯一的最终 mse/mae 行与结果文本逐字一致；18 条逐种子 CSV 与原始结果一致；6 行聚合 CSV 的均值、样本 SD、论文引用重算一致。该核对不等于从预测数组独立重算 MSE/MAE（没有保存 pred/true）。
- `figures/etth1_three_seed_mean_sd_vs_paper.png` / `.pdf`：每设置 3 个种子点、均值 ± 样本 SD 与论文点估计的 MSE/MAE 对照（纵轴为放大差异而截断，已在图内注明）。图和聚合表由 `scripts/build_handoff_artifacts.py` 从已有 CSV/原始结果重建；重建脚本还检查了 CSV 数值和原始结果文本在容差内一致。
- `附录C_复现日志_C张铭伦_1223.md`：起止时间、用时、运行清单、问题与解决、验证记录。
- 日志原始文件名到规范交接文件名的映射见完整交接包的顶层说明；仓库内保留原始名称以便与 `EXPERIMENT_LOG.md` 对照。

## 6. 已知缺口（不要把此快照当作整篇论文的完整复现）

- 仅复现 ETTh1、`seq_len=96`、`pred_len=96/192`。没有预测 336/720，也没有多输入长度（lookback）对照或其他数据集。
- 仅做了主模型、`w/o Filter` 与 DLinear 三类设置。没有做 w/o `L_imp`、w/o `L_dyn`、其他静态路由/路由分布实验；`--disable_filter` 只关闭 PSF，不是所有消融的全开关。
- 成员 C 分工中的 `scripts/benchmark_efficiency.py`、参数/显存/耗时效率 JSON 尚未实现或测量；`run_meta.json` 里的 `elapsed_sec` 是已有训练日志记录的墙钟，不是效率基准。
- 没有保存 `routing_stats`、路由热图、预测曲线，也没有按设置保存 `pred.npy`/`true.npy`。因此无法在此快照中从预测数组独立重算 MSE/MAE，只能核对日志/结果文本并重算统计量。
- DLinear 采用本仓库同一训练循环与 10 epoch，结果系统性低于论文 baseline；如需与论文逐项对齐，应再核对原文 baseline 的训练超参。
- 只有一台机器的结果，不包含四机交叉核对、跨机器方差分析或最终团队总包。成员 A/B/D 的交接材料未在本地，不能代替汇总同学工作。
- 论文 std 是四预测长度平均的 std（Table 7），本快照 std 是单预测长度三种子样本 SD；两者不能逐格比较。

## 7. AI 使用与学术诚信说明

本快照的代码修改、结果整理、作图和文档撰写使用了 AI 编程助手辅助；实际训练在作者本人的本机 conda 环境中运行，保留了未改名的原始训练日志与结果文本，可逐条复核。本地提交已使用成员 GitHub 账号 `shoulike123` 对应的身份；提交前应按小组规范核对内容，推送后请在账号内确认。未进行任何数字篡改或结果伪造。训练日志、汇总表和图表均可由仓库内原始记录重建。
