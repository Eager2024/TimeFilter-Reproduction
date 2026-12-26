# 附录 C：个人复现日志（胡正一 / 成员 A）

- **组号**：第 3 组
- **成员编号与姓名**：A 胡正一（huzhengyi）
- **学号**：24331007
- **GitHub 账号**：`Eager2024`（个人完整存档分支：`member/a-huzhengyi-full`；本次功能分支：`feat/env-docs`）
- **整理日期**：2026-12-24（由 2026-12-22 交接材料整理）；2026-12-26 补录组号与学号
- **种子验证日志启动时间**：2026-12-22 18:14:30–18:16:29（3 份原始日志）
- **起止时间与总耗时**：待本人按实际投入补全（原始日志仅记录程序运行时间，不能代替个人工时）
- **实验设备与环境**：`NVIDIA GeForce RTX 4060 Laptop GPU` (8 GB VRAM) / `Python 3.10.22` / `PyTorch 2.5.1+cu121` / `CUDA 12.1` / `NumPy 2.2.5` / `Pandas 2.3.3` / `SciPy 1.15.3` / `scikit-learn 1.7.1` / `matplotlib 3.10.9`

## 一、已完成工作清单
1. **源码与数据准备**：获取官方 `TimeFilter` (ICML 2025) 仓库与 `ETTh1.csv` 数据集（17,420 小时行，7 变量），导出 `environment.yml` 与 `requirements_repro.txt`。
2. **代码排查与修复**：
   - 修复 `run.py` 硬编码 `fix_seed = 2021` 导致 `--seed` 无效的问题，并补充独立种子验证（`04_实验记录/A/seed_verification.json` 全部通过）。
   - 修复 NumPy 2.x `np.Inf` 兼容报错与 Pandas 2.x `drop(['date'], 1)` 报错，保护未使用依赖导入（`sktime`/`patoolib`/`tqdm`）。
   - 新增标准 `DLinear` 基线（`models/DLinear.py`）、PSF 与 MoE 消融开关（`--filter_mode`、`--disable_filter`、`--disable_moe_loss`）及路由分布导出钩子。
   - 新增批处理运行脚本 `scripts/run_experiments.py`、受控效率测试脚本 `scripts/benchmark_efficiency.py`、独立重算核验脚本 `scripts/aggregate_and_verify.py`、科研绘图脚本 `scripts/plot_figures.py`。
3. **实验完成规模**：
   - 正式实验 **58 组** + 随机种子验证 **3 组** + 同设备效率测试 **7 组**；
   - `aggregate_and_verify.py` 独立重算 `pred.npy`/`true.npy`：**Verified=50, Mismatched=0, Skipped=8**（8 组 lookback 未落盘 `.npy`）。
   - 生成全套 7 张高清图（300 DPI PNG + 矢量 PDF），归档于 `04_实验记录/figures/`。

## 二、关键结果速览（ETTh1, L=96）
- `TimeFilter` `seed=2021`：T=96 `0.3691 / 0.3935`，T=192 `0.4122 / 0.4205`，T=336 `0.4470 / 0.4387`，T=720 `0.4463 / 0.4564`，Avg `0.4187 / 0.4273`（原文 Table 8：`0.420 / 0.428`）。
- `TimeFilter` 3 种子均值：Avg `0.4319 ± 0.0120 / 0.4334 ± 0.0053`。
- `w/o Filter` 3 种子均值：Avg `0.4420 ± 0.0036 / 0.4370 ± 0.0032`（原文 Table 11：`0.442 / 0.438`）。
- `DLinear` 3 种子均值：Avg `0.4605 ± 0.0026 / 0.4548 ± 0.0039`（原文 Table 8：`0.461 / 0.457`）。
- 详细统计检验与消融/回看/效率结果见 `04_实验记录/SUMMARY_RESULTS.md`。

## 三、主要问题、发现与解决方法
1. **依赖安装冲突**：`pip install scikit-learn` 因 `msvcp140.dll` 权限拒绝失败 → 改用 `conda install -n pytorch_env -y scikit-learn` 成功安装。
2. **MoE 路由单专家坍缩 bug**：发现官方 `loss_importance` 对排序后列求和、`loss_dynamic` 最小化信息熵，导致 3 个种子均坍缩至单专家；去掉两项损失（`w/o L_imp&dyn`）后多专家动态路由恢复正常；`Static Routing` 结果与 `s2021` 主模型几乎一致。
3. **打包排除说明**：已按小组规范剔除 `checkpoints/`（337 MB）、`pytorch_env/`、原始 `data/ETTh1.csv`、`input.npy`（327 MB）及其余 49 组大体积 `pred.npy`/`true.npy`（约 2.06 GB），仅在 `05_check_npy/` 保留 `Main_TF L=96 T=96 s=2021` 核验组及全部 8 份 `routing_stats.npz`。

## 四、AI 工具辅助说明（如实申报）
- 本人使用了 AI 编程助手辅助：源码排查与补丁编写、批处理与核验脚本编写、图表美化迭代、文档整理与打包；所有实验均在本机 RTX 4060 Laptop GPU 实际运行完成，全部指标均经 `aggregate_and_verify.py` 独立重算核验（50/50 通过）。
- **本人核对与签字**：待本人阅读确认后自行签署
