# C · exp/ablation-baseline

## 附录 B 个人贡献声明

| 项目 | 内容 |
| --- | --- |
| 成员编号 / 姓名 | C / 张铭伦 |
| 学号 | 24331023 |
| 组号 | 第 3 组 |
| 提交分支 | `exp/ablation-baseline` |
| 个人完整存档分支 | `member/c-zhangminglun-full` |
| 承担任务 | 模型与消融、DLinear 基线、效率测试、C 日志与结果归档 |
| 自评贡献百分比 | 25%（全组 100%，按四人分工计划） |
| 签名 | 张铭伦（电子署名） |
| 日期 | 2026-12-25 |

### 实际工作与产出

- **模型与消融**：提交 `models/TimeFilter.py`、`layers/TimeFilter_layers.py` 等模型代码，支持完整 PSF、`w/o Filter`、`w/o MoE Loss`、`Static Routing` 消融开关；相关 26 条消融日志归档于 `04_实验记录/A/logs/ablation/`。
- **DLinear 基线**：提交 `models/DLinear.py`，核对 `DLinear` 在 ETTh1、输入长度 96、预测长度 96/192/336/720 下的三个种子基线日志共 12 条，归档于 `04_实验记录/A/logs/baseline/`。
- **效率测试**：提交 `scripts/benchmark_efficiency.py` 与 7 组实测结果 `04_实验记录/A/efficiency_benchmark.json`，覆盖 TimeFilter、w/o Filter、Static Routing、DLinear，以及输入长度 192/336/512 的扩展配置。
- **C 日志与结果**：提交 `docs/C_个人日志.md`，归档 ETTh1 三种子实验共 18 条正式日志与 1 条冒烟日志，以及 `04_实验记录/C/etth1_three_seed_summary.csv`、`run_meta.json` 等汇总证据；另外保存 `docs/env/C/` 的 GPU 与依赖环境记录。
- **对应 Git 提交**：本分支上以 `feat(c): submit C ablation baseline and efficiency package` 为题的提交；远端记录见 `git log origin/exp/ablation-baseline`。

### 问题及解决过程

- 训练环境与官方依赖的 PyTorch/CUDA 版本不匹配：核对 GPU 驱动与 CUDA 支持后，在可用版本上完成训练并运行 `torch.cuda.is_available()` 检查；环境与 GPU 证据见 `docs/env/C/`。
- 官方入口把随机种子固定为 2021：在个人存档分支增加 `--fix_seed` 并核对 PyTorch、Python 与 NumPy 随机源，补齐 2022/2023 两个种子；本功能包归档了三种子 18 条正式结果及汇总表。
- 日志编码与轮次核验：原始日志由 PowerShell 写出，为 UTF-16LE；按该编码读取后核对 19 条日志的 epoch 数，并将最终 `mse/mae` 与结果文本逐条核对。
- 消融与基线需要统一比较口径：核对 `filter_mode`、`disable_filter`、`disable_moe_loss` 开关和训练超参；效率基准在固定 batch、输入形状和测量脚本下比较参数量、耗时和峰值显存，原值保存在 JSON 中。

本人确认以上工作、产出和提交均为本人负责的 C 部分；全组贡献比例按分工核对结果执行，最终比例以全组签字表为准。
