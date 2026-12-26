# 成员 D 提交说明与个人贡献声明（整理稿）

> 本稿根据 `docs/D_个人日志.md`、独立复跑记录（`04_实验记录/D/`、`independent_D/`）及评估分析材料整理，供贾佳腾本人核对、补充和签署。

## 附录 B 个人贡献声明

| 项目 | 内容 |
| --- | --- |
| 成员编号 / 姓名 | D / 贾佳腾（jiajiateng） |
| 学号 | 24331036 |
| 组号 | 第 3 组 |
| GitHub PR 作者 / 提交作者显示名 | `haoruyanhailing1-blip` / `Slyphy`、`jiajiateng` |
| 个人完整存档分支 | `member/d-jiajiateng-full` |
| 功能分支与 PR | `feat/eval-viz` / PR #4（合并提交 `cc54883`） |
| 自评贡献比例 | 25%（按四人分工计划；最终以全组核对签字为准） |
| 签名 / 日期 | 待本人签署 |

### 实际工作与产出

- **独立复跑**：在 `independent_D/` 中独立实现训练与评估循环，在 RTX 4060 Laptop GPU、Python 3.13、PyTorch 2.11.0+cu130、CUDA 13.0 下完成 30 组正式运行：TimeFilter 12 组、DLinear 6 组、no_filter 6 组、no_loss 6 组。每组保存 `run.json` 与逐轮 `epochs.json`，并汇总到 `independent_D/outputs/`。
- **指标核验**：在 `evaluation/` 中实现均值、样本标准差、配对差、逐日误差、分变量误差和路由统计；`scripts/check_release.py` 汇总 A 58 组、B 24 组、C 18 组、D 30 组，共 130 条正式记录。
- **跨机与路由分析**：整理 `04_实验记录/cross_machine_check.md`、`audit_130.csv`、`SUMMARY_RESULTS.md` 及 `figures/`；比较四台机器的同配置结果，并按种子分析路由选择率、误差分布与预测曲线。
- **汇总文档与图**：提交 `成果汇总.md`、`evaluation/README.md`、`independent_D/README.md` 和 `independent_D/outputs/` 中 7 张图及配套 CSV。

对应历史：评估分支的早期提交 `4a4ec73`、`ac3296b`；合并最新 `main` 的记录 `32f95dd`；功能提交 `4927887`。PR #4 的 116 个新增文件与 D 的分包清单一致，原分支历史保留。

### 遇到的问题与处理

- 独立训练器的输出口径与既有评估表不同：改为从保存的预测和真值重新计算，按种子与步长汇总，并对单种子结果留空标准差。
- 各成员的种子覆盖范围不同：在 130 条审计记录中按配置对照，区分完整三种子、单种子、重复配置和无法重算的记录，没有用缺失值补齐。
- 路由选择率容易与最终图边权重混淆：单独提取门控选择，保留官方掩码在 softmax 前作用的限制，并用预测一致性检查约束路由结果。

### AI 辅助说明

`independent_D/README.md`、`evaluation/README.md` 与 `docs/D_个人日志.md` 记载，独立实验代码及执行使用了 Codex 辅助，评估工具也有 Codex 参与实现。现有材料同时注明需由本人确认实际人工用时、工作内容与核验情况；本整理稿不代替 D 本人确认，也不代签。
