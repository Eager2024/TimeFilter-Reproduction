# 附录 C：个人复现日志（贾佳腾 / 成员 D）

> 以下内容根据个人提交、`04_实验记录/D/`、`independent_D/` 与 `evaluation/` 中的本地记录整理，供本人核对确认。

- **组号**：第 3 组
- **成员编号与姓名**：D 贾佳腾（jiajiateng）
- **学号**：24331036
- **GitHub PR 作者**：`haoruyanhailing1-blip`
- **个人完整存档分支**：`member/d-jiajiateng-full`
- **功能分支**：`feat/eval-viz`
- **整理日期**：2026-12-26（在 2026-12-23 整理稿基础上补全）
- **实验设备与环境**：Windows / NVIDIA GeForce RTX 4060 Laptop GPU / Python 3.13 / PyTorch `2.11.0+cu130` / CUDA 13.0 / NumPy 2.4.3 / Matplotlib 3.10.9。依赖见 `independent_D/requirements.txt`，运行元数据见各组 `run.json`。

## 一、工作记录

| 日期 | 成员 | 工作内容 | 用时 | 遇到的问题 | 处理 | 产出 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-17 15:38:09–16:41:35（首末运行记录） | D 贾佳腾 | 独立复跑 ETTh1：TimeFilter、DLinear、no_filter、no_loss，共 30 组正式运行 | 程序计时累计 3990.24 秒（不是人工工时） | 训练与评估的输出口径不同 | 从保存的预测和真值重算，按种子与步长汇总 | `04_实验记录/D/runs/`、`independent_D/outputs/`、提交 `4a4ec73` |
| 2026-12-23 | D 贾佳腾 | 四人资料汇总与证据核对 | 待本人确认 | 种子覆盖不一致、部分预测缺失 | 按配置对照，标记证据层级，保留空值 | `04_实验记录/audit_130.csv`、`cross_machine_check.md`、`SUMMARY_RESULTS.md` |
| 2026-12-25 | D 贾佳腾 | 同步最新 `main`，整理 D 功能包并提交 PR #4 | 待本人确认 | 旧 `feat/eval-viz` 与合并后的 `main` 存在版本差 | 保留原历史，合并 `origin/main` 后提交 D 包 | 合并提交 `32f95dd`、功能提交 `4927887`、PR #4 |

## 二、主要产出

- **独立复跑**：`independent_D/`。30 组正式运行包括 TimeFilter 12 组（T=96/192/336/720 × 种子 2021/2022/2023）、DLinear 6 组、no_filter 6 组、no_loss 6 组（后三者均为 T=96/192 × 三种子）；另有逐轮 `epochs.json` 与汇总表。
- **结果汇总**：`04_实验记录/D/`、`04_实验记录/SUMMARY_RESULTS.md`、`comparison.csv`、`primary.csv`、`lookback_2021.csv`、`routing_check.csv`、`audit_130.csv`、`cross_machine_check.md`。
- **评估脚本**：`evaluation/analyze.py`、`evaluation/routes.py`、`evaluation/test_analysis.py` 以及 `scripts/check_release.py`、`scripts/plot_check.py`。`scripts/check_release.py` 对 130 条正式记录的核对结果为 `PASS 130`。
- **图表**：`04_实验记录/figures/` 与 `independent_D/outputs/`。包含主结果对照、消融对比、预测曲线、过滤器热图、路由坍缩诊断、训练曲线与效率、回看窗口敏感性和按种子分层的路由图。

## 三、问题与解决

1. **评估口径不一致**：独立训练器与既有表格的统计方式不同，统一从预测和标准化真值重算指标，再按种子、预测长度汇总；单种子不计算跨种子标准差。
2. **路由指标含义不同**：门控概率、选择率和最终图边权重不是同一个量。分析中分别保存，并按官方 `_get_mask()` 的 Spatial、Temporal、Joint 顺序解释；对路由脚本的预测一致性设置最大绝对差检查。
3. **跨机器差异**：D 与 A 均为 RTX 4060 Laptop，但 A 使用 DataLoader、D 使用张量滑窗，初始化与末轮取权重口径也不同。`cross_machine_check.md` 分别记录这些差异，没有把全部偏差归因于 GPU。
4. **结果方向反转与边界**：部分设置下 2022 种子方向与其他种子相反，保留原始结果并说明三种子不足以证明普遍显著；DLinear 的学习率与训练方案和其他成员不同，单列比较。

## 四、核验与待确认事项

- `evaluation/test_analysis.py` 通过 3 项测试；`scripts/check_release.py` 输出 `PASS 130`；`scripts/plot_check.py` 可生成校验图。以上均以最终 `main` 为准。
- 本人实际投入起止时间与总工时、实际完成的工作范围及核验情况：**待本人确认后在最终表内补充**；程序计时和提交时间不能替代人工工时。
- 本人签字：待本人核对后签署。

## 五、AI 辅助说明

`independent_D/README.md` 记载本地实验由 Codex 辅助编写和执行，`evaluation/README.md` 记载评估工具由 Codex 辅助实现。该说明予以保留；具体自动化范围和个人核验由 D 本人在提交前确认，并在最终报告中如实说明。
