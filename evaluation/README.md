# 成员 D · ETTh1 结果核验与可视化

在 independent_D 目录中运行，先完成训练生成 runs 下的预测和权重。分析只读取已结束的实验，不会修改预测文件或重新训练。

```powershell
python ../evaluation/test_analysis.py
python ../evaluation/analyze.py
python ../evaluation/routes.py
```

汇总只依赖 NumPy、Matplotlib。路由分析另需 PyTorch、CUDA、与训练时一致的官方 TimeFilter 模型及检查点。正式 30 组全部跑完后使用 `python ../evaluation/analyze.py --require-all`，会验证所有组合齐全。每次执行覆盖 outputs/ 下同名图表。

## 输入约定

- data/ETTh1.csv 保留原始 date、HUFL、HULL、MUFL、MULL、LUFL、LULL、OT 列。按顺序使用前 8640 小时训练，随后各 2880 小时验证和测试，标准化参数仅从训练段拟合。
- 每次实验单独保存在 runs/模型/预测长度/种子/。模型名为 TimeFilter、no_filter、no_loss、DLinear。示例为 runs/TimeFilter/96/2021/。
- pred.npy 与 true.npy 是标准化后的七通道预测与真值，形状为 [2881−T, T, 7]。测试不打乱、步幅 1、保留尾批。次序与时间戳都要一致。input.npy 保存 [2881−T,96,7] 的标准化历史。路由分析需要 input.npy 和 checkpoint.pth。
- 最后写入 run.json 表示该组已完成。包含 model、h、seed、n、mse、mae、data_sha256（CSV 文件哈希小写）、seconds、ms_step、peak_mib、date。提取路由时 config 要包含官方模型初始化所需的参数。外部实验若缺文件须先适配，不可虚构缺失指标。试跑数据请另存，不混入 runs/。

## 结果怎么读

| 文件（outputs/） | 说明 |
| --- | --- |
| runs.csv | 每次测试的指标、耗时、显存 |
| summary.csv | 每格先按单次运行全体元素计算，再跨种子求均值和样本标准差。delta = 本地均值减论文。只有同一种子跑齐四个长度才计入 Avg |
| paired.csv | 同种子、同步长、同一测试窗口，对照模型减完整模型。正数表示完整模型误差更低 |
| ot_daily.csv | 每个模型、种子和预测日的 OT 平均绝对误差、平均有符号误差，已还原原始单位 |
| channel.csv | 各变量在标准化尺度的 MAE |
| routing.csv | 在测试集逐层统计二值选择次数和平均门控概率。两者含义不同。每个分片可以多选，选择率之和可能超过 1 |
| 01–07 PNG | 模型对照、首个窗口油温、油温误差累计分布、按预测日的误差、分变量误差、两层路由、按种子分层的路由选择率 |

主指标比对 arXiv 2501.13041v2 表 8 和表 11。表 4 的 ETTh1 汇总与附录不一致。标准差使用 ddof=1，单种子留空。重叠预测窗口并非独立观测，不用窗口数量推断显著性。曲线固定种子 2021 的首个测试窗口，分布图使用该种子全部窗口。过滤器顺序按官方 _get_mask() 为 Spatial、Temporal、Joint。路由脚本独立检查累积概率阈值选择，并对照保存的预测，最大绝对差超过 0.0001 则中止。

源码依据：[TimeFilter](https://github.com/TROUBADOUR000/TimeFilter/tree/dffde87e4fff0fdeeebbacde03dc1e432e15b3a1)。工具由 Codex 辅助实现，使用者应核查结果与贡献记录。
