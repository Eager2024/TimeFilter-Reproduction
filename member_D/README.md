# 成员 D · jiajiateng · ETTh1 独立实验存档

本分支保存 30 次训练的代码、日志、指标和图表。见 [汇总](outputs/summary.csv)、[路由分析](outputs/07_seed_routing.png)、[评估说明](evaluation/README.md) 和 [复现日志](personal_log.md)。历史记录在 archive/runs，重新运行时写入 runs。原始数据、权重和预测数组未上传。请先进入 member_D 目录。ETTh1.csv 使用 LF 换行。

## 复跑方法

从本目录启动。使用 Windows、Python 3.13、NumPy 2.4.3、Matplotlib 3.10.9、PyTorch 2.11.0+cu130 和支持 CUDA 的显卡。数据为 [ETTh1.csv](https://github.com/zhouhaoyi/ETDataset/blob/main/ETT-small/ETTh1.csv)，校验值见 train.py。模型来自 [TimeFilter 官方版本](https://github.com/TROUBADOUR000/TimeFilter/tree/dffde87e4fff0fdeeebbacde03dc1e432e15b3a1)，保留 models/TimeFilter.py（本目录中为 TimeFilter.py）、layers/Embed.py、layers/StandardNorm.py、layers/TimeFilter_layers.py。论文 arXiv 2501.13041v2。

```powershell
python -u train.py --scope all
python evaluation/test_analysis.py
python evaluation/analyze.py --require-all
python evaluation/routes.py
```

训练器跳过含 run.json 的已完成目录。重跑请复制代码和 data 到新目录，避免误用旧结果。quick 范围仅 2021 种子、96 步四种模型；main 范围 96/192 步三种子四种模型；all 另含 TimeFilter 336/720 各三种子。每组的 epochs.json 记录每轮验证与训练耗时。train.log 是本次终端输出。

## 实验设计决定

- 保留官方网络，独立实现训练循环。固定 Python、NumPy、PyTorch 随机种子。使用张量滑窗、每轮训练集随机重排、验证与测试顺序不打乱，全部保留尾批。省略无用的时间标记，不在训练过程中根据测试集表现调整任何参数。数据顺序与原版 DataLoader 的随机数消耗会有区别。
- 输入 96、分片 2、7 个变量、2 层、4 头、维度 128、前馈 256（720 为 128）、dropout 0.8、alpha 0.1、top_p 0.5、Adam、初始学习率 0.0001、余弦衰减、批大小 32、10 轮。按官方 utils/tools.py 实际保存逻辑统一取末轮。主模型目标为 MSE + 0.05 × 官方 moe_loss。
- no_filter 让门控返回乘数 1 和损失 0，保留图构建及近邻掩码。它包含去除门控损失的影响。no_loss 保留门控、去掉辅助损失。比较 no_filter 与 no_loss 有助于区分无辅助项时过滤的影响。官方 mask 在 softmax 之前将分数乘零，不能把路由选择率当成最终图边权重。
- DLinear 为按论文思路本地实现的共享线性头对照。趋势使用宽度 25 的移动平均和端点复制，趋势和残差分别线性预测，相加得到输出。初始学习率 0.001，其他训练周期和评估窗口一致。没有逐项还原原论文引用的 DLinear 搜参过程。
- ms_step 按训练段同步计时，不含验证与测试。seconds 包括构建、训练、验证、测试和保存等。峰值显存是 PyTorch 已分配峰值。部分时间路由分析与其他训练并行，时间只供本机开销参考。
- 本地实验由 Codex 辅助编写和执行。正式使用时需如实记录自动化范围、个人核验与组内选用的实验版本。
