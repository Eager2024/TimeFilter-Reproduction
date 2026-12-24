# TimeFilter · ICML 2025 复现实验

先看 [成果汇总](成果汇总.md)。以[官方实现](https://github.com/TROUBADOUR000/TimeFilter)为基础。各成员包为功能分支增量，请合并后运行。04_实验记录 为归档，generated 为新输出。

## 无需 GPU 的复核

Python 3.10+，从仓库根目录依次执行 python scripts/verify_b.py 和 python scripts/check_release.py。后者核对 130 条归档记录。安装 NumPy、Matplotlib 后可执行 python evaluation/test_analysis.py 与 python scripts/plot_check.py。请勿用 -O 禁用断言。

原始证据深度核验另需 A、C 原始 ZIP 与完整 TimeFilter-Local 并排存放。设置环境变量 TF_INPUT 为其共同父目录，TF_OUTPUT 为新核验目录，然后运行 python audit_source/verify_acd.py，B 单独执行上面的 verify_b.py。仅分发包不能重算未附带的预测数组。

## 主实验

按 [数据说明](data/README.md) 放置文件。在 A 环境（Python 3.10，RTX 4060，CUDA 12.1）下使用以下命令。其他设备按驱动选择兼容的 PyTorch，详见 docs/env。requirements_repro.txt 是 A 的环境快照。

~~~sh
python -m pip install -r requirements_repro.txt --extra-index-url https://download.pytorch.org/whl/cu121
python scripts/run_experiments.py --suite seed_verify
python scripts/run_experiments.py --suite all
python scripts/benchmark_efficiency.py
python scripts/aggregate_and_verify.py
python scripts/plot_figures.py
~~~

只跑一个配置可用 python scripts/run_experiments.py --suite main --seeds 2021 --horizons 96。聚合和原始图表脚本依赖新训练生成的 results，单次运行不足以生成全套图表。

## 扩展与独立验证

B 使用独立目录保留其官方配置。进入 extension_B，创建 logs 目录，在 Bash 下分别执行 bash repro_scripts/ETTh1.sh 等六个脚本。已将本机解释器改为 python，Weather 扩展限定为已完成的 96 步。B 固定 2021，不能直接按主程序的多种子接口调用。B 依赖见 docs/env/B。

D 进入 independent_D，按该目录 README 安装环境和运行。历史元数据位于 04_实验记录/D，复跑产生的 runs 才包含权重和数组。evaluation 在上一级。

## 来源和提交

归档日志统一为 UTF-8，部分本机路径已替换为相对路径，原始交接包另存。主项目采用 A 交接版本的统一接口和实验矩阵。B 保留独立多数据集代码。C 的开关及 DLinear 实现以个人分支为证，统一版选用支持更多消融的 A 接口。D 独立训练、评估和路由分析单列。docs/code_diff.csv 给出按换行标准化后的原始 Python 文件哈希，空白代表缺失。功能分支负责集成和测试，不变更原作者归属。图表引用请注明论文和实验来源。

AI 辅助涉及 D 的代码实现、实验执行与分析，以及组内资料对比、核验脚本和汇总整理。报告中请结合各人实际使用和核验情况说明。
