# 成员 D 的运行环境与依赖

本页由 `independent_D/README.md`、`independent_D/requirements.txt` 和 `04_实验记录/D/runs/*/run.json` 中的环境字段整理，供独立复跑核对。D 的原始交接材料中没有单独导出的 `gpu_info.txt`，因此这里不把整理表当作原始显卡日志。

| 项目 | 值 | 记录来源 |
| --- | --- | --- |
| 操作系统 | Windows | `independent_D/README.md` |
| 显卡 | NVIDIA GeForce RTX 4060 Laptop GPU | 30 份 `run.json` 的 `gpu` 字段 |
| Python | 3.13 | `independent_D/README.md` |
| PyTorch | 2.11.0+cu130 | 30 份 `run.json` 的 `torch` 字段 |
| CUDA | 13.0 | 30 份 `run.json` 的 `cuda` 字段 |
| NumPy | 2.4.3 | `independent_D/README.md`、`independent_D/requirements.txt` |
| Matplotlib | 3.10.9 | `independent_D/README.md`、`independent_D/requirements.txt` |

独立复跑使用 `independent_D/requirements.txt`。该目录保留了完整训练脚本、运行元数据与评估结果；模型权重和预测数组未进入 Git。
