# 成员 A 提交说明与个人贡献声明

> 根据仓库提交记录和 `docs/A_个人日志.md` 整理。内容待本人核对后签署。

## 附录 B 个人贡献声明

| 项目 | 内容 |
| --- | --- |
| 成员编号 / 姓名 | A / 胡正一 |
| 学号 | 24331007 |
| 组号 | 第 3 组 |
| 角色 | 组长，负责环境、数据说明、种子检查、仓库文档与汇总交接 |
| 个人完整存档分支 | `member/a-huzhengyi-full`（提交 `229fced`） |
| 功能分支与 PR | `feat/env-docs` / PR #1（提交 `dc0b47b`，合并提交 `e888364`） |
| 自评贡献比例 | 25%（按四人分工计划；最终以全组核对签字为准） |
| 签名 / 日期 | 待本人签署 |

### 实际工作与产出

- **环境与依赖**：整理 RTX 4060 Laptop GPU、Python 3.10.22、PyTorch 2.5.1+cu121、CUDA 12.1 的环境记录，提交 `environment.yml`、`requirements_repro.txt`、`docs/env/A/`。
- **代码与数据说明**：提交 `data_provider/`、`utils/` 的兼容性修改，以及 `data/README.md`、`assets/pipline.png`。修复内容涉及 NumPy 2.x 的 `np.Inf`、Pandas 2.x 的 `drop` 参数和未使用依赖导入。
- **种子验证与实验记录**：归档 3 份种子验证日志、`04_实验记录/A/seed_verification.json` 和 `parameters.csv`。种子验证检查了同种子初始化的可复现性和不同种子的独立性。
- **仓库文档与交接**：提交统一 `README.md`、`README_official.md` 及 `docs/`；整理个人完整存档分支，并按接力顺序提交、审核和合并 PR #1 至 #4（`cc54883`），后续通过 PR #5（`aa00c3c`）、PR #6（`1aecdee`）补全成员记录与仓库来源快照，四项离线复核通过。

### 遇到的问题与处理

- 官方 `run.py` 把 `fix_seed` 固定为 2021，命令行 `--seed` 未进入主训练路径；通过独立种子验证记录确认修改前后的差异，并在报告中区分默认种子复现和三种子统计。
- 安装 `scikit-learn` 时遇到 `msvcp140.dll` 权限问题，改用 `conda install -n pytorch_env -y scikit-learn` 后成功。
- NumPy、Pandas 版本较新导致官方代码报错；按兼容性问题逐项修改，并保留原始日志和校验记录。

### AI 辅助说明

AI 编程助手用于源码排查、兼容性补丁、批处理与核验脚本编写、图表调整及文档整理与打包。实验在本人电脑的 RTX 4060 Laptop GPU 上运行，主要指标由 `aggregate_and_verify.py` 对预测数组和真值独立重算核验。AI 辅助不替代本人对内容和签字的确认；最终报告仍需按课程要求说明实际使用范围。
