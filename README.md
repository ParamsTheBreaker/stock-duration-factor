# 基于深度学习的时长因子参数优化、筛选与收益转化

以 792 只 A 股 2016–2025 年的日频 OHLCV 数据为样本，构建 78 个严格因果的时长因子，按参数优化、因子筛选、因子组合三条路线做实证，检验深度学习方法能否提升横截面排序能力、以及该能力能否转化为可实现的投资收益。

全部实验遵守同一套合同：方向取自训练期，选择与早停取自验证期，测试期只评价一次。训练 / 验证 / 测试 = 1208 / 480 / 722 个交易日，预测目标为未来 5 日收盘价收益。

论文源文件与编译结果见 `paper/`；三份中文分析报告见 `reports/`。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/factors/` | 78 个人工因子与注册表，趋势 / 波动 / 成交量 / K 线形态 / 时长五类 |
| `src/data/` | 预处理、标签、数据加载（`PanelData`） |
| `src/models/` | 权重层与可学习因子（滞后权重、衰减、节点插值） |
| `src/training/` | 训练循环与早停（代理损失 = 秩高斯标签上的 Pearson 相关） |
| `src/evaluation/` | 评价器（RankIC、ICIR、多空、NW t） |
| `src/optimization/` | 网格 / 随机 / 可学习参数搜索，自由度、正则与滚动稳定性诊断 |
| `src/selections/` | 相关性去重、显著性筛选、Greedy、自编码器去重、组稀疏选择 |
| `src/portfolio/` | 等权 / IC 加权 / MLP 权重方案与组合评价 |
| `src/analysis/` | RankIC 与多空一致性诊断（分位、斜率、尾部占比） |
| `experiments/` | 每个实验一个可运行脚本（`run_*.py`），`harness.py` 负责存档与 `results/manifest.csv` |
| `notebooks/` | 绘图脚本：`eda.py`（图 1–6 与附录 A1–A6）、`figures_routes.py`（图 7–16） |
| `results/` | 全部结果：数据集、因子、优化、筛选、一致性、组合、图表；`manifest.csv` 记录每次运行 |
| `reports/` | `EDA_notes.md`、`一致性检验_RankIC与多空.md`、`权重方案与排名转化.md` |
| `paper/` | `main.tex`、`main.pdf`；`\graphicspath` 指向 `../results/figures/` |
| `data/` | 原始行情（`raw/bars/*.pkl`）与处理后数据（`processed/`），**不入库** |

## 环境

- Python 3.13（Windows x64），依赖见 `requirements.txt`。
- 安装：`pip install -r requirements.txt`。
- 本机原先把第三方库解包在 `.pylibs/` 并通过 `PYTHONPATH` 注入，该目录不入库。
- 运行实验时把 `src/`、`experiments/` 加入路径：

```powershell
$env:PYTHONPATH="$PWD\.pylibs;$PWD\src;$PWD\experiments"
```

## 数据

原始行情不随仓库分发。`data/raw/bars/<symbol>.pkl` 每只股票一个文件，列包括 `date, open, close, high, low, volume, symbol, amount_proxy`，价格为前复权；`data/raw/universe.csv` 为股票池，`data/raw/integrity.csv` 为逐只数据校验。`data/processed/` 由下面两条命令重建。

## 复现顺序

```powershell
python experiments/run_preprocess.py        # 面板与标签 -> data/processed/model_data.pkl
python experiments/run_build_factors.py     # 78 因子 -> data/processed/factors.npz/.npy
python experiments/run_eda.py               # 图 1-6 与 EDA 表
python experiments/run_grid.py              # 参数优化：网格
python experiments/run_random.py            # 参数优化：随机搜索
python experiments/run_learnable.py         # 参数优化：可学习权重
python experiments/run_compare.py           # 五种方法对照（只读结果，不重跑）
python experiments/run_dof.py               # 自由度扫描
python experiments/run_regularisation.py    # 正则强度扫描与审计
python experiments/run_decay_stability.py   # 滚动窗口稳定性
python experiments/run_selection.py         # 因子筛选（含自编码器与组稀疏）
python experiments/run_consistency.py       # RankIC 与多空一致性（第 2.3 节）
python experiments/run_combine.py           # 因子组合：等权 / IC 加权 / MLP
python experiments/run_weight_diag.py       # 权重诊断与残差 MLP 改进
python notebooks/figures_routes.py          # 三条路线的论文插图
```

| 结果目录 | 对应论文位置 |
|---|---|
| 
esults/dataset/ | 表 1（样本划分） |
| 
esults/factors/ | 表 2–3（因子库与代表性因子定义） |
| 
esults/tables/、
eports/EDA_notes.md | 表 5、附录图 A1–A5 |
| 
esults/optimization/ | 表 6–7、附表 A1–A3，正文图 4，附录图 A6 |
| 
esults/selections/ | 表 8–9，正文图 5 |
| 
esults/consistency/ | 表 4，正文图 2 |
| 
esults/combination/ | 表 10、12、13、15，正文图 6–7 |
| 
esults/combine_diag/ | 表 11、14，附录图 A7 |
| 
esults/figures/ | 正文图 1–7 与附录图 A1–A7 |

论文正文第 2.3 节的机制分析见 
eports/一致性检验_RankIC与多空.md，第 5 节的权重对比见 
eports/权重方案与排名转化.md。完整实验设计规范见 docs/实验流程规范.md。

## 随机性与种子

所有随机过程固定种子，默认 seed = 0，可用命令行覆盖（`run_dof.py`、`run_learnable.py`、`run_random.py` 的 `--seed`）。具体位置：

| 位置 | 做法 |
|---|---|
| `src/training/trainer.py` | `torch.manual_seed(seed)`、`np.random.seed(seed)`，训练批序用 `np.random.permutation` |
| `src/selections/dl.py` | 自编码器与组稀疏 MLP 初始化 `torch.manual_seed(seed)`，批序与置换重要性 `np.random.default_rng(seed)` |
| `src/optimization/random.py` | 随机搜索 `random.Random(seed*10000 + family_index)`，逐家族独立 |
| `src/portfolio/weights.py` | MLP 与残差 MLP 初始化 `torch.manual_seed(seed)` |
| `src/metrics.py` | 块自助法 `np.random.default_rng(seed)` |
| `notebooks/eda.py` | 主成分抽样子图 `np.random.default_rng(seed)` |
| `experiments/run_combine.py` | MLP 三种子 0/1/2，取首个为正式结果，其余报告种子离散度 |
| `experiments/run_weight_diag.py` | 残差集成默认 5 种子 0–4 |

## 论文编译

`paper/main.tex` 用 xelatex 或 lualatex 编译两遍（第一遍生成目录与交叉引用），不要用 pdflatex。图片通过 `\graphicspath` 从 `results/figures/` 读取，正文图 1 为技术路线流程图（`fig0_roadmap.png`，由 `results/figures/roadmap_source.png` 白底合成）。
