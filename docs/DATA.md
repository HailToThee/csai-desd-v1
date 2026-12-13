# 训练数据

## 1. 范围

只使用 11 个 CS/AI arXiv 类别：

```text
cs.AI  cs.LG  cs.CL  cs.CV  cs.RO  cs.SE
cs.CR  cs.DC  cs.DB  cs.IR  cs.NE
```

只使用 `ar5iv`、`arxiv_html`、`latex` 三种干净文本来源。PDF 抽取句数为 0，避免双栏、页眉页脚、公式图片和断词噪声进入训练集。

## 2. License 过滤

arXiv 论文的 license 并不都允许文本挖掘和再分发。数据构建时逐篇检查 license，只保留允许类别中 license 通过的论文。

| 阶段 | 数量 |
|---|---:|
| 允许类别 license 通过（去重） | 2,963 篇 |
| 已抽取 | 2,425 篇 |
| 有干净 HTML/LaTeX 且产出句子 | 2,363 篇 |
| 无干净 HTML/LaTeX 跳过 | 538 篇 |
| 干净句级数据 | 170,873 句 |

跳过的 538 篇没有退回 PDF 抽取，也没有进入训练、验证或测试。

## 3. 切分

按 `paper_id` 切分，train / val / final 三组论文零重叠。

| 分组 | 句数 | 论文数 |
|---|---:|---:|
| train | 166,712 | 2,303 |
| val | 2,000 | 40 |
| final | 500 | 20 |
| **合计** | **170,873** | **2,363** |

## 4. 来源类型

| 分组 | arxiv_html | ar5iv | PDF | 合计 |
|---|---:|---:|---:|---:|
| train | 111,173 | 55,539 | 0 | 166,712 |
| val | 1,544 | 456 | 0 | 2,000 |
| final | 325 | 175 | 0 | 500 |
| **合计** | **114,329** | **56,544** | **0** | **170,873** |

val 和 final 的干净 HTML/LaTeX 占比为 100%；train 同样为 100%。

## 5. 类别分布

| 类别 | 句数 |
|---|---:|
| cs.LG | 33,654 |
| cs.CR | 25,975 |
| cs.CL | 23,439 |
| cs.CV | 23,282 |
| cs.DC | 19,248 |
| cs.DB | 18,961 |
| cs.AI | 10,921 |
| cs.SE | 4,921 |
| cs.IR | 4,303 |
| cs.RO | 3,543 |
| cs.NE | 2,626 |

平均 72.3 句/篇：

| 每篇句数 | 论文数 |
|---|---:|
| 25–49 | 701 |
| 50–99 | 1,191 |
| ≥100 | 413 |

## 6. 句子清洗

- 去除页眉、页脚、导航、参考文献列表和明显模板文本。
- 保留 LaTeX 公式、URL、DOI、引用编号和作者-年份引用，训练时用 `[[M#]]` 占位符保护。
- 过滤空串、超短句、纯符号串和重复句。
- 不把 PDF 断词、双栏交错和图表文字混入句级数据。

## 7. 数据产物

原始实验目录中的文件：

```text
data/csai_sentences_full.jsonl
data/train_full_clean.jsonl
data/val_full_clean.jsonl
data/final_clean_500.jsonl
data/clean_split_summary.json
data/stage2_ready.json
data/csai_inventory.json
```

发布仓库不包含原始论文文本，只保留统计和构建说明，以避免再分发受版权保护的全文。
