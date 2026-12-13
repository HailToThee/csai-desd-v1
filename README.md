# Noetis CSAI EN-ZH

面向计算机科学 / 人工智能论文的英译中模型。基于 NLLB-200-distilled-600M 做深 Encoder + 浅 Decoder 蒸馏，使用 CTranslate2 INT8 量化，纯 CPU 推理。

- 模型权重：[HailToThee/Noetis-CSAI-EN-ZH](https://huggingface.co/HailToThee/Noetis-CSAI-EN-ZH)
- 代码与训练说明：[HailToThee/csai-desd-v1](https://github.com/HailToThee/csai-desd-v1)
- 阅读器集成：[Noetis](https://github.com/HailToThee/Noetis)

## 模型概览

| 项目 | 值 |
|---|---|
| 方向 | 英文 → 简体中文 |
| 基础模型 | `facebook/nllb-200-distilled-600M` |
| 学生结构 | 12 层 Encoder + 4 层 Decoder |
| 词表 | 40,000 共享 SentencePiece |
| 教师 | Tencent Hunyuan-MT-7B |
| 训练数据 | 151,289 条教师对（CS/AI 论文句级） |
| 发布权重 | 4A / 4B 等权 Soup，CT2 INT8 |
| 权重大小 | 265,057,907 bytes（约 253 MiB） |
| 运行时 | CTranslate2 4.9+，CPU，无需 GPU |
| 默认解码 | `beam=2`，8 线程，batch 32，`max_decoding_length=256` |

## 快速开始

### 1. 安装

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install "csai-desd-translator[hf] @ git+https://github.com/HailToThee/csai-desd-v1.git"
```

也可以从源码安装：

```bash
git clone https://github.com/HailToThee/csai-desd-v1.git
cd csai-desd-v1
python3 -m venv .venv
.venv/bin/pip install -e ".[hf]"
```

### 2. 下载权重

首次运行会自动从 HuggingFace 下载。也可以提前下载：

```bash
.venv/bin/hf download HailToThee/Noetis-CSAI-EN-ZH \
  model.bin config.json shared_vocabulary.json sentencepiece.bpe.model \
  --local-dir models/soup_ct2_int8
```

国内网络可以使用镜像：

```bash
HF_ENDPOINT=https://hf-mirror.com .venv/bin/hf download \
  HailToThee/Noetis-CSAI-EN-ZH \
  model.bin config.json shared_vocabulary.json sentencepiece.bpe.model \
  --local-dir models/soup_ct2_int8
```

也可以直接下载打包好的权重：[百度网盘](https://pan.baidu.com/s/1WUcFqudRE9CRBzUpq82zGg?pwd=ritw)（提取码 `ritw`）。

### 3. Python

```python
from csai_translator import CsaTranslator

translator = CsaTranslator(beam=2, threads=8)
result = translator.translate("We propose a method for $x=1$.")

print(result["translation"])
print(result["sentences"], result["seconds"], result["warnings"])
```

返回：

```python
{
    "translation": "完整译文",
    "paragraphs": [
        {
            "paragraph_id": 0,
            "source": "...",
            "translation": "...",
            "sentences": 1,
        }
    ],
    "sentences": 1,
    "seconds": 0.12,
    "warnings": 0,
}
```

如果权重已经下载到本地：

```python
translator = CsaTranslator(
    model_dir="models/soup_ct2_int8",
    spm_path="models/soup_ct2_int8/sentencepiece.bpe.model",
)
```

也可以用环境变量：

```bash
export CSAI_MODEL_DIR=/path/to/soup_ct2_int8
export CSAI_SPM=/path/to/sentencepiece.bpe.model
```

### 4. 命令行

```bash
csai-translate \
  --input paper.txt \
  --output paper.zh.jsonl \
  --text-output paper.zh.txt \
  --beam 2 \
  --threads 8
```

输出：

```text
paper.zh.jsonl
paper.zh.txt
paper.zh.summary.json
```

### 5. HTTP 服务

```bash
csai-serve --host 127.0.0.1 --port 8766 --beam 2 --threads 8
```

接口：

```http
GET /health
```

```json
{"ok": true}
```

```http
POST /translate
Content-Type: application/json
```

```json
{
  "text": "The model runs at 1–24 h.",
  "source": "en",
  "target": "zh"
}
```

```json
{
  "translation": "该模型运行于 1-24 小时。",
  "sentences": 1,
  "seconds": 0.287,
  "warnings": 0
}
```

只支持 `en → zh`；其他方向返回 `400`。

默认 `preserve_lines=true`：按行翻译并保留换行，适合对照 PDF 原文。传 `"preserve_lines": false` 则按段落翻译，句子更连贯。

## 在 Noetis 中使用

1. 启动本地服务：

   ```bash
   csai-serve --host 127.0.0.1 --port 8766
   ```

2. 打开 Noetis，进入「设置 → 模型 → 翻译」。
3. 在「划词翻译引擎」中选择 **本地 CS/AI 英中 (CPU)**。
4. 服务地址填：

   ```text
   http://127.0.0.1:8766
   ```

5. 选中英文段落，点「翻译」。

Noetis 发送的请求体是：

```json
{"text": "...", "source": "en", "target": "zh"}
```

读取响应中的 `translation` 字段。

## 训练数据

- 只使用 11 个 CS/AI 类别：`cs.AI`、`cs.LG`、`cs.CL`、`cs.CV`、`cs.RO`、`cs.SE`、`cs.CR`、`cs.DC`、`cs.DB`、`cs.IR`、`cs.NE`。
- 只使用 `ar5iv` / `arxiv_html` / `latex` 干净文本，**PDF 句数为 0**。
- 只保留 license 允许的 arXiv 论文。
- 按 `paper_id` 划分 train / val / final，三组零重叠。

| 项目 | 数量 |
|---|---:|
| 干净句级数据 | 170,873 |
| 论文 | 2,363 |
| train | 166,712 句 / 2,303 篇 |
| val | 2,000 句 / 40 篇 |
| final | 500 句 / 20 篇 |

类别分布：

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

详细数据构建流程见 [docs/DATA.md](docs/DATA.md)。

## 教师蒸馏

教师模型为 Tencent Hunyuan-MT-7B。每条源句生成 4 个候选，再用 chrF++ 共识 MBR、硬规则和长度归一化 log-prob 过滤：

| 阶段 | 数量 |
|---|---:|
| 源句 | 170,873 |
| Best-of-4 候选 | 683,492 |
| 硬规则拒绝 | 10,174 |
| 无有效候选 | 2,307 |
| log-prob 尾部剔除（8%） | 13,484 |
| 最终教师对 | 155,082 |
| train | 151,289 |
| val | 1,835 |
| final | 460 |

教师数据质量：

| 指标 | 结果 |
|---|---:|
| 数字保留率 | 99.68% |
| keep-en 实体保留率 | 100% |
| 术语首选率 | 99.28% |
| 局部重复率 | 0.00% |
| 平均译文长度 | 63.4 字 |

详细流程见 [docs/TRAINING.md](docs/TRAINING.md)。

## 训练与发布

- 词表从 NLLB 256k 裁剪到 40k，保留 EN/ZH、CS/AI 子词、数字、标点、LaTeX 和 `[[M#]]`。
- 架构对比后选择 12+4；恢复训练 2 epoch。
- 4A：151,289 条教师对，6 epoch，batch 8 × grad-accum 2，bf16，cosine LR，label smoothing 0.1。
- 4B：从 4A best 出发，用 Top 20% 精品 + 难句 37,821 条退火 2 epoch，lr 6e-6。
- 发布权重为 `0.5 × 4A + 0.5 × 4B` 的 Soup，再导出 CT2 INT8。

## 评测

句级评测使用 chrF++、BLEU、数字保留率、keep-en 实体保留率和局部重复率。

### val 1,835 句

| 模型 | chrF++ | 数字 | 实体 | 重复 |
|---|---:|---:|---:|---:|
| 4A | 51.54 | 91.61% | 95.45% | 0.87% |
| 4B | 51.62 | 91.33% | 90.91% | 0.82% |
| **Soup** | **51.91** | **91.89%** | **93.18%** | **0.49%** |

### final 460 句

| 模型 | chrF++ | BLEU | 数字 | 实体 | 重复 |
|---|---:|---:|---:|---:|---:|
| 4A | 52.57 | 58.42 | 95.35% | 98.0% | 0.43% |
| 4B | **53.22** | **59.18** | **96.51%** | **98.0%** | **0.22%** |
| **Soup** | 52.91 | — | 96.51% | 98.0% | 0.22% |

### 生产链路 regression CS 200

分句 → 翻译 → 拼回，841 句，beam2：

| 模型 | chrF++ | BLEU | 数字 | 实体 | 重复 | 总耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 4A | **39.12** | **53.44** | 87.52% | 87.5% | 0.5% | 20.16s |
| 4B | 39.06 | 53.27 | 87.83% | 87.5% | 0.0% | 24.71s |
| **Soup** | 39.04 | 53.25 | 87.67% | 81.25% | **0.0%** | 23.21s |

### 10 页论文端到端

`2608.06241`，29,688 字符，58 段，222 句：

| 指标 | 结果 |
|---|---:|
| 总耗时 | 37.88s |
| 单句 | 170.64ms |
| 单段 | 653.12ms |
| 占位符 warning | 0 |

详细评测与错例见 [docs/EVALUATION.md](docs/EVALUATION.md)。

## 限制

- 只支持英译中。
- 面向句级 CS/AI 论文文本；长 chunk、非 11 类 CS 文本、数字密集表格可能退化。
- `max_decoding_length=256`，超长句可能截断；生产链路会先分句。
- 术语表 `glossary_csai.json` 已随仓库提供，但当前推理链路未强制加载。
- 纯 CPU 推理，速度取决于线程数和 CPU；beam2 比 beam1 慢约 30–40%。
- 训练数据只覆盖 11 个 CS/AI 类别，其他领域效果未系统评测。

## 许可证

本仓库代码使用 **Apache-2.0**。

模型权重使用 **CC-BY-NC-4.0**，因为基础模型 `facebook/nllb-200-distilled-600M` 使用该许可证。权重同时受 **Tencent Hunyuan Community License Agreement** 约束，因为训练数据包含 Tencent Hunyuan-MT-7B 的输出。使用或分发权重前请阅读：

- [LICENSE](LICENSE)
- [LICENSE-TENCENT-HUNYUAN.txt](LICENSE-TENCENT-HUNYUAN.txt)
- [NOTICE](NOTICE)

重要限制：

- 仅限非商业研究使用。
- Tencent 许可证的 Territory 不包含欧盟、英国和韩国；这些地区的用户不得下载或使用权重。
- 不得使用本模型或教师输出改进其他 AI 模型（Tencent 许可证第 5(b) 条）。
- 如需商业使用，需要同时获得 NLLB 和 Tencent 的授权。

## 引用

```bibtex
@misc{noetis-csai-en-zh-2026,
  title  = {Noetis CSAI EN-ZH: A CPU-only CS/AI English-Chinese Translation Model},
  author = {HailToThee},
  year   = {2026},
  url    = {https://huggingface.co/HailToThee/Noetis-CSAI-EN-ZH}
}
```

## 相关项目

- [Noetis](https://github.com/HailToThee/Noetis)：本地优先的 AI 研究阅读器。
- [CTranslate2](https://github.com/OpenNMT/CTranslate2)：CPU 推理运行时。
- [NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-600M)：基础模型。
- [Hunyuan-MT-7B](https://huggingface.co/tencent/Hunyuan-MT-7B)：教师模型。
