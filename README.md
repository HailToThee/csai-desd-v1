# Noetis CSAI EN-ZH

面向计算机科学 / 人工智能论文的**纯 CPU 离线英译中模型**。基于 `facebook/nllb-200-distilled-600M` 蒸馏为 12+4 深编码器 / 浅解码器架构（40k 词表，CTranslate2 INT8，约 253 MB），无需 GPU，普通笔记本 CPU 即可快速翻译整篇论文。

- **模型权重**：[百度网盘](https://pan.baidu.com/s/1aTMJmDUp-oXp7YjzpPmQzg?pwd=q25n)（提取码 `q25n`）
- **阅读器集成**：[Noetis](https://github.com/HailToThee/Noetis)
- **技术文档**：[数据构建](docs/DATA.md) · [蒸馏训练](docs/TRAINING.md) · [详细评测](docs/EVALUATION.md)

## 特点

- **纯 CPU 轻量离线**：模型约 253 MB，仅依赖 CTranslate2，无需 PyTorch / Transformers / GPU。
- **CS/AI 领域专精**：基于 15.1 万条纯净 CS/AI 论文句级数据（覆盖 11 个 arXiv CS 方向，零 PDF 噪声）与 600 条术语规范蒸馏。
- **学术格式保护**：自动分句，保护 `$...$` / `$$...$$` 公式、URL/DOI、数字与作者-年份引用及数字区间（如 `1–24`、`59–82%`），规范中英混排标点。
- **多种接入方式**：提供 Python API、命令行批处理与本地 HTTP 服务。

## 快速开始

### 1. 安装

```bash
pip install "git+https://github.com/HailToThee/csai-desd-v1.git"
```

### 2. 下载权重

从[百度网盘](https://pan.baidu.com/s/1aTMJmDUp-oXp7YjzpPmQzg?pwd=q25n)下载 `Noetis-CSAI-EN-ZH-v1.0.1.zip`（提取码 `q25n`）并解压到 `Noetis-CSAI-EN-ZH/`。

可通过环境变量指定默认权重路径（CLI / HTTP 服务通用）：

```bash
export CSAI_MODEL_DIR=/path/to/Noetis-CSAI-EN-ZH
```

### 3. 使用

#### Python

```python
from csai_translator import CsaTranslator

translator = CsaTranslator(model_dir="Noetis-CSAI-EN-ZH", beam=2, threads=8)
result = translator.translate("We propose a method for $x=1$ running at 1–24 h.")
print(result["translation"])
```

#### 命令行

```bash
csai-translate --input paper.txt --output paper.zh.jsonl --text-output paper.zh.txt --beam 2 --threads 8
```

#### 本地 HTTP 服务 & 接入 Noetis

启动服务：

```bash
csai-serve --host 127.0.0.1 --port 8766 --beam 2 --threads 8
```

调用 `POST /translate`（仅支持 `en → zh`；传 `"preserve_lines": true` 可按行保留换行）：

```bash
curl -X POST http://127.0.0.1:8766/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "The model runs at 1–24 h.", "source": "en", "target": "zh"}'
```

在 [Noetis](https://github.com/HailToThee/Noetis) 中使用：进入「设置 → 模型 → 翻译」，划词翻译引擎选择 **本地 CS/AI 英中 (CPU)**，服务地址填 `http://127.0.0.1:8766` 即可。

## 模型与性能概览

| 项目 | 说明 |
|---|---|
| 架构 / 体积 | NLLB-600M 裁剪蒸馏（12 Enc + 4 Dec，40k 词表），CT2 INT8（~253 MB） |
| 教师与数据 | Tencent Hunyuan-MT-7B Best-of-4 MBR 蒸馏；151,289 条纯净 CS/AI 单句 |
| 句级质量（final 460 句，beam=2） | chrF++ **52.91** · 数字保留 **96.51%** · 实体保留 **98.0%** · 局部重复 **0.22%** |
| 10 页论文速度（222 句） | i5-13420H：`37.9s`（beam=2）/ `26.2s`（beam=1）；服务器 CPU 8 线程：`7.9s` |

完整的类别分布、过滤漏斗与多测试集对比请查阅 [docs/DATA.md](docs/DATA.md)、[docs/TRAINING.md](docs/TRAINING.md) 和 [docs/EVALUATION.md](docs/EVALUATION.md)。

## 限制

- 仅支持 **英文 → 简体中文**，面向 CS/AI 论文正文（11 个 arXiv CS 类别）；非 CS 学科或密集数值表格可能退化。
- 单句解码上限 256 tokens，长段输入会自动分句处理。
- 随仓附带的 `glossary_csai.json` 用于蒸馏阶段，推理时未强制词表替换。

## 许可证

- **代码**：[Apache-2.0](LICENSE)
- **模型权重**：采用 **CC-BY-NC-4.0**（源自 `facebook/nllb-200-distilled-600M`），并受 **Tencent Hunyuan Community License Agreement** 约束（训练数据包含 Hunyuan-MT-7B 输出）。使用或分发前请阅读 [LICENSE-TENCENT-HUNYUAN.txt](LICENSE-TENCENT-HUNYUAN.txt) 与 [NOTICE](NOTICE)：
  - 仅限非商业研究使用；如需商用须另行获得 NLLB 与 Tencent 授权。
  - 不得用于训练或改进其他 AI 模型（Tencent 许可证第 5(b) 条）。
  - 欧盟、英国及韩国地区用户不得下载或使用模型权重。

## 引用

```bibtex
@misc{noetis-csai-en-zh-2026,
  title  = {Noetis CSAI EN-ZH: A CPU-only CS/AI English-Chinese Translation Model},
  author = {HailToThee},
  year   = {2026},
  url    = {https://github.com/HailToThee/csai-desd-v1}
}
```
