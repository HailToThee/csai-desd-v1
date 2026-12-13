from __future__ import annotations

import os
import time
from pathlib import Path

import ctranslate2
import pysbd
import sentencepiece as spm

from . import rules

DEFAULT_HF_REPO = "HailToThee/Noetis-CSAI-EN-ZH"
MODEL_FILES = ("model.bin", "config.json", "shared_vocabulary.json", "sentencepiece.bpe.model")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _download_model() -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "Model files are not available locally. Pass model_dir=..., set CSAI_MODEL_DIR, "
            "or install the HuggingFace extra: pip install 'csai-desd-translator[hf]'."
        ) from error
    return Path(snapshot_download(DEFAULT_HF_REPO, allow_patterns=list(MODEL_FILES)))


def _resolve_model_dir(model_dir: str | Path | None, auto_download: bool) -> Path:
    if model_dir:
        path = Path(model_dir).expanduser()
        if not (path / "model.bin").is_file():
            raise FileNotFoundError(f"model.bin not found in {path}")
        return path
    env = os.environ.get("CSAI_MODEL_DIR")
    if env:
        path = Path(env).expanduser()
        if not (path / "model.bin").is_file():
            raise FileNotFoundError(f"CSAI_MODEL_DIR has no model.bin: {path}")
        return path
    local = _repo_root() / "models" / "soup_ct2_int8"
    if (local / "model.bin").is_file():
        return local
    local = _repo_root()
    if (local / "model.bin").is_file():
        return local
    if auto_download:
        return _download_model()
    raise FileNotFoundError(
        "Model files not found. Pass model_dir=..., set CSAI_MODEL_DIR, "
        "or enable auto_download=True."
    )


def _resolve_spm(model_dir: Path, spm_path: str | Path | None) -> Path:
    if spm_path:
        path = Path(spm_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"SentencePiece model not found: {path}")
        return path
    env = os.environ.get("CSAI_SPM")
    if env:
        path = Path(env).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"CSAI_SPM has no SentencePiece model: {path}")
        return path
    for path in (model_dir / "sentencepiece.bpe.model", model_dir.parent / "sentencepiece.bpe.model"):
        if path.is_file():
            return path
    raise FileNotFoundError(
        "sentencepiece.bpe.model not found. Pass spm_path=... or set CSAI_SPM."
    )


class CsaTranslator:
    """Sentence-level English-to-Chinese CS/AI translator running on CPU."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        spm_path: str | Path | None = None,
        beam: int = 2,
        threads: int = 8,
        batch_size: int = 32,
        max_decoding_length: int = 256,
        auto_download: bool = True,
    ):
        self.model_dir = _resolve_model_dir(model_dir, auto_download)
        self.spm_path = _resolve_spm(self.model_dir, spm_path)
        self.beam = beam
        self.batch_size = batch_size
        self.max_decoding_length = max_decoding_length
        self.sp = spm.SentencePieceProcessor(model_file=str(self.spm_path))
        self.seg = pysbd.Segmenter(language="en", clean=False)
        self.tr = ctranslate2.Translator(
            str(self.model_dir),
            device="cpu",
            compute_type="int8",
            intra_threads=threads,
        )

    def _prepare(self, paragraphs: list[str]) -> list[dict]:
        prepared = []
        for paragraph_index, paragraph in enumerate(paragraphs):
            protected, mapping = rules.protect(paragraph)
            flat = protected.replace("\r\n", "\n").replace("\n", " ")
            cursor = 0
            for raw_sentence in self.seg.segment(flat):
                start = flat.find(raw_sentence, cursor)
                if start < 0:
                    start = cursor
                newline_before = "\n" in protected[max(0, start - 4):start]
                cursor = start + len(raw_sentence)
                sentence = " ".join(raw_sentence.split()).strip()
                if sentence:
                    prepared.append({
                        "pi": paragraph_index,
                        "src": sentence,
                        "mapping": mapping,
                        "nl": newline_before,
                    })
        return prepared

    def translate(self, text: str, beam: int | None = None, preserve_lines: bool = False) -> dict:
        if preserve_lines:
            return self._translate_lines(text, beam)
        paragraphs = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
        prepared = self._prepare(paragraphs)
        if not prepared:
            return {"translation": "", "paragraphs": [], "sentences": 0, "seconds": 0.0, "warnings": 0}
        sources = [
            ["eng_Latn"] + self.sp.encode(item["src"], out_type=str) + ["</s>"]
            for item in prepared
        ]
        started = time.perf_counter()
        outputs = self.tr.translate_batch(
            sources,
            beam_size=beam or self.beam,
            max_batch_size=self.batch_size,
            max_input_length=512,
            min_decoding_length=0,
            max_decoding_length=self.max_decoding_length,
            target_prefix=[["zho_Hans"]] * len(sources),
            repetition_penalty=1.05,
            no_repeat_ngram_size=3,
            return_end_token=False,
        )
        elapsed = time.perf_counter() - started
        by_paragraph: dict[int, list[str]] = {}
        warnings = 0
        for item, output in zip(prepared, outputs):
            tokens = [token for token in output.hypotheses[0] if token not in rules.SPECIALS]
            translated = rules.normalize_punct(self.sp.decode_pieces(tokens).strip())
            translated, info = rules.restore(translated, item["mapping"])
            translated = " ".join(translated.split()).strip()
            warnings += not info["complete"]
            by_paragraph.setdefault(item["pi"], []).append((translated, item["nl"]))
        records = []
        for index, paragraph in enumerate(paragraphs):
            parts = by_paragraph.get(index, [])
            translation = ""
            for part_index, (part, newline_before) in enumerate(parts):
                if part_index and newline_before:
                    translation += "\n"
                translation += part
            records.append({
                "paragraph_id": index,
                "source": paragraph,
                "translation": translation,
                "sentences": len(parts),
            })
        return {
            "translation": "\n\n".join(record["translation"] for record in records),
            "paragraphs": records,
            "sentences": len(prepared),
            "seconds": round(elapsed, 3),
            "warnings": warnings,
        }

    def _translate_lines(self, text: str, beam: int | None = None) -> dict:
        lines = text.replace("\r\n", "\n").split("\n")
        merged = []
        for line in lines:
            if merged and merged[-1].endswith(("-", "\u2010", "\u2011")) and line[:1].islower():
                merged[-1] = merged[-1][:-1] + line.lstrip()
            else:
                merged.append(line)
        outputs = []
        records = []
        sentences = 0
        seconds = 0.0
        warnings = 0
        for index, line in enumerate(merged):
            if not line.strip():
                outputs.append("")
                continue
            result = self.translate(line, beam=beam, preserve_lines=False)
            translated = result["translation"].replace("\n", " ")
            outputs.append(translated)
            records.append({
                "paragraph_id": index,
                "source": line,
                "translation": translated,
                "sentences": result["sentences"],
            })
            sentences += result["sentences"]
            seconds += result["seconds"]
            warnings += result["warnings"]
        return {
            "translation": "\n".join(outputs).strip("\n"),
            "paragraphs": records,
            "sentences": sentences,
            "seconds": round(seconds, 3),
            "warnings": warnings,
        }

    def translate_paragraphs(self, paragraphs: list[str], beam: int | None = None) -> dict:
        return self.translate("\n\n".join(p.strip() for p in paragraphs if p.strip()), beam=beam)
