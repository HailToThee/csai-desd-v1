from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .translator import CsaTranslator


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate a UTF-8 English text file to Chinese.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="JSONL output path")
    parser.add_argument("--text-output", default="", help="Plain text output path")
    parser.add_argument("--model", default=None)
    parser.add_argument("--spm", default=None)
    parser.add_argument("--beam", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-decoding-length", type=int, default=256)
    parser.add_argument("--preserve-lines", action="store_true", help="Translate each source line separately")
    args = parser.parse_args()

    raw = Path(args.input).read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    translator = CsaTranslator(
        model_dir=args.model,
        spm_path=args.spm,
        beam=args.beam,
        threads=args.threads,
        batch_size=args.batch_size,
        max_decoding_length=args.max_decoding_length,
    )
    result = translator.translate(
        raw if args.preserve_lines else "\n\n".join(paragraphs),
        preserve_lines=args.preserve_lines,
    )
    records = result["paragraphs"]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if args.text_output:
        Path(args.text_output).write_text(
            "\n\n".join(record["translation"] for record in records),
            encoding="utf-8",
        )

    summary = {
        "model": str(translator.model_dir),
        "beam": args.beam,
        "paragraphs": len(records),
        "sentences": result["sentences"],
        "seconds": result["seconds"],
        "ms_per_sentence": round(1000 * result["seconds"] / max(1, result["sentences"]), 2),
        "ms_per_paragraph": round(1000 * result["seconds"] / max(1, len(records)), 2),
        "placeholder_warnings": result["warnings"],
        "output": str(output),
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
