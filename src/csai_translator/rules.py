"""Text protection and Chinese punctuation rules used by the translator."""
from __future__ import annotations

import re

CJK = r"\u3400-\u9fff"
MALFORMED = re.compile(r"[\[\(]{0,2}\s*M(\d+)\s*[\]\)]{0,4}")
SPECIALS = {"<s>", "</s>", "<pad>", "<unk>", "eng_Latn", "zho_Hans"}

AUTHOR_YEAR = re.compile(
    r"\([^()]{0,600}?(?:(?:et\s+al\.?)[^()]{0,300}?(?:19|20)\d{2}[a-z]?"
    r"|(?:19|20)\d{2}[a-z]?[^()]{0,300}?;[^()]{0,300}?(?:19|20)\d{2})[^()]{0,600}?\)"
)
RANGE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(\s*%?)")


def protect(text: str) -> tuple[str, list[dict]]:
    """Replace formulas, URLs, citations and numeric ranges with placeholders."""
    mapping: list[dict] = []
    text = re.sub(r"(?<=\d)\s*[–—−]\s*(?=\d)", "-", text)
    patterns = [
        re.compile(r"\$\$.*?\$\$", re.S),
        re.compile(r"\$[^$]{1,1000}\$"),
        re.compile(r"https?://\S+|doi:\S+|10\.\d{4,9}/\S+", re.I),
        re.compile(r"\[[0-9][0-9,;\-– ]*\]"),
        AUTHOR_YEAR,
    ]

    def add(raw: str) -> str:
        index = len(mapping)
        mapping.append({"id": index, "raw": raw})
        return f" [[M{index}]] "

    for pattern in patterns:
        text = pattern.sub(lambda match: add(match.group(0)), text)
    text = RANGE.sub(lambda match: add(f"{match.group(1)}-{match.group(2)}{match.group(3) or ''}"), text)
    return text, mapping


def restore(text: str, mapping: list[dict]) -> tuple[str, dict]:
    """Restore placeholders, tolerating brackets changed by the model."""

    def repl(match: re.Match) -> str:
        if not re.search(r"[\[\(\)\]]", match.group(0)):
            return match.group(0)
        index = int(match.group(1))
        for item in mapping:
            if item["id"] == index:
                return item["raw"]
        return match.group(0)

    for _ in mapping:
        text = MALFORMED.sub(repl, text)
    residual = re.findall(r"M\d+", text)
    return text, {"complete": not residual, "residual": residual}


def normalize_punct(text: str) -> str:
    """Normalize punctuation at CJK/Latin boundaries and collapse stutters."""
    for mark, full in ((r",", "，"), (r";", "；"), (r":", "：")):
        text = re.sub(rf"(?<=[{CJK}])\s*{mark}\s*(?=[A-Za-z0-9])", full, text)
        text = re.sub(rf"(?<=[A-Za-z0-9])\s*{mark}\s*(?=[{CJK}])", full, text)
    text = re.sub(rf"(?<=[\]\)])\s*,\s*(?=[{CJK}A-Za-z0-9])", "，", text)
    text = re.sub(rf"(?<=[\]\)])\s*;\s*(?=[{CJK}A-Za-z0-9])", "；", text)
    text = re.sub(rf"(?<=[\]\)])\s*:\s*(?=[{CJK}A-Za-z0-9])", "：", text)
    text = re.sub(rf"(?<=[{CJK}])\s*,\s*(?=[{CJK}])", "，", text)
    text = re.sub(rf"(?<=[{CJK}])\s*;\s*(?=[{CJK}])", "；", text)
    text = re.sub(rf"(?<=[{CJK}])\s*:\s*(?=[{CJK}])", "：", text)
    text = re.sub(rf"(?<=[{CJK}])\s*\?\s*(?=[{CJK}])", "？", text)
    text = re.sub(rf"(?<=[{CJK}])\s*!\s*(?=[{CJK}])", "！", text)
    text = re.sub(rf"(?<=[{CJK}])\.$", "。", text)
    text = re.sub(rf"(?<=[0-9%])\s*;\s*(?=[{CJK}])", "；", text)
    text = re.sub(rf"(?<=[0-9%])\s*:\s*(?=[{CJK}])", "：", text)
    text = re.sub(rf"\(([^()]*[{CJK}][^()]*)\)", r"（\1）", text)
    text = re.sub(rf"([{CJK}])\1{{2,}}", r"\1", text)
    text = re.sub(r"([%$。，；！？])\1{2,}", r"\1", text)
    return text
