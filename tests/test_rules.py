from __future__ import annotations

import unittest

from csai_translator import rules


def squash(text: str) -> str:
    return " ".join(text.split())


class RulesTest(unittest.TestCase):
    def test_numeric_range(self) -> None:
        protected, mapping = rules.protect("It runs at 1–24 h.")
        self.assertIn("[[M0]]", protected)
        restored, info = rules.restore(protected, mapping)
        self.assertEqual(squash(restored), "It runs at 1-24 h.")
        self.assertTrue(info["complete"])

    def test_citation_and_url(self) -> None:
        text = "See (Smith et al., 2024) and https://example.com/a-b."
        protected, mapping = rules.protect(text)
        restored, info = rules.restore(protected, mapping)
        self.assertEqual(squash(restored), text)
        self.assertTrue(info["complete"])

    def test_malformed_placeholder(self) -> None:
        protected, mapping = rules.protect("Use $x=1$ here.")
        restored, info = rules.restore("用 [[M0]] 这里。", mapping)
        self.assertEqual(restored, "用 $x=1$ 这里。")
        self.assertTrue(info["complete"])

    def test_chinese_punctuation(self) -> None:
        self.assertEqual(rules.normalize_punct("模型,数据"), "模型，数据")
        self.assertEqual(rules.normalize_punct("准准准确率"), "准确率")
        self.assertEqual(rules.normalize_punct("(模型)"), "（模型）")


if __name__ == "__main__":
    unittest.main()
