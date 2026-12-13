"""Minimal Python integration example."""
from csai_translator import CsaTranslator

translator = CsaTranslator(beam=2, threads=8)
result = translator.translate("We propose a method for $x=1$.")
print(result["translation"])
print(result["sentences"], result["seconds"], result["warnings"])
