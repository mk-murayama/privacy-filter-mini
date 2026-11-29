"""配布用フォルダを作る。transformers.js でそのまま読み込める形にする。

dist/privacy-filter-mini/
  config.json, tokenizer.json, tokenizer_config.json
  onnx/model_q4.onnx  （約106MB、外部データなしの1ファイル）
  README.md, LICENSE, NOTICE
"""
import json
import shutil
import sys
from pathlib import Path

src_onnx = sys.argv[1] if len(sys.argv) > 1 else "out/final.onnx"
d = Path("dist/privacy-filter-mini")
(d / "onnx").mkdir(parents=True, exist_ok=True)
cfg = json.load(open("hf/config.json"))
cfg.pop("transformers.js_config", None)
cfg["max_position_embeddings"] = 4096
cfg["privacy_filter_mini"] = {
    "base_model": "openai/privacy-filter",
    "experts_per_layer": 12,
    "expert_quant": "int4 symmetric, block 128",
    "vocab": "52,000 tokens exact (int4) + 148,064 tokens rank-128 low-rank (int4)",
    "max_tokens_per_call": 4096,
}
json.dump(cfg, open(d / "config.json", "w"), indent=2, ensure_ascii=False)
for f in ("tokenizer.json", "tokenizer_config.json"):
    shutil.copy(Path("hf") / f, d / f)
shutil.copy(src_onnx, d / "onnx" / "model_q4.onnx")
for f in ("README.md", "LICENSE", "NOTICE"):
    if Path(f).exists():
        shutil.copy(f, d / f)
print("packaged", d)
