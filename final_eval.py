"""公式の4bit版・再学習前・再学習後を、同じ評価用の文章で比べて表にする。"""
import json
import sys

import eval_onnx

paths = {
    "公式4bit版（917MB）": "hf/onnx/model_q4.onnx",
    "12エキスパート・再学習前": "out/prehealed_k12.onnx",
    "12エキスパート・再学習後": sys.argv[1] if len(sys.argv) > 1 else "out/final.onnx",
}
res = {k: eval_onnx.evaluate(p) for k, p in paths.items()}
json.dump(res, open("out/final_eval.json", "w"), ensure_ascii=False, indent=1)
