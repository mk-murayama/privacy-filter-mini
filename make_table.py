"""評価結果を README 用の表にする。"""
import json
import sys

res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "out/final_eval.json"))
cols = list(res.keys())
rows = [
    ("業務文・日本語", "synth_ja_eval", "agree", "元のモデルとの一致（全トークン）"),
    ("業務文・日本語", "synth_ja_eval", "agree_ent", "元のモデルとの一致（個人情報のトークン）"),
    ("業務文・日本語", "synth_ja_eval", "gold_hit_student", "正解の範囲を拾えた割合（重なり）"),
    ("業務文・日本語", "synth_ja_eval", "gold_f1_student", "正解の範囲との完全一致（F1）"),
    ("業務文・英語", "synth_en_eval", "agree", "元のモデルとの一致（全トークン）"),
    ("業務文・英語", "synth_en_eval", "agree_ent", "元のモデルとの一致（個人情報のトークン）"),
    ("業務文・英語", "synth_en_eval", "gold_hit_student", "正解の範囲を拾えた割合（重なり）"),
    ("業務文・英語", "synth_en_eval", "gold_f1_student", "正解の範囲との完全一致（F1）"),
    ("Wikipedia・日本語", "wiki_ja_eval", "agree", "元のモデルとの一致（全トークン）"),
    ("Wikipedia・英語", "wiki_en_eval", "agree", "元のモデルとの一致（全トークン）"),
    ("Wikipedia・英語", "wiki_en_eval", "agree_ent", "元のモデルとの一致（個人情報のトークン）"),
]
teacher_key = {"gold_hit_student": "gold_hit_teacher", "gold_f1_student": "gold_f1_teacher"}
print("| 文章 | 指標 | 元のモデル（bf16） | " + " | ".join(cols) + " |")
print("|---|---|---|" + "---|" * len(cols))
for group, s, k, label in rows:
    t = res[cols[0]][s].get(teacher_key.get(k, ""), None)
    tcell = f"{t:.3f}" if t is not None else "1.000"
    print(f"| {group} | {label} | {tcell} | " + " | ".join(f"{res[c][s][k]:.3f}" for c in cols) + " |")
