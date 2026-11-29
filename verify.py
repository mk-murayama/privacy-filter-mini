"""検証: 一度も使っていない言い回しと乱数で評価データを作り直し、元のモデル・公式4bit版・小型版を同じ条件で比べる。

採点は2通り。
- 区間の完全一致（従来の評価と同じ考え方を、別実装で）
- 文字単位の一致（境界の取り方の揺れに強い）
"""
import json
import random

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

import gen_data as G

NEW_JA = [
    "【至急】{P}様（{T}）から納期の問い合わせがありました。",
    "見積依頼者：{P}　所属：{O}　連絡先：{E}",
    "{Ps}係長が{A}の倉庫へ向かいます。",
    "本人確認書類の生年月日（{D}）が申込内容と違います。",
    "{Ps}さん、先日の議事録を{E}宛に送ってください。",
    "解約申請：{P}様、口座番号{AC}、電話{T}",
    "サーバーのrootパスワードは「{S}」に変更済みです。",
    "{O}の担当者は{P}さんに代わりました。",
    "来月の展示会は{O}主催で、会場は東京ビッグサイトです。",
    "{P}さん（{D}生）の住所は{A}です。",
    "{Ps}先生のゼミ資料は{U}に置いてあります。",
    "カード（{CD}）の再発行を{P}様より受け付けました。",
]
NEW_EN = [
    "Reminder: {P} ({E}) owes the deposit by Friday.",
    "Delivery address updated for {P}: {A}.",
    "Use token {S} only in the staging pipeline.",
    "{P}, born {D}, called from {T}.",
    "The board of {O} met on Tuesday to review the budget.",
    "Wire {AC} belongs to {P}.",
]


def build(seed=7):
    r = random.Random(seed)
    data = G.make(r, NEW_JA, "ja", "verify", 300) + G.make(r, NEW_EN, "en", "verify", 150)
    return data


def spans_from(labels, offsets, id2, text):
    from common import labels_to_spans
    return labels_to_spans(labels, offsets, id2, text)


def char_f1(pred, gold, n):
    """文字ごとに種類が合っているかで数える（Oは数えない）。"""
    tp = fp = fn = 0
    for p, g, L in zip(pred, gold, n):
        pa = np.full(L, "", object)
        ga = np.full(L, "", object)
        for s, e, c in p:
            pa[s:e] = c
        for s, e, c in g:
            ga[s:e] = c
        tp += int(((pa == ga) & (ga != "")).sum())
        fp += int(((pa != "") & (pa != ga)).sum())
        fn += int(((ga != "") & (pa != ga)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * pr * rc / max(pr + rc, 1e-9)


def exact_f1(pred, gold):
    tp = fp = fn = 0
    for p, g in zip(pred, gold):
        ps, gs = set(map(tuple, p)), set(map(tuple, g))
        tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * pr * rc / max(pr + rc, 1e-9)


def main():
    torch.set_num_threads(2)
    data = build()
    tok = AutoTokenizer.from_pretrained("hf")
    id2 = {int(k): v for k, v in json.load(open("hf/config.json"))["id2label"].items()}
    enc = tok([x["text"] for x in data], add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]

    labels = {}
    teacher = AutoModelForTokenClassification.from_pretrained("hf", dtype=torch.bfloat16).eval()
    out = []
    with torch.no_grad():
        for i in ids:
            out.append(teacher(input_ids=torch.tensor([i])).logits[0].float().argmax(-1).numpy())
    labels["元のモデル（bf16）"] = out
    del teacher
    for name, path in [("公式4bit版", "hf/onnx/model_q4.onnx"), ("小型版（106MB）", "dist/privacy-filter-mini/onnx/model_q4.onnx")]:
        so = ort.SessionOptions(); so.intra_op_num_threads = 2
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        labels[name] = [s.run(None, {"input_ids": np.array([i], np.int64),
                                     "attention_mask": np.ones((1, len(i)), np.int64)})[0][0].argmax(-1) for i in ids]

    res = {}
    for lang in ("ja", "en"):
        idx = [k for k, x in enumerate(data) if x["lang"] == lang]
        gold = [[tuple(s) for s in data[k]["spans"]] for k in idx]
        lens = [len(data[k]["text"]) for k in idx]
        t = labels["元のモデル（bf16）"]
        for name, lab in labels.items():
            pred = [spans_from(lab[k], offs[k], id2, data[k]["text"]) for k in idx]
            agree = np.mean(np.concatenate([lab[k] == t[k] for k in idx]))
            res[(lang, name)] = (exact_f1(pred, gold), char_f1(pred, gold, lens), agree)
    print(f"{'言語':4s} {'モデル':16s} 完全一致F1  文字単位F1  元のモデルとの一致")
    for (lang, name), (a, b, c) in res.items():
        print(f"{lang:4s} {name:16s} {a:9.3f}  {b:9.3f}  {c:9.3f}")
    # 小型版と元のモデルの判定が分かれた例をいくつか出す
    print("\n判定が分かれた例（日本語）")
    shown = 0
    for k, x in enumerate(data):
        if x["lang"] != "ja":
            continue
        a = spans_from(labels["元のモデル（bf16）"][k], offs[k], id2, x["text"])
        b = spans_from(labels["小型版（106MB）"][k], offs[k], id2, x["text"])
        if set(a) != set(b):
            print(" 文:", x["text"][:70])
            print("  元:", [(x["text"][s:e], c) for s, e, c in a])
            print("  小:", [(x["text"][s:e], c) for s, e, c in b])
            shown += 1
        if shown >= 4:
            break


if __name__ == "__main__":
    main()
