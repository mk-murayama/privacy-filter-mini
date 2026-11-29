"""外部の日本語データで評価する（Nemotron-PII-Japan の取り分け分、Sumi test・OOD・negatives）。

採点はラベルを Privacy Filter の分類にそろえて行う。
  人名 / 住所 / 電話 / メール / URL / 口座・カード番号
日付は、データ側の正解が生年月日だけなどデータごとに範囲が違うため採点から外す。
採点しない種類の正解（会社名・会員番号など）に重なる予測は、誤りとも正解とも数えない。
"""
import glob
import hashlib
import json
import sys

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from common import labels_to_spans

NEMO_MAP = {"first_name": "person", "last_name": "person", "street_address": "address", "prefecture": "address",
            "city": "address", "postcode": "address", "phone_number": "phone", "previous_phone_number": "phone",
            "fax_number": "phone", "email": "email", "url": "url", "account_number": "account",
            "credit_debit_card": "account"}
SUMI_MAP = {"NAME": "person", "PHONE": "phone", "EMAIL": "email", "POSTAL_CODE": "address", "ADDRESS": "address",
            "BANK_ACCOUNT": "account", "CREDIT_CARD": "account"}
PF_MAP = {"private_person": "person", "private_address": "address", "private_phone": "phone",
          "private_email": "email", "private_url": "url", "account_number": "account"}
CATS = ["person", "address", "phone", "email", "url", "account"]


def is_heldout(uid):
    return int(hashlib.md5(uid.encode()).hexdigest(), 16) % 100 < 2  # 約2%を評価用に固定で取り分ける


def merge(spans, text, gap=" 　〒\t"):
    """同じ種類で、間が空白などだけの区間をつなげる（人名の姓名、住所の郵便番号と本文など）。"""
    out = []
    for s, e, c in sorted(spans):
        if out and out[-1][2] == c and s >= out[-1][1] and all(ch in gap for ch in text[out[-1][1]:s]) and s - out[-1][1] <= 2:
            out[-1] = (out[-1][0], max(e, out[-1][1]), c)
        elif out and out[-1][2] == c and s < out[-1][1]:
            out[-1] = (out[-1][0], max(e, out[-1][1]), c)
        else:
            out.append((s, e, c))
    return out


def load(name, n=None):
    docs = []
    if name == "nemotron":
        t = pq.read_table("dl/nemo/data.parquet", columns=["uid", "text", "spans"]).to_pylist()
        for r in t:
            if not is_heldout(r["uid"]):
                continue
            gold = [(s["start"], s["end"], NEMO_MAP[s["label"]]) for s in r["spans"] if s["label"] in NEMO_MAP]
            ign = [(s["start"], s["end"]) for s in r["spans"] if s["label"] not in NEMO_MAP]
            docs.append((r["text"], merge(gold, r["text"]), ign))
    else:
        t = pq.read_table(glob.glob(f"dl/sumi/data/{name}-*.parquet")[0]).to_pylist()
        for r in t:
            sp = json.loads(r["spans"])
            gold = [(s["start"], s["end"], SUMI_MAP[s["label"]]) for s in sp if s["label"] in SUMI_MAP]
            ign = [(s["start"], s["end"]) for s in sp if s["label"] not in SUMI_MAP]
            docs.append((r["text"], merge(gold, r["text"]), ign))
    return docs[:n] if n else docs


class Runner:
    def __init__(self, path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained("hf")
        self.id2 = {int(k): v for k, v in json.load(open("hf/config.json"))["id2label"].items()}

    def predict(self, text, chunk=2000):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        labels = []
        for st in range(0, len(ids), chunk):
            x = np.array([ids[st:st + chunk]], np.int64)
            labels.append(self.s.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0].argmax(-1))
        labels = np.concatenate(labels) if labels else np.zeros(0, int)
        sp = labels_to_spans(labels, offs, self.id2, text)
        sp = [(s, e, PF_MAP[c]) for s, e, c in sp if c in PF_MAP]
        return merge(sp, text)


def score(docs, preds):
    tp = fp = fn = 0
    ctp = cfp = cfn = 0
    per = {c: [0, 0] for c in CATS}
    for (text, gold, ign), pred in zip(docs, preds):
        pred = [p for p in pred if not any(p[0] < e and p[1] > s for s, e in ign)
                or any(p[0] < g[1] and p[1] > g[0] for g in gold)]
        ps, gs = set(pred), set(gold)
        tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
        for s, e, c in gold:
            per[c][1] += 1
            if any(pc == c and ps_ < e and pe > s for ps_, pe, pc in pred):
                per[c][0] += 1
        L = len(text)
        ga = np.zeros(L, object); pa = np.zeros(L, object)
        for s, e, c in gold:
            ga[s:e] = c
        for s, e, c in pred:
            pa[s:e] = c
        mask = np.ones(L, bool)
        for s, e in ign:
            mask[s:e] = False
        g, p = ga[mask], pa[mask]
        ctp += int(((g == p) & (g != 0)).sum()); cfp += int(((p != 0) & (g != p)).sum()); cfn += int(((g != 0) & (g != p)).sum())

    def f(a, b, c):
        pr, rc = a / max(a + b, 1), a / max(a + c, 1)
        return 2 * pr * rc / max(pr + rc, 1e-9), pr, rc
    ef, ep, er = f(tp, fp, fn)
    cf, _, _ = f(ctp, cfp, cfn)
    return {"exact_f1": ef, "exact_p": ep, "exact_r": er, "char_f1": cf,
            "hit_by_cat": {c: (round(a / b, 3) if b else None) for c, (a, b) in per.items()}, "fp_spans": fp}


def score_negatives(preds):
    """negatives は個人情報を含まない文書。予測した区間の数がそのまま誤検出。"""
    return {"docs": len(preds), "false_spans": sum(len(p) for p in preds),
            "docs_with_false": sum(1 for p in preds if p)}


if __name__ == "__main__":
    models = {"公式4bit版": "hf/onnx/model_q4.onnx", "小型版": "dist/privacy-filter-mini/onnx/model_q4.onnx"}
    if len(sys.argv) > 1:
        models = dict(a.split("=", 1) for a in sys.argv[1:])
    sets = {"nemotron": load("nemotron"), "sumi_test": load("test", 600), "sumi_ood": load("ood"),
            "sumi_neg": load("negatives")}
    print({k: len(v) for k, v in sets.items()}, flush=True)
    res = {}
    for mname, path in models.items():
        r = Runner(path)
        for sname, docs in sets.items():
            preds = [r.predict(t) for t, _, _ in docs]
            res[f"{mname}/{sname}"] = score_negatives(preds) if sname == "sumi_neg" else score(docs, preds)
            print(mname, sname, json.dumps(res[f"{mname}/{sname}"], ensure_ascii=False), flush=True)
    json.dump(res, open("out/ext_eval_" + "_".join(models) + ".json", "w"), ensure_ascii=False, indent=1)
