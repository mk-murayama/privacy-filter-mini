"""Nemotron-PII-Japan（評価用に取り分けた分を除く）から、トークンごとの正解ラベルを作る。

- 人名・住所・電話・メール・URL・口座/カード番号・生年月日・パスワード/APIキーを Privacy Filter の分類に対応付ける
- それ以外の種類（会社名・一般の日付・年齢など）に重なるトークンは学習で使わない（-100）
  Privacy Filter の方針と Nemotron の注釈方針がずれる所を、無理に教え込まないため
"""
import json
import random
import sys

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from ext_eval import is_heldout

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
MAP = {"first_name": "private_person", "last_name": "private_person", "street_address": "private_address",
       "prefecture": "private_address", "city": "private_address", "postcode": "private_address",
       "phone_number": "private_phone", "previous_phone_number": "private_phone", "fax_number": "private_phone",
       "email": "private_email", "url": "private_url", "account_number": "account_number",
       "credit_debit_card": "account_number", "date_of_birth": "private_date", "password": "secret",
       "api_key": "secret"}
cfg = json.load(open("hf/config.json"))
label2id = {v: int(k) for k, v in cfg["id2label"].items()}
tok = AutoTokenizer.from_pretrained("hf")

rows = [r for r in pq.read_table("dl/nemo/data.parquet", columns=["uid", "text", "spans"]).to_pylist()
        if not is_heldout(r["uid"])]
random.Random(0).shuffle(rows)
out = []
for r in rows[:N]:
    text = r["text"]
    # 姓と名が空白だけで隣り合う場合は1つの人名にまとめる（Privacy Filter は姓名を1区間で出す）
    spans = sorted((s["start"], s["end"], MAP.get(s["label"])) for s in r["spans"])
    merged = []
    for s, e, c in spans:
        if merged and c and merged[-1][2] == c and 0 <= s - merged[-1][1] <= 1 and text[merged[-1][1]:s].strip(" 　") == "":
            merged[-1] = (merged[-1][0], e, c)
        else:
            merged.append((s, e, c))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=1024)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    lab = [0] * len(ids)
    for s, e, c in merged:
        toks = [i for i, (a, b) in enumerate(offs) if a < e and b > s]
        if not toks:
            continue
        if c is None:
            for i in toks:
                lab[i] = -100
            continue
        if len(toks) == 1:
            lab[toks[0]] = label2id[f"S-{c}"]
        else:
            lab[toks[0]] = label2id[f"B-{c}"]
            for i in toks[1:-1]:
                lab[i] = label2id[f"I-{c}"]
            lab[toks[-1]] = label2id[f"E-{c}"]
    out.append((ids, lab))
torch.save(out, "data/nemo_train.pt")
print(len(out), "docs", sum(len(x[0]) for x in out), "tokens")
