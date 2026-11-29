"""残す語彙を決め、捨てたトークンを埋め込みが一番近い残りのトークンに寄せる対応表を作る。

評価用の文章は数えない（評価で未知のトークンが出る状況を再現するため）。
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 48000
V = 200064
tok = Tokenizer.from_file("hf/tokenizer.json")
scripts = json.load(open("data/token_scripts.json"))
synth = json.load(open("data/synth.json"))
wiki_ja = json.load(open("data/wiki_ja.json"))
wiki_en = json.load(open("data/wiki_en.json"))
train_ja = [x["text"] for x in synth if x["split"] == "train"] + wiki_ja[:2400] + wiki_ja[2700:]
train_en = wiki_en[:1200] + wiki_en[1400:]


def count(texts):
    c = np.zeros(V, np.int64)
    for i in range(0, len(texts), 2000):
        for enc in tok.encode_batch(texts[i:i + 2000], add_special_tokens=False):
            np.add.at(c, enc.ids, 1)
    return c


c_ja = count(train_ja)
p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet",
                    repo_type="dataset", local_dir="dl")
big_en = [t.strip() for t in pq.read_table(p).column("text").to_pylist() if len(t.strip()) > 40]
big_en = [t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".") for t in big_en[:300000]]
c_en = count(train_en + big_en)
np.save("data/counts_train_ja.npy", c_ja)
np.save("data/counts_train_en.npy", c_en)

ids = np.arange(V)
sc = np.array(scripts)
vocab = tok.get_vocab()
id2tok = {i: t for t, i in vocab.items()}
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs, n = bs[:], 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}


def text_of(i):
    try:
        return bytes(dec[c] for c in id2tok[i]).decode()
    except Exception:
        return None


texts = [text_of(i) if sc[i] == "ascii" else None for i in range(V)]
must = (sc == "ja") | (sc == "fragment") | (c_ja > 0)
must[199998:] = True  # 特殊トークン
for i, t in enumerate(texts):
    if t is None:
        continue
    core = t.lstrip(" ")
    # 数字のかたまり（電話・口座番号の部品）と、3文字以下の英数字（ランダムな文字列の部品）は全部残す
    if core.isdigit() or (t == core and core.isalnum() and len(core) <= 3):
        must[i] = True
keep = must.copy()
# 残りの枠を英語の頻度順に埋める。文頭などで空白なしになる形・大文字始まりの形も一緒に残す
order = np.argsort(-c_en)
for i in order:
    if keep.sum() >= TARGET or c_en[i] == 0:
        break
    keep[i] = True
    t = texts[i]
    if t and t.startswith(" ") and t[1:].isalpha():
        for v in (t[1:], t[1:].capitalize(), " " + t[1:].capitalize()):
            j = vocab.get("".join(chr(cs[bs.index(b)]) for b in v.encode()))
            if j is not None:
                keep[j] = True
keep_ids = np.nonzero(keep)[0]
print("kept", len(keep_ids), "ja/fragment/seen-ja", int(must.sum()))

f = safe_open("hf/model.safetensors", "pt")
emb = f.get_tensor("model.embed_tokens.weight").float()
embn = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
kept_n = embn[keep_ids]
remap = np.empty(V, np.int64)
remap[keep_ids] = np.arange(len(keep_ids))
drop = np.nonzero(~keep)[0]
for s in range(0, len(drop), 4096):
    chunk = torch.from_numpy(drop[s:s + 4096])
    sim = embn[chunk] @ kept_n.T
    remap[drop[s:s + 4096]] = sim.argmax(-1).numpy()
np.save("data/keep_vocab.npy", keep_ids)
np.save("data/remap.npy", remap)
# 評価用の文章で、捨てた語彙に当たるトークンの割合
ev = [x["text"] for x in synth if x["split"] == "eval"] + wiki_ja[2400:2700] + wiki_en[1200:1400]
c_ev = count(ev)
print(f"eval tokens hitting dropped vocab: {c_ev[~keep].sum() / c_ev.sum():.4%}")
