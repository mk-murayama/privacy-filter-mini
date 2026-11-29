"""語彙の使われ方を数える。日本語・英語の文章で実際に出るトークンと、文字の種類ごとの数を出す。"""
import collections
import json
import unicodedata

import numpy as np
from tokenizers import Tokenizer

tok = Tokenizer.from_file("hf/tokenizer.json")
V = 200064
synth = json.load(open("data/synth.json"))
wiki_ja = json.load(open("data/wiki_ja.json"))
wiki_en = json.load(open("data/wiki_en.json"))

counts = np.zeros(V, np.int64)
for texts in ([x["text"] for x in synth], wiki_ja, wiki_en):
    for enc in tok.encode_batch(texts, add_special_tokens=False):
        np.add.at(counts, enc.ids, 1)
np.save("data/token_counts.npy", counts)

# 各トークンのバイト列を復元して、文字の種類で分ける
byte_decoder = {}
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1
byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
vocab = tok.get_vocab()
id2tok = {i: t for t, i in vocab.items()}


def script_of(i):
    t = id2tok.get(i)
    if t is None:
        return "missing"
    try:
        raw = bytes(byte_decoder[c] for c in t)
    except KeyError:
        return "special"
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "fragment"
    kinds = set()
    for ch in s:
        o = ord(ch)
        if o < 128:
            kinds.add("ascii")
        elif 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF65 <= o <= 0xFF9F:
            kinds.add("kana")
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF:
            kinds.add("han")
        elif 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFF64 or 0x2000 <= o <= 0x206F:
            kinds.add("cjkpunct")
        elif 0x80 <= o <= 0x24F:
            kinds.add("latin_ext")
        else:
            kinds.add("other:" + unicodedata.name(ch, "?").split(" ")[0])
    if kinds <= {"ascii"}:
        return "ascii"
    if kinds <= {"ascii", "kana", "han", "cjkpunct"}:
        return "ja" if ("kana" in kinds or "han" in kinds or "cjkpunct" in kinds) else "ascii"
    if kinds <= {"ascii", "latin_ext"}:
        return "latin_ext"
    return "other"


scripts = [script_of(i) for i in range(V)]
json.dump(scripts, open("data/token_scripts.json", "w"))
c = collections.Counter(scripts)
seen = counts > 0
print("vocab by script:", dict(c))
print("seen in corpus:", int(seen.sum()))
for k in c:
    idx = [i for i in range(V) if scripts[i] == k]
    print(f"  {k:10s} total {len(idx):6d}  seen {int(seen[idx].sum()):6d}")
tot = counts.sum()
order = np.argsort(-counts)
for keep in [8000, 16000, 24000, 32000, 48000]:
    print(f"top {keep} tokens cover {counts[order[:keep]].sum() / tot:.4%} of corpus tokens")
