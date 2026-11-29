"""残すエキスパートの数を変えて作り、元のモデルとの一致と正解との一致を比べる（再学習なし）。"""
import json
import sys

import numpy as np
import onnx
import torch

import eval_onnx
from prune_onnx import Source, build, size_breakdown

mix = torch.load("data/router_mix.pt")
keep_vocab = np.load("data/keep_vocab.npy")
remap = np.load("data/remap.npy")
src = Source()

# 速く回すため、wiki は先頭100件だけ使う
T = eval_onnx.teacher()
for k in ("wiki_ja_eval", "wiki_en_eval"):
    for f in ("ids", "offsets", "probs", "items"):
        T[k][f] = T[k][f][:100]

results = {}
for K in [int(x) for x in sys.argv[1:]] or [128, 32, 16, 12, 8]:
    keep = {l: torch.topk(mix[l], K).indices.tolist() for l in range(8)} if K < 128 else None
    m = build(src, keep, keep_vocab=keep_vocab, remap=remap)
    path = f"out/sweep_k{K}.onnx"
    onnx.save(m, path)
    sz = size_breakdown(m)
    del m
    r = eval_onnx.evaluate(path)
    results[K] = {"size": sz, "metrics": r}
    print("size", sz, flush=True)
json.dump(results, open("out/sweep.json", "w"), indent=1)
