"""「重みを書き換えて1本にまとめる」案を作る。

上位M個のエキスパートを、振り分けなしで常に全部使う密な層にする（重みは使用頻度の比で固定）。
QMoE の k を M にし、ルーターを「入力によらず一定」にすると、幅 M×640 の密な層と同じ計算になる。
"""
import sys

import numpy as np
import onnx
import torch

import eval_onnx
from build_final import make

M = int(sys.argv[1]) if len(sys.argv) > 1 else 12
mix = torch.load("data/router_mix.pt")
keep = {l: sorted(torch.topk(mix[l], M).indices.tolist()) for l in range(8)}
path = make(keep, None, 128, out_path=f"out/dense_m{M}.onnx")
m = onnx.load(path)
inits = {t.name: t for t in m.graph.initializer}
for l in range(8):
    w = np.zeros((640, M), np.float32)
    b = np.log(mix[l][torch.tensor(keep[l])].numpy() + 1e-9).astype(np.float32)
    inits[f"router_{l}_fp32_weight"].CopyFrom(onnx.numpy_helper.from_array(w, f"router_{l}_fp32_weight"))
    name = f"model.layers.{l}.moe.router.Add.bias"
    inits[name].CopyFrom(onnx.numpy_helper.from_array(b, name))
for n in m.graph.node:
    if n.op_type == "QMoE":
        for a in n.attribute:
            if a.name == "k":
                a.i = M
onnx.save(m, path)
T = eval_onnx.teacher()
eval_onnx.evaluate(path, sets=["synth_ja_eval", "synth_en_eval"])
