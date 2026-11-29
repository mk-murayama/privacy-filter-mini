"""語彙の表を2段にする。よく使う語彙は元の4bitの行をそのまま残し、残りは低ランクで近似する。

出力:
  data/embed_parts.npz  ONNXに書き込む部品（主表の行番号、低ランク表の4bit値、B、平均、索引表）
  data/embed_deployed.npy  デプロイ時と同じ数値になる埋め込み表 [200064, 640]（再学習で使う）
"""
import sys

import numpy as np
import torch
from safetensors import safe_open

from prune_onnx import Source
from quant_utils import deq_gbq, quant_gbq

R = int(sys.argv[1]) if len(sys.argv) > 1 else 128
V = 200064
keep = np.load("data/keep_vocab.npy")
drop = np.setdiff1d(np.arange(V), keep)

src = Source()
I = {t.name: t for t in src.fresh().graph.initializer}
main_q = src.read(I["model_embed_tokens_weight_quant"])[keep]
main_s = src.read(I["model_embed_tokens_weight_scales"])[keep]
main_z = src.read(I["model_embed_tokens_weight_zp"])[keep]
main_deq = deq_gbq(main_q, main_s, main_z)

emb = safe_open("hf/model.safetensors", "pt").get_tensor("model.embed_tokens.weight").float()
D = emb[torch.from_numpy(drop)]
mu = D.mean(0, keepdim=True)
U, S, Vh = torch.linalg.svd(D - mu, full_matrices=False)
c = float(np.sqrt(len(drop)))
A = (U[:, :R] * c).numpy()  # 列の大きさをそろえて、行ごとの4bit量子化の誤差を均す
B = ((S[:R, None] * Vh[:R]) / c).numpy()
a_q, a_s, a_z = quant_gbq(A)
A_deq = deq_gbq(a_q, a_s, a_z)
low = A_deq @ B + mu.numpy()

Dn = D.numpy()
cos = (low * Dn).sum(-1) / (np.linalg.norm(low, axis=-1) * np.linalg.norm(Dn, axis=-1))
print(f"rank {R}: dropped rows {len(drop)}, cosine after 4bit mean {cos.mean():.3f} median {np.median(cos):.3f}")

index = np.empty(V, np.int32)
index[keep] = np.arange(len(keep), dtype=np.int32)
index[drop] = -1 - np.arange(len(drop), dtype=np.int32)
deployed = np.empty((V, 640), np.float32)
deployed[keep] = main_deq
deployed[drop] = low
np.save("data/embed_deployed.npy", deployed)
np.savez("data/embed_parts.npz", keep=keep, index=index, a_q=a_q, a_s=a_s, a_z=a_z,
         B=B.astype(np.float32), mu=mu.numpy().astype(np.float32)[0])
size = (main_q.nbytes + main_s.nbytes + main_z.nbytes + a_q.nbytes + a_s.nbytes + a_z.nbytes + B.nbytes
        + index.nbytes) / 1e6
print(f"embedding size {size:.1f} MB")
