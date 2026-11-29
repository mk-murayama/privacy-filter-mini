"""再学習したモデルを PyTorch で動かした結果と、ONNX に書き出した結果を比べて、ずれの原因を探す。"""
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoConfig, AutoModelForTokenClassification
from safetensors import safe_open

from prune_onnx import Source
from quant_utils import deq_matmulnbits

torch.set_num_threads(2)
import sys
CK = sys.argv[1] if len(sys.argv) > 1 else "out/healed_k12.pt"
ONNX = sys.argv[2] if len(sys.argv) > 2 else "out/final.onnx"
ck = torch.load(CK)
keep, K = ck["keep"], ck["k"]
T = torch.load("data/teacher.pt", weights_only=False)["sets"]
S = T["synth_ja_train"]
ids_list = S["ids"][:6]

cfg = AutoConfig.from_pretrained("hf")
cfg.num_local_experts = K
model = AutoModelForTokenClassification.from_config(cfg, dtype=torch.float32)
model.config._attn_implementation = "eager"
f = safe_open("hf/model.safetensors", "pt")
src = Source()
I = {t.name: t for t in src.fresh().graph.initializer}


def st(k):
    return f.get_tensor(k).float()


def onnx_w(prefix, Kdim):
    return torch.from_numpy(deq_matmulnbits(src.read(I[prefix + "_quant"]), src.read(I[prefix + "_scales"]),
                                            src.read(I[prefix + "_zp"]), Kdim))


def fq(w, block=128):
    E, A, B = w.shape
    x = w.reshape(E, A // block, block, B)
    sc = x.abs().amax(2, keepdim=True).clamp_min(1e-8) / 7.0
    return (torch.clamp(torch.round(x / sc), -8, 7) * sc).reshape(E, A, B)


sd = {"model.embed_tokens.weight": torch.from_numpy(np.load("data/embed_deployed.npy", mmap_mode="r")[:].copy())}
for l in range(8):
    pre = f"model.layers.{l}."
    for n, kd in (("q", 640), ("k", 640), ("v", 640), ("o", 896)):
        # ONNX では q と k に head_dim**-0.25 が掛け込まれている。PyTorch 側は掛け算を自前でするので割り戻す
        qk = (64 ** -0.25) if n in ("q", "k") else 1.0
        sd[pre + f"self_attn.{n}_proj.weight"] = onnx_w(f"model_layers_{l}_attn_{n}_proj_MatMul_weight", kd) / qk
        sd[pre + f"self_attn.{n}_proj.bias"] = torch.from_numpy(src.read(I[f"model.layers.{l}.attn.{n}_proj.Add.bias"]).copy()) / qk
    sd[pre + "self_attn.sinks"] = st(pre + "self_attn.sinks")
    sd[pre + "input_layernorm.weight"] = st(pre + "input_layernorm.weight")
    sd[pre + "post_attention_layernorm.weight"] = st(pre + "post_attention_layernorm.weight")
    tr = ck["trainable"]
    p = pre + "mlp."
    sd[p + "router.weight"] = tr[p + "router.weight"]
    sd[p + "router.bias"] = tr[p + "router.bias"]
    sd[p + "experts.gate_up_proj"] = fq(tr[p + "experts._raw_gu"])
    sd[p + "experts.down_proj"] = fq(tr[p + "experts._raw_dn"])
    sd[p + "experts.gate_up_proj_bias"] = tr[p + "experts.gate_up_proj_bias"]
    sd[p + "experts.down_proj_bias"] = tr[p + "experts.down_proj_bias"]
sd["model.norm.weight"] = st("model.norm.weight")
sd["score.weight"] = onnx_w("model_score_MatMul_weight", 640)
sd["score.bias"] = st("score.bias")
print(model.load_state_dict(sd, strict=False))
model.eval()

so = ort.SessionOptions()
so.intra_op_num_threads = 2
sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
for i, ids in enumerate(ids_list):
    x = torch.tensor([ids])
    with torch.no_grad():
        pt = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0].numpy()
    ox = sess.run(None, {"input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, len(ids)), np.int64)})[0][0]
    tp = S["probs"][i].float().numpy()
    print(i, len(ids), "pt-vs-onnx maxdiff %.3f" % np.abs(pt - ox).max(),
          "agree(pt,teacher) %.3f" % (pt.argmax(-1) == tp.argmax(-1)).mean(),
          "agree(onnx,teacher) %.3f" % (ox.argmax(-1) == tp.argmax(-1)).mean())
