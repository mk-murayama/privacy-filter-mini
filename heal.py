"""エキスパートを減らしたモデルを、元のモデル（bf16）のラベル確率に合わせて再学習する。

- 埋め込み・注意層・出力層は、デプロイ時と同じ4bitの値に固定する（学習と実行のずれをなくす）
- 学習するのは、残したエキスパートとルーターだけ
- エキスパートは4bit化を模擬しながら学習する（ブロック128の対称4bit）
"""
import argparse
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForTokenClassification

from prune_onnx import Source
from quant_utils import deq_matmulnbits

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, default=12)
p.add_argument("--epochs", type=float, default=2.0)
p.add_argument("--lr", type=float, default=1.5e-4)
p.add_argument("--max_tokens", type=int, default=2048)
p.add_argument("--block", type=int, default=128)
p.add_argument("--qat", type=int, default=1)
p.add_argument("--out", default="out/healed_k12.pt")
p.add_argument("--max_minutes", type=float, default=1e9)
p.add_argument("--resume", default="")
p.add_argument("--bench", type=int, default=0)
p.add_argument("--ckpt", type=int, default=1)
p.add_argument("--wiki_frac", type=float, default=1.0)
p.add_argument("--synth_frac", type=float, default=1.0)
p.add_argument("--warm", type=int, default=20)
args = p.parse_args()
torch.manual_seed(0)
random.seed(0)
torch.set_num_threads(2)

K = args.k
cfg = AutoConfig.from_pretrained("hf")
cfg.num_local_experts = K

f = safe_open("hf/model.safetensors", "pt")
src = Source()
I = {t.name: t for t in src.fresh().graph.initializer}
mix = torch.load("data/router_mix.pt")
keep = {l: sorted(torch.topk(mix[l], K).indices.tolist()) for l in range(cfg.num_hidden_layers)}


def st(k):
    return f.get_tensor(k).float()


def onnx_w(prefix, Kdim):
    return torch.from_numpy(deq_matmulnbits(src.read(I[prefix + "_quant"]), src.read(I[prefix + "_scales"]),
                                            src.read(I[prefix + "_zp"]), Kdim))


# 学習データに出るトークンだけの小さな埋め込み表を作る（メモリ節約。値はデプロイ時と同じ）
T = torch.load("data/teacher.pt", weights_only=False)["sets"]
TRAIN_SETS = ("synth_ja_train", "synth_en_train", "wiki_ja_train", "wiki_en_train")
used_ids = sorted(set(i for name in TRAIN_SETS for ids in T[name]["ids"] for i in ids) | {199999})
compact = {tid: j for j, tid in enumerate(used_ids)}
full = np.load("data/embed_deployed.npy", mmap_mode="r")
emb_small = torch.from_numpy(np.ascontiguousarray(full[np.array(used_ids)]))
del full
cfg.vocab_size = len(used_ids)
cfg.pad_token_id = compact[199999]
model = AutoModelForTokenClassification.from_config(cfg, dtype=torch.float32)
model.config._attn_implementation = "eager"
sd = {"model.embed_tokens.weight": emb_small}
for l in range(cfg.num_hidden_layers):
    pre = f"model.layers.{l}."
    for n, kd in (("q", 640), ("k", 640), ("v", 640), ("o", 896)):
        # ONNX では q と k に head_dim**-0.25 が掛け込まれている。PyTorch 側は掛け算を自前でするので割り戻す
        qk = (64 ** -0.25) if n in ("q", "k") else 1.0
        sd[pre + f"self_attn.{n}_proj.weight"] = onnx_w(f"model_layers_{l}_attn_{n}_proj_MatMul_weight", kd) / qk
        sd[pre + f"self_attn.{n}_proj.bias"] = torch.from_numpy(src.read(I[f"model.layers.{l}.attn.{n}_proj.Add.bias"]).copy()) / qk
    sd[pre + "self_attn.sinks"] = st(pre + "self_attn.sinks")
    sd[pre + "input_layernorm.weight"] = st(pre + "input_layernorm.weight")
    sd[pre + "post_attention_layernorm.weight"] = st(pre + "post_attention_layernorm.weight")
    idx = torch.tensor(keep[l])
    sd[pre + "mlp.router.weight"] = st(pre + "mlp.router.weight")[idx]
    sd[pre + "mlp.router.bias"] = st(pre + "mlp.router.bias")[idx]
    for n in ("gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias"):
        sd[pre + f"mlp.experts.{n}"] = st(pre + f"mlp.experts.{n}")[idx]
sd["model.norm.weight"] = st("model.norm.weight")
sd["score.weight"] = onnx_w("model_score_MatMul_weight", 640)
sd["score.bias"] = st("score.bias")
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not unexpected, unexpected
assert not [m for m in missing if "rotary" not in m], missing
del sd, emb_small
import gc

gc.collect()
if args.ckpt:
    model.gradient_checkpointing_enable()
if args.resume:
    rs = {k.replace("._raw_gu", ".gate_up_proj").replace("._raw_dn", ".down_proj"): v
          for k, v in torch.load(args.resume)["trainable"].items()}
    mi, un = model.load_state_dict(rs, strict=False)
    assert not un, un
    print("resumed", len(rs), "tensors")

train_names = []
for n, prm in model.named_parameters():
    trainable = (".mlp.experts." in n) or (".mlp.router." in n)
    prm.requires_grad_(trainable)
    if trainable:
        train_names.append(n)


def fake_quant(w, block):
    """dim=1（入力側）にそってブロック化した対称4bitを模擬する（STE）。"""
    E, A, Bd = w.shape
    x = w.reshape(E, A // block, block, Bd)
    s = x.abs().amax(2, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(x / s), -8, 7) * s
    return w + (q.reshape(E, A, Bd) - w).detach()


experts = [layer.mlp.experts for layer in model.model.layers]
if args.qat:
    for ex in experts:
        ex._raw_gu = ex.gate_up_proj
        ex._raw_dn = ex.down_proj
        del ex._parameters["gate_up_proj"]
        del ex._parameters["down_proj"]
        ex.register_parameter("raw_gate_up_proj", ex._raw_gu)
        ex.register_parameter("raw_down_proj", ex._raw_dn)
    train_names = [n for n, prm in model.named_parameters() if prm.requires_grad]


def set_quant_views():
    if args.qat:
        for ex in experts:
            ex.gate_up_proj = fake_quant(ex.raw_gate_up_proj, args.block)
            ex.down_proj = fake_quant(ex.raw_down_proj, args.block)


params = [prm for prm in model.parameters() if prm.requires_grad]
print("trainable params", sum(x.numel() for x in params) / 1e6, "M")
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.98))

CHUNK = 256
examples = []
for name in TRAIN_SETS:
    pairs = list(zip(T[name]["ids"], T[name]["probs"]))
    if name.startswith("wiki"):
        pairs = pairs[:int(len(pairs) * args.wiki_frac)]
    else:
        pairs = pairs[:int(len(pairs) * args.synth_frac)]
    for ids, pr in pairs:
        cids = [compact[i] for i in ids]
        for s in range(0, len(cids), CHUNK):
            examples.append((cids[s:s + CHUNK], pr[s:s + CHUNK]))
del T
print("train examples", len(examples), "tokens", sum(len(e[0]) for e in examples))
PAD = compact[199999]


def make_batches():
    order = list(range(len(examples)))
    random.shuffle(order)
    chunks = [order[i:i + 256] for i in range(0, len(order), 256)]
    out = []
    for ch in chunks:
        ch.sort(key=lambda i: len(examples[i][0]))
        b, mx = [], 0
        for i in ch:
            L = len(examples[i][0])
            if b and max(mx, L) * (len(b) + 1) > args.max_tokens:
                out.append(b)
                b, mx = [], 0
            b.append(i)
            mx = max(mx, L)
        if b:
            out.append(b)
    random.shuffle(out)
    return out


steps_per_epoch = len(make_batches())
total_steps = int(steps_per_epoch * args.epochs)
warm = args.warm
print("steps", total_steps)


def lr_at(s):
    if s < warm:
        return args.lr * (s + 1) / warm
    pr = (s - warm) / max(1, total_steps - warm)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * pr)))


model.train()
step, t0, seen = 0, time.time(), 0
log_loss = 0.0
done = False
while not done:
    for b in make_batches():
        L = max(len(examples[i][0]) for i in b)
        x = torch.full((len(b), L), PAD, dtype=torch.long)
        m = torch.zeros((len(b), L), dtype=torch.long)
        tp = torch.zeros((len(b), L, 33))
        for r, i in enumerate(b):
            ids, pr = examples[i]
            x[r, :len(ids)] = torch.tensor(ids)
            m[r, :len(ids)] = 1
            tp[r, :len(ids)] = pr.float()
        set_quant_views()
        logits = model(input_ids=x, attention_mask=m).logits
        logq = F.log_softmax(logits.float(), -1)
        kl = (tp * (torch.log(tp + 1e-9) - logq)).sum(-1)
        w = m.float() * (1.0 + 1.0 * (tp.argmax(-1) != 0).float())
        loss = (kl * w).sum() / w.sum()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        seen += int(m.sum())
        log_loss += loss.item()
        if step % 20 == 0 or args.bench:
            el = time.time() - t0
            print(f"step {step}/{total_steps} loss {log_loss / (1 if args.bench else 20):.4f} "
                  f"lr {lr_at(step):.2e} {seen / el:.0f} tok/s elapsed {el / 60:.1f} min", flush=True)
            log_loss = 0.0
        if args.bench and step >= args.bench:
            done = True
            break
        if step >= total_steps or (time.time() - t0) / 60 > args.max_minutes:
            done = True
            break

state = {n: prm.detach().clone() for n, prm in model.named_parameters() if prm.requires_grad}
torch.save({"trainable": state, "keep": keep, "k": K, "block": args.block, "qat": args.qat, "step": step}, args.out)
print("saved", args.out, "step", step)
import resource
print("max rss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
