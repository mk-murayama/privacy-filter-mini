"""配布用のONNXを組み立てる。

- エキスパート: 残したK個を、ブロック128の対称4bitで QMoE に書き込む（再学習した重み、または元の重み）
- ルーター: fp32 の MatMul に置き換える（K×640 なので小さい）
- 語彙: よく使う語彙は元の4bit行、残りは低ランク（4bitの係数 × B + 平均）で引く2段構え
- 回転位置の表: 4096トークン分に切り詰める（1回に渡す長さは4096トークンまで）
"""
import argparse

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from safetensors import safe_open

from prune_onnx import Source, build, size_breakdown
from quant_utils import quant_qmoe, to_qmoe_bias1, to_qmoe_fc1


def expert_tensors(healed_path, keep):
    """層ごとに (gate_up[K,640,1280], gate_up_bias, down[K,640,640], down_bias, router_w, router_b) を返す。"""
    out = {}
    if healed_path:
        st = torch.load(healed_path)["trainable"]
        for l in keep:
            p = f"model.layers.{l}.mlp."
            gu = next(st[p + "experts." + n] for n in ("_raw_gu", "raw_gate_up_proj", "gate_up_proj") if p + "experts." + n in st)
            dn = next(st[p + "experts." + n] for n in ("_raw_dn", "raw_down_proj", "down_proj") if p + "experts." + n in st)
            out[l] = [t.float().numpy() for t in (gu, st[p + "experts.gate_up_proj_bias"], dn,
                                                   st[p + "experts.down_proj_bias"], st[p + "router.weight"],
                                                   st[p + "router.bias"])]
    else:
        f = safe_open("hf/model.safetensors", "pt")
        for l, ks in keep.items():
            idx = torch.tensor(sorted(ks))
            p = f"model.layers.{l}.mlp."
            out[l] = [f.get_tensor(p + n).float()[idx].numpy() for n in
                      ("experts.gate_up_proj", "experts.gate_up_proj_bias", "experts.down_proj",
                       "experts.down_proj_bias", "router.weight", "router.bias")]
    return out


def make(keep, healed_path=None, block=128, rope_len=4096, out_path="out/final.onnx"):
    src = Source()
    tensors = expert_tensors(healed_path, keep)
    replace, router = {}, {}
    for l, (gu, gub, dn, dnb, rw, rb) in tensors.items():
        q1, s1 = quant_qmoe(to_qmoe_fc1(gu), block, search=False)
        q2, s2 = quant_qmoe(np.ascontiguousarray(np.transpose(dn, (0, 2, 1))), block, search=False)
        pre = f"model_layers_{l}_moe_experts_"
        replace[pre + "gate_up_proj_weight_quant"] = q1
        replace[pre + "gate_up_proj_weight_scales"] = s1
        replace[pre + "down_proj_weight_quant"] = q2
        replace[pre + "down_proj_weight_scales"] = s2
        replace[f"model.layers.{l}.moe.experts.gate_up_proj.bias"] = to_qmoe_bias1(gub).astype(np.float32)
        replace[f"model.layers.{l}.moe.experts.down_proj.bias"] = dnb.astype(np.float32)
        router[l] = (rw, rb)

    parts = np.load("data/embed_parts.npz")
    keepv = parts["keep"]
    I0 = {t.name: t for t in src.fresh().graph.initializer}
    for suf in ("quant", "scales", "zp"):
        replace[f"model_embed_tokens_weight_{suf}"] = src.read(I0[f"model_embed_tokens_weight_{suf}"])[keepv]
    cos = src.read(I0["cos_cache"])[:rope_len]
    sin = src.read(I0["sin_cache"])[:rope_len]
    replace["cos_cache"], replace["sin_cache"] = cos, sin

    m = build(src, keep_experts=keep, replace=replace, router_fp32=router)
    g = m.graph
    for n in g.node:
        if n.op_type == "QMoE":
            for a in n.attribute:
                if a.name == "block_size":
                    a.i = block

    # 語彙の2段構え
    add = g.initializer.append
    add(numpy_helper.from_array(parts["index"].astype(np.int32), "emb_index"))
    add(numpy_helper.from_array(parts["a_q"], "emb_low_quant"))
    add(numpy_helper.from_array(parts["a_s"], "emb_low_scales"))
    add(numpy_helper.from_array(parts["a_z"], "emb_low_zp"))
    add(numpy_helper.from_array(parts["B"], "emb_low_B"))
    add(numpy_helper.from_array(parts["mu"], "emb_low_mu"))
    add(numpy_helper.from_array(np.array(0, np.int32), "emb_i32_0"))
    add(numpy_helper.from_array(np.array(1, np.int32), "emb_i32_1"))
    add(numpy_helper.from_array(np.array([-1], np.int64), "emb_axes_last"))
    gbq = [n for n in g.node if n.op_type == "GatherBlockQuantized"][0]
    final_out = gbq.output[0]
    gbq.output[0] = "emb_main_out"
    gbq.input[1] = "emb_main_idx"
    attrs = {a.name: helper.get_attribute_value(a) for a in gbq.attribute}
    new = [
        helper.make_node("Gather", ["emb_index", "input_ids"], ["emb_v"], name="/emb/index", axis=0),
        helper.make_node("GreaterOrEqual", ["emb_v", "emb_i32_0"], ["emb_is_main"], name="/emb/is_main"),
        helper.make_node("Max", ["emb_v", "emb_i32_0"], ["emb_main_idx"], name="/emb/main_idx"),
        helper.make_node("Neg", ["emb_v"], ["emb_neg"], name="/emb/neg"),
        helper.make_node("Sub", ["emb_neg", "emb_i32_1"], ["emb_low_raw"], name="/emb/low_raw"),
        helper.make_node("Max", ["emb_low_raw", "emb_i32_0"], ["emb_low_idx"], name="/emb/low_idx"),
        helper.make_node("GatherBlockQuantized", ["emb_low_quant", "emb_low_idx", "emb_low_scales", "emb_low_zp"],
                         ["emb_low_coef"], name="/emb/low_gather", domain="com.microsoft", **attrs),
        helper.make_node("MatMul", ["emb_low_coef", "emb_low_B"], ["emb_low_mm"], name="/emb/low_mm"),
        helper.make_node("Add", ["emb_low_mm", "emb_low_mu"], ["emb_low_out"], name="/emb/low_add"),
        helper.make_node("Unsqueeze", ["emb_is_main", "emb_axes_last"], ["emb_cond"], name="/emb/cond"),
        helper.make_node("Where", ["emb_cond", "emb_main_out", "emb_low_out"], [final_out], name="/emb/select"),
    ]
    pos = list(g.node).index(gbq)
    for i, n in enumerate(new[:6]):
        g.node.insert(pos + i, n)
    pos = list(g.node).index(gbq) + 1
    for i, n in enumerate(new[6:]):
        g.node.insert(pos + i, n)
    onnx.save(m, out_path)
    print(out_path, size_breakdown(m))
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--healed", default="")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--out", default="out/final.onnx")
    a = ap.parse_args()
    if a.healed:
        keep = torch.load(a.healed)["keep"]
    else:
        mix = torch.load("data/router_mix.pt")
        keep = {l: sorted(torch.topk(mix[l], a.k).indices.tolist()) for l in range(8)}
    make(keep, a.healed or None, a.block, out_path=a.out)
