"""公式の4bit ONNXから、エキスパートと語彙を直接切り出して小さなONNXを作る。

- 各層の QMoE の重み・スケール・バイアスを、残すエキスパートだけに切り出す
- ルーター（MatMulNBits と bias）も同じ行だけに切り出し、出力の幅を合わせる
- 埋め込み（GatherBlockQuantized）は残す語彙の行だけに切り出し、
  元のトークン番号→新しい行番号の対応表を Gather で挟む（トークナイザーはそのまま使える）

メモリを節約するため、重みは外部データファイルから必要な分だけ読む。
"""
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

SRC_DIR = "hf/onnx"
SRC = "model_q4.onnx"

NP_DTYPE = {TensorProto.FLOAT: np.float32, TensorProto.UINT8: np.uint8, TensorProto.INT64: np.int64,
            TensorProto.FLOAT16: np.float16, TensorProto.INT32: np.int32}


class Source:
    def __init__(self, src_dir=SRC_DIR, src=SRC):
        self.dir = src_dir
        self.graph_path = os.path.join(src_dir, src)
        self.mm = {}

    def fresh(self):
        return onnx.load(self.graph_path, load_external_data=False)

    def read(self, t):
        if t.data_location != TensorProto.EXTERNAL:
            return numpy_helper.to_array(t)
        info = {e.key: e.value for e in t.external_data}
        path = os.path.join(self.dir, info["location"])
        if path not in self.mm:
            self.mm[path] = np.memmap(path, dtype=np.uint8, mode="r")
        off, ln = int(info.get("offset", 0)), int(info["length"])
        buf = np.asarray(self.mm[path][off:off + ln])
        return buf.view(NP_DTYPE[t.data_type]).reshape(tuple(t.dims))


def set_inline(t, arr):
    arr = np.ascontiguousarray(arr)
    new = numpy_helper.from_array(arr, t.name)
    t.CopyFrom(new)


def build(src, keep_experts=None, keep_vocab=None, remap=None, replace=None, router_fp32=None):
    """keep_experts: {layer: [expert ids]}。keep_vocab: 残すトークン番号。
    remap: 長さ200064の配列（元の番号→新しい行番号）。
    replace: {初期値の名前: 配列}（切り出し後の形で差し替える）。
    router_fp32: {layer: (weight[K,640], bias[K])} を渡すと、その層のルーターを fp32 の MatMul に置き換える。"""
    m = src.fresh()
    g = m.graph
    nodes = {n.name: n for n in g.node}
    inits = {t.name: t for t in g.initializer}
    sliced = {}

    keep_experts = keep_experts or {}
    for layer, keep in keep_experts.items():
        keep = np.asarray(sorted(keep))
        K = len(keep)
        p = f"model_layers_{layer}_moe_router_MatMul_weight"
        for suf in ("_quant", "_scales", "_zp"):
            sliced[p + suf] = keep
        rn = nodes[f"/model/layers.{layer}/moe/router/MatMul_Quant"]
        for a in rn.attribute:
            if a.name == "N":
                a.i = K
        sliced[f"model.layers.{layer}.moe.router.Add.bias"] = keep
        resh = nodes[f"/model/layers.{layer}/moe/router/Reshape"]
        cname = f"/model/constants/INT64/[-1, {K}]"
        if cname not in inits:
            g.initializer.append(numpy_helper.from_array(np.array([-1, K], np.int64), cname))
            inits[cname] = g.initializer[-1]
        resh.input[1] = cname
        for w in ("gate_up_proj", "down_proj"):
            for suf in ("_weight_quant", "_weight_scales"):
                sliced[f"model_layers_{layer}_moe_experts_{w}{suf}"] = keep
            sliced[f"model.layers.{layer}.moe.experts.{w}.bias"] = keep

    if keep_vocab is not None:
        for suf in ("quant", "scales", "zp"):
            sliced[f"model_embed_tokens_weight_{suf}"] = np.asarray(keep_vocab)
        g.initializer.append(numpy_helper.from_array(remap.astype(np.int32), "vocab_remap"))
        g.node.insert(0, helper.make_node("Gather", ["vocab_remap", "input_ids"], ["input_ids_remapped"],
                                          name="/model/embed_tokens/vocab_remap", axis=0))
        for n in g.node:
            if n.op_type == "GatherBlockQuantized":
                n.input[1] = "input_ids_remapped"

    if router_fp32:
        for layer, (w, b) in router_fp32.items():
            rn = nodes[f"/model/layers.{layer}/moe/router/MatMul_Quant"]
            wname = f"router_{layer}_fp32_weight"
            g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(w.T.astype(np.float32)), wname))
            rn.op_type, rn.domain = "MatMul", ""
            del rn.attribute[:]
            x = rn.input[0]
            del rn.input[:]
            rn.input.extend([x, wname])
            bname = f"model.layers.{layer}.moe.router.Add.bias"
            replace = dict(replace or {})
            replace[bname] = b.astype(np.float32)

    used = set(i for n in g.node for i in n.input)
    new_inits = []
    for t in list(g.initializer):
        if t.name not in used:
            continue
        if replace and t.name in replace:
            set_inline(t, replace[t.name])
        elif t.name in sliced:
            set_inline(t, src.read(t)[sliced[t.name]])
        elif t.data_location == TensorProto.EXTERNAL:
            set_inline(t, src.read(t))
        new_inits.append(t)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    del g.value_info[:]
    return m


def size_breakdown(m):
    tot = {}
    for t in m.graph.initializer:
        n = t.name
        k = ("embed" if ("embed" in n or n == "vocab_remap") else "experts" if "experts" in n
             else "router" if "router" in n else "attn/other")
        tot[k] = tot.get(k, 0) + len(t.raw_data)
    tot["total"] = sum(tot.values())
    return {k: round(v / 1e6, 1) for k, v in tot.items()}
