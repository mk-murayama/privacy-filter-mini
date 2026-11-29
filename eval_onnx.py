"""ONNXモデルを評価用の文章で動かし、元のモデル（bf16）の判定とどれだけ一致するかを測る。"""
import json
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

from common import batches_by_length, labels_to_spans, overlap_recall, span_prf

EVAL_SETS = ["synth_ja_eval", "synth_en_eval", "wiki_ja_eval", "wiki_en_eval"]
ID2LABEL = {int(k): v for k, v in json.load(open("hf/config.json"))["id2label"].items()}
_T = None


def teacher():
    global _T
    if _T is None:
        _T = torch.load("data/teacher.pt", weights_only=False)["sets"]
    return _T


def run_onnx(path, ids_list, threads=2, max_tokens=4096):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    out = [None] * len(ids_list)
    for b in batches_by_length(ids_list, max_tokens=max_tokens):
        L = max(len(ids_list[i]) for i in b)
        x = np.full((len(b), L), 199999, np.int64)
        m = np.zeros((len(b), L), np.int64)
        for r, i in enumerate(b):
            x[r, :len(ids_list[i])] = ids_list[i]
            m[r, :len(ids_list[i])] = 1
        lg = s.run(None, {"input_ids": x, "attention_mask": m})[0]
        for r, i in enumerate(b):
            out[i] = lg[r, :len(ids_list[i])]
    return out


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def evaluate(path, sets=EVAL_SETS, verbose=True):
    T = teacher()
    res = {}
    t0 = time.time()
    ntok = 0
    for name in sets:
        S = T[name]
        logits = run_onnx(path, S["ids"])
        agree = ent_tot = ent_agree = 0
        kl = 0.0
        n = 0
        p_spans, t_spans, gold = [], [], []
        for i, lg in enumerate(logits):
            tp = S["probs"][i].float().numpy()
            sp = softmax(lg.astype(np.float64))
            ta, sa = tp.argmax(-1), sp.argmax(-1)
            agree += int((ta == sa).sum())
            ent = ta != 0
            ent_tot += int(ent.sum())
            ent_agree += int((ta[ent] == sa[ent]).sum())
            kl += float((tp * (np.log(tp + 1e-9) - np.log(sp + 1e-9))).sum())
            n += len(ta)
            text = S["items"][i]["text"]
            p_spans.append(labels_to_spans(sa, S["offsets"][i], ID2LABEL, text))
            t_spans.append(labels_to_spans(ta, S["offsets"][i], ID2LABEL, text))
            if S["items"][i].get("spans") is not None:
                gold.append([tuple(x) for x in S["items"][i]["spans"]])
        ntok += n
        r = {"agree": agree / n, "agree_ent": ent_agree / max(ent_tot, 1), "kl": kl / n,
             "span_f1_vs_teacher": span_prf(p_spans, t_spans)["f1"]}
        if gold:
            r["gold_f1_student"] = span_prf(p_spans, gold)["f1"]
            r["gold_f1_teacher"] = span_prf(t_spans, gold)["f1"]
            r["gold_hit_student"] = overlap_recall(p_spans, gold)
            r["gold_hit_teacher"] = overlap_recall(t_spans, gold)
        res[name] = r
    if verbose:
        print(f"[{path}] {ntok / (time.time() - t0):.0f} tok/s")
        for k, r in res.items():
            print(f"  {k:14s} " + " ".join(f"{a}={b:.3f}" for a, b in r.items()))
    return res


if __name__ == "__main__":
    for p in sys.argv[1:]:
        evaluate(p)
