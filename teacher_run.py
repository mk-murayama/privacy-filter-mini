"""元のモデル（bf16）を教師として動かし、判定とエキスパートの使われ方を記録する。"""
import sys
import time

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from common import batches_by_length, encode, load_texts, pad

torch.set_num_threads(2)
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None

tok = AutoTokenizer.from_pretrained("hf")
model = AutoModelForTokenClassification.from_pretrained("hf", dtype=torch.bfloat16)
model.eval()
cfg = model.config
L, E = cfg.num_hidden_layers, cfg.num_local_experts

state = {"cnt": None, "w": None, "mask": None}


def make_hook(layer):
    def hook(mod, inp, out):
        _, scores, idx = out
        m = state["mask"]
        idx, scores = idx[m], scores[m] * idx.shape[-1]
        state["cnt"][layer].index_add_(0, idx.reshape(-1), torch.ones(idx.numel()))
        state["w"][layer].index_add_(0, idx.reshape(-1), scores.reshape(-1).float())
    return hook


for i, layer in enumerate(model.model.layers):
    layer.mlp.router.register_forward_hook(make_hook(i))

sets = load_texts()
result = {"router": {}, "sets": {}}
t0 = time.time()
ntok = 0
for name, items in sets.items():
    if LIMIT:
        items = items[:LIMIT]
    texts = [x["text"] for x in items]
    ids, offs = encode(tok, texts)
    probs = [None] * len(ids)
    state["cnt"], state["w"] = torch.zeros(L, E), torch.zeros(L, E)
    for b in batches_by_length(ids):
        x, mask = pad(ids, b, cfg.pad_token_id)
        state["mask"] = mask.reshape(-1).bool()
        with torch.no_grad():
            logits = model(input_ids=x, attention_mask=mask).logits.float()
        p = torch.softmax(logits, -1)
        for r, i in enumerate(b):
            probs[i] = p[r, : len(ids[i])].half()
        ntok += int(mask.sum())
    result["router"][name] = {"cnt": state["cnt"], "w": state["w"]}
    result["sets"][name] = {"ids": ids, "offsets": offs, "probs": probs, "items": items}
    print(f"{name}: {len(items)} texts, elapsed {time.time() - t0:.0f}s, {ntok / (time.time() - t0):.0f} tok/s", flush=True)

torch.save(result, "data/teacher.pt" if not LIMIT else "data/teacher_small.pt")
print("saved", ntok, "tokens")
