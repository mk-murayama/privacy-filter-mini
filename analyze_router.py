"""エキスパートの使われ方を集計する。層ごとに、上位K個で振り分けの重みの何割を占めるかを出す。"""
import torch

d = torch.load("data/teacher.pt", weights_only=False)
R = d["router"]
calib = ["synth_ja_train", "synth_en_train", "wiki_ja_train", "wiki_en_train"]
L, E = R[calib[0]]["w"].shape


def norm(w):
    return w / w.sum(-1, keepdim=True)


# 出どころごとに比重をそろえてから足す（日本語の業務文を重めに）
weights = {"synth_ja_train": 0.4, "synth_en_train": 0.2, "wiki_ja_train": 0.25, "wiki_en_train": 0.15}
mix = sum(weights[k] * norm(R[k]["w"]) for k in calib)
torch.save(mix, "data/router_mix.pt")

print("layer | mass covered by top-K experts (mixed calib)")
for l in range(L):
    s = torch.sort(mix[l], descending=True).values.cumsum(0)
    print(f"  L{l}: " + "  ".join(f"K{k}:{s[k - 1]:.2f}" for k in (4, 8, 12, 16, 24, 32, 48, 64)))

print("\nper source, top-16 coverage per layer")
for k in calib:
    w = norm(R[k]["w"])
    cov = [float(torch.sort(w[l], descending=True).values[:16].sum()) for l in range(L)]
    print(f"  {k:15s} " + " ".join(f"{c:.2f}" for c in cov))

print("\noverlap of top-16 experts: ja-synth vs en-synth, ja-synth vs ja-wiki")
for l in range(L):
    a = set(torch.topk(R["synth_ja_train"]["w"][l], 16).indices.tolist())
    b = set(torch.topk(R["synth_en_train"]["w"][l], 16).indices.tolist())
    c = set(torch.topk(R["wiki_ja_train"]["w"][l], 16).indices.tolist())
    print(f"  L{l}: ja/en {len(a & b):2d}/16   synth/wiki {len(a & c):2d}/16")
