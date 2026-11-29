"""4bit量子化の形式（ONNX Runtime の MatMulNBits / GatherBlockQuantized / QMoE）の読み書き。"""
import numpy as np


def unpack4(q):
    """uint8 に2つずつ詰めた4bit値を、下位ニブルを先にして並べ直す。"""
    q = np.asarray(q)
    out = np.empty(q.shape[:-1] + (q.shape[-1] * 2,), np.uint8)
    out[..., 0::2] = q & 0x0F
    out[..., 1::2] = q >> 4
    return out


def pack4(v):
    v = np.asarray(v, np.uint8)
    return (v[..., 0::2] & 0x0F) | ((v[..., 1::2] & 0x0F) << 4)


def deq_matmulnbits(quant, scales, zp, K, block=32):
    """MatMulNBits の重み [N, n_blocks, block/2] を、[N, K] の実数に戻す。"""
    N, nb, _ = quant.shape
    q = unpack4(quant.reshape(N, nb * block // 2)).astype(np.float32).reshape(N, nb, block)
    z = unpack4(zp)[:, :nb].astype(np.float32)[:, :, None]
    w = (q - z) * scales[:, :, None]
    return w.reshape(N, nb * block)[:, :K]


def deq_gbq(quant, scales, zp, block=32):
    """GatherBlockQuantized の表 [V, D/2] を [V, D] の実数に戻す（ゼロ点あり）。"""
    V = quant.shape[0]
    q = unpack4(quant).astype(np.float32)
    D = q.shape[1]
    nb = D // block
    z = unpack4(zp)[:, :nb].astype(np.float32)
    return ((q.reshape(V, nb, block) - z[:, :, None]) * scales[:, :, None]).reshape(V, D)


def quant_gbq(w, block=32):
    """[V, D] を GatherBlockQuantized 用の非対称4bitにする。"""
    V, D = w.shape
    nb = D // block
    x = w.reshape(V, nb, block)
    mn, mx = x.min(-1), x.max(-1)
    scale = (mx - mn) / 15.0
    scale[scale == 0] = 1e-8
    zp = np.clip(np.round(-mn / scale), 0, 15)
    q = np.clip(np.round(x / scale[:, :, None] + zp[:, :, None]), 0, 15).astype(np.uint8)
    zpp = zp.astype(np.uint8)
    if nb % 2:
        zpp = np.concatenate([zpp, np.zeros((V, 1), np.uint8)], 1)
    return pack4(q.reshape(V, D)), scale.astype(np.float32), pack4(zpp)


def deq_qmoe(quant, scales, block=32):
    """QMoE の4bit対称重み [E, N, K/2]（ゼロ点なし、8を引く）を [E, N, K] に戻す。"""
    E, N, _ = quant.shape
    q = unpack4(quant).astype(np.float32) - 8.0
    K = q.shape[-1]
    return (q.reshape(E, N, K // block, block) * scales[:, :, :, None]).reshape(E, N, K)


def quant_qmoe(w, block=32, search=True):
    """[E, N, K] を QMoE 用の対称4bitにする。ブロックごとに誤差が最小になる倍率を少し探す。"""
    E, N, K = w.shape
    x = w.reshape(E, N, K // block, block).astype(np.float32)
    amax = np.abs(x).max(-1)
    amax[amax == 0] = 1e-8
    best_s = amax / 7.0
    if search:
        best_err = None
        for f in (1.0, 0.95, 0.9, 0.85, 0.8):
            s = amax * f / 7.0
            q = np.clip(np.round(x / s[..., None]), -8, 7)
            err = ((q * s[..., None] - x) ** 2).sum(-1)
            if best_err is None:
                best_err, best_s = err, s
            else:
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_s = np.where(better, s, best_s)
    q = (np.clip(np.round(x / best_s[..., None]), -8, 7) + 8).astype(np.uint8)
    return pack4(q.reshape(E, N, K)), best_s.astype(np.float32)


def to_qmoe_fc1(gate_up):
    """transformers の gate_up_proj [E, H, 2I]（前半gate・後半up）を、QMoE の行並び [E, 2I, H]（交互）にする。"""
    E, H, I2 = gate_up.shape
    I = I2 // 2
    w = np.transpose(gate_up, (0, 2, 1))
    out = np.empty_like(w)
    out[:, 0::2] = w[:, :I]
    out[:, 1::2] = w[:, I:]
    return out


def to_qmoe_bias1(b):
    E, I2 = b.shape
    I = I2 // 2
    out = np.empty_like(b)
    out[:, 0::2] = b[:, :I]
    out[:, 1::2] = b[:, I:]
    return out


def from_qmoe_fc1(w):
    """to_qmoe_fc1 の逆。[E, 2I, H] → [E, H, 2I]。"""
    E, I2, H = w.shape
    I = I2 // 2
    cat = np.concatenate([w[:, 0::2], w[:, 1::2]], 1)
    return np.transpose(cat, (0, 2, 1))
