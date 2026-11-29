"""共通の読み込み・前処理・評価の関数。"""
import json
import random

import numpy as np
import torch

ID2LABEL = None


def load_texts(seed=0):
    """評価と調整に使う文章を、出どころ別に返す。"""
    synth = json.load(open("data/synth.json"))
    wiki_ja = json.load(open("data/wiki_ja.json"))
    wiki_en = json.load(open("data/wiki_en.json"))
    sets = {
        "synth_ja_train": [x for x in synth if x["split"] == "train" and x["lang"] == "ja"],
        "synth_en_train": [x for x in synth if x["split"] == "train" and x["lang"] == "en"],
        "synth_ja_eval": [x for x in synth if x["split"] == "eval" and x["lang"] == "ja"],
        "synth_en_eval": [x for x in synth if x["split"] == "eval" and x["lang"] == "en"],
        "wiki_ja_train": [{"text": t, "spans": None, "lang": "ja"} for t in wiki_ja[:1200]],
        "wiki_ja_eval": [{"text": t, "spans": None, "lang": "ja"} for t in wiki_ja[2400:2700]],
        "wiki_en_train": [{"text": t, "spans": None, "lang": "en"} for t in wiki_en[:600]],
        "wiki_en_eval": [{"text": t, "spans": None, "lang": "en"} for t in wiki_en[1200:1400]],
    }
    return sets


def encode(tok, texts, max_len=512):
    enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_len)
    return enc["input_ids"], enc["offset_mapping"]


def batches_by_length(ids_list, max_tokens=6000):
    order = sorted(range(len(ids_list)), key=lambda i: len(ids_list[i]))
    batch, cur_max = [], 0
    for i in order:
        L = len(ids_list[i])
        if batch and max(cur_max, L) * (len(batch) + 1) > max_tokens:
            yield batch
            batch, cur_max = [], 0
        batch.append(i)
        cur_max = max(cur_max, L)
    if batch:
        yield batch


def pad(ids_list, idx, pad_id):
    L = max(len(ids_list[i]) for i in idx)
    ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(idx), L), dtype=torch.long)
    for r, i in enumerate(idx):
        n = len(ids_list[i])
        ids[r, :n] = torch.tensor(ids_list[i])
        mask[r, :n] = 1
    return ids, mask


def labels_to_spans(labels, offsets, id2label, text=None):
    """トークンごとのラベル番号から、(開始, 終了, 種類) の文字区間を作る。

    BIOESの境界は使わず、同じ種類が続くトークンを1つの区間にまとめる（型の一致で比べるため）。
    B/S が来たら新しい区間を始める。
    """
    spans = []
    cur = None
    for t, lab in enumerate(labels):
        name = id2label[int(lab)]
        if name == "O":
            if cur:
                spans.append(tuple(cur))
                cur = None
            continue
        tag, cat = name.split("-", 1)
        s, e = offsets[t]
        if cur and cur[2] == cat and tag in ("I", "E"):
            cur[1] = e
        else:
            if cur:
                spans.append(tuple(cur))
            cur = [s, e, cat]
        if tag in ("E", "S"):
            spans.append(tuple(cur))
            cur = None
    if cur:
        spans.append(tuple(cur))
    if text is not None:
        cleaned = []
        for s, e, c in spans:
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if e > s:
                cleaned.append((s, e, c))
        spans = cleaned
    return spans


def span_prf(pred, gold):
    """区間の一致率（完全一致）を数える。pred, gold は [(s,e,c), ...] のリストのリスト。"""
    tp = fp = fn = 0
    for p, g in zip(pred, gold):
        ps, gs = set(map(tuple, p)), set(map(tuple, g))
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"p": prec, "r": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def overlap_recall(pred, gold):
    """正解の区間のうち、同じ種類で少しでも重なる予測があった割合（見落としの少なさ）。"""
    hit = tot = 0
    for p, g in zip(pred, gold):
        for gs, ge, gc in g:
            tot += 1
            if any(pc == gc and ps < ge and pe > gs for ps, pe, pc in p):
                hit += 1
    return hit / tot if tot else 1.0
