"""Shapley decomposition of pair micro-F1 over input blocks (game-theoretic feature-group attribution in the sense of
Štrumbelj & Kononenko, Knowl Inf Syst 2014, with coalition values obtained by retraining rather than by marginalising).

Part A, frozen MiniLM + flat MLP (dedup protocol, Table 3 model): players = content, name, framework, counts. Every one of the
16 coalitions is trained (3 head seeds), thresholds tuned on validation, scored on the three test sets. The empty coalition is the
trivial floor (no model can be trained on no input), so Shapley values add up to (full model - floor).
Part B, 14-encoder fine-tuned ensemble (saved dump): players = name block, peer block; exact two-player Shapley from the four
test-time masks (head seeds averaged; thresholds re-tuned per mask on validation, as in the paper).
Output: aegis/results/block_shapley.json.   Run: python -m aegis.scripts.block_shapley
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from aegis.scripts.compare_test_files import convo_hash
from aegis.src.baselines.flat_mlp import decode, train_one, tune
from aegis.src.eval.block_ablation import counts, floor_counts, micro
from aegis.src.features import FRAMEWORKS, EmbStore, agent_vocab, build
from aegis.src.loaders import load_paper_splits, load_split

ROOT = Path(__file__).resolve().parents[2]
SETS = {"repo_test": "test_repo", "hf_test": "test", "who_when": "who_when"}
E = 384
PLAYERS = ("content", "name", "framework", "counts")


def columns(vocab_len):
    f0 = E
    n0 = f0 + len(FRAMEWORKS)
    c0 = n0 + vocab_len + 1
    return {"content": slice(0, E), "framework": slice(f0, n0), "name": slice(n0, c0), "counts": slice(c0, c0 + 4)}


def shapley(v, players):
    phi = {}
    n = len(players)
    for p in players:
        tot = 0.0
        others = [q for q in players if q != p]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
                tot += w * (v[frozenset(S) | {p}] - v[frozenset(S)])
        phi[p] = tot
    return phi


def part_a(n_seeds=3):
    store = EmbStore()
    paper = load_paper_splits()
    sets = {k: load_split(v) for k, v in SETS.items()}
    banned = {convo_hash(t) for k in ("hf_test", "repo_test") for t in sets[k]}
    sp = {**paper, **{k: [t for t in paper[k] if convo_hash(t) not in banned] for k in ("train", "val")}}
    vocab = agent_vocab(sp["train"])
    cols = columns(len(vocab))
    Xtr0, Ytr, _ = build(sp["train"], store, vocab)
    Xva0, Yva, mva = build(sp["val"], store, vocab)
    feats = {k: build(ts, store, vocab) for k, ts in sets.items()}
    pair = lambda c: 100 * micro(c.sum(1)).mean(0)[0]
    v = {k: {} for k in sets}
    for k, ts in sets.items():
        v[k][frozenset()] = pair(floor_counts(ts)[None])
    part = ROOT / "aegis/results/block_shapley_partial.json"
    done = json.loads(part.read_text()) if part.exists() else {}
    for r in range(1, 5):
        for S in itertools.combinations(PLAYERS, r):
            key = "+".join(S)
            if key in done:
                for k in sets:
                    v[k][frozenset(S)] = done[key][k]
                continue
            keep = np.zeros(Xtr0.shape[1], bool)
            for p in S:
                keep[cols[p]] = True
            mask = lambda X: np.where(keep, X, 0.0).astype(np.float32)
            per = {k: [] for k in sets}
            for s in range(n_seeds):
                model, probs, _, _ = train_one(mask(Xtr0), Ytr, mask(Xva0), Yva, s)
                _, ta, tm, _ = tune(probs, mva, sp["val"])
                for k, ts in sets.items():
                    with torch.no_grad():
                        p = torch.sigmoid(model(torch.tensor((mask(feats[k][0]) - model.mu) / model.sd, dtype=torch.float32))).numpy()
                    per[k].append(counts([t.labels for t in ts], decode(p, feats[k][2], len(ts), ta, tm)))
            for k in sets:
                v[k][frozenset(S)] = pair(np.stack(per[k]))
            done[key] = {k: float(v[k][frozenset(S)]) for k in sets}
            part.write_text(json.dumps(done, indent=1))
            print(S, {k: round(v[k][frozenset(S)], 2) for k in sets}, flush=True)
    out = {}
    for k in sets:
        phi = shapley(v[k], PLAYERS)
        out[k] = {"floor": round(v[k][frozenset()], 2), "full": round(v[k][frozenset(PLAYERS)], 2),
                  "phi": {p: round(x, 2) for p, x in phi.items()},
                  "coalitions": {"+".join(sorted(S)) or "none": round(x, 2) for S, x in v[k].items()}}
    return out


def part_b():
    from aegis.src.eval.improve_cpu import decode2, tune2
    d = np.load(ROOT / "aegis/results/rr/dump_s4_dedup.npz", allow_pickle=True)
    paper = load_paper_splits()
    banned = {convo_hash(t) for f in ("test_repo", "test") for t in load_split(f)}
    val = [t for t in paper["val"] if convo_hash(t) not in banned]
    meta = lambda k: list(zip(d[f"ti|{k}"].tolist(), d[f"ag|{k}"].tolist()))
    tests = {"repo_test": load_split("test_repo"), "who_when": load_split("who_when")}
    key = {("name", "peer"): "names+peer", ("name",): "names", ("peer",): "peer", (): "neither"}
    out = {}
    for k, ts in tests.items():
        v = {}
        for S, m in key.items():
            cs = []
            for s in range(3):
                _, ta, tm = tune2("prod", d[f"p|{s}|{m}|val"], meta("val"), val)
                cs.append(counts([t.labels for t in ts], decode2(d[f"p|{s}|{m}|{k}"], meta(k), len(ts), "prod", ta, tm)))
            v[frozenset(S)] = 100 * micro(np.stack(cs).sum(1)).mean(0)[0]
        phi = shapley(v, ("name", "peer"))
        out[k] = {"v": {"+".join(sorted(S)) or "none": round(x, 2) for S, x in v.items()}, "phi": {p: round(x, 2) for p, x in phi.items()}}
    return out


if __name__ == "__main__":
    res = {"frozen_four_player": part_a()}
    res["ensemble_two_player"] = part_b()
    (ROOT / "aegis/results/block_shapley.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
