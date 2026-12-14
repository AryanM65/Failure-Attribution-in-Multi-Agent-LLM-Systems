"""Comparative baselines requested in review (KAIS): multi-label learners, unsupervised anomaly / root-cause rankers,
and a StepFinder-style sequence model, all under the SAME protocol as the frozen flat MLP of Table 3.

Protocol (identical to block_ablation.py, "dedup"):
  - train / val = released split minus every record whose conversation also occurs in either test file
  - features = features.build on frozen all-MiniLM-L6-v2 vectors (content | framework | agent name | counts)
  - every model outputs per-(record, agent) probabilities for 14 modes + 1 faulty-agent output (rows x 15)
  - decoding = flat_mlp.decode with (t_a, t_m) tuned on validation only (flat_mlp.tune), top pair if none fires
  - test sets: authors' file (primary), HF file, Who&When (never used for training, tuning or thresholds)
  - 95% intervals: 2,000 record-level bootstrap resamples, seeds pooled (block_ablation.bootstrap)

Families and sources
  multi-label (problem transformation / algorithm adaptation; Zhang & Zhou, IEEE TKDE 2014):
    br       Binary Relevance, one L2 logistic regression per output
    ecc      Ensemble of Classifier Chains (5 random orders, logistic regression base)
    rakel    RAkEL (Tsoumakas et al., IEEE TKDE 2011): label powerset on random 3-label subsets, 2L subsets
    mlknn    ML-kNN (Zhang & Zhou 2007), k = 10, Laplace smoothing 1
    lgbm     gradient-boosted trees, one per output (strong tabular reference)
  unsupervised agent ranking + training mode prior (no attribution labels used except the mode prior and thresholds):
    iforest  Isolation Forest (Liu, Ting & Zhou, ICDM 2008 / ACM TKDD 2012) on agent content vectors
    rwr      random walk with restart on the agent hand-off graph (as in REASON, KDD 2023; CIRCA-style scoring,
             KDD 2022), personalised by each agent's deviation from its peers
  sequence model:
    stepfinder  StepFinder (Zhu et al., KDD 2026) architecture, imported unchanged from the authors' code
                (BiLSTM temporal extraction, agent-aware attention and gating, multi-scale differencing, position bias,
                temporal-consistency loss). Adapted: MiniLM turn vectors (384-d) and character n-gram agent-name vectors (PCA 32-d)
                instead of Qwen3-Embedding (not reachable here); a per-turn faulty-agent BCE target in place of the
                single-step softmax, plus a 14-mode head on each agent's pooled step states. Agent probability =
                max over the agent's turns.

Run: python -m aegis.src.eval.venue_baselines --models br,ecc,... --seeds 5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from ..baselines.flat_mlp import decode, tune
from ..features import EmbStore, agent_vocab, build
from ..loaders import load_paper_splits, load_split
from ..schema import ERROR_MODES, MODE_INDEX
from ..utils import log_run
from .block_ablation import bootstrap, counts

OUT = Path(__file__).resolve().parents[2] / "results" / "venue_baselines.json"
SETS = {"repo_test": "test_repo", "hf_test": "test", "who_when": "who_when", "reeval": "reeval"}
E = 384
L = len(ERROR_MODES) + 1  # 14 modes + faulty agent


def targets(Y):
    return np.concatenate([Y, (Y.sum(1, keepdims=True) > 0).astype(np.float32)], 1)


def standardise(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-3, 1.0, sd)
    return [(X - mu) / sd for X in (Xtr,) + others]


# ---------------------------------------------------------------- multi-label learners
def fit_br(Xtr, T, seed):
    from sklearn.linear_model import LogisticRegression
    ms = [LogisticRegression(C=0.1, max_iter=2000, random_state=seed).fit(Xtr, T[:, j]) for j in range(L)]
    return lambda X: np.stack([m.predict_proba(X)[:, 1] for m in ms], 1)


def fit_ecc(Xtr, T, seed, n_chains=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.multioutput import ClassifierChain
    chains = [ClassifierChain(LogisticRegression(C=0.1, max_iter=2000), order="random", random_state=seed * 100 + c).fit(Xtr, T)
              for c in range(n_chains)]
    return lambda X: np.mean([c.predict_proba(X) for c in chains], 0)


def fit_rakel(Xtr, T, seed, k=3):
    """RAkEL-o: m = 2L overlapping random k-labelsets, label powerset per subset, per-label vote = mean P(label=1)."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    m = 2 * L
    subsets, models = [], []
    seen = set()
    while len(subsets) < m:
        s = tuple(sorted(rng.choice(L, k, replace=False)))
        if s in seen:
            continue
        seen.add(s)
        codes = (T[:, s] * (2 ** np.arange(k))).sum(1).astype(int)
        clf = LogisticRegression(C=0.1, max_iter=2000).fit(Xtr, codes)
        subsets.append(s)
        models.append(clf)

    def predict(X):
        num, den = np.zeros((len(X), L)), np.zeros(L)
        for s, clf in zip(subsets, models):
            P = clf.predict_proba(X)
            for ci, code in enumerate(clf.classes_):
                bits = [(code >> b) & 1 for b in range(k)]
                for b, lab in enumerate(s):
                    if bits[b]:
                        num[:, lab] += P[:, ci]
            den[list(s)] += 1
        return num / np.maximum(den, 1)
    return predict


def fit_mlknn(Xtr, T, seed, k=10, s=1.0):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    pca = PCA(64, random_state=seed).fit(Xtr)
    Ztr = pca.transform(Xtr)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Ztr)
    n = len(Ztr)
    prior = (s + T.sum(0)) / (2 * s + n)
    idx = nn.kneighbors(Ztr, return_distance=False)[:, 1:]       # leave self out
    C = T[idx].sum(1).astype(int)                                   # n x L neighbour counts
    c1 = np.zeros((k + 1, L))
    c0 = np.zeros((k + 1, L))
    for j in range(L):
        np.add.at(c1[:, j], C[T[:, j] == 1, j], 1)
        np.add.at(c0[:, j], C[T[:, j] == 0, j], 1)
    p1 = (s + c1) / (s * (k + 1) + c1.sum(0))
    p0 = (s + c0) / (s * (k + 1) + c0.sum(0))

    def predict(X):
        ids = nn.kneighbors(pca.transform(X), n_neighbors=k, return_distance=False)
        Cx = T[ids].sum(1).astype(int)
        a = prior * p1[Cx, np.arange(L)]
        b = (1 - prior) * p0[Cx, np.arange(L)]
        return a / (a + b)
    return predict


def fit_lgbm(Xtr, T, seed):
    import lightgbm as lgb
    ms = [lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.5, random_state=seed, verbose=-1, n_jobs=2).fit(Xtr, T[:, j]) for j in range(L)]
    return lambda X: np.stack([m.predict_proba(X)[:, 1] for m in ms], 1)


# ---------------------------------------------------------------- unsupervised agent rankers
def within_record_rank(score, meta):
    """Map a raw score to [0, 1] inside each record (1 = most suspicious agent)."""
    out = np.zeros(len(score))
    by = {}
    for i, (ti, _) in enumerate(meta):
        by.setdefault(ti, []).append(i)
    for ids in by.values():
        s = score[ids]
        if len(ids) == 1:
            out[ids] = 1.0
        else:
            r = s.argsort().argsort()
            out[ids] = r / (len(ids) - 1)
    return out


def with_prior(agent_p, prior):
    prior = prior / prior.max()   # so the mode threshold t_m selects the most frequent training modes
    return np.concatenate([np.tile(prior, (len(agent_p), 1)), agent_p[:, None]], 1)


def orient(raw_va, meta_va, trajs_va, *raws):
    """Unsupervised scores have no inherent sign for 'faulty'; pick the sign with higher agent AUC on VALIDATION only."""
    from sklearn.metrics import roc_auc_score
    y = np.array([1 if a in {x for x, _ in trajs_va[ti].labels} else 0 for ti, a in meta_va])
    sgn = 1.0 if roc_auc_score(y, raw_va) >= 0.5 else -1.0
    return sgn, roc_auc_score(y, sgn * raw_va), [sgn * r for r in (raw_va,) + raws]


def fit_iforest(Xtr_raw, T, seed):
    from sklearn.ensemble import IsolationForest
    f = IsolationForest(n_estimators=300, random_state=seed, n_jobs=2).fit(Xtr_raw[:, :E])
    return lambda X: -f.score_samples(X[:, :E])


def rwr_scores(trajs, store, alpha=0.15):
    """Per (record, agent) root-cause score: RWR on the reversed hand-off graph, restart ∝ peer deviation."""
    out = {}
    for ti, t in enumerate(trajs):
        agents = list(dict.fromkeys(u.agent for u in t.turns))
        ix = {a: i for i, a in enumerate(agents)}
        n = len(agents)
        vec = {a: np.mean([store.lookup(u.text) for u in t.turns if u.agent == a], 0) for a in agents}
        dev = np.zeros(n)
        for a in agents:
            others = [vec[b] for b in agents if b != a]
            if others:
                o = np.mean(others, 0)
                dev[ix[a]] = 1 - np.dot(vec[a], o) / (np.linalg.norm(vec[a]) * np.linalg.norm(o) + 1e-9)
        W = np.zeros((n, n))
        for u, v in zip(t.turns[:-1], t.turns[1:]):
            if u.agent != v.agent:
                W[ix[v.agent], ix[u.agent]] += 1.0   # reversed edge: effect -> cause
        W = W + 1e-6
        P = W / W.sum(1, keepdims=True)
        r = dev + 1e-6
        r = r / r.sum()
        x = np.full(n, 1 / n)
        for _ in range(100):
            x = (1 - alpha) * x @ P + alpha * r
        for a in agents:
            out[(ti, a)] = x[ix[a]]
    return out


# ---------------------------------------------------------------- StepFinder-style sequence model
def stepfinder_run(sp, sets, store, seed, epochs=None):
    import os
    VARIANT = os.environ.get('SF_VARIANT', 'bce')   # bce: per-turn faulty-agent BCE; native: softmax over steps (authors' objective)
    LR = float(os.environ.get('SF_LR', '1e-3'))
    epochs = epochs or int(os.environ.get('SF_EPOCHS', '8'))
    import torch
    import torch.nn as nn
    sys.path.insert(0, os.environ.get("STEPFINDER_DIR", str(Path(__file__).resolve().parents[2] / "third_party" / "StepFinder")))
    from model import StepFinder  # authors' module, unchanged
    from sklearn.decomposition import PCA

    torch.manual_seed(seed)
    np.random.seed(seed)
    names = sorted({u.agent for t in sp["train"] for u in t.turns})
    from sklearn.feature_extraction.text import HashingVectorizer
    all_names = sorted({u.agent for ts in [sp["train"], sp["val"]] + list(sets.values()) for t in ts for u in t.turns})
    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2048, lowercase=True, alternate_sign=False)
    nvec = dict(zip(all_names, hv.transform(all_names).toarray().astype(np.float32)))
    pca = PCA(32, random_state=seed).fit(np.stack([nvec[a] for a in names]))
    avec = {a: pca.transform(nvec[a][None])[0].astype(np.float32) for a in all_names}
    MAXT = 64

    def encode(t):
        turns = t.turns[-MAXT:] if len(t.turns) > MAXT else t.turns
        c = np.stack([store.lookup(u.text) for u in turns]).astype(np.float32)
        r = np.stack([avec[u.agent] for u in turns])
        agents = list(dict.fromkeys(u.agent for u in t.turns))
        own = np.array([agents.index(u.agent) for u in turns])
        fa = {a for a, _ in t.labels}
        y_step = np.array([1.0 if u.agent in fa else 0.0 for u in turns], np.float32)
        Y = np.zeros((len(agents), len(ERROR_MODES)), np.float32)
        for a, m in t.labels:
            if a in agents:
                Y[agents.index(a), MODE_INDEX[m]] = 1
        return c, r, own, agents, y_step, Y

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.sf = StepFinder(content_dim=E, agent_dim=32, hidden_dim=64)
            self.mode = nn.Sequential(nn.Linear(128 + 32, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, len(ERROR_MODES)))

        def forward(self, c, r, mask):
            H_out = self.sf.tfe(c, mask)
            H = self.sf.asi(H_out, r, mask)
            logits, tl = self.sf.scoring(H, mask)
            return logits, tl, H

    def batchify(items):
        T = max(len(i[0]) for i in items)
        B = len(items)
        c = np.zeros((B, T, E), np.float32)
        r = np.zeros((B, T, 32), np.float32)
        m = np.zeros((B, T), bool)
        y = np.zeros((B, T), np.float32)
        for b, it in enumerate(items):
            n = len(it[0])
            c[b, :n], r[b, :n], m[b, :n], y[b, :n] = it[0], it[1], True, it[4]
        return torch.tensor(c), torch.tensor(r), torch.tensor(m), torch.tensor(y)

    def agent_rows(H, it, b):
        own = torch.tensor(it[2])
        feats = []
        for ai in range(len(it[3])):
            sel = own == ai
            if sel.any():
                h = H[b, :len(it[0])][sel].mean(0)
            else:
                h = torch.zeros(H.shape[-1])
            feats.append(torch.cat([h, torch.tensor(avec[it[3][ai]])]))
        return torch.stack(feats)

    tr = [encode(t) for t in sp["train"]]
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-2)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    va_items = [encode(t) for t in sp["val"]]

    def step_loss(logits, y, m):
        if VARIANT == "native":
            lg = logits.masked_fill(~m, -1e9)
            logp = torch.log_softmax(lg, 1)
            tgt = y / y.sum(1, keepdim=True).clamp(min=1)          # uniform over the faulty agents' turns
            return -(tgt * logp).sum(1).mean()
        return (bce(logits, y) * m).sum() / m.sum()

    def step_prob(logits, m):
        if VARIANT == "native":
            return torch.softmax(logits.masked_fill(~m, -1e9), 1)
        return torch.sigmoid(logits)

    def predict(items):
        net.eval()
        rows = []
        with torch.no_grad():
            for i in range(0, len(items), 64):
                chunk = items[i:i + 64]
                c, r, m, _ = batchify(chunk)
                logits, _, H = net(c, r, m)
                pstep = step_prob(logits, m)
                for b, it in enumerate(chunk):
                    pm = torch.sigmoid(net.mode(agent_rows(H, it, b))).numpy()
                    own = it[2]
                    for ai in range(len(it[3])):
                        sel = own == ai
                        ps = pstep[b, :len(it[0])][torch.tensor(sel)]
                        pa = (float(ps.sum().clamp(max=1)) if VARIANT == "native" else float(ps.max())) if sel.any() else 0.0
                        rows.append(np.concatenate([pm[ai], [pa]]))
        return np.stack(rows)

    best = (1e9, None)
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(len(tr))
        for i in range(0, len(perm), 32):
            chunk = [tr[j] for j in perm[i:i + 32]]
            c, r, m, y = batchify(chunk)
            logits, tl, H = net(c, r, m)
            ls = step_loss(logits, y, m)
            mode_logits = torch.cat([net.mode(agent_rows(H, it, b)) for b, it in enumerate(chunk)])
            Ym = torch.tensor(np.concatenate([it[5] for it in chunk]))
            fa = Ym.sum(1) > 0
            lm = bce(mode_logits[fa], Ym[fa]).mean() if fa.any() else torch.tensor(0.0)
            loss = ls + lm + 0.9 * tl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        # val loss for early stopping
        net.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(va_items), 64):
                chunk = va_items[i:i + 64]
                c, r, m, y = batchify(chunk)
                logits, tl, H = net(c, r, m)
                vl += float(step_loss(logits, y, m)) * len(chunk)
        print(f"   stepfinder seed {seed} epoch {ep + 1} val step-loss {vl / len(va_items):.4f}", flush=True)
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    out = {"val": predict(va_items)}
    for k, ts in sets.items():
        out[k] = predict([encode(t) for t in ts])
    return out


# ---------------------------------------------------------------- driver
def main(models, n_seeds, seed_list=None, aggregate_only=False):
    from ...scripts.compare_test_files import convo_hash

    t_start = time.time()
    store = EmbStore()
    paper = load_paper_splits()
    sets = {k: load_split(v) for k, v in SETS.items()}
    banned = {convo_hash(t) for k in ("hf_test", "repo_test") for t in sets[k]}  # reeval is a subset of hf_test
    sp = {**paper, **{k: [t for t in paper[k] if convo_hash(t) not in banned] for k in ("train", "val")}}
    assert len(sp["train"]) == 6912 and len(sp["val"]) == 1657, (len(sp["train"]), len(sp["val"]))
    vocab = agent_vocab(sp["train"])
    Xtr0, Ytr, _ = build(sp["train"], store, vocab)
    Xva0, _, mva = build(sp["val"], store, vocab)
    feats = {k: build(ts, store, vocab) for k, ts in sets.items()}
    Ttr = targets(Ytr)
    Xtr, Xva, *Xte = standardise(Xtr0, Xva0, *[feats[k][0] for k in sets])
    Xte = dict(zip(sets, Xte))
    result = json.loads(OUT.read_text()) if OUT.exists() else {"rows": {}, "config": {}}
    rw_cache = None
    for name in models:
        per = {k: [] for k in sets}
        cfg = []
        deterministic = name in ("br", "mlknn", "rwr")
        seeds = [0] if deterministic else (seed_list if seed_list is not None else list(range(n_seeds)))
        CD = OUT.parent / "venue_counts"
        CD.mkdir(exist_ok=True)
        for s in ([] if aggregate_only else seeds):
            t0 = time.time()
            if name == "stepfinder":
                P = stepfinder_run(sp, sets, store, s)
                pva, pte = P["val"], {k: P[k] for k in sets}
            elif name in ("iforest", "rwr"):
                prior = Ttr[Ttr[:, -1] == 1, :-1].mean(0)
                if name == "iforest":
                    f = fit_iforest(Xtr0, Ttr, s)
                    raw_va, raw_te = f(Xva0), [f(feats[k][0]) for k in sets]
                else:
                    def raw(ts, meta):
                        sc = rwr_scores(ts, store)
                        return np.array([sc[(ti, a)] for ti, a in meta])
                    raw_va, raw_te = raw(sp["val"], mva), [raw(sets[k], feats[k][2]) for k in sets]
                sgn, auc, oriented = orient(raw_va, mva, sp["val"], *raw_te)
                print(f"   {name}: sign {sgn:+.0f} chosen on val (agent AUC {auc:.3f})", flush=True)
                pva = with_prior(within_record_rank(oriented[0], mva), prior)
                pte = {k: with_prior(within_record_rank(o, feats[k][2]), prior) for k, o in zip(sets, oriented[1:])}
            else:
                f = {"br": fit_br, "ecc": fit_ecc, "rakel": fit_rakel, "mlknn": fit_mlknn, "lgbm": fit_lgbm}[name](Xtr, Ttr, s)
                pva = f(Xva)
                pte = {k: f(Xte[k]) for k in sets}
            _, ta, tm, vres = tune(pva, mva, sp["val"])
            cfg.append({"seed": s, "t_a": ta, "t_m": tm, "seconds": round(time.time() - t0, 1),
                        "val_pair": 100 * vres["pair"]["micro_f1"],
                        **({"sf_variant": __import__("os").environ.get("SF_VARIANT", "bce"), "sf_lr": __import__("os").environ.get("SF_LR", "1e-3"),
                            "sf_epochs": __import__("os").environ.get("SF_EPOCHS", "8")} if name == "stepfinder" else {})})
            cnt = {}
            for k, ts in sets.items():
                pred = decode(pte[k], feats[k][2], len(ts), ta, tm)
                cnt[k] = counts([t.labels for t in ts], pred)
            np.savez(CD / f"{name}_s{s}.npz", **cnt, cfg=json.dumps(cfg[-1]))
            print(f"{name} seed {s}: t_a {ta} t_m {tm} val pair {100 * vres['pair']['micro_f1']:.2f}  {time.time() - t0:.0f}s", flush=True)
            log_run(phase="R1", model=f"venue_{name}", seed=s, split="dedup", n_params=0,
                    config={"t_a": ta, "t_m": tm}, metrics={"val_pair": vres["pair"]["micro_f1"]},
                    notes="review round 1: comparative baselines, dedup protocol, frozen MiniLM")
        files = sorted(CD.glob(f"{name}_s*.npz"))
        if not files:
            continue
        zs = [np.load(f) for f in files]
        for k in sets:
            result["rows"][f"{name}|dedup|{k}"] = bootstrap(np.stack([z[k] for z in zs]))
        result["config"][name] = [json.loads(str(z["cfg"])) for z in zs]
        OUT.write_text(json.dumps(result, indent=1))
        r = result["rows"]
        print(f"== {name}: " + "  ".join(f"{k} " + "/".join(f"{r[f'{name}|dedup|{k}'][lv]['micro']:.2f}" for lv in ("pair", "agent", "error")) for k in sets), flush=True)
    print(f"total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="br,ecc,rakel,mlknn,lgbm,iforest,rwr,stepfinder")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-list", default=None, help="comma list; run only these seeds (counts are saved per seed and pooled)")
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    main(a.models.split(","), a.seeds, [int(x) for x in a.seed_list.split(",")] if a.seed_list else None, a.aggregate_only)
