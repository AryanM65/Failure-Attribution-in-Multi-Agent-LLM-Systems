"""Label-shift estimators compared on the deduplicated 14-encoder ensemble (saved dump, CPU only, no training).

Estimators of the Who&When mode prior (all transductive: unlabelled Who&When inputs only, except the oracle row):
  none     no correction
  em       Saerens et al. 2002 EM (the paper's method; same code path as shift_paired.py)
  bbse     black-box shift estimation (Lipton et al. 2018), soft confusion matrix from VALIDATION, non-negative least squares
  bcts_em  EM after bias-corrected temperature scaling fitted on VALIDATION (Alexandari et al. 2020)
  oracle   the true Who&When mode prior (uses labels; an upper bound for prior correction only, not a method)
Every estimate is turned into weights exactly as in rr_common.apply_shift (ratio to source prior, mean one, clip) and decoded with the
AEGIS-tuned thresholds. Also reported: L1 error of each prior estimate against the true Who&When prior, and expected calibration error
(ECE, 15 bins) of the agent and mode probabilities on validation and Who&When.
Output: aegis/results/shift_methods.json.   Run: python -m aegis.scripts.shift_methods   (repo root)
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls

from aegis.scripts.compare_test_files import convo_hash
from aegis.src.eval.block_ablation import counts, micro
from aegis.src.eval.improve_cpu import decode2, tune2
from aegis.src.eval.ww_focus import estimate_prior
from aegis.src.loaders import load_paper_splits, load_split
from aegis.src.schema import ERROR_MODES, MODE_INDEX

ROOT = Path(__file__).resolve().parents[2]
NM = len(ERROR_MODES)
MASKS = ("names+peer", "names", "peer", "neither")
d = np.load(ROOT / "aegis/results/rr/dump_s4_dedup.npz", allow_pickle=True)
ww = load_split("who_when"); n = len(ww); truth = [t.labels for t in ww]
paper = load_paper_splits()
banned = {convo_hash(t) for f in ("test_repo", "test") for t in load_split(f)}
val = [t for t in paper["val"] if convo_hash(t) not in banned]
assert list(d["ids|val"]) == [t.id for t in val] and list(d["ids|who_when"]) == [t.id for t in ww]
meta = lambda k: list(zip(d[f"ti|{k}"].tolist(), d[f"ag|{k}"].tolist()))
MV, MW = meta("val"), meta("who_when")
src = d["src_prior"]


def rec_q(p, mt, nt):
    q = np.zeros((nt, NM))
    for (ti, _), r in zip(mt, p):
        q[ti] += r[-1] * r[:-1]
    return q / np.clip(q.sum(1, keepdims=True), 1e-9, None)


def gold_dist(trajs):
    g = np.zeros((len(trajs), NM))
    for i, t in enumerate(trajs):
        for _, m in t.labels:
            g[i, MODE_INDEX[m]] += 1
    return g / np.clip(g.sum(1, keepdims=True), 1e-9, None)


GV, GW = gold_dist(val), gold_dist(ww)
TRUE_PRIOR = GW.mean(0)


def weights_apply(p, pri):
    w = pri / src
    w = w / w.mean()
    q = p.copy()
    q[:, :-1] = np.clip(q[:, :-1] * w, 0, 1)
    return q


def est_bbse(pv, pw):
    C = rec_q(pv, MV, len(val)).T @ GV / len(val)        # C[i, j] = P_s(pred i, true j)
    mu = rec_q(pw, MW, n).mean(0)
    w, _ = nnls(C, mu)
    pri = w * GV.mean(0)
    return pri / pri.sum()


def fit_bcts(pv):
    qv = np.clip(rec_q(pv, MV, len(val)), 1e-6, 1)
    L = np.log(qv)

    def nll(x):
        T, b = np.exp(x[0]), x[1:]
        z = L / T + b
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -(GV * lp).sum() / len(val)
    x = minimize(nll, np.zeros(NM + 1), method="L-BFGS-B").x
    T, b = np.exp(x[0]), x[1:]

    def cal(q):
        z = np.log(np.clip(q, 1e-6, 1)) / T + b
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    return cal


def est_bcts_em(pv, pw, iters=100):
    cal = fit_bcts(pv)
    qs, qt = cal(rec_q(pv, MV, len(val))), cal(rec_q(pw, MW, n))
    s = qs.mean(0)                                       # calibrated source prior (Alexandari et al.)
    pri = s.copy()
    for _ in range(iters):
        post = qt * (pri / s)
        post = post / post.sum(1, keepdims=True)
        pri = post.mean(0)
    return pri * (src / s) / (pri * (src / s)).sum()   # express relative to the decoder's source prior


def ece(prob, y, bins=15):
    prob, y = np.asarray(prob).ravel(), np.asarray(y).ravel()
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (prob >= lo) & (prob < hi) if hi < 1 else (prob >= lo)
        if s.any():
            e += s.mean() * abs(prob[s].mean() - y[s].mean())
    return float(e)


def row_targets(trajs, mt):
    A, M = [], []
    for ti, a in mt:
        lab = trajs[ti].labels
        A.append(1.0 if any(x == a for x, _ in lab) else 0.0)
        M.append([1.0 if (a, m) in lab else 0.0 for m in ERROR_MODES])
    return np.array(A), np.array(M)


out = {"true_prior": TRUE_PRIOR.round(4).tolist(), "rows": {}, "prior_l1": {}, "ece": {}}
AV, MVt = row_targets(val, MV)
AW, MWt = row_targets(ww, MW)
pm = lambda c, ix: micro(c[:, ix].sum(1)).mean(0) * 100
rng = np.random.default_rng(0)
IX = [rng.integers(0, n, n) for _ in range(10000)]
FULL = np.arange(n)
for mask in MASKS:
    C = {}
    l1 = {k: [] for k in ("em", "bbse", "bcts_em", "source")}
    for s in range(3):
        pv, pw = d[f"p|{s}|{mask}|val"], d[f"p|{s}|{mask}|who_when"]
        _, ta, tm = tune2("prod", pv, MV, val)
        pri = {"em": estimate_prior(pw, MW, n, src), "bbse": est_bbse(pv, pw), "bcts_em": est_bcts_em(pv, pw), "oracle": TRUE_PRIOR}
        for k in ("em", "bbse", "bcts_em"):
            l1[k].append(float(np.abs(pri[k] - TRUE_PRIOR).sum()))
        l1["source"].append(float(np.abs(src / src.sum() - TRUE_PRIOR).sum()))
        for meth in ("none", "em", "bbse", "bcts_em", "oracle"):
            q = pw if meth == "none" else weights_apply(pw, pri[meth])
            C.setdefault(meth, []).append(counts(truth, decode2(q, MW, n, "prod", ta, tm)))
        if mask == "names+peer":
            out["ece"].setdefault("val_agent", []).append(ece(pv[:, -1], AV))
            out["ece"].setdefault("ww_agent", []).append(ece(pw[:, -1], AW))
            out["ece"].setdefault("val_mode_given_faulty", []).append(ece(pv[AV == 1, :-1], MVt[AV == 1]))
            out["ece"].setdefault("ww_mode_given_faulty", []).append(ece(pw[AW == 1, :-1], MWt[AW == 1]))
    C = {k: np.stack(v) for k, v in C.items()}
    for meth, c in C.items():
        pt = pm(c, FULL)
        g = np.array([pm(c, ix)[0] - pm(C["none"], ix)[0] for ix in IX])
        lo, hi = np.percentile(g, [2.5, 97.5])
        out["rows"][f"{mask}|{meth}"] = {"pair": round(float(pt[0]), 2), "agent": round(float(pt[1]), 2), "error": round(float(pt[2]), 2),
                                         "gain": round(float(pt[0] - pm(C["none"], FULL)[0]), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}
    out["prior_l1"][mask] = {k: round(float(np.mean(v)), 3) for k, v in l1.items()}
out["ece"] = {k: round(float(np.mean(v)), 4) for k, v in out["ece"].items()}
(ROOT / "aegis/results/shift_methods.json").write_text(json.dumps(out, indent=1))
for k, v in out["rows"].items():
    print(f"{k:28s} {v}")
print("prior L1", json.dumps(out["prior_l1"]))
print("ECE", out["ece"])
