"""Our rows on the AEGIS authors' 477-record re-evaluation subset (split-fix-v1/historical-reeval/test.jsonl, Dec 2026):
the Hugging Face test file minus the 123 records whose conversations also occur in the old training split.

Rows: trivial floor; frozen MiniLM + flat MLP (full / shortcut-only / content-only) under the deduplicated protocol and, for the
full model, the released protocol (5 seeds each); 14-encoder fine-tuned ensemble from the saved dump (3 head seeds, all blocks, no shift).
The frozen rows are also re-scored on the authors' file as a reproduction check against the published Table 3 values.
Output: aegis/results/reeval477.json.   Run: python -m aegis.scripts.reeval477
"""
import json
from pathlib import Path

import numpy as np
import torch

from aegis.scripts.compare_test_files import convo_hash
from aegis.src.baselines.flat_mlp import decode, train_one, tune
from aegis.src.eval.block_ablation import bootstrap, counts, floor_counts, mask_cols
from aegis.src.eval.improve_cpu import decode2, tune2
from aegis.src.features import EmbStore, agent_vocab, build
from aegis.src.loaders import load_paper_splits, load_split

ROOT = Path(__file__).resolve().parents[2]
store = EmbStore()
paper = load_paper_splits()
sets = {"repo_test": load_split("test_repo"), "hf_test": load_split("test"), "reeval": load_split("reeval")}
banned = {convo_hash(t) for k in ("hf_test", "repo_test") for t in sets[k]}
protos = {"paper": paper, "dedup": {**paper, **{k: [t for t in paper[k] if convo_hash(t) not in banned] for k in ("train", "val")}}}
out = {"rows": {}}
for k, ts in sets.items():
    out["rows"][f"floor|{k}"] = bootstrap(floor_counts(ts)[None])
for proto, variants in (("dedup", ("full", "shortcut_only", "content_only")), ("paper", ("full",))):
    sp = protos[proto]
    vocab = agent_vocab(sp["train"])
    Xtr0, Ytr, _ = build(sp["train"], store, vocab)
    Xva0, Yva, mva = build(sp["val"], store, vocab)
    feats = {k: build(ts, store, vocab) for k, ts in sets.items()}
    for v in variants:
        per = {k: [] for k in sets}
        for s in range(5):
            model, probs, _, _ = train_one(mask_cols(Xtr0, v, 0), Ytr, mask_cols(Xva0, v, 0), Yva, s)
            _, ta, tm, _ = tune(probs, mva, sp["val"])
            for k, ts in sets.items():
                X = mask_cols(feats[k][0], v, 0)
                with torch.no_grad():
                    p = torch.sigmoid(model(torch.tensor((X - model.mu) / model.sd, dtype=torch.float32))).numpy()
                per[k].append(counts([t.labels for t in ts], decode(p, feats[k][2], len(ts), ta, tm)))
        for k in sets:
            out["rows"][f"{v}|{proto}|{k}"] = bootstrap(np.stack(per[k]))
        print(proto, v, {k: round(out["rows"][f"{v}|{proto}|{k}"]["pair"]["micro"], 2) for k in sets}, flush=True)
# ensemble from the dump: hf_test rows restricted to the 477 ids
d = np.load(ROOT / "aegis/results/rr/dump_s4_dedup.npz", allow_pickle=True)
val = protos["dedup"]["val"]
mv = list(zip(d["ti|val"].tolist(), d["ag|val"].tolist()))
hf = sets["hf_test"]
assert list(d["ids|hf_test"]) == [t.id for t in hf]
keep = {t.id for t in sets["reeval"]}
pos = [i for i, t in enumerate(hf) if t.id in keep]
remap = {old: new for new, old in enumerate(pos)}
ti, ag = d["ti|hf_test"].tolist(), d["ag|hf_test"].tolist()
rows = [r for r, t in enumerate(ti) if t in remap]
meta_r = [(remap[ti[r]], ag[r]) for r in rows]
ts_r = [hf[i] for i in pos]
mh = list(zip(ti, ag))
per = {"hf_test": [], "reeval": []}
for s in range(3):
    _, ta, tm = tune2("prod", d[f"p|{s}|names+peer|val"], mv, val)
    p = d[f"p|{s}|names+peer|hf_test"]
    per["hf_test"].append(counts([t.labels for t in hf], decode2(p, mh, len(hf), "prod", ta, tm)))
    per["reeval"].append(counts([t.labels for t in ts_r], decode2(p[rows], meta_r, len(ts_r), "prod", ta, tm)))
for k in per:
    out["rows"][f"ensemble14|dedup|{k}"] = bootstrap(np.stack(per[k]))
print("ensemble", {k: round(out["rows"][f"ensemble14|dedup|{k}"]["pair"]["micro"], 2) for k in per})
(ROOT / "aegis/results/reeval477.json").write_text(json.dumps(out, indent=1))
for k, r in out["rows"].items():
    print(f"{k:32s} " + " | ".join(f"{lv} {r[lv]['micro']:.2f} [{r[lv]['lo']:.1f},{r[lv]['hi']:.1f}]" for lv in ("pair", "agent", "error")))
