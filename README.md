# Failure attribution in LLM-based multi-agent systems: an audit of AEGIS-Bench and transfer to natural failures

Code, result files, logs and probability dumps for the paper of the same name (Mahajan, Kumar, Yadav, Yadav; NSUT New Delhi).

When a multi-agent LLM system fails, *which agent* is to blame and *what kind of mistake* did it make? This repository audits AEGIS-Bench (9,533 injected failures), compares trained attributors with the published results and with standard data-mining baselines under one protocol, and tests transfer to Who&When (184 natural failures).

## Main findings

| Finding | Evidence | Result file |
|---|---|---|
| 123 of 600 Hugging Face test conversations (and 125 of the authors' GitHub file) are verbatim copies of training records | removing them costs one fixed model 6.1–9.2 pair micro-F1 | `aegis/results/test_file_comparison.json`, `block_ablation.json` |
| Confirmed by the benchmark authors' corrected release (`split-fix-v1`, Dec 2026) | a model trained with duplicates scores 33.06 on the HF file but 24.14 on the authors' 477-record clean subset | `aegis/results/reeval477.json` |
| A model that never reads the text beats several published rows | 10.75 pair micro-F1 vs 8.33 (DCL) and ≤ 7.86 (zero-shot LLMs) | `block_ablation.json` |
| Fine-tuned 14-encoder MiniLM ensemble | 35.77 pair / 45.79 error vs 16.62 / 27.53 for the 14B Aegis-SFT; 40.08 on the 477 subset | `s4_ensemble.json`, `reeval477.json` |
| Eight data-mining baselines under one protocol (BR, ECC, RAkEL, ML-kNN, LightGBM, Isolation Forest, random walk with restart, StepFinder) | multi-label learners 9.7–17.3 pair, below the frozen MLP (20.02); anomaly/RCA rankers at the trivial floor | `venue_baselines.json` |
| No transfer to natural failures | every model family stays near the floor / no-text level on Who&When | `s4_ensemble.json`, `venue_baselines.json` |
| Label shift: the correction works, the estimate does not | true prior: +3.7 to +6.8 pair under every mask; EM, BBSE and calibrated EM all move the prior further from the truth; agent ECE 0.022 (AEGIS val) vs 0.155 (Who&When) | `shift_methods.json` |
| Shapley decomposition of input blocks | content drives in-domain scores but has a negative value on Who&When | `block_shapley.json` |

Every number in the paper maps to a script, command and log in [`aegis/docs/provenance.md`](aegis/docs/provenance.md).

## Layout

```
aegis/
  src/            loaders, features, metrics (scorer-parity tested), baselines, evaluation drivers
    eval/venue_baselines.py   comparative baselines of the review revision (Section "Comparative Study")
  scripts/        audits and statistics (compare_test_files, shift_paired, robustness_stats,
                  name_audit, reeval477, shift_methods, block_shapley, ...)
  results/        result JSON, logs, prediction and probability dumps
  tests/          unit tests incl. scorer parity with the authors' evaluate.py
paper/            manuscript and cover letter (PDF)
Failure_attribution_AEGIS-Bench_audit.tex   manuscript source (Springer Nature sn-jnl class)
```

## Data

Not redistributed. Place them as follows:

| Data | Source | Path |
|---|---|---|
| AEGIS train / val / test (old split) | Hugging Face `Fancylalala/AEGIS`, revision `b936269a` | `aegis/data/raw/Aegis-Training/{train,val}.jsonl`, `aegis/data/raw/Aegis-Bench/test.jsonl` |
| Authors' GitHub test file and Who&When | `github.com/kfq20/AEGIS`, **commit `18fecc5`** (the file was replaced on 4 Dec 2026) | `aegis/third_party/AEGIS/evaluation/data/{aegis,whowhen}.jsonl` |
| 477-record re-evaluation subset | Hugging Face `Fancylalala/AEGIS`, revision `split-fix-v1`, `historical-reeval/test.jsonl` | `aegis/data/raw/split-fix-v1/test.jsonl` |

MiniLM turn embeddings are cached under `aegis/data/cache/` by `python -m aegis.src.embed`.

## Reproducing the review-revision results (CPU only)

```bash
pip install -r requirements-aegis.txt lightgbm
python -m aegis.src.eval.venue_baselines --models br,mlknn,rwr,iforest,ecc,rakel,lgbm --seeds 5
SF_VARIANT=native SF_LR=1e-3 SF_EPOCHS=10 python -m aegis.src.eval.venue_baselines --models stepfinder --seeds 3
python -m aegis.scripts.reeval477
python -m aegis.scripts.shift_methods
python -m aegis.scripts.block_shapley
```

StepFinder is imported unchanged from `github.com/taiyu-zhu/StepFinder` (clone it to `aegis/third_party/StepFinder` or set `STEPFINDER_DIR`). Long runs can be split with `--seed-list`; per-seed counts are saved and pooled. The fine-tuned ensemble needs free Kaggle T4 GPUs; see the paper's appendix.

## Earlier project phase

The mid-semester uncertainty-propagation pipeline (retriever/reasoner/writer DAGs with injected faults) is described in [`aegis/docs/midsem_uncertainty_pipeline_README.md`](aegis/docs/midsem_uncertainty_pipeline_README.md); its code is not part of this paper.

## Citation

See `CITATION.cff`. Archived on Zenodo, doi:10.5281/zenodo.24353926.
