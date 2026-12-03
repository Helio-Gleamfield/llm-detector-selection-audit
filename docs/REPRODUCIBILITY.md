# Reproducibility and provenance

## Verified local research package

The source is the later local copy of the 15 November revision bundle. Its nested supplement binds the manuscript, the experiment configuration and the frozen evidence. The source subset used here preserves all three evaluation modules and the three frozen replay inputs byte-for-byte. The repository keeps the subtitle *Evaluating LLM Recommendations* in its version note. The later reported title *Auditing LLM-Based Selection* and actual submission identity have yet to be matched to a local manuscript and supplement. The 17 November local P0/P1 audit is a separate historical check, so its top-k diagnostic is outside the reported manuscript endpoints.

## Commands

Run the following from the repository root in a Python 3.12 environment. `runs/` holds newly generated output and is Git-ignored. Use a fresh path for subsequent runs.

```bash
python -m pip install -r requirements.txt
python -B run_replay.py
python -B checks/verify_example_arms.py
python -m pip install -r requirements-core.txt
python -B -m unittest discover -s checks -p "test_frozen_detector_core.py" -v
python -m pip install -r requirements-figures.txt
python -B scripts/plot_transfer.py runs/numeric_claims.csv runs/mitdb-transfer.png
python -B run_replay.py --output runs/second/replay_full.json
```

The replay writes `replay_full.json` and `numeric_claims.csv`. A PASS covers arithmetic on frozen decisions and candidate AP, including count-constrained assignment, group resampling, completion and fallback. It includes comparisons against saved out-of-fold outputs from Ridge. Those are historical predictions. The synthetic tests fit small local candidate detectors and check CSV tailing, missing-value imputation, AP semantics and rank-zero PCA in the pinned environment.

## Repository changes

The portfolio launcher verifies hashes for the selected code and inputs. The original archive-wide checksum was verified separately and documented in the local audit. The original single-channel unit test expected a ValueError. With scikit-learn 1.7.2 and the unchanged rank-zero implementation, an inference result is returned, so the test now checks its squared residual. All manuscript windows have at least two channels. A synthetic data-loader test was also added, and the smoke-test dependency versions are pinned to the locally checked environment.

The current repository carries an original-code subset and the derived results needed for offline verification. It excludes the manuscript binaries, typesetting code, raw signals, raw labels, model request logs, provider response text and original research archives. The generated figure uses the replayed common-eight means.
