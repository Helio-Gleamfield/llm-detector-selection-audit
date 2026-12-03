# From Detector Choices to Detection Utility

This project audits whether recommendations from large language models improve downstream time-series anomaly detection. The evaluator fixes the available detectors and their measured outcomes, then asks what changes when a recommender assigns a detector to each series.

## Motivation

Two policies can choose the same detectors equally often and produce different utility if they assign those detectors to different series. Incomplete answers also matter. A fallback can improve the deployed policy's utility while the recommender's completed decisions contribute little to that change.

## Method

For each series, the evaluator holds one pointwise AP value per detector fixed. It maps a valid recommendation to the corresponding value, compares assignments at fixed detector counts, and evaluates paired Full and numerically Masked prompts. Invalid and unsent calls retain their original slots. Completion bounds and a fixed-IF fallback are reported as separate outcomes of the same protocol.

```mermaid
flowchart LR
    accTitle: Detector recommendation audit
    accDescr: The recommender sees a prompt and candidate cards. The offline evaluator joins selections and incomplete slots to a frozen matrix of measured detector outcomes.
    P[Matched Full or Masked prompt] --> C[Recorded choice or incomplete slot]
    D[Frozen detector AP matrix] --> J[Offline outcome join]
    C --> J
    J --> U[Preference, assignment and utility]
    J --> F[Completion bounds and fallback attribution]
```

## Main findings

The example-arm analysis uses 32 files for choice shares and 22 AP-defined files for mean utility. On the separate common eight MITDB records, the evaluated DeepSeek configuration obtained 0.3079 mean AP with the full numerical summary and 0.3457 with masking. Fixed Isolation Forest reached 0.3634. Ridge, fitted using historical AP supervision, reached 0.3763. The contrast applies to these eight records and this prompt intervention.

![Four audited policies on the same eight MITDB records](figures/mitdb-transfer.png)

In the earlier neutral-arm pilot, replacing incomplete outputs with fixed IF changes the Full-minus-Masked system contrast to +0.022594 AP. The slot-level attribution is +0.025107 from IF takeovers and −0.002513 from valid full responses. The wider historical panel also contains beneficial completed choices. MiniMax's planned-slot contrast remains unresolved across admissible completions.

## Experimental setup

The frozen candidate set has seven detectors. It includes global robust deviation, rolling z-score, rolling MAD, kNN distance, LOF, Isolation Forest and PCA reconstruction. The raw scoring implementation uses the final 5,000 observations where available, with Isolation Forest seed 20261103. The audit retains the mixed22 and real16 cohorts separately. External benchmarks include Daphnet, OPPORTUNITY, MITDB and synthetic GutenTAG. The Ridge reference uses 123 AP-defined development files. The [experiment configuration](configs/experiment_configuration.csv) records the individual model and prompt settings.

## Reproducibility

The CPU replay uses Python 3.12. It verifies frozen file hashes and reruns 4,511 numerical and bookkeeping checks. The optional detector tests exercise a synthetic CSV, scoring and metric definitions.

```bash
python -m pip install -r requirements.txt
python -B run_replay.py
python -B checks/verify_example_arms.py
```

See the [reproducibility notes](docs/REPRODUCIBILITY.md) for the detector checks, figure command and exact limits.

## Repository structure

- `src/` contains the archived detector implementation and replay logic.
- `data/historical/` contains frozen, derived AP, canonical choices and reference endpoints.
- `configs/` records the experiment settings and `checks/` contains focused verification.
- `figures/` and `scripts/` contain the common-eight figure and its generator.

## Research status and limitations

The frozen evidence in this repository matches the 19 November 2026 manuscript and supplement, *From Detector Choices to Detection Utility: Auditing LLM-Based Selection*. The replay starts from saved outcomes and decisions. It leaves original signals, hosted responses and model refits outside its scope. The MITDB follow-up adds records within one source, and the masking contrast changes prompt length and missingness cues as well as numerical availability.

## Citation and acknowledgements

This is ongoing independent research. Publication status and a formal citation are pending. The [data attribution and scope](DATA_ATTRIBUTION_AND_SCOPE.md) record credits and reuse terms for mTSBench and the original datasets.
