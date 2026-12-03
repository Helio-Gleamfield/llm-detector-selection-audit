# Derived-result attribution and reproduction scope

Checked on 2026-11-09. This is a locally prepared research-audit artifact, not a remote publication or a new grant of rights in upstream material. The export is limited to this study's computed candidate AP, saved canonical selections, missingness/completion states, anonymous cohort/group identifiers, protocol metadata, and saved out-of-fold performance results. It excludes waveforms, network packets, original per-sample labels, numerical input summaries, provider response bodies, account evidence, credentials, private paths and reviewer correspondence.

The reproduction boundary starts with the frozen candidate-AP tables and saved decisions. It does not regenerate the original labels, fit detectors from raw signals, train Ridge, obtain new LLM responses or establish a fresh independent test cohort. Historical supervision and label-aware diagnostics are identified separately. Unknown or unavailable evidence must retain an explicit status rather than a substituted successful result.

## Source facts and attribution

The [mTSBench authors' dataset card](https://huggingface.co/datasets/PLAN-Lab/mTSBench/blob/main/README.md), verified revision `8dea9af`, identifies a CC BY-NC 4.0 dataset-card license and says the source datasets retain their own licenses. Cite Xiaona Zhou, Constantin Brif and Ismini Lourentzou, *mTSBench: Benchmarking Multivariate Time Series Anomaly Detection and Model Selection at Scale*, TMLR 2026 ([technical version](https://arxiv.org/abs/2506.21550v2)). A missing local LICENSE file is not by itself a prohibition, and the card is not a blanket replacement for each original source's conditions.

The historical external cohort uses the following sources:

- [Daphnet Freezing of Gait, UCI dataset 245](https://archive.ics.uci.edu/dataset/245/daphnet%2Bfreezing%2Bof%2Bgait): the original repository identifies CC BY 4.0. Credit Daniel Roggen, Meir Plotnik and Jeff Hausdorff; DOI [10.24432/C56K78](https://doi.org/10.24432/C56K78).
- [OPPORTUNITY Activity Recognition, UCI dataset 226](https://archive.ics.uci.edu/dataset/226/opportunity%2Bactivity%2Brecognition): the original repository identifies CC BY 4.0. Credit Daniel Roggen, Alberto Calatroni, Long-Van Nguyen-Dinh, Ricardo Chavarriaga and Hesam Sagha; DOI [10.24432/C5M027](https://doi.org/10.24432/C5M027).
- [MIT-BIH Arrhythmia Database v1.0.0, PhysioNet](https://physionet.org/content/mitdb/1.0.0/): Open Data Commons Attribution License v1.0 is stated on its project page. Credit George Moody and Roger Mark; DOI [10.13026/C2F305](https://doi.org/10.13026/C2F305), with the original database publication specified by PhysioNet. The derived benchmark flags and AP are research evaluation quantities, not diagnoses.
- [GutenTAG, original authors' repository](https://github.com/TimeEval/GutenTAG): the software is MIT licensed; its README supplies the TimeEval citation (Wenig, Schmidl and Papenbrock, PVLDB 2022, DOI [10.14778/3554821.3554873](https://doi.org/10.14778/3554821.3554873)). This artifact exports study results on the saved synthetic benchmark, not the generator's source or newly generated signals.

The development cohort has eight recorded sources: CalIt2, CIC-IDS-2017 (`cicids`), Exathlon, MSL, PSM, SMAP, SMD and Metro. The mTSBench card records CC BY 4.0 for CalIt2/PSM/Metro, BSD 3-Clause for MSL/SMAP, MIT for SMD, and a citation requirement for CIC-IDS-2017. These are author-card descriptions; this package does not redistribute those raw datasets or relicense them.

Two original sources need more precise wording than a blanket permissive-license label:

- [CIC-IDS2017, University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2017.html): its License section describes research availability and asks for the Sharafaldin, Lashkari and Ghorbani ICISSP 2018 citation. It does not name a Creative Commons license there. This artifact contains no packet captures, network addresses or flow records.
- [Exathlon, original authors' repository](https://github.com/exathlonbenchmark/exathlon): the repository code displays Apache 2.0, but its separate **Data License** section states CC BY-NC-SA 4.0. The original source's explicit distinction takes precedence over reading the mTSBench table's Apache entry as a raw-data grant. Credit Jacob, Song, Stiegler, Rad, Diao and Tatbul, PVLDB 14(11), 2021. No raw Exathlon traces are copied here.

## What is and is not cleared by this notice

The locally prepared export provides the authors' derived performance facts for noncommercial research verification, with the above attribution and retained source conditions. It makes no claim that all original datasets, input features, labels or generator code can be redistributed under a new common license. Any later raw-data distribution, new licensing of author code, commercial reuse or remote publication needs its own appropriate review. Source-version matching to every upstream raw download is outside this cached-result replay; original file hashes and private provenance remain in the complete project.

## Reference Track

All links above were actually consulted in this revision. Only first-party dataset cards, original dataset repositories and the authors' paper record were used for the licensing/source statements. Search aggregators and third-party license summaries were not relied on. This notice records observed terms and the export's limits; it is not a legal certification of every possible downstream use.
