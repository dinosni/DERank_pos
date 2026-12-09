# DERank_pos

Code and results for **DERank_pos**, an unsupervised graph-based keyword extraction model that adds token position information to DERank (community-entropy weighting on a sentence TF-IDF token network).

This repository accompanies a manuscript in preparation. It contains the data preparation scripts, the six model scripts, the model comparison script, the document selection lists, and the per-model results reported in the manuscript. Source code comments are written in Korean.

## Contents

| File or folder | Role |
|---|---|
| `download_Inspec_test.py` | Downloads Inspec test XML and references from a pinned commit of ake-datasets into `Inspec_test/` |
| `download_Inspec_test_csv.py` | Builds `Inspec_test.csv` from the same pinned commit |
| `261023_data_processing.py` | Stanza preprocessing of Inspec (`Inspec_test_processed.csv`) |
| `tm-textrank_grad_data_processing_KDIS_0330.py` | Earlier preprocessing script whose rules `261023_data_processing.py` follows (reference only, not needed to run) |
| `261025_prepare_Inspec.py` | Prepares Inspec documents, original token positions, and the document selection list |
| `261031_prepare_WWW.py` | Downloads and prepares WWW (`WWW_test/`) |
| `261120_prepare_DUC2001.py` | Downloads and prepares DUC-2001 (`DUC2001_test/`) |
| `261125_prepare_inputs.py` | Builds model inputs and gold-label files in `261125_입력/` |
| `261125_TextRank.py`, `261125_MGRank.py`, `261125_PositionRank.py`, `261125_MultipartiteRank.py`, `261125_DERank.py`, `261125_DERank_pos.py` | Model scripts. Each writes predictions and per-document F1 to `261125_모델별_결과/<model>/` |
| `261125_compare_models.py` | Combines results, runs the paired bootstrap (20,000 resamples, seed 20261120), and builds the comparison tables |
| `261125_DERank_pos_freeze.json` | Frozen specification and SHA-256 of `261125_DERank_pos.py` |
| `*_min15_selection.csv` | Documents used in the manuscript (Inspec 456, WWW 1226, DUC-2001 303) |
| `261125_모델별_결과/` | Results reported in the manuscript: top-15 predicted stems per document, per-document F1, summaries, and contribution estimates |

## Data

The datasets are **not redistributed** here. The preparation scripts download Inspec, WWW, and DUC-2001 from
[boudinfl/ake-datasets](https://github.com/boudinfl/ake-datasets) at commit `0395f120f8505405dc6f8fc04eefffabfd920918`.
Please follow the terms of that repository and of the original datasets.

## Requirements

Python 3.10.9 and the package versions in `requirements.txt`. The Stanza English models (`tokenize,mwt,pos,lemma`) are downloaded by Stanza on first use.

```
pip install -r requirements.txt
```

## Paths

Several scripts set the working folder to `D:\대학원\논문\journal`. Before running, change these lines to the folder where you cloned this repository:

| Script | Line(s) |
|---|---|
| `download_Inspec_test_csv.py` | 19 |
| `261023_data_processing.py` | 24, 25 |
| `261025_prepare_Inspec.py` | 13 |
| `261125_prepare_inputs.py` | 16 |
| `261125_TextRank.py`, `261125_PositionRank.py`, `261125_MultipartiteRank.py`, `261125_DERank_pos.py` | 43 |
| `261125_DERank.py` | 40 |
| `261125_MGRank.py` | 45 |
| `261125_compare_models.py` | 26 |

`download_Inspec_test.py`, `261031_prepare_WWW.py`, and `261120_prepare_DUC2001.py` use the folder that contains the script.

`261125_DERank_pos.py` is frozen. Its SHA-256 is recorded in `261125_DERank_pos_freeze.json`; changing only the `ROOT` line changes the hash but not the model computation.

## Run order

```
python download_Inspec_test.py
python download_Inspec_test_csv.py
python 261023_data_processing.py
python 261025_prepare_Inspec.py
python 261031_prepare_WWW.py
python 261120_prepare_DUC2001.py
python 261125_prepare_inputs.py
python 261125_TextRank.py
python 261125_MGRank.py
python 261125_PositionRank.py
python 261125_MultipartiteRank.py
python 261125_DERank.py
python 261125_DERank_pos.py
python 261125_compare_models.py
```

The preparation scripts rewrite the `*_min15_selection.csv` files. The copies in this repository record the documents used in the manuscript and can be used to check the regenerated lists.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licenses.

## Prior work

DERank: Lee YD. A study on a network-based keyword extraction algorithm using community detection [dissertation]. Busan: Pusan National University; 2026. Korean. Available from: https://dcollection.pusan.ac.kr/srch/srchDetail/000000173697
