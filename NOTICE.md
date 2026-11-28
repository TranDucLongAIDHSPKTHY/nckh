# Code and data sources

## Code

- `taxsem/models/lightgcn.py`, `taxsem/models/simgcl.py`, `taxsem/nn/losses.py` and `taxsem/nn/graph.py` are copied or
  adapted from **ID-GRec** by Yi Zhang et al. (https://github.com/BlueGhostYi/ID-GRec, commit 85a2b15), with the authors'
  permission.
  - Related paper: Y. Zhang, Y. Zhang, L. Sang, V. S. Sheng, "Simplify to the Limit! Embedding-less Graph Collaborative
    Filtering for Recommender Systems", ACM TOIS 43(1), 2025, doi:10.1145/3701230.
  - Email from Yi Zhang, 13/11/2026: "We are happy to grant permission to use, modify, and publicly redistribute the
    portions of the ID-GRec for which we hold the relevant rights, for non-commercial research purposes, provided that
    appropriate attribution is given to the ID-GRec framework and the relevant publications." The code derived from
    ID-GRec is used only for these purposes and under these conditions.
  - Changes per file:
    - `lightgcn.py`, `simgcl.py`: import paths only; the `Trainer` class is removed;
    - `losses.py`: verbatim;
    - `graph.py`: `convert_sp_mat_to_sp_tensor` is verbatim. `sparse_adjacency_matrix` uses no cache and is built with
      `sp.bmat`; the resulting matrix is identical to the original (test in `tests/test_models.py`).
  - `taxsem/nn/backbones.py` converts the adjacency matrix to a torch CSR tensor for speed.
- Models: LightGCN (X. He et al., SIGIR 2020, doi:10.1145/3397271.3401063); SimGCL (J. Yu et al., SIGIR 2022,
  doi:10.1145/3477495.3532110).
- Everything else (data, taxonomy, evaluation, the TaxPrior method, controls, protocol, statistics) is written by the
  research group. The split algorithm and the within-group ranking endpoint follow the conventions of a companion study
  of the group (protocol section 14); the code here is its own.

## Data

- Amazon-Book: the public preprocessed release of LightGCN (https://github.com/gusye1234/LightGCN-PyTorch,
  `data/amazon-book`).
- Video Games and Arts-Crafts-Sewing: Amazon Review Data 2018 (J. Ni, J. Li, J. McAuley, EMNLP 2019), 5-core files
  `Video_Games_5.json.gz` and `Arts_Crafts_and_Sewing_5.json.gz`.
- Category metadata in three releases from McAuley Lab (UCSD):
  - 2014: R. He, J. McAuley, WWW 2016; J. McAuley et al., SIGIR 2015;
  - 2018: Ni et al., 2019;
  - 2023: Y. Hou et al., "Bridging Language and Items for Retrieval and Recommendation", 2024.
- Download: https://mcauleylab.ucsd.edu/public_datasets/data/. Research use only. The Amazon data may not be
  redistributed, so the repository ships no data; rebuild it with `python -m taxsem.data.prepare` and compare the hashes
  in the manifests.
- `scripts/download_data.py` fetches every file from these sources (exact URLs in the script; Amazon-Book pinned to
  LightGCN-PyTorch commit ae21737) and checks it against the SHA-256 of the file used in the study. The 2014 metadata
  comes from McAuley Lab (`amazon/categoryFiles/`); the 2014 files of the SNAP mirror (snap.stanford.edu) are another
  version and are not used.
