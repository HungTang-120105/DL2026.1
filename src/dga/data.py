"""Process author-released data; never construct side graphs from DG labels."""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer


def sha256(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def topk(matrix, k):
    matrix = matrix.tocsr(copy=True)
    for i in range(matrix.shape[0]):
        start, end = matrix.indptr[i : i + 2]
        if end - start > k:
            bad = np.argpartition(matrix.data[start:end], -k)[:-k]
            matrix.data[start + bad] = 0
    matrix.eliminate_zeros()
    return matrix


def prepare(raw, out, min_score=0.1):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # These are pickles from the pinned author repository; do not load untrusted replacements.
    with (raw / "DO_data/do_graph.pkl").open("rb") as f:
        ontology = pickle.load(f)
    with (raw / "HumanNet_data/humannet_graph_common.pkl").open("rb") as f:
        gene_graph = pickle.load(f)
    frame = pd.read_csv(raw / "Dis2Gene.tsv", sep="\t")
    pairs = frame.loc[frame.score >= min_score, ["DOID", "geneSymbol"]].drop_duplicates()
    pairs = pairs[pairs.DOID.isin(ontology) & pairs.geneSymbol.isin(gene_graph)]
    diseases = sorted(pairs.DOID.unique())
    genes = sorted(
        gene_graph.nodes()
    )  # Entire HumanNet candidate universe, including unlabelled genes.
    di, gi = {v: i for i, v in enumerate(diseases)}, {v: i for i, v in enumerate(genes)}
    dg = sp.csr_matrix(
        (np.ones(len(pairs), dtype=np.float32), (pairs.DOID.map(di), pairs.geneSymbol.map(gi))),
        shape=(len(diseases), len(genes)),
    )
    terms = sorted(ontology)
    ti = {v: i for i, v in enumerate(terms)}
    # Child -> parent edges: ancestors are descendants in this directed NetworkX representation.
    rr, cc = [], []
    for d in diseases:
        ancestors = nx.descendants(ontology, d) | {d}
        rr.extend([di[d]] * len(ancestors))
        cc.extend(ti[t] for t in ancestors)
    features = sp.csr_matrix(
        (np.ones(len(rr), dtype=np.float32), (rr, cc)), shape=(len(diseases), len(terms))
    )
    features = TfidfTransformer().fit_transform(features).astype(np.float32)
    similarity = features @ features.T
    similarity.setdiag(0)
    similarity.eliminate_zeros()
    dd = topk(similarity, 10)
    dd = dd.maximum(dd.T)
    gg = nx.to_scipy_sparse_array(gene_graph, nodelist=genes, dtype=np.float32, format="csr")
    gg = sp.csr_matrix(gg.maximum(gg.T))
    gg.setdiag(0)
    gg.eliminate_zeros()
    gg.data[:] = 1  # Author release is unweighted.
    for name, mat in [("dg", dg), ("dd", dd), ("gg", gg), ("disease_features", features)]:
        sp.save_npz(out / (name + ".npz"), mat)
    pd.DataFrame(
        {"id": diseases, "name": [ontology.nodes[d].get("label", d) for d in diseases]}
    ).to_csv(out / "diseases.csv", index=False)
    pd.DataFrame({"id": genes}).to_csv(out / "genes.csv", index=False)
    metadata = dict(
        min_score=min_score,
        diseases=len(diseases),
        genes=len(genes),
        dg_edges=int(dg.nnz),
        dd_directed_edges=int(dd.nnz),
        gg_directed_edges=int(gg.nnz),
        raw_rows=len(frame),
        unique_raw_pairs=len(frame[["DOID", "geneSymbol"]].drop_duplicates()),
        source_hashes={
            str(p.relative_to(raw)): sha256(p) for p in sorted(raw.rglob("*")) if p.is_file()
        },
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps({k: v for k, v in metadata.items() if k != "source_hashes"}, indent=2))


def load(path):
    path = Path(path)
    return tuple(sp.load_npz(path / (name + ".npz")).tocsr() for name in ["dg", "dd", "gg"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/gdas_ot")
    p.add_argument("--out", default="data/processed/gdas_ot_01")
    p.add_argument("--min-score", type=float, default=0.1)
    a = p.parse_args()
    prepare(a.raw, a.out, a.min_score)
