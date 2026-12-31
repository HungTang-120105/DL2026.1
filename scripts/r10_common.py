"""Shared provenance guard for supplemental published-baseline comparisons."""

import hashlib
import json
from pathlib import Path


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def graph_hash(path):
    """Hash CSR contents independently of ZIP metadata and platform integer width."""
    import numpy as np
    import scipy.sparse as sp

    matrix = sp.load_npz(path).tocsr()
    digest = hashlib.sha256(np.asarray(matrix.shape, dtype="<i8").tobytes())
    for index in (matrix.indptr, matrix.indices):
        digest.update(index.astype("<i8").tobytes())
    digest.update(matrix.data.dtype.str.encode())
    digest.update(matrix.data.tobytes())
    return digest.hexdigest()


def verify_sources(frozen):
    for relative, expected in frozen["source_sha256"].items():
        if file_hash(relative) != expected:
            raise ValueError(f"Supplemental frozen source/data changed: {relative}")
    for relative, expected in frozen.get("graph_sha256", {}).items():
        if graph_hash(relative) != expected:
            raise ValueError(f"Supplemental frozen matrix changed: {relative}")


def check_supplemental_freeze(args, method):
    if getattr(args, "phase", "development") == "development":
        return None
    path = Path(args.freeze)
    if not path.exists():
        raise ValueError("Supplemental test inference requires a committed baseline freeze")
    frozen = json.loads(path.read_text())
    if args.seed not in frozen["seeds"] or method not in frozen["methods"]:
        raise ValueError("Unfrozen supplemental seed or method")
    actual = {k: v for k, v in vars(args).items() if k not in {"seed", "out", "phase", "freeze"}}
    if actual != frozen["methods"][method]["training_args"]:
        raise ValueError("Baseline configuration differs from supplemental freeze")
    verify_sources(frozen)
    return file_hash(path)
