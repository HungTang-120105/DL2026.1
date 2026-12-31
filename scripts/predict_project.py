"""Predict with the portable CET checkpoint on its reproducible benchmark support."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from r10_common import file_hash

from dga.data import load
from dga.evidence_transport import EvidenceTransport, TransportGraph, candidate_logits
from dga.protocol import make_split


def load_checkpoint(path, device="cpu"):
    record = json.loads(Path(path).read_text())
    if record["schema"] != 1 or record["mode"] != "local":
        raise ValueError("Unsupported checkpoint schema/mode")
    for source, expected in record["prediction_sources"].items():
        if file_hash(source) != expected:
            raise ValueError("Prediction source/data changed: " + source)
    model = EvidenceTransport("local").to(device)
    model.load_state_dict(
        {
            name: torch.tensor(value, dtype=torch.float32, device=device)
            for name, value in record["state_dict"].items()
        },
        strict=True,
    )
    model.eval()
    return model, record


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model, record = load_checkpoint(args.checkpoint, args.device)
    dg, dd, gg = load(record["data"])
    split = make_split(dg, dd, record["seed"], "standard")
    diseases = pd.read_csv(Path(record["data"]) / "diseases.csv")
    genes = pd.read_csv(Path(record["data"]) / "genes.csv")["id"].tolist()
    mapping = {name: index for index, name in enumerate(diseases["id"])}
    query = int(args.disease) if args.disease.isdigit() else mapping[args.disease]
    graph = TransportGraph(split.train, dd, gg, args.device)
    scores = candidate_logits(model(graph, [query]), graph.known([query], args.device))[0]
    excluded = split.train + split.val if args.exclude == "train_val" else split.train
    scores[excluded.getrow(query).indices] = -torch.inf
    ranking = torch.argsort(scores, descending=True, stable=True)[: args.topk].cpu().tolist()
    output = dict(
        disease=diseases.iloc[query].to_dict(),
        seed=record["seed"],
        training_degree=int(split.train.getrow(query).nnz),
        excluded=args.exclude,
        predictions=[
            dict(rank=i + 1, gene=genes[g], score=float(scores[g])) for i, g in enumerate(ranking)
        ],
        scope="Reproducible retrospective benchmark inference; support is the checkpoint's fixed training split, not all available associations. Score is model evidence, not clinical probability.",
        checkpoint_sha256=file_hash(args.checkpoint),
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(output, indent=2) + "\n")
    else:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/cet_seed111.json")
    parser.add_argument("--disease", required=True, help="DOID or integer benchmark disease index")
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--exclude", choices=["train", "train_val"], default="train_val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out")
    run(parser.parse_args())
