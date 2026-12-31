"""Step 1 (mlp env): predictions of the compared methods on the unseen-object folds -> candidate examples.

    python qualitative/predict.py

Writes, under outputs/qualitative:
    predictions.json   every test query: its window, ground truth, and each method's top-1 span per seed
    candidates.json    queries where the last method finds the segment and the first one does not, for every
                       seed, best first. The figure shows the first seed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mlp.base import common_functions as cmf  # NOQA
from mlp.data.hoi import FPS  # NOQA
from mlp.utils.eval_utils import compute_tiou  # NOQA

FOLDS = "ABC"
# method -> run folder of each seed; the first seed is the one the figure shows.
# These are the 100-epoch runs of the README's table
RUNS = {
    "arctic_only": ["arctic_unseen_v2/arctic_only/fold{fold}",
                    "arctic_unseen/arctic_only/fold{fold}/seed1",
                    "arctic_unseen/arctic_only/fold{fold}/seed1234"],
    "hoi_gen": ["arctic_unseen_v2/ft_all_10k/fold{fold}",
                "arctic_unseen_v2/ft_all_10k_seed1/fold{fold}",
                "arctic_unseen_v2/ft_all_10k_seed1234/fold{fold}"],
}


def load_config(run):
    config = OmegaConf.load(run / ".hydra/config.yaml")
    # The saved paths are resolved by Hydra at run time, which is not running here
    config.path = {"datasets": str(ROOT / "datasets"), "deps": str(ROOT / "deps"), "code_dir": str(ROOT),
                   "working_dir": "", "glove_dir": "", "vocab_path": ""}
    return config


@torch.no_grad()
def predict(run, ckpt, loader):
    """Top-1 span [start, end) of every test query, in frames of its window."""
    net, _ = cmf.factory_model(load_config(run), loader.dataset)
    net.load_checkpoint(run / "checkpoints" / ckpt / "ckpt.pkl", True)
    net.eval_mode()

    spans = []
    for batch in loader:
        inputs, _ = net.prepare_batch(batch)
        out = net.forward_only(inputs, "Test")["net_output"]
        start, end = net.extract_index(out["grounding_start_loc"], out["grounding_end_loc"])
        spans.append(torch.stack([start[:, 0], end[:, 0] + 1], dim=1).cpu().numpy())
    return np.concatenate(spans)


def rank_candidates(queries, min_iou, max_iou):
    """Queries where the last method has IoU >= min_iou and the first one IoU <= max_iou for every seed."""
    baseline, ours = list(RUNS)[0], list(RUNS)[-1]
    kept = [q for q in queries if min(q["iou"][ours]) >= min_iou and max(q["iou"][baseline]) <= max_iou]
    kept.sort(key=lambda q: np.mean(q["iou"][baseline]) - np.mean(q["iou"][ours]))
    # A clip repeats its actions: the same text again is nearly the same example
    seen, unique = set(), []
    for q in kept:
        if (q["clip"], q["text"]) not in seen:
            seen.add((q["clip"], q["text"]))
            unique.append(q)
    return unique


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="latest", help="model_best was picked on the test set")
    parser.add_argument("--min_iou", type=float, default=0.6)
    parser.add_argument("--max_iou", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/qualitative")
    args = parser.parse_args()

    queries, recall = [], {m: np.zeros((len(FOLDS), len(runs))) for m, runs in RUNS.items()}
    for f, fold in enumerate(FOLDS):
        # All runs of a fold are tested on the same queries and windows
        config = load_config(ROOT / "outputs" / RUNS["arctic_only"][0].format(fold=fold))
        dsets, loaders = cmf.get_loader(cmf.get_dataset(config.data.dataname), split=["test"], data_config=config.data)
        dset = dsets["test"]
        rows = []
        for i, (query, begin) in enumerate(zip(dset.queries, dset.test_starts)):
            item, begin = dset[i], int(begin)
            # gt: all segments that answer the query, as in the *_ckd metrics
            rows.append({"id": f"{fold}{i:04d}", "clip": query["clip"].split("/", 1)[1], "text": query["text"],
                         "window": [begin, begin + len(item["motion_feats"])],
                         "gt": [[begin + round(t * FPS) for t in span] for span in item["timestamps_ckd"]],
                         "pred": {m: [] for m in RUNS}, "iou": {m: [] for m in RUNS}})
        for method, runs in RUNS.items():
            for s, run in enumerate(runs):
                run = ROOT / "outputs" / run.format(fold=fold)
                assert load_config(run).data.sources.test == config.data.sources.test, run
                for row, (start, end) in zip(rows, predict(run, args.ckpt, loaders["test"]).tolist()):
                    pred = [row["window"][0] + start, row["window"][0] + end]
                    row["pred"][method].append(pred)
                    row["iou"][method].append(max(compute_tiou(pred, gt) for gt in row["gt"]))
                recall[method][f, s] = 100 * np.mean([row["iou"][method][s] >= 0.5 for row in rows])
        queries += rows

    candidates = rank_candidates(queries, args.min_iou, args.max_iou)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.json").write_text(json.dumps(queries))
    (args.out / "candidates.json").write_text(json.dumps(candidates, indent=1))

    print("\nAny-match R@1 (IoU 0.5), rows: folds, columns: seeds")
    for method, r in recall.items():
        print(f"{method}: {np.mean([np.array(q['iou'][method]) >= 0.5 for q in queries]) * 100:.1f} over all queries")
        print(r.round(2))
    # How typical the candidates are: count the opposite cases with the same thresholds
    baseline, ours = (np.array([q["iou"][m] for q in queries]) for m in (list(RUNS)[0], list(RUNS)[-1]))
    print(f"{((ours.min(1) >= args.min_iou) & (baseline.max(1) <= args.max_iou)).sum()} queries of {len(queries)} "
          f"where the last method wins for every seed, {len(candidates)} after removing repeats; "
          f"{((baseline.min(1) >= args.min_iou) & (ours.max(1) <= args.max_iou)).sum()} where the first one does")


if __name__ == "__main__":
    main()
