import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.utils.data as data
from hydra.utils import instantiate

from mlp.data.abstract_dataset import AbstractDataset

FPS = 30


def create_loaders(split, data_config):
    dsets, L = {}, {}
    for dt in split:
        dsets[dt] = instantiate(data_config, split=dt)
        steps = data_config["steps_per_epoch"] if dt == "train" else None
        # Equal steps for training sets of different sizes: an epoch draws `steps` batches, without
        # repeating a query before all have been drawn
        sampler = data.RandomSampler(dsets[dt], num_samples=steps * data_config["batch_size"]) if steps else None
        L[dt] = data.DataLoader(
            dsets[dt],
            batch_size=data_config["batch_size"],
            num_workers=data_config["num_workers"],
            shuffle=dt == "train" and sampler is None,
            sampler=sampler,
            collate_fn=dsets[dt].collate_fn,
            drop_last=dt == "train",
        )
    return dsets, L


def velocity(x):
    """Per-second change since the previous frame; the first frame repeats the second one's."""
    v = np.diff(x, axis=0) * FPS
    return np.concatenate([v[:1], v])


def clip_features(motion):
    """Per-frame inputs of a whole clip (see prepare/arctic_hoi.py for the stored arrays).

    Returns:
        motion_feats [T, 270]: hand joint positions (126) and velocities (126),
                               base keypoint positions (9) and velocities (9)
        link_feats [T, L, 18]: base-relative surface keypoint positions (9) and velocities (9)
    """
    hands, links = motion["hand_joints"], motion["link_keypoints"]
    base_rot, base_trans = motion["base_rot"], motion["base_trans"]
    T, L = links.shape[:2]

    # The origin is the object's position in the first frame of the entire clip, not of the window
    origin = base_trans[0]
    hands = (hands - origin).reshape(T, 126)
    base = (links[:, 0] - origin).reshape(T, 9)
    motion_feats = np.concatenate([hands, velocity(hands), base, velocity(base)], axis=1)

    # In the base link's frame only the articulation is left, the object's global motion is not
    local = np.einsum("tji,tlkj->tlki", base_rot, links - base_trans[:, None, None]).reshape(T, L, 9)
    link_feats = np.concatenate([local, velocity(local)], axis=2)
    return motion_feats.astype(np.float32), link_feats.astype(np.float32)


class HOIGroundingDataset(AbstractDataset):
    """Bimanual articulated HOI clips with text queries.

    Each item is one query and one `window`-frame window that contains the whole queried segment:
    a random one in training, a fixed one per query in testing.

    Args:
        sources: split -> folders under `datapath`. Each has <folder>.json, splits/<split>.txt,
            preprocess/objects.npz and preprocess/motions/. "folder:name" reads splits/<name>.txt instead.
        training_checked: label all segments with the query's text, not only the queried one.
    """

    def __init__(self, datapath, sources, window, batch_size, training_checked=False,
                 split="train", debug=False, **kwargs):
        super().__init__()
        self.split = split
        self.window = window
        self.training_checked = training_checked

        self.motion, self.link, self.bps, self.queries = {}, {}, {}, []
        for source in sources[split]:
            source, _, split_file = source.partition(":")
            root = os.path.join(datapath, source)
            with open(os.path.join(root, f"{source}.json")) as f:
                anns = json.load(f)
            with open(os.path.join(root, "splits", f"{split_file or split}.txt")) as f:
                clips = f.read().split()
            objects = np.load(os.path.join(root, "preprocess/objects.npz"))
            for clip in clips:
                key = f"{source}/{clip}"
                motion = np.load(os.path.join(root, "preprocess/motions", f"{anns[clip]['path']}.npz"))
                self.motion[key], self.link[key] = clip_features(motion)
                self.bps[key] = objects[str(motion["object"])]

                segments = defaultdict(list)
                for ann in anns[clip]["annotations"]:
                    segments[ann["text"]].append((round(ann["start"] * FPS), round(ann["end"] * FPS)))
                for text, spans in segments.items():
                    for span in spans:
                        self.queries.append({"clip": key, "text": text, "span": span, "same_text": spans})
            if debug:
                self.queries = self.queries[:batch_size]

        rng = np.random.default_rng(0)
        self.test_starts = [rng.integers(*self._start_range(q)) for q in self.queries]
        self.num_instances = len(self.queries)
        print(f"{split}: {len(self.motion)} clips, {self.num_instances} queries")

    def _start_range(self, query):
        """Window starts [low, high) that keep the queried segment inside the window."""
        start, end = query["span"]
        T = len(self.motion[query["clip"]])
        assert end - start <= self.window, query
        return max(0, end - self.window), min(start, max(0, T - self.window)) + 1

    def __getitem__(self, idx):
        query = self.queries[idx]
        if self.split == "train":
            begin = int(torch.randint(*self._start_range(query), (1,)))
        else:
            begin = self.test_starts[idx]
        motion = self.motion[query["clip"]][begin:begin + self.window]
        link = self.link[query["clip"]][begin:begin + self.window]
        nfeats = len(motion)

        span = (query["span"][0] - begin, query["span"][1] - begin)
        # Other segments with the same text also answer the query if at least half of them is visible
        checked = []
        for start, end in query["same_text"]:
            s, e = max(start - begin, 0), min(end - begin, nfeats)
            if 2 * (e - s) >= end - start:
                checked.append((s, e))

        # One feature per frame: the labels need no conversion from seconds to snippets
        h_label, s_label, e_label = np.zeros(nfeats, dtype=np.int64), np.zeros(nfeats), np.zeros(nfeats)
        targets = checked if self.training_checked else [span]
        for s, e in targets:
            h_label[s:e] = 1
            s_label[s] += 1 / len(targets)
            e_label[e - 1] += 1 / len(targets)

        return {
            "mids": query["clip"],
            "qids": str(idx),
            "timestamps": [span[0] / FPS, span[1] / FPS],  # seconds from the window's start
            "timestamps_ckd": [[s / FPS, e / FPS] for s, e in checked],
            "duration": nfeats / FPS,
            "query": query["text"],
            "nfeats": torch.FloatTensor([nfeats]),
            "motion_feats": torch.from_numpy(motion),  # [T, 270]
            "motion_masks": torch.ones(nfeats, dtype=torch.bool),
            "link_feats": torch.from_numpy(link),  # [T, L, 18]
            "link_bps": torch.from_numpy(self.bps[query["clip"]]),  # [L, 512]
            "grounding_h_labels": torch.IntTensor(h_label),
            "grounding_s_labels": torch.FloatTensor(s_label),
            "grounding_e_labels": torch.FloatTensor(e_label),
        }

    def collate_fn(self, items):
        batch = {k: [item[k] for item in items] for k in items[0]}
        batch["nfeats"] = torch.cat(batch["nfeats"])
        for k in ("motion_feats", "motion_masks", "grounding_h_labels", "grounding_s_labels", "grounding_e_labels"):
            batch[k] = torch.nn.utils.rnn.pad_sequence(batch[k], batch_first=True)

        # Objects differ in their number of links
        B, T = batch["motion_masks"].shape
        L = max(len(bps) for bps in batch["link_bps"])
        link_feats = torch.zeros(B, T, L, batch["link_feats"][0].shape[-1])
        link_bps = torch.zeros(B, L, batch["link_bps"][0].shape[-1])
        link_masks = torch.zeros(B, L, dtype=torch.bool)
        for i, (feats, bps) in enumerate(zip(batch["link_feats"], batch["link_bps"])):
            link_feats[i, :feats.shape[0], :feats.shape[1]] = feats
            link_bps[i, :len(bps)] = bps
            link_masks[i, :len(bps)] = True
        batch.update(link_feats=link_feats, link_bps=link_bps, link_masks=link_masks)
        return batch
