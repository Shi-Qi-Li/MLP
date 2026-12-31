"""hoi_gen -> the HOI grounding format read by mlp/data/hoi.py (see prepare/arctic_hoi.py for the files).

Uses hoi_gen's own URDF loader, so it needs yourdfpy besides arctic_hoi.py's packages:

    conda activate hoir
    python prepare/hoigen_hoi.py --hoigen_root /path/to/hoi_gen --motion_dir /path/to/hoi_gen_motion_data

Writes datasets/hoi_gen, all clips as training data:
    hoi_gen.json, splits/train.txt     every clip
    splits/train_1hinge.txt            clips where exactly one joint moves, a hinge
    splits/train_unrelated.txt         clips without the kinds of objects ARCTIC has, for its unseen-object folds
    splits/val.txt                     5% of train_unrelated, to see when pretraining converges
    splits/pretrain_{all,unrelated}.txt    train and train_unrelated without val
    preprocess/segments.jsonl          every segment with the note and the rule behind its verb

Links that do not move against the root link during the clip are merged into the base, links that move as one into one, so an
object is its base (link 0) plus its moving parts, like ARCTIC's. The world is turned into ARCTIC's (z up, person
facing -y). URDF root frames point anywhere, so the base link's axes are the world's in the first frame.
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import smplx
import torch
import yaml

from arctic_hoi import FPS, hand_joints, query_text
from hoi_geometry import link_bps, link_keypoints, sample_surface
from hoigen_text import clip_segments

TO_ARCTIC = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)  # +90 deg about x
# Catalog types close to an ARCTIC object: BimArt's lists for its folds (hoigen_near) and toaster ovens, besides
# the whole family of boxes
ARCTIC_KINDS = {"laptop", "binder", "flip_phone", "smartphone", "contact_grill", "bottle", "stand_mixer",
                "coffee_machine", "microwave", "scissors", "snips", "toaster_oven"}
RIGID_TOL = 1e-4      # m, and rotation matrix entries


def rigid_groups(poses):
    """[[link indices]] moving as one, the root link's group first. poses: [T, L, 4, 4] relative to the root."""
    groups = []
    for l in range(poses.shape[1]):
        for g in groups:
            relative = np.linalg.inv(poses[:, g[0]]) @ poses[:, l]
            if np.abs(relative - relative[0]).max() < RIGID_TOL:
                g.append(l)
                break
        else:
            groups.append([l])
    return groups


def process(job):
    """Everything but the hands, which need MANO on the GPU."""
    folder, args, row = job
    torch.set_num_threads(1)
    from hoi_gen.assets.urdf import load_object
    z = np.load(next((args.hoigen_root / "_DATA/hoi_gen_motion_data_mano" / folder).glob("*_mano.npz")))
    links = [str(n) for n in z["object_link_names"]]
    world = z["object_link_poses"].astype(np.float64)  # [T, L, 4, 4]
    assert int(z["fps"]) == FPS and np.allclose(world[:, 0], z["object_base_pose"], atol=1e-5), folder
    urdf = load_object(str(z["object_urdf"]))

    # Moving parts
    poses = np.linalg.inv(world[:, :1]) @ world
    groups = rigid_groups(poses)
    meshes = {links.index(n): m for n, m in urdf.link_meshes.items() if m.area > 0}
    groups = [g for g in groups if any(l in meshes for l in g)]
    if 0 not in groups[0]:  # the root link's group has no surface: the largest part is the base
        groups.sort(key=lambda g: -sum(meshes[l].area for l in g if l in meshes))
    base = world[:, groups[0][0]]
    base_rot = TO_ARCTIC @ base[:, :3, :3] @ (TO_ARCTIC @ base[0, :3, :3]).T
    base_trans = base[:, :3, 3] @ TO_ARCTIC.T
    bps, keypoints = [], []
    for group in groups:
        parts = [(meshes[l], l) for l in group if l in meshes]
        # The part as it stands in the first frame, in the world's axes
        place = [(world[0, l, :3, :3], world[0, l, :3, 3]) for _, l in parts]
        area = np.array([m.area for m, _ in parts])
        points = [sample_surface(m.vertices, np.asarray(m.faces), num=max(1, round(20000 * a / area.sum()))) @ R.T + t
                  for (m, _), (R, t), a in zip(parts, place, area)]
        verts = [np.asarray(m.vertices) @ R.T + t for (m, _), (R, t) in zip(parts, place)]
        bps.append(link_bps(np.concatenate(points) @ TO_ARCTIC.T))
        rest = link_keypoints(np.concatenate(verts))
        motion = world[:, group[0]] @ np.linalg.inv(world[0, group[0]])
        keypoints.append((np.einsum("tij,kj->tki", motion[:, :3, :3], rest) + motion[:, None, :3, 3]) @ TO_ARCTIC.T)

    # Segments
    with open(args.motion_dir / folder / "spec.yaml") as f:
        spec = yaml.load(f, Loader=yaml.CSafeLoader)
    kinds = {j.name: j.type for j in urdf.joints}
    joints = [str(n) for n in z["object_joint_names"]]
    qpos = {n: z["object_qpos"][:, i].astype(np.float64) for i, n in enumerate(joints)}
    segments = clip_segments(z["phase"], z["hand_state"], spec["phases"], row["object_name"].lower(),
                             row["interactions"], qpos, {n for n in joints if kinds[n] == "prismatic"},
                             keypoints[0].mean(1)[:, 2])
    moving = [kinds[n] for n in joints if np.ptp(qpos[n]) > 1e-3]
    hands = {side: {"pose": z[f"{side}_hand_pose"], "rot": z[f"{side}_global_orient"], "trans": z[f"{side}_transl"],
                    "shape": z[f"{side}_betas"]} for side in ("left", "right")}
    motion = dict(link_keypoints=np.stack(keypoints, axis=1).astype(np.float32), base_rot=base_rot.astype(np.float32),
                  base_trans=base_trans.astype(np.float32), object=folder)
    return folder, motion, np.stack(bps), hands, segments, moving in (["revolute"], ["continuous"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hoigen_root", type=Path, default="/data/lishiqi/art/hoi_gen")
    parser.add_argument("--motion_dir", type=Path, default="/data/lishiqi/art/hoi_gen_motion_data")
    parser.add_argument("--mano_dir", type=Path, default="/home/lishiqi/mano_v1_2/models")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "datasets/hoi_gen")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1, help="convert every n-th clip only (for testing)")
    args = parser.parse_args()
    sys.path.insert(0, str(args.hoigen_root))

    with open(args.hoigen_root / "_DATA/catalog.jsonl") as f:
        catalog = {r["uid"].replace("/", "__", 1): r for r in map(json.loads, f)}
    folders = sorted(p.parent.name for p in args.motion_dir.glob("*/spec.yaml"))[::args.stride]

    (args.out / "splits").mkdir(parents=True, exist_ok=True)
    (args.out / "preprocess/motions").mkdir(parents=True, exist_ok=True)
    annotations, objects, one_hinge, rules = {}, {}, [], Counter()
    with Pool(args.workers) as pool, open(args.out / "preprocess/segments.jsonl", "w") as log:
        # hoi_gen's poses are absolute, ARCTIC's are relative to MANO's mean pose
        layers = {side: smplx.create(str(args.mano_dir / f"MANO_{side.upper()}.pkl"), "mano", use_pca=False,
                                     is_rhand=side == "right", flat_hand_mean=True).to(args.device)
                  for side in ("left", "right")}
        jobs = ((folder, args, catalog[folder]) for folder in folders)
        for folder, motion, bps, hands, segments, is_one_hinge in pool.imap(process, jobs, chunksize=4):
            joints = np.stack([hand_joints(hands[s], layers[s], args.device) for s in ("left", "right")], axis=1)
            np.savez(args.out / "preprocess/motions" / f"{folder}.npz",
                     hand_joints=(joints @ TO_ARCTIC.T).astype(np.float32), **motion)
            objects[folder] = bps
            name = catalog[folder]["object_name"].lower()
            annotations[folder] = {
                "path": folder, "duration": len(joints) / FPS,
                "annotations": [{"text": query_text(seg["verb"], name, side), "start": seg["start"] / FPS,
                                 "end": seg["end"] / FPS} for seg in segments for side in seg["sides"]]}
            if is_one_hinge:
                one_hinge.append(folder)
            for seg in segments:
                rules[seg["rule"]] += 1
                log.write(json.dumps(dict(seg, clip=folder, object=name)) + "\n")

    np.savez(args.out / "preprocess/objects.npz", **objects)
    (args.out / "hoi_gen.json").write_text(json.dumps(annotations, indent=1))
    unrelated = [f for f in folders if catalog[f]["type"] not in ARCTIC_KINDS and catalog[f]["family"] != "boxes"]
    val = set(np.random.default_rng(0).choice(unrelated, round(0.05 * len(unrelated)), replace=False).tolist())
    for split, clips in (("train", folders), ("train_1hinge", one_hinge), ("train_unrelated", unrelated),
                         ("val", sorted(val)), ("pretrain_all", [f for f in folders if f not in val]),
                         ("pretrain_unrelated", [f for f in unrelated if f not in val])):
        (args.out / "splits" / f"{split}.txt").write_text("\n".join(clips) + "\n")
        print(f"{split}: {len(clips)} clips, {sum(len(annotations[c]['annotations']) for c in clips)} queries")
    print("segments per rule:", dict(rules.most_common()))


if __name__ == "__main__":
    main()
