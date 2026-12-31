"""ARCTIC -> the HOI grounding format read by mlp/data/hoi.py.

Needs smplx and chumpy (for the MANO .pkl files) and trimesh, which the `mlp` env does not have:

    conda activate hoir
    python prepare/arctic_hoi.py --arctic_root /path/to/ARCTIC --mano_dir /path/to/mano_v1_2/models

Writes, under datasets/arctic:
    arctic.json                    clip -> {path, duration, annotations: [{text, start, end}]}, in seconds
    splits/{train,test}.txt        s01-s09 without s03 (no public motion) / s10
    splits/{train,test}_fold{A,B,C}.txt
                                   unseen objects: s01-s09 without the fold's objects / its objects, all subjects
    splits/val_fold{A,B,C}.txt     s10 without the fold's objects: in neither of the two, for choosing settings
    preprocess/motions/<clip>.npz  world space, meters, 30 fps. Link 0 is the base link.
        hand_joints     [T, 2, 21, 3]  left, right; 16 MANO joints + 5 fingertips
        link_keypoints  [T, L, 3, 3]   three surface points per link
        base_rot        [T, 3, 3]
        base_trans      [T, 3]
        object          name in objects.npz
    preprocess/objects.npz         <object>: [L, 512] BPS of each link
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import smplx
import torch
import trimesh
from scipy.spatial.transform import Rotation

from hoi_geometry import link_bps, link_keypoints, sample_surface

FPS = 30
TRAIN_SUBJECTS = ["s01", "s02", "s04", "s05", "s06", "s07", "s08", "s09"]
TEST_SUBJECTS = ["s10"]
# Held-out objects by shape family, BimArt's folds
FOLDS = {
    "A": ("laptop", "notebook", "phone", "waffleiron"),  # two flat halves, level hinge
    "B": ("box", "capsulemachine", "ketchup", "mixer"),  # lid, cap or head on a bulky body
    "C": ("espressomachine", "microwave", "scissors"),  # vertical hinge
}
FINGERTIPS = [744, 320, 443, 554, 671]  # MANO vertices: thumb, index, middle, ring, pinky

OBJECT_TEXT = {"capsulemachine": "capsule machine", "espressomachine": "espresso machine", "waffleiron": "waffle iron"}
VERB_TEXT = {"cut": "cut with", "point": "point at", "type": "type on", "write": "write in"}


def query_text(verb, object_name, side):
    hands = "both hands" if side == "both" else f"the {side} hand"
    return f"{VERB_TEXT.get(verb, verb)} the {OBJECT_TEXT.get(object_name, object_name)} using {hands}.".capitalize()


def load_annotations(path, object_name, num_frames):
    """'40-59 grasp, both hands' (1-based, both ends included) -> text, start and end in seconds."""
    annotations = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        # The files contain "rigth hand", "left hnad", "both hand", "lift right hand" (no comma), ...
        start, end, verb, side = re.match(r"(\d+)-(\d+) (\w+),? (\w+) \w+\s*$", line).groups()
        side = {"rigth": "right"}.get(side, side)
        start, end = int(start), int(end)
        # Three lines run backwards. Swapping the ends is not safe: "160-116 grasp" precedes "116-138 lift"
        if start >= end:
            print(f"skipped {path.parent.parent.name}/{path.parent.name}: {line}")
            continue
        assert side in ("both", "left", "right") and 1 <= start and end <= num_frames, f"{path}: {line}"

        annotations.append({"text": query_text(verb, object_name, side), "start": (start - 1) / FPS, "end": end / FPS})
    return annotations


def load_object(folder):
    """BPS [2, 512] and rest-pose keypoints [2, 3, 3] of the base (bottom) and the moving (top) part."""
    mesh = trimesh.load(folder / "mesh.obj", process=False, maintain_order=True)
    verts = np.asarray(mesh.vertices) / 1000  # mm -> m
    part = np.array(json.loads((folder / "parts.json").read_text())).astype(int)  # 0: top, 1: bottom
    assert len(part) == len(verts), folder
    bps, keypoints = [], []
    for p in (1, 0):
        faces = mesh.faces[(part[mesh.faces] == p).all(1)]
        bps.append(link_bps(sample_surface(verts, faces)))
        keypoints.append(link_keypoints(verts[part == p]))
    return np.stack(bps), np.stack(keypoints)


def object_motion(state, keypoints):
    """ARCTIC object state [T, 7]: angle about the template's -z axis, axis-angle rotation, translation in mm."""
    base_rot = Rotation.from_rotvec(state[:, 1:4]).as_matrix()
    base_trans = state[:, 4:7] / 1000
    top_rot = base_rot @ Rotation.from_rotvec(state[:, :1] * np.array([[0, 0, -1.0]])).as_matrix()
    link_rot = np.stack([base_rot, top_rot], axis=1)  # [T, 2, 3, 3]
    # Both parts turn about the template's origin, which lies on the hinge
    world = np.einsum("tlij,lkj->tlki", link_rot, keypoints) + base_trans[:, None, None]
    return world, base_rot, base_trans


@torch.no_grad()
def hand_joints(params, layer, device):
    pose, rot, trans = (torch.as_tensor(params[k], dtype=torch.float32, device=device) for k in ("pose", "rot", "trans"))
    betas = torch.as_tensor(params["shape"], dtype=torch.float32, device=device).expand(len(pose), -1)
    out = layer(betas=betas, global_orient=rot, hand_pose=pose, transl=trans)
    return torch.cat([out.joints[:, :16], out.vertices[:, FINGERTIPS]], dim=1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arctic_root", type=Path, default="/data/lishiqi/art/ARCTIC")
    parser.add_argument("--mano_dir", type=Path, default="/home/lishiqi/mano_v1_2/models")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "datasets/arctic")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # ARCTIC's poses are relative to MANO's mean pose
    layers = {
        side: smplx.create(str(args.mano_dir / f"MANO_{side.upper()}.pkl"), "mano", use_pca=False,
                           is_rhand=side == "right", flat_hand_mean=False).to(args.device)
        for side in ("left", "right")
    }

    (args.out / "splits").mkdir(parents=True, exist_ok=True)
    objects, annotations = {}, {}
    for split, subjects in (("train", TRAIN_SUBJECTS), ("test", TEST_SUBJECTS)):
        clips = []
        for subject in subjects:
            for path in sorted((args.arctic_root / "description" / subject).glob("*/description.txt")):
                name = path.parent.name
                clip = f"{subject}/{name}"
                object_name = name.split("_")[0]
                raw = args.arctic_root / "raw_seqs" / subject
                state = np.load(raw / f"{name}.object.npy").astype(np.float64)
                hands = np.load(raw / f"{name}.mano.npy", allow_pickle=True).item()

                if object_name not in objects:
                    objects[object_name] = load_object(args.arctic_root / "meta/object_vtemplates" / object_name)
                links, base_rot, base_trans = object_motion(state, objects[object_name][1])
                joints = np.stack([hand_joints(hands[s], layers[s], args.device) for s in ("left", "right")], axis=1)
                assert len(joints) == len(links), clip

                out = args.out / "preprocess/motions" / f"{clip}.npz"
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez(out, hand_joints=joints.astype(np.float32), link_keypoints=links.astype(np.float32),
                         base_rot=base_rot.astype(np.float32), base_trans=base_trans.astype(np.float32),
                         object=object_name)
                annotations[clip] = {"path": clip, "duration": len(state) / FPS,
                                     "annotations": load_annotations(path, object_name, len(state))}
                clips.append(clip)
        (args.out / "splits" / f"{split}.txt").write_text("\n".join(clips) + "\n")
        print(f"{split}: {len(clips)} clips, {sum(len(annotations[c]['annotations']) for c in clips)} queries")

    for fold, held_out in FOLDS.items():
        unseen = {clip: clip.split("/")[1].split("_")[0] in held_out for clip in annotations}
        train = [c for c in annotations if not unseen[c] and c.split("/")[0] in TRAIN_SUBJECTS]
        val = [c for c in annotations if not unseen[c] and c.split("/")[0] in TEST_SUBJECTS]
        test = [c for c in annotations if unseen[c]]
        for split, clips in ((f"train_fold{fold}", train), (f"val_fold{fold}", val), (f"test_fold{fold}", test)):
            (args.out / "splits" / f"{split}.txt").write_text("\n".join(clips) + "\n")
            print(f"{split}: {len(clips)} clips, {sum(len(annotations[c]['annotations']) for c in clips)} queries")

    np.savez(args.out / "preprocess/objects.npz", **{k: bps for k, (bps, _) in objects.items()})
    (args.out / "arctic.json").write_text(json.dumps(annotations, indent=1))


if __name__ == "__main__":
    main()
