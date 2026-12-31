"""Step 2 (an env with smplx, chumpy and trimesh, e.g. hoir): keyframe meshes of the examples.

    python qualitative/meshes.py                      # all candidates
    python qualitative/meshes.py --ids C0411 A1250    # any query of predictions.json

Writes outputs/qualitative/examples/<id>/{example.json, meshes.npz}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import smplx
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prepare"))

from arctic_hoi import object_motion  # NOQA


def pick_keyframes(window, gt, preds, num):
    """`num` frames: the middle of every ground-truth segment, then of every prediction that contains no
    keyframe yet, then the middle of the largest remaining gap. Segments last about 1 s of a 12 s
    window, so evenly spaced frames would miss most of them."""
    frames = sorted((s + e) // 2 for s, e in gt)
    for s, e in preds:
        if not any(s <= f < e for f in frames):
            frames.append((s + e) // 2)
    while len(frames) < num:
        frames.sort()
        # Mirrored at both ends: a keyframe stands for the time around it, so the border counts double
        knots = [2 * window[0] - frames[0], *frames, 2 * window[1] - frames[-1]]
        gap = int(np.argmax(np.diff(knots)))
        if gap == 0:
            frames.append((window[0] * 2 + frames[0]) // 3)
        elif gap == len(frames):
            frames.append((window[1] * 2 + frames[-1]) // 3)
        else:
            frames.append((knots[gap] + knots[gap + 1]) // 2)
    return sorted(frames)


def close_wrist(faces):
    """MANO's mesh is open at the wrist. Fan triangles over the boundary loop, without new vertices."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    directed = {(a, b) for a, b in edges.tolist()}
    # The cap runs along each boundary edge the other way round
    following = {b: a for a, b in directed if (b, a) not in directed}
    loop = [next(iter(following))]
    while following[loop[-1]] != loop[0]:
        loop.append(following[loop[-1]])
    assert len(loop) == len(following)
    return np.concatenate([faces, [[loop[0], a, b] for a, b in zip(loop[1:-1], loop[2:])]])


@torch.no_grad()
def hand_vertices(params, frames, layer):
    pose, rot, trans = (torch.as_tensor(params[k][frames], dtype=torch.float32) for k in ("pose", "rot", "trans"))
    betas = torch.as_tensor(params["shape"], dtype=torch.float32).expand(len(pose), -1)
    return layer(betas=betas, global_orient=rot, hand_pose=pose, transl=trans).vertices.numpy()


def load_part(path):
    """Vertices in meters and faces of one part's scan. The features come from mesh.obj, a coarse mesh of
    both parts in the same frame (about 1 mm apart), which has no clean edge between them."""
    mesh = trimesh.load(path, process=False, force="mesh")
    return np.asarray(mesh.vertices) / 1000, np.asarray(mesh.faces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="default: all of candidates.json")
    parser.add_argument("--num_frames", type=int, default=8)
    parser.add_argument("--arctic_root", type=Path, default="/data/lishiqi/art/ARCTIC")
    parser.add_argument("--mano_dir", type=Path, default="/home/lishiqi/mano_v1_2/models")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/qualitative")
    args = parser.parse_args()

    if args.ids:
        queries = {q["id"]: q for q in json.loads((args.out / "predictions.json").read_text())}
        examples = [queries[i] for i in args.ids]
    else:
        examples = json.loads((args.out / "candidates.json").read_text())

    # Same hand model as prepare/arctic_hoi.py
    layers = {side: smplx.create(str(args.mano_dir / f"MANO_{side.upper()}.pkl"), "mano", use_pca=False,
                                 is_rhand=side == "right", flat_hand_mean=False) for side in ("left", "right")}
    for example in examples:
        subject, name = example["clip"].split("/")
        raw = args.arctic_root / "raw_seqs" / subject
        state = np.load(raw / f"{name}.object.npy").astype(np.float64)
        hands = np.load(raw / f"{name}.mano.npy", allow_pickle=True).item()

        example["frames"] = pick_keyframes(example["window"], example["gt"],
                                           [spans[0] for spans in example["pred"].values()], args.num_frames)
        meshes, lowest = {}, []
        for link, part, file in ((0, "base", "bottom.obj"), (1, "top", "top.obj")):
            verts, faces = load_part(args.arctic_root / "meta/object_vtemplates" / name.split("_")[0] / file)
            pose = lambda states, points: object_motion(states, np.stack([points, points]))[0][:, link]
            meshes[f"{part}_verts"] = pose(state[example["frames"]], verts).astype(np.float32)
            meshes[f"{part}_faces"] = faces
            lowest.append(pose(state, verts[::20])[..., 2].min())
        meshes["support"] = min(lowest)  # the table: the object's lowest point in the clip
        for side, layer in layers.items():
            meshes[f"{side}_verts"] = hand_vertices(hands[side], example["frames"], layer)
            meshes[f"{side}_faces"] = close_wrist(layer.faces.astype(np.int64))
        folder = args.out / "examples" / example["id"]
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "meshes.npz", **meshes)
        (folder / "example.json").write_text(json.dumps(example, indent=1))
    print(f"{len(examples)} examples -> {args.out / 'examples'}")


if __name__ == "__main__":
    main()
