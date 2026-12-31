"""Step 3 (an env with bpy 4.2): two transparent images per keyframe k, under outputs/qualitative/examples/<id>:
<k>.png with the hands and the object, <k>_shadow.png with their shadow on the table.

    python qualitative/render.py [--ids C0411 A1250] [--azimuth 30]
    python qualitative/render.py --shard 0 3 & python qualitative/render.py --shard 1 3 & ...    # several GPUs

The first run on a machine compiles OptiX kernels for a few minutes; after that an example takes seconds.
"""
import argparse
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"left": "#A08CD0", "right": "#EE8A6C", "base": "#C4C8CE", "top": "#EDBE55"}
# The camera follows the object. For these verbs only horizontally, so that its height stays visible
KEEP_HEIGHT = ("Grasp", "Lift", "Place")
REACH = 0.10  # meters around the object that must fit in the image; hands farther away may be cut


def linear(color):
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return (*np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4), 1)


def material(name, color, roughness=0.55):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = linear(color)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    return mat


def setup(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    gpus = [d for d in prefs.devices if d.type == "OPTIX"]
    for d in prefs.devices:
        d.use = bool(gpus) and d == gpus[args.shard[0] % len(gpus)]
    scene.cycles.device = "GPU" if gpus else "CPU"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = args.size
    scene.view_settings.view_transform = "Standard"

    scene.world = bpy.data.worlds.new("world")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy, sun.data.angle = 2.4, 0.35
    scene.collection.objects.link(sun)

    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type = "ORTHO"
    scene.collection.objects.link(camera)
    scene.camera = camera

    bpy.ops.mesh.primitive_plane_add(size=40)
    table = bpy.context.object
    table.is_shadow_catcher = True
    scene.render.film_transparent = True
    return scene, camera, sun, table, {name: material(name, color) for name, color in COLORS.items()}


def add_mesh(scene, name, verts, faces, mat):
    used, faces = np.unique(faces, return_inverse=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts[used].tolist(), [], faces.reshape(-1, 3).tolist())
    mesh.shade_smooth()
    if name in ("base", "top"):
        mesh.set_sharp_from_angle(angle=np.radians(35))
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def render_example(folder, args, scene, camera, sun, table, mats):
    meshes = np.load(folder / "meshes.npz")
    parts = {name: meshes[f"{name}_verts"] - [0, 0, meshes["support"]] for name in COLORS}
    used = {name: np.unique(meshes[f"{name}_faces"]) for name in ("base", "top")}
    objects = np.concatenate([parts[name][:, used[name]] for name in used], axis=1)  # [K, V, 3]
    verb = json.loads((folder / "example.json").read_text())["text"].split()[0]
    center = (objects.min(1) + objects.max(1)) / 2 * [1, 1, 0 if verb in KEEP_HEIGHT else 1]  # [K, 3]

    # The subject faces -y with the right hand at -x. Azimuth 0 looks over the subject's shoulder, which
    # keeps the right hand on the right
    azimuth, elevation = np.radians(args.azimuth), np.radians(args.elevation)
    back = np.array([np.sin(azimuth) * np.cos(elevation), np.cos(azimuth) * np.cos(elevation), np.sin(elevation)])
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)

    # One scale for all keyframes: the object and the hands' parts near it fit in every image
    near = []
    for k in range(len(center)):
        low, high = objects[k].min(0) - REACH, objects[k].max(0) + REACH
        hands = np.concatenate([parts["left"][k], parts["right"][k]])
        near.append(np.concatenate([objects[k], hands[((hands > low) & (hands < high)).all(1)]]) - center[k])
    xy = np.concatenate(near) @ np.stack([right, up], axis=1)
    low, high = xy.min(0), xy.max(0)
    middle = (low + high) / 2
    width = max(high[0] - low[0], (high[1] - low[1]) * args.size[0] / args.size[1]) * 1.06
    camera.data.ortho_scale = width * max(1, args.size[1] / args.size[0])  # Blender: extent of the longer side

    sun.rotation_euler = Vector((-0.45 * right + 0.35 * up + 0.9 * np.array([0, 0, 1]))).to_track_quat("Z", "Y").to_euler()
    for k in range(len(center)):
        added = [add_mesh(scene, name, parts[name][k], meshes[f"{name}_faces"], mats[name]) for name in COLORS]
        eye = center[k] + right * middle[0] + up * middle[1] + back * 5
        camera.matrix_world = Matrix.Translation(eye) @ Matrix(np.stack([right, up, back], axis=1)).to_4x4()
        # In one image the table would hide hands that reach below its edge
        for suffix, shadow in (("", False), ("_shadow", True)):
            table.hide_render = not shadow
            for obj in added:
                obj.visible_camera = not shadow
            scene.render.filepath = str(folder / f"{k}{suffix}.png")
            bpy.ops.render.render(write_still=True)
        for obj in added:
            bpy.data.meshes.remove(obj.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="default: all folders in examples")
    parser.add_argument("--azimuth", type=float, default=25)
    parser.add_argument("--elevation", type=float, default=35)
    parser.add_argument("--size", type=int, nargs=2, default=(420, 480), help="pixels, 1000 per inch in the figure")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--shard", type=int, nargs=2, default=(0, 1), help="i n: every n-th example from i, on GPU i")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/qualitative")
    args = parser.parse_args()

    ids = args.ids or sorted(p.name for p in (args.out / "examples").iterdir())
    context = setup(args)
    for i in ids[args.shard[0]::args.shard[1]]:
        render_example(args.out / "examples" / i, args, *context)


if __name__ == "__main__":
    main()
