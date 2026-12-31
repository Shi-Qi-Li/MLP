"""Step 4 (mlp env): the figure, as wide as one column of the ACM/SIGGRAPH template (3.33 in).

    python qualitative/figure.py                                # every rendered example on its own + an overview
    python qualitative/figure.py --ids C0411 A1250 C0335        # these examples stacked in one figure

Each keyframe is linked to its time in the 12 s window that the models see; keyframes inside a ground-truth
segment have a green frame. --iou adds each prediction's IoU with the best-matching ground-truth segment, as in
the *_ckd metrics.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("agg")
import matplotlib.font_manager as fm  # NOQA
import matplotlib.image as mpimg  # NOQA
import matplotlib.pyplot as plt  # NOQA
import numpy as np  # NOQA
from matplotlib.patches import Rectangle  # NOQA

ROOT = Path(__file__).resolve().parents[1]
FPS = 30
# Row -> label, bar color, track color
ROWS = {"gt": ("Ground truth", "#23804D", "#DAECE1"),
        "arctic_only": ("ARCTIC only", "#A6A6A6", "#EEEEEE"),
        "hoi_gen": ("w. pretraining", "#2B6CB8", "#DCE8F5")}
INK, MUTED = "#1A1A1A", "#6E6E6E"
BACKGROUNDS = {"light": "#F4F4F2", "dark": "#3F3F42"}

# Inches
WIDTH = 3.33
LABELS, SCORES = 0.64, 0.25  # columns left and right of the bars, the right one only with --iou
TILE_GAP = 0.025
EDGE = 0.008  # keeps the outer tiles' frames inside the figure
TITLE, LINKS, ROW, BAR, AXIS, SPACE = 0.15, 0.11, 0.105, 0.07, 0.11, 0.09


def load_tile(folder, k, background, shadow):
    """Background, then the shadow, then the hands and the object."""
    image = np.ones((1, 1, 3)) * matplotlib.colors.to_rgb(background)
    alpha = mpimg.imread(folder / f"{k}_shadow.png")[..., 3:] * shadow
    image = image * (1 - alpha)
    render = mpimg.imread(folder / f"{k}.png")
    return image * (1 - render[..., 3:]) + render[..., :3] * render[..., 3:]


def tile_size(num, shape):
    width = (WIDTH - 2 * EDGE - (num - 1) * TILE_GAP) / num
    return width, width * shape[0] / shape[1]


def draw_example(ax, folder, top, args):
    """Draws from y = `top` downwards and returns the y it ends at. Units are inches."""
    example = json.loads((folder / "example.json").read_text())
    begin, end = example["window"]
    x0, x1 = LABELS, WIDTH - (SCORES if args.iou else EDGE)
    to_x = lambda frame: x0 + (x1 - x0) * (frame - begin) / (end - begin)

    label = ax.text(0, top - TITLE / 2, "Query:", weight="bold", size=8, va="center", color=INK)
    offset = label.get_window_extent().transformed(ax.transData.inverted()).x1
    ax.text(offset + 0.04, top - TITLE / 2, f"“{example['text']}”", style="italic", size=8, va="center", color=INK)
    y = top - TITLE

    tiles = [load_tile(folder, k, BACKGROUNDS[args.background], args.shadow) for k in range(len(example["frames"]))]
    width, height = tile_size(len(tiles), tiles[0].shape)
    bars_top, bars_bottom = y - height - LINKS, y - height - LINKS - len(ROWS) * ROW
    for k, (tile, frame) in enumerate(zip(tiles, example["frames"])):
        left = EDGE + k * (width + TILE_GAP)
        hit = any(s <= frame < e for s, e in example["gt"])
        color = ROWS["gt"][1] if hit else "#BDBDBD"
        ax.imshow(tile, extent=(left, left + width, y - height, y), interpolation="antialiased", zorder=2)
        ax.add_patch(Rectangle((left, y - height), width, height, fill=False, ec=color, lw=1.1 if hit else 0.4, zorder=3))
        ax.plot([left + width / 2, to_x(frame), to_x(frame)], [y - height, bars_top, bars_bottom],
                color=color, lw=0.7 if hit else 0.35, zorder=1.5, solid_joinstyle="round")

    for r, (row, (name, color, track)) in enumerate(ROWS.items()):
        middle = bars_top - (r + 0.5) * ROW
        ax.add_patch(Rectangle((x0, middle - BAR / 2), x1 - x0, BAR, color=track, lw=0, zorder=1))
        for s, e in example["gt"] if row == "gt" else example["pred"][row][:1]:
            length = max(to_x(e) - to_x(s), 0.01)  # a prediction may be a single frame, 0.006 in
            ax.add_patch(Rectangle((to_x(s), middle - BAR / 2), length, BAR, color=color, lw=0, zorder=2))
        ax.text(x0 - 0.05, middle, name, size=7, ha="right", va="center", color=INK)
        if not args.iou:
            continue
        score = "IoU" if row == "gt" else f"{example['iou'][row][0]:.2f}"
        ax.text(WIDTH, middle, score, size=6.5 if row == "gt" else 7, ha="right", va="center",
                color=MUTED if row == "gt" else INK)
    for second in range(0, (end - begin) // FPS + 1, 3):
        x = to_x(begin + second * FPS)
        ax.plot([x, x], [bars_bottom, bars_bottom - 0.02], color=MUTED, lw=0.4)
        # Without the IoU column the bars end at the figure's edge, where a centered label would be cut
        ax.text(min(x, WIDTH - 0.08), bars_bottom - 0.03, f"{second} s", size=6, ha="center", va="top", color=MUTED)
    return bars_bottom - AXIS


def draw_figure(folders, args, path):
    shape = mpimg.imread(folders[0] / "0.png").shape
    num = len(json.loads((folders[0] / "example.json").read_text())["frames"])
    height = len(folders) * (TITLE + tile_size(num, shape)[1] + LINKS + len(ROWS) * ROW + AXIS + SPACE) - SPACE + 0.02
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    ax.set(xlim=(0, WIDTH), ylim=(0, height))
    top = height
    for folder in folders:
        top = draw_example(ax, folder, top, args) - SPACE
        ax.set(xlim=(0, WIDTH), ylim=(0, height), aspect="auto")  # imshow changes them
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=600)
    plt.close(fig)


def draw_overview(paths, path, columns=3):
    images = [mpimg.imread(p.with_suffix(".png"))[::2, ::2] for p in paths]
    h, w = images[0].shape[:2]
    rows = -(-len(images) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * w / 300 + 0.4 * columns, rows * (h / 300 + 0.28)))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, image, p in zip(np.ravel(axes), images, paths):
        ax.imshow(image)
        ax.set_title(p.stem, size=9, weight="bold", loc="left", pad=3)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="examples to stack, top to bottom")
    parser.add_argument("--name", default="comparison", help="file name of the stacked figure")
    parser.add_argument("--iou", action="store_true", help="show the IoU of each prediction")
    parser.add_argument("--background", choices=BACKGROUNDS, default="light")
    parser.add_argument("--shadow", type=float, default=0.5, help="opacity of the shadows")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/qualitative")
    args = parser.parse_args()

    # The ACM template's font, if its .otf files are in <out>/fonts (CTAN: fonts/libertine/opentype)
    fonts = sorted((args.out / "fonts").glob("LinLibertine_R*.otf"))
    for font in fonts:
        fm.fontManager.addfont(font)
    plt.rcParams.update({"font.family": "Linux Libertine O" if fonts else "STIXGeneral",
                         "pdf.fonttype": 42})  # ACM does not accept Type 3 fonts

    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if args.ids:
        draw_figure([args.out / "examples" / i for i in args.ids], args, figures / args.name)
        return
    ids = [q["id"] for q in json.loads((args.out / "candidates.json").read_text())]
    ids = [i for i in ids if (args.out / "examples" / i / "0.png").exists()]
    for i in ids:
        draw_figure([args.out / "examples" / i], args, figures / i)
    draw_overview([figures / i for i in ids], figures / "overview.png")


if __name__ == "__main__":
    main()
