"""
Appendix figure: one training image per class for each of the four datasets.

Images are pulled through the SAME transform the model sees (grayscale, resized to
28x28, scaled to [0,1]) -- so what the figure shows is what the network is encoded from,
not the datasets' native formats.

Usage:
    python experiments/RF_article/plot_dataset_samples.py
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
os.chdir(REPO)   # the notMNIST deeplake copy is looked up by relative path

from neurosnn._data.get_data import ImageDataStreamer  # noqa: E402

DATASETS = [("mnist", "MNIST"), ("kmnist", "KMNIST"),
            ("fmnist", "FMNIST"), ("notmnist", "notMNIST")]
# Column headers: the class index is shared, but its meaning is not.
CLASS_NAMES = {
    "mnist":    [str(i) for i in range(10)],
    "kmnist":   ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"],
    "fmnist":   ["T-shirt", "trouser", "pullover", "dress", "coat",
                 "sandal", "shirt", "sneaker", "bag", "boot"],
    "notmnist": list("ABCDEFGHIJ"),
}


def first_per_class(ds):
    """(10, 28, 28) array: the first training image of each class label 0..9."""
    s = ImageDataStreamer(data_dir=os.path.join(REPO, "data"), pixel_size=28, dataset=ds)
    imgs = s.train_images
    labels = np.asarray(s.train_labels)
    out = []
    for k in range(10):
        idx = int(np.flatnonzero(labels == k)[0])
        im = np.asarray(imgs[idx]).squeeze()
        out.append(im)
    return np.stack(out)


def figure(rows, out):
    # Drawn at its printed width (\linewidth, ~5.2 in), so font sizes are true points
    # (NCA: 8-12 pt). Row names are vertical so the ten columns get the full width, which
    # the class names under each image need at 8.5 pt.
    nds, ncls = len(rows), 10
    fig, axes = plt.subplots(nds, ncls, figsize=(5.18, 3.15))
    for r, (ds, pretty, imgs) in enumerate(rows):
        for c in range(ncls):
            ax = axes[r, c]
            ax.imshow(imgs[c], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4); sp.set_color("#999999")
            ax.set_xlabel(CLASS_NAMES[ds][c], fontsize=8.5, labelpad=1.5)
            if c == 0:
                ax.set_ylabel(pretty, fontsize=9, rotation=90, labelpad=3)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.99, bottom=0.06,
                        wspace=0.22, hspace=0.38)
    # Guard: no two class names in a row may touch at this size.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for r in range(nds):
        boxes = [axes[r, c].xaxis.label.get_window_extent(rend) for c in range(ncls)]
        for c in range(ncls - 1):
            gap = (boxes[c + 1].x0 - boxes[c].x1) * 72 / fig.dpi
            if gap < 1.0:
                print(f"[warn] {rows[r][0]}: labels {c} and {c + 1} are {gap:.1f} pt apart")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02,
                    facecolor="white")
    plt.close(fig)


def main():
    rows = []
    for ds, pretty in DATASETS:
        try:
            rows.append((ds, pretty, first_per_class(ds)))
            print(f"[ok] {ds}")
        except Exception as exc:
            print(f"[skip] {ds}: {exc}")
    out = os.path.join(REPO, "results", "figures", "dataset_samples")
    figure(rows, out)
    print("wrote", out + ".pdf")


if __name__ == "__main__":
    main()
