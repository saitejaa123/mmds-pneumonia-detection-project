"""
Combine three dashboard screenshots into one wide 3-panel figure.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os

imgs = [
    ("report/fig7_dashboard_overview.png",       "Overview Page"),
    ("report/fig8_dashboard_classification.png",  "Classification Results"),
    ("report/fig9_dashboard_clustering.png",      "Clustering Results"),
]

panels = []
for path, label in imgs:
    im = Image.open(path).convert("RGB")
    arr = np.array(im)
    mask = (arr < 250).any(axis=(1, 2))
    rows = np.where(mask)[0]
    if len(rows):
        last_row = min(rows[-1] + 10, im.height)
        im = im.crop((0, 0, im.width, last_row))
    panels.append((im, label))

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, (im, label) in zip(axes, panels):
    ax.imshow(im)
    ax.axis("off")
    ax.set_title(label, fontsize=9, fontweight="bold", color="#1A374D", pad=3)

fig.tight_layout(pad=0.2, w_pad=0.4)
fig.savefig("report/fig_dashboard_panel.png",         dpi=150, bbox_inches="tight")
fig.savefig("output/figures/fig_dashboard_panel.png",  dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved fig_dashboard_panel.png")
