"""Draws Fig. 1-3 of the final report.

Fig. 1: images per class (folder counts of the Kaggle tomato subset).
Fig. 2: ResNet18 fine-tuning log printed by units/U8/231401006_U8.ipynb (Part B-2).
Fig. 3: test confusion matrix of the re-trained ResNet18 (final/confusion_test.json,
        taken from the output of final/final_rapor_ek.ipynb).
Fig. 4 and 5 are saved directly by final/final_rapor_ek.ipynb (gradcam_examples.png, near_dup_band_097.png).

Usage (from the repository root): python scripts/report_figures.py
"""
import argparse, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--cm", default="final/confusion_test.json")
ap.add_argument("--outdir", default="figs")
args = ap.parse_args(); os.makedirs(args.outdir, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
W = 3.45  # IEEE column width (inches)
NAMES = ["Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria leaf spot",
         "Spider mites", "Target spot", "YLCV", "Mosaic virus", "Healthy"]
COUNTS = np.array([2127, 1000, 1909, 952, 1771, 1676, 1404, 3208, 373, 1591])

# Fig. 1
o = np.argsort(COUNTS); fig, ax = plt.subplots(figsize=(W, 2.3))
bars = ax.barh(np.array(NAMES)[o], COUNTS[o], color="#4C72B0", height=0.7)
for r, v in zip(bars, COUNTS[o]):
    ax.text(v + 30, r.get_y() + r.get_height() / 2, f"{v:,}", va="center", fontsize=6.5)
ax.set_xlabel("Number of images"); ax.set_xlim(0, 3700)
plt.tight_layout(pad=0.3); plt.savefig(os.path.join(args.outdir, "fig1_class_counts.pdf"))

# Fig. 2 (U8 Part B-2 log)
ep = np.arange(1, 7)
tl = [.3191, .0728, .0513, .0378, .0264, .0333]; vl = [.0768, .0548, .0733, .0341, .0379, .0380]
vf = [.9687, .9794, .9808, .9894, .9811, .9827]
fig, ax = plt.subplots(figsize=(W, 2.25))
ax.plot(ep, tl, "o--", color="#4C72B0", ms=3, lw=1, label="Train loss")
ax.plot(ep, vl, "o-", color="#4C72B0", ms=3, lw=1.2, label="Val loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss"); ax.set_ylim(0, 0.34)
a2 = ax.twinx(); a2.spines["right"].set_visible(True)
a2.plot(ep, vf, "s-", color="#C44E52", ms=3, lw=1.2, label="Val macro F1")
a2.set_ylabel("Validation macro F1"); a2.set_ylim(0.96, 0.995)
ax.axvline(4, color="gray", ls=":", lw=0.8); ax.text(4.08, 0.12, "kept (epoch 4)", fontsize=6.5, color="gray")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9)); plt.savefig(os.path.join(args.outdir, "fig2_training.pdf"))

# Fig. 3
cm = np.array(json.load(open(args.cm))["confusion_test"])
fig, ax = plt.subplots(figsize=(W, 3.2))
ax.imshow(np.zeros((10, 10)), cmap="Greys", vmin=0, vmax=1)
ax.imshow(np.where(np.eye(10, dtype=bool) | (cm == 0), np.nan, cm), cmap="Reds", vmin=-1, vmax=7)
for i in range(10):
    ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fc="#dfe8f3", ec="none"))
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(NAMES, rotation=45, ha="right"); ax.set_yticklabels(NAMES)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
for s in ax.spines.values(): s.set_visible(True)
ax.set_xticks(np.arange(-.5, 10), minor=True); ax.set_yticks(np.arange(-.5, 10), minor=True)
ax.grid(which="minor", color="#e6e6e6", lw=0.5); ax.tick_params(which="minor", length=0)
plt.tight_layout(pad=0.3); plt.savefig(os.path.join(args.outdir, "fig3_confusion.pdf"))
print("written:", sorted(os.listdir(args.outdir)))
