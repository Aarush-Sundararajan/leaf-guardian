"""
Compare the neural network with the rule-based (HSV + VARI) scorer on our own photos.

For each photo, both methods score the same grid of cells. The figure shows the
photo, the rule-based scores, and the neural-network scores side by side. Cells with
almost no vegetation are greyed out in the network panel, since it was only trained
on images of plants.

Run from the repo root:
    .venv/Scripts/python ml/compare_on_site_photos.py --run health_v1
"""

import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join('software', 'ndvi_pipeline'))
from rgb_health import combined_cell_score   # noqa: E402
from health_model import load_model, score_grid, vegetation_fraction   # noqa: E402

PHOTOS = [
    ('data/drone_imagery/grid_test/1.1.jpg', 'Overhead photo 1.1'),
    ('data/drone_imagery/grid_test/1.2.jpg', 'Overhead photo 1.2'),
    ('data/drone_imagery/grid_test/2.1.jpg', 'Overhead photo 2.1'),
    ('data/drone_imagery/grid_test/2.2.jpg', 'Overhead photo 2.2'),
    ('data/drone_imagery/test/healthy_image.jpg', 'Healthy plant test photo'),
]
GRID = 4
MIN_VEG = 0.15


def rule_scores(bgr, n):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = bgr.shape[:2]
    ch, cw = h // n, w // n
    return np.array([[combined_cell_score(hsv[i*ch:(i+1)*ch, j*cw:(j+1)*cw], bgr[i*ch:(i+1)*ch, j*cw:(j+1)*cw])
                      for j in range(n)] for i in range(n)])


def draw(ax, rgb, scores, title, mask=None):
    ax.imshow(rgb)
    h, w = rgb.shape[:2]
    n = scores.shape[0]
    ch, cw = h / n, w / n
    cmap = plt.cm.RdYlGn
    for i in range(n):
        for j in range(n):
            if mask is not None and mask[i, j]:
                ax.add_patch(plt.Rectangle((j*cw, i*ch), cw, ch, color='grey', alpha=0.55))
                ax.text((j+.5)*cw, (i+.5)*ch, 'no\nplants', ha='center', va='center', fontsize=7, color='white')
                continue
            ax.add_patch(plt.Rectangle((j*cw, i*ch), cw, ch, color=cmap(scores[i, j]), alpha=0.45))
            ax.text((j+.5)*cw, (i+.5)*ch, f'{scores[i, j]:.2f}', ha='center', va='center',
                    fontsize=9, color='black', fontweight='bold')
    ax.set_title(title, fontsize=10)
    ax.axis('off')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='health_v2')
    a = ap.parse_args()
    model, meta = load_model(os.path.join('ml', 'runs', a.run, 'best.pt'))

    fig, axes = plt.subplots(len(PHOTOS), 3, figsize=(11, 3.9 * len(PHOTOS)))
    for row, (path, label) in enumerate(PHOTOS):
        bgr = cv2.imread(path)
        small = cv2.resize(bgr, (bgr.shape[1] // 4, bgr.shape[0] // 4), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rule = rule_scores(bgr, GRID)
        nn_s = score_grid(model, meta, bgr, GRID, GRID)
        no_veg = vegetation_fraction(bgr, GRID, GRID) < MIN_VEG
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(label, fontsize=10)
        axes[row, 0].axis('off')
        draw(axes[row, 1], rgb, rule, 'Rule-based (HSV + VARI)')
        draw(axes[row, 2], rgb, nn_s, 'Neural network P(healthy)', mask=no_veg)
        print(f'{label}: rule mean {rule.mean():.2f} | NN mean (plant cells) '
              f'{nn_s[~no_veg].mean() if (~no_veg).any() else float("nan"):.2f}')
    plt.tight_layout()
    out = os.path.join('ml', 'runs', a.run, 'site_photo_comparison.png')
    plt.savefig(out, dpi=110)
    print('saved', out)


if __name__ == '__main__':
    main()
