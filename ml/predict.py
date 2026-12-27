"""
Run the health model on individual photos and make a labeled gallery.

Prints the prediction and confidence for each image. If a filename starts with
`healthy__` or `stressed__` (as in ml/test_samples/individual), the true label is
also checked and shown in the gallery (green border = correct, red = wrong).

Run from the repo root:
    .venv/Scripts/python ml/predict.py ml/test_samples/individual
    .venv/Scripts/python ml/predict.py path/to/photo.jpg
"""

import argparse
import glob
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from health_model import load_model, score_crops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path', help='an image or a folder of images')
    ap.add_argument('--run', default='health_v3')
    a = ap.parse_args()

    paths = [a.path] if os.path.isfile(a.path) else sorted(set(
        p for ext in ('jpg', 'jpeg', 'png', 'JPG') for p in glob.glob(os.path.join(a.path, f'*.{ext}'))))   # set(): Windows globs are case-insensitive
    model, meta = load_model(os.path.join('ml', 'runs', a.run, 'best.pt'))
    imgs = [Image.open(p).convert('RGB') for p in paths]
    p_healthy = []
    for i in range(0, len(imgs), 32):
        p_healthy.extend(score_crops(model, meta, imgs[i:i + 32]))

    right = total = 0
    rows = []
    for path, ph in zip(paths, p_healthy):
        pred = 'healthy' if ph >= 0.5 else 'stressed'
        name = os.path.basename(path)
        truth = name.split('__')[0] if name.split('__')[0] in ('healthy', 'stressed') else None
        ok = None if truth is None else truth == pred
        if ok is not None:
            right += ok
            total += 1
        rows.append((path, ph, pred, truth, ok))
        mark = '' if ok is None else ('  OK' if ok else '  WRONG')
        print(f'{name:45s} -> {pred:8s}  P(healthy)={ph:.2f}{mark}')
    if total:
        print(f'\n{right}/{total} correct ({right / total:.0%})')

    if len(rows) > 1:
        cols = 6
        n_rows = math.ceil(len(rows) / cols)
        fig, axes = plt.subplots(n_rows, cols, figsize=(cols * 2.6, n_rows * 2.9))
        for ax in axes.flat:
            ax.axis('off')
        for ax, (path, ph, pred, truth, ok), img in zip(axes.flat, rows, imgs):
            img.thumbnail((300, 300))
            ax.imshow(img)
            color = 'grey' if ok is None else ('#2ea043' if ok else '#d73a49')
            for s in ax.spines.values():
                s.set_visible(True)
                s.set_color(color)
                s.set_linewidth(4)
            ax.axis('on')
            ax.set_xticks([])
            ax.set_yticks([])
            title = f'pred: {pred} ({ph:.2f})'
            if truth:
                title += f'\ntrue: {truth}'
            ax.set_title(title, fontsize=8, color=color)
        if total:
            fig.suptitle(f'Model predictions on held-out test photos: {right}/{total} correct', fontsize=12)
        plt.tight_layout()
        out = os.path.join(os.path.dirname(os.path.normpath(a.path)),
                           os.path.basename(os.path.normpath(a.path)) + '_predictions.png')
        plt.savefig(out, dpi=100)
        print('gallery saved to', out)


if __name__ == '__main__':
    main()
