"""
Validate orchard mode's per-tree damage scoring on real drone imagery with per-tree labels.

Dataset: Larch Casebearer (Swedish Forest Agency, CDLA-Permissive) via AgML: 1500x1500 px drone
images with every tree crown boxed and labeled healthy_larch / light_damage / high_damage.
This is moth damage (whole-crown browning), not Eutypa, but it tests the same two steps orchard
mode depends on: finding individual crowns from above, and measuring how damaged each one is.

For each test image the script computes the same "stressed" mask orchard mode uses (neural-network
heatmap with crown-sized windows OR dead-foliage color), then measures the damaged share of each
labeled crown, and checks how many labeled larch crowns the crown finder detects.

Run from the repo root:
    .venv/Scripts/python ml/eval_larch.py               # first 60 test images (~25 min on a laptop GPU)
    .venv/Scripts/python ml/eval_larch.py --max-images 167
"""

import argparse
import glob
import io
import json
import os
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from analyze_areas import health_heatmap   # noqa: E402
from analyze_orchard import dead_foliage_mask, find_crowns, plant_mask, smooth_canopy   # noqa: E402
from health_model import load_model   # noqa: E402

NAMES = {0: 'healthy', 1: 'light_damage', 2: 'high_damage'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-images', type=int, default=60)
    max_images = ap.parse_args().max_images
    model, meta = load_model(os.path.join('ml', 'runs', 'health_v3', 'best.pt'))
    rows, det_hit, det_total, n_img, auto_r = [], 0, 0, 0, []
    for f in sorted(glob.glob('ml/data/raw/larch_casebearer/*.parquet')):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8):
            for r in batch.to_pylist():
                if r['split'] != 'test' or n_img >= max_images:
                    continue
                bgr = cv2.cvtColor(np.asarray(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')),
                                   cv2.COLOR_RGB2BGR)
                boxes = [(b, c) for b, c in zip(r['objects']['bbox'], r['objects']['categories']) if c in NAMES]
                if not boxes:
                    continue
                radius = float(np.median([min(b[2], b[3]) for b, _ in boxes])) / 2
                side = min(bgr.shape[:2])
                with torch.no_grad():
                    heat = health_heatmap(model, meta, bgr, (min(1, 2 * radius / side), min(1, 1.2 * radius / side)))
                dead = dead_foliage_mask(bgr)
                stressed = (heat < 0.40) | dead
                H, W = heat.shape
                yy, xx = np.mgrid[0:H, 0:W]
                for (x, y, w, h), c in boxes:
                    cx, cy = x + w / 2, y + h / 2
                    ell = ((xx - cx) / (w / 2)) ** 2 + ((yy - cy) / (h / 2)) ** 2 <= 1   # crown ~ inscribed ellipse
                    if ell.sum() < 50:
                        continue
                    rows.append({'label': NAMES[c], 'dieback': float(stressed[ell].mean()),
                                 'nn_health': float(heat[ell].mean()), 'site': r['site']})
                # crown detection recall: is each labeled larch crown center inside a detected crown?
                crown_area, r_auto = smooth_canopy(plant_mask(bgr))     # fully automatic crown size
                crowns = find_crowns(crown_area, r_auto)
                auto_r.append((r_auto, radius))
                lab = np.zeros((H, W), np.int32)
                for i, m in enumerate(crowns, 1):
                    lab[m] = i
                for (x, y, w, h), c in boxes:
                    det_total += 1
                    det_hit += lab[min(H - 1, int(y + h / 2)), min(W - 1, int(x + w / 2))] > 0
                n_img += 1
                if n_img % 10 == 0:
                    print(f'  {n_img} test images done', flush=True)

    print(f'\n{n_img} test images, {len(rows)} labeled larch crowns')
    by = {k: np.array([r['dieback'] for r in rows if r['label'] == k]) for k in NAMES.values()}
    for k, v in by.items():
        print(f'  {k:13s} n={len(v):5d}  mean damaged share of crown {v.mean():.2f}  (median {np.median(v):.2f})')
    res = {}
    for a, b in [('healthy', 'high_damage'), ('healthy', 'light_damage'), ('light_damage', 'high_damage')]:
        y = np.r_[np.zeros(len(by[a])), np.ones(len(by[b]))]
        s = np.r_[by[a], by[b]]
        res[f'{a}_vs_{b}'] = auc = roc_auc_score(y, s)
        print(f'  AUC {a} vs {b}: {auc:.3f}')
    print(f'  crown detection (automatic crown size): {det_hit}/{det_total} labeled crown centers inside a found crown '
          f'({det_hit / det_total:.1%})')
    ratio = np.array([a / t for a, t in auto_r])
    print(f'  automatic crown radius / true radius: median {np.median(ratio):.2f} (IQR {np.percentile(ratio, 25):.2f}-{np.percentile(ratio, 75):.2f})')
    out = os.path.join('ml', 'runs', 'health_v3', 'larch_eval.json')
    json.dump({'images': n_img, 'crowns': len(rows),
               'mean_damage': {k: float(v.mean()) for k, v in by.items()}, 'auc': res,
               'detection_recall': det_hit / det_total}, open(out, 'w'), indent=2)
    print('saved', out)


if __name__ == '__main__':
    main()
