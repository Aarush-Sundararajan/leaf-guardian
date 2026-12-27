"""
Orchard mode: per-tree health and branch-dieback screening (e.g. Eutypa dieback in apricot).

Eutypa dieback kills one limb at a time: in late spring/summer the branch wilts suddenly and its
brown, curled leaves stay attached, often into winter (UC IPM). From above that looks like a
dead SECTOR inside an otherwise green crown. This script:

  1. finds individual tree crowns (vegetation blobs split with a watershed, sized to the
     expected crown diameter)
  2. scores each crown with the neural network (health heatmap with crown-sized windows) plus a
     dead-foliage color check (brown / tan leaves)
  3. measures how much of each crown is dead or stressed and WHERE: damage concentrated in one
     side of the crown -> "limb dieback (Eutypa-like)"; damage spread evenly -> "whole-canopy
     stress" (water, nutrients, roots); most of the crown -> "severe decline"
  4. writes a map with numbered trees, a per-tree report with recommended actions, and JSON

It is a SCREENING flag, not a diagnosis: Botryosphaeria and other cankers cause similar dieback,
so confirm in the field (cankers at old pruning wounds, amber gum, brown wedge in cut wood).

Run from the repo root:
    .venv/Scripts/python ml/analyze_orchard.py path/to/orchard.jpg --gsd 2 --crown-m 4
    .venv/Scripts/python ml/analyze_orchard.py path/to/orchard.jpg            # crown size estimated
"""

import argparse
import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from analyze_areas import WORK_SIZE, health_heatmap, load_site, position_name   # noqa: E402
from health_model import load_model   # noqa: E402

HEALTHY, LIMB, DIFFUSE, SEVERE = 'Healthy', 'Limb dieback (Eutypa-like)', 'Whole-canopy stress', 'Severe decline'
STATUS_BGR = {HEALTHY: (67, 160, 46), LIMB: (40, 40, 220), DIFFUSE: (12, 140, 232), SEVERE: (60, 20, 140)}
ACTIONS = {
    HEALTHY: 'No action needed.',
    LIMB: ('Inspect the affected limb for cankers at old pruning wounds, amber gum, and a brown wedge in cut wood. '
           'If confirmed, prune at least 1 ft (30 cm) below the canker in dry summer weather and remove the wood '
           '(UC IPM). Send a sample to a lab if unsure: Botryosphaeria causes similar dieback.'),
    DIFFUSE: 'Whole crown is stressed: check irrigation and soil moisture first, then nutrients, roots, and trunk.',
    SEVERE: 'Most of the crown is dead or dying: inspect the trunk and roots; consider removal or replacement.',
}
DIEBACK_MIN = 0.05        # below this share of the crown, the tree counts as healthy
SEVERE_MIN = 0.60         # above this share, severe decline
SECTORAL_MIN = 0.65       # share of damage inside the 3 most-affected adjacent sectors (of 8) -> one-sided
SIDE = ['right', 'lower-right', 'lower', 'lower-left', 'left', 'upper-left', 'upper', 'upper-right']


def dead_foliage_mask(bgr):
    """Brown / tan / grey-brown leaves (dead foliage that stays attached, like Eutypa-killed limbs)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 5) & (h <= 28) & (s >= 40) & (v >= 50) & (v <= 235)


def plant_mask(bgr):
    """Pixel-level plant mask for tree work: green or strongly colored foliage, plus dead foliage; deep shadows
    (the gaps between neighbouring crowns) are excluded so touching crowns can be separated."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    live = ((h >= 33) & (h <= 85) & (s > 30)) | ((h >= 20) & (h < 33) & (s > 120) & (v > 110))
    # Dry soil is the same tan as dead leaves, so dead foliage only counts when it is attached to live canopy
    # AND doesn't match this site's soil color.
    reach = max(5, min(bgr.shape[:2]) // 30) | 1
    near_live = cv2.dilate(live.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
    soil, has_ground = soil_like(bgr, live)
    # With a soil model, dead foliage needn't touch live leaves, so mostly-dead trees are still found;
    # without one (dense canopy, no open ground) fall back to requiring contact with live canopy.
    dead = dead_foliage_mask(bgr) & ~soil & (True if has_ground else near_live)
    return (live | dead) & (v > 60)


def soil_like(bgr, live):
    """Pixels matching this image's own ground color. The ground is sampled far from any live plants and modeled
    as a Gaussian in Lab color space; pixels within Mahalanobis distance 3.4 (~99% of soil) are soil-like.
    If the image has too little open ground (dense canopy), nothing is excluded.
    Returns (soil-like mask, whether a soil model could be built)."""
    far = cv2.dilate(live.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(9, min(bgr.shape[:2]) // 12) | 1,) * 2)) == 0
    far &= bgr.max(2) > 12          # ignore empty (black) parts of a mosaic: they are not ground
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    ground = lab[far.ravel()]
    if len(ground) < 2000:
        return np.zeros(live.shape, bool), False
    mu = ground.mean(0)
    cov = np.cov(ground.T) + np.eye(3) * 4.0
    d = lab - mu
    m2 = np.einsum('ij,jk,ik->i', d, np.linalg.inv(cov), d)
    return (m2 < 3.4 ** 2).reshape(live.shape), True


def smooth_canopy(plant, crown_radius=None):
    """Blur away small gaps (between needles / leaves) but keep wider gaps between crowns.

    If the crown size is unknown, pick the blur automatically: estimated crown radius grows with the blur, and at
    the right blur it is about 11x the blur sigma (calibrated on real drone imagery with labeled crowns: estimated
    radius 66 px vs true median 62 px). Returns (smoothed mask, crown radius in px)."""
    def estimate(sigma):
        sm = cv2.GaussianBlur(plant.astype(np.float32), (0, 0), sigma) > 0.5
        dist = cv2.distanceTransform(sm.astype(np.uint8), cv2.DIST_L2, 5)
        k = int(4 * sigma) | 1
        pk = (dist == cv2.dilate(dist, np.ones((k, k), np.uint8))) & (dist > 2 * sigma)
        return sm, (float(np.median(dist[pk])) if pk.any() else 0.0)

    if crown_radius:
        sm, _ = estimate(max(1.0, crown_radius / 11))
        return sm, crown_radius
    prev = None
    for sigma in np.geomspace(1.5, max(2.0, min(plant.shape) / 40), 14):
        sm, r = estimate(sigma)
        if r >= 11 * sigma:          # crossed the target ratio: interpolate between this and the previous blur
            if prev and prev[1] < 11 * prev[0]:
                (s0, r0), (s1, r1) = prev, (sigma, r)
                t = (11 * s0 - r0) / ((r1 - r0) - 11 * (s1 - s0) + 1e-6)
                sig = s0 + max(0.0, min(1.0, t)) * (s1 - s0)
                sm, r = estimate(sig)
            return sm, max(12.0, r)
        prev = (sigma, r)
    return sm, max(12.0, r)


def find_crowns(canopy, radius):
    """Split a canopy mask into tree crowns: watershed seeded at distance-map peaks, each crown capped
    to a disc of 1.3 x the expected radius so it can't leak into ground cover."""
    mask = canopy.astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    k = max(3, int(radius * 0.6)) | 1
    peaks = (dist == cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))) & (dist > radius * 0.35)
    n, seeds = cv2.connectedComponents(peaks.astype(np.uint8))
    markers = seeds.astype(np.int32) + 1
    markers[(mask > 0) & (seeds == 0)] = 0
    markers[mask == 0] = 1
    ws = cv2.watershed(cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR), markers)
    H, W = mask.shape
    centers = {}
    for lab, ys, xs in _label_pixels(seeds):
        centers[lab + 1] = (ys.mean(), xs.mean())
    crowns, cap = [], 1.3 * radius
    for lab, ys, xs in _label_pixels(np.where(ws > 1, ws, 0)):
        if lab not in centers:
            continue
        cy, cx = centers[lab]
        keep = (ys - cy) ** 2 + (xs - cx) ** 2 <= cap ** 2     # cap the crown to a disc around its seed
        if keep.sum() < 0.25 * np.pi * radius ** 2:            # too small to be a tree
            continue
        region = np.zeros((H, W), bool)
        region[ys[keep], xs[keep]] = True
        crowns.append(region)
    return crowns


def _label_pixels(labels):
    """Yield (label, ys, xs) for every positive label, in one pass over the image."""
    flat = labels.ravel()
    idx = np.flatnonzero(flat > 0)
    if idx.size == 0:
        return
    order = np.argsort(flat[idx], kind='stable')
    idx = idx[order]
    labs = flat[idx]
    cuts = np.flatnonzero(np.diff(labs)) + 1
    W = labels.shape[1]
    for group in np.split(idx, cuts):
        yield int(flat[group[0]]), group // W, group % W


def crown_stats(region, stressed):
    ys, xs = np.nonzero(region)
    cy, cx = ys.mean(), xs.mean()
    bad = stressed[ys, xs]
    frac = float(bad.mean())
    ang = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360 + 22.5) % 360   # 0 = right, clockwise (image coords)
    sector = (ang // 45).astype(int)
    per = np.array([bad[sector == s].sum() for s in range(8)], float)
    total = per.sum()
    if total == 0:
        return frac, 0.0, None, (cx, cy)
    window = np.array([per[s] + per[(s + 1) % 8] + per[(s + 2) % 8] for s in range(8)])
    best = int(window.argmax())
    return frac, float(window[best] / total), SIDE[(best + 1) % 8], (cx, cy)


def classify(frac, concentration):
    if frac < DIEBACK_MIN:
        return HEALTHY
    if frac >= SEVERE_MIN:
        return SEVERE
    return LIMB if concentration >= SECTORAL_MIN else DIFFUSE


def analyze_orchard(composite, model, meta, label='orchard', gsd=None, crown_m=None, crown_px=None):
    """Per-tree analysis of one BGR image. Returns a dict like analyze_areas.analyze()."""
    h, w = composite.shape[:2]
    scale = min(1.0, WORK_SIZE / max(h, w))
    work = cv2.resize(composite, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    dead = dead_foliage_mask(work)
    canopy = plant_mask(work)
    if crown_px:
        known = crown_px * scale / 2
    elif crown_m and gsd:
        known = (crown_m * 100 / gsd) * scale / 2
    else:
        known = None
    crown_area, radius = smooth_canopy(canopy, known)

    side = min(work.shape[:2])
    scales = (min(1.0, 2 * radius / side), min(1.0, 1.2 * radius / side))   # windows ~ 1 and 0.6 crown diameters
    with torch.no_grad():
        heat = health_heatmap(model, meta, work, scales)
    stressed = canopy & ((heat < 0.40) | dead)

    trees = []
    for region in find_crowns(crown_area, radius):
        frac, conc, worst_side, (cx, cy) = crown_stats(region & canopy, stressed)
        status = classify(frac, conc)
        trees.append({
            'mask': region, 'status': status, 'dieback_pct': round(100 * frac, 1),
            'one_sided': round(conc, 2), 'damaged_side': worst_side if status == LIMB else None,
            'health': float(heat[region].mean()), 'center_xy': [int(cx), int(cy)],
            'location': position_name(cy, cx, *work.shape[:2]),
        })
    # number trees in reading order (top-to-bottom rows, then left-to-right)
    row_h = 2 * radius
    trees.sort(key=lambda t: (int(t['center_xy'][1] // row_h), t['center_xy'][0]))
    for i, t in enumerate(trees, 1):
        t['id'] = i

    strip = lambda d: {k: v for k, v in d.items() if k != 'mask'}   # noqa: E731
    return {
        'work': work, 'heat': heat, 'trees': trees, 'radius': radius,
        'map_img': draw(work, stressed, trees),
        'report': report(label, trees, 2 * radius / scale, gsd, estimated=known is None),
        'summary': {'site': label, 'mode': 'orchard', 'model': meta['model'],
                    'crown_diameter_px': round(2 * radius / scale),
                    'counts': {s: sum(t['status'] == s for t in trees) for s in STATUS_BGR},
                    'trees': [strip(t) for t in trees]},
    }


def draw(work, stressed, trees):
    out = (work * 0.6).astype(np.uint8)
    for t in trees:
        m = t['mask']
        out[m] = work[m]
        red = m & stressed
        out[red] = (0.45 * work[red] + 0.55 * np.array([40, 40, 230])).astype(np.uint8)
    for t in trees:
        cs, _ = cv2.findContours(t['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (255, 255, 255), 5)
        cv2.drawContours(out, cs, -1, STATUS_BGR[t['status']], 3)
        x, y = t['center_xy']
        txt = str(t['id'])
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(out, (x - tw // 2 - 6, y - th // 2 - 6), (x + tw // 2 + 6, y + th // 2 + 6), (255, 255, 255), -1)
        cv2.putText(out, txt, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, STATUS_BGR[t['status']], 2, cv2.LINE_AA)
    return out


def report(label, trees, crown_px, gsd, estimated=False):
    sep = '=' * 64
    counts = {s: sum(t['status'] == s for t in trees) for s in STATUS_BGR}
    size = f'~{crown_px:.0f} px' + (f' (~{crown_px * gsd / 100:.1f} m)' if gsd else '')
    if estimated:
        size += ' (estimated automatically; give --gsd and --crown-m for better tree separation)'
    lines = [sep, 'LEAF GUARDIAN ORCHARD REPORT (per-tree dieback screening)', f'Site: {label}',
             f'Date: {datetime.now():%Y-%m-%d %H:%M}', f'Trees found: {len(trees)}   |   crown diameter {size}', sep,
             'SUMMARY']
    for s in STATUS_BGR:
        lines.append(f'  {s + ":":28s} {counts[s]}')
    flagged = sorted([t for t in trees if t['status'] != HEALTHY], key=lambda t: -t['dieback_pct'])
    lines += [sep, 'TREES TO INSPECT (worst first)']
    if not flagged:
        lines.append('  None. All trees look healthy in this image.')
    for t in flagged:
        where = f", damage on the {t['damaged_side']} side of the crown" if t['damaged_side'] else ''
        lines += [f"  Tree #{t['id']} ({t['location']}): {t['status']} - {t['dieback_pct']:.0f}% of crown{where}",
                  f"      Action: {ACTIONS[t['status']]}"]
    lines += [sep, 'METHOD',
              '  Crowns are found from color and split with a watershed. Each crown is scored by a neural',
              '  network (crown-sized windows) plus a dead-foliage color check. Damage concentrated on one side',
              f'  of the crown (>= {SECTORAL_MIN:.0%} of it within a 135-degree wedge) is flagged as limb dieback,',
              '  the typical Eutypa pattern. This is a screening flag, not a diagnosis.',
              '  Best survey times: summer (dead leaves contrast with green foliage) and winter (Eutypa-killed',
              '  limbs keep dry leaves after healthy limbs drop theirs).', sep]
    return '\n'.join(lines)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('site', help='orchard image (or folder of row.col.jpg photos)')
    ap.add_argument('--run', default='health_v3')
    ap.add_argument('--gsd', type=float, default=None, help='cm per pixel of the original image')
    ap.add_argument('--crown-m', type=float, default=None, help='typical crown diameter in meters (needs --gsd)')
    ap.add_argument('--crown-px', type=float, default=None, help='typical crown diameter in original-image pixels')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    composite, _, _ = load_site(a.site)
    model, meta = load_model(os.path.join('ml', 'runs', a.run, 'best.pt'))
    label = os.path.basename(os.path.normpath(a.site if os.path.isdir(a.site) else os.path.splitext(a.site)[0]))
    r = analyze_orchard(composite, model, meta, label, a.gsd, a.crown_m, a.crown_px)
    out = a.out or os.path.join(a.site if os.path.isdir(a.site) else os.path.dirname(a.site), 'nn_results')
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, f'orchard_map_{label}.jpg'), r['map_img'], [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(os.path.join(out, f'orchard_report_{label}.txt'), 'w', encoding='utf-8') as f:
        f.write(r['report'] + '\n')
    json.dump(r['summary'], open(os.path.join(out, f'orchard_{label}.json'), 'w'), indent=2)
    print(r['report'])
    print('saved to', out)


if __name__ == '__main__':
    main()
