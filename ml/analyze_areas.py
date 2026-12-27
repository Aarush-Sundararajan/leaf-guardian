"""
Find individual plants and problem AREAS in a stitched site image (no fixed grid).

Instead of scoring a fixed grid, this script:

  1. builds a smooth HEALTH HEATMAP by sliding the neural network over the image in
     overlapping windows at two scales (each pixel's health = weighted average of every
     window that covers it)
  2. finds VEGETATION pixels and splits them into individual PLANTS / plant patches
     (distance-transform watershed, so touching shrubs are separated)
  3. outlines PROBLEM AREAS: connected regions of plants whose health is below the
     Monitor threshold, traced along the real plant shapes
  4. ranks problem areas by severity x size, describes where they are, how big they are
     (share of the site, or m^2 if --gsd is given), and what to do
  5. writes an annotated map, a heatmap, a text report and a JSON file

Run from the repo root:
    .venv/Scripts/python ml/analyze_areas.py data/drone_imagery/grid_test
    .venv/Scripts/python ml/analyze_areas.py path/to/composite.jpg --gsd 0.5   # 0.5 cm per pixel
"""

import argparse
import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join('software', 'ndvi_pipeline'))
from rgb_health import (TIER_COLORS_BGR, TIER_CRITICAL, TIER_HEALTHY, TIER_MONITOR,   # noqa: E402
                        TIER_STRESSED, classify_tier, get_recommendation)
from stitch_grid import scan_grid_folder, stitch_composite   # noqa: E402
from health_model import load_model, score_crops   # noqa: E402

WORK_SIZE = 1600          # long side of the working image, in pixels (never enlarged)
# Window size as a fraction of the short side. The right size depends on how zoomed-in the image is:
# small windows find individual patches in a site survey; a close-up of one plant needs big windows,
# or the network sees only fragments of a leaf (tested: healthy close-up scored 0.39 at 1/8, 0.87 at 1/2).
SCALES = {'site': (1 / 4, 1 / 8), 'closeup': (1 / 2, 1 / 3)}
MIN_WINDOW = 96           # pixels; smaller windows get blurry when upscaled and read as stressed
STRIDE = 1 / 3            # window step as a fraction of the window size
PROBLEM_BELOW = 0.40      # health below this (Action Needed / Critical) counts as a problem
MIN_AREA = 0.002          # ignore problem areas / plants smaller than 0.2% of the image
TIER_ORDER = [TIER_CRITICAL, TIER_STRESSED, TIER_MONITOR, TIER_HEALTHY]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_site(path):
    if os.path.isdir(path):
        tiles, gr, gc = scan_grid_folder(path)
        composite, _, _ = stitch_composite(tiles, gr, gc)
    else:
        composite = cv2.imread(path)
        if composite is None:
            raise FileNotFoundError(path)
    h, w = composite.shape[:2]
    scale = min(1.0, WORK_SIZE / max(h, w))
    work = cv2.resize(composite, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return composite, work, scale


# ---------------------------------------------------------------------------
# 1. Health heatmap
# ---------------------------------------------------------------------------

def health_heatmap(model, meta, bgr, scales=SCALES['site']):
    """Dense P(healthy) map from overlapping windows at several scales, Hann-weighted."""
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    for frac in scales:
        p = min(min(H, W), max(MIN_WINDOW, int(min(H, W) * frac)))
        step = max(8, int(p * STRIDE))
        ys = list(range(0, max(1, H - p + 1), step)) + [max(0, H - p)]
        xs = list(range(0, max(1, W - p + 1), step)) + [max(0, W - p)]
        boxes = sorted({(y, x) for y in ys for x in xs})
        win = np.outer(np.hanning(p + 2)[1:-1], np.hanning(p + 2)[1:-1]).astype(np.float32)
        for i in range(0, len(boxes), 128):
            chunk = boxes[i:i + 128]
            crops = [Image.fromarray(rgb[y:y + p, x:x + p]) for y, x in chunk]
            scores = score_crops(model, meta, crops)
            for (y, x), s in zip(chunk, scores):
                acc[y:y + p, x:x + p] += s * win
                wsum[y:y + p, x:x + p] += win
    return acc / np.maximum(wsum, 1e-6)


# ---------------------------------------------------------------------------
# 2. Vegetation mask and individual plants
# ---------------------------------------------------------------------------

def vegetation_mask(bgr, sparse=False):
    """Pixel-level plant mask (same color rule as health_model.vegetation_fraction), cleaned up.

    sparse=True is for fine-grained vegetation seen from a height (seedlings in furrows, grass, thin
    canopies): instead of keeping only solid blobs, it marks zones where at least 10% of nearby pixels
    are plant-colored. The result is "vegetated ground", not individual leaves."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # yellow counts only when bright and strongly saturated (yellowing leaves); dry tan soil is H~19, S~95
    veg = (((h >= 33) & (h <= 85) & (s > 30)) | ((h >= 20) & (h < 33) & (s > 120) & (v > 110))) & (v > 30)
    if sparse:
        win = max(9, int(min(bgr.shape[:2]) / 60)) | 1
        density = cv2.blur(veg.astype(np.float32), (win, win))
        zone = (cv2.GaussianBlur(density, (0, 0), win / 3) > 0.10).astype(np.uint8)
        zone = cv2.morphologyEx(zone, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win)))
        return zone > 0
    veg = veg.astype(np.uint8) * 255
    k = max(3, int(min(bgr.shape[:2]) / 150)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    veg = cv2.morphologyEx(veg, cv2.MORPH_OPEN, kernel)
    veg = cv2.morphologyEx(veg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k)))
    return fill_holes(veg > 0, max_frac=0.01)


def fill_holes(mask, max_frac):
    """Fill small gaps fully enclosed by vegetation (deep shadows inside a shrub are still the shrub)."""
    inv = (~mask).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    H, W = mask.shape
    out = mask.copy()
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches_edge = x == 0 or y == 0 or x + w == W or y + h == H
        if not touches_edge and area < max_frac * H * W:
            out[lab == i] = True
    return out


def split_plants(veg):
    """Split the vegetation mask into individual plants / patches with a distance-transform watershed."""
    mask = veg.astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    min_side = min(veg.shape)
    # Seeds: well-separated local maxima of the distance map (plant "centers")
    peak_r = max(5, int(min_side / 25))
    dil = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * peak_r + 1, 2 * peak_r + 1)))
    seeds = ((dist == dil) & (dist > min_side / 60)).astype(np.uint8)
    n, markers = cv2.connectedComponents(seeds)
    markers = markers + 1
    markers[mask == 0] = 0
    unknown = (mask > 0) & (seeds == 0)
    markers[unknown] = 0
    markers[mask == 0] = 1                         # background marker
    ws = cv2.watershed(cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR), markers.astype(np.int32))
    labels = np.where((ws > 1) & (mask > 0), ws - 1, 0)
    return labels


# ---------------------------------------------------------------------------
# 3-4. Problem areas and descriptions
# ---------------------------------------------------------------------------

def position_name(cy, cx, H, W):
    v = ['upper', 'middle', 'lower'][min(2, int(3 * cy / H))]
    h = ['left', 'center', 'right'][min(2, int(3 * cx / W))]
    return 'center' if (v, h) == ('middle', 'center') else (f'{v}-{h}' if v != 'middle' else f'middle-{h}')


def size_text(px, total_px, px_per_m2):
    pct = 100 * px / total_px
    return f'{pct:.1f}% of site' + (f', ~{px / px_per_m2:.1f} m²' if px_per_m2 else '')


def problem_areas(heat, veg, px_per_m2, site_px=None):
    H, W = heat.shape
    bad = (veg & (heat < PROBLEM_BELOW)).astype(np.uint8)
    k = max(3, int(min(H, W) / 60)) | 1
    bad = cv2.morphologyEx(bad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bad)
    areas = []
    for i in range(1, n):
        px = stats[i, cv2.CC_STAT_AREA]
        if px < MIN_AREA * H * W:
            continue
        region = lab == i
        score = float(heat[region & veg].mean()) if (region & veg).any() else float(heat[region].mean())
        tier = classify_tier(score)
        areas.append({
            'mask': region,
            'score': score,
            'tier': tier,
            'pixels': int(px),
            'size': size_text(px, site_px or H * W, px_per_m2),
            'location': position_name(cents[i][1], cents[i][0], H, W),
            'center_xy': [int(cents[i][0]), int(cents[i][1])],
            'priority': float((1 - score) * px),
        })
    areas.sort(key=lambda a: -a['priority'])
    for r, a in enumerate(areas, 1):
        a['rank'] = r
    return areas


def plants_table(labels, heat, px_per_m2, site_px=None):
    H, W = heat.shape
    plants = []
    for i in range(1, labels.max() + 1):
        m = labels == i
        px = int(m.sum())
        if px < MIN_AREA * H * W:
            continue
        ys, xs = np.nonzero(m)
        score = float(heat[m].mean())
        plants.append({'mask': m, 'score': score, 'tier': classify_tier(score), 'pixels': px,
                       'size': size_text(px, site_px or H * W, px_per_m2),
                       'location': position_name(ys.mean(), xs.mean(), H, W),
                       'center_xy': [int(xs.mean()), int(ys.mean())]})
    plants.sort(key=lambda p: p['score'])
    for r, p in enumerate(plants, 1):
        p['id'] = r
    return plants


# ---------------------------------------------------------------------------
# 5. Outputs
# ---------------------------------------------------------------------------

def draw_map(work, veg, plants, areas):
    out = work.copy()
    tint = work.copy()
    for p in plants:
        tint[p['mask']] = TIER_COLORS_BGR[p['tier']]
    out = np.where(veg[..., None], cv2.addWeighted(tint, 0.35, work, 0.65, 0), (work * 0.55).astype(np.uint8))
    for p in plants:   # thin outline around every plant / patch
        cs, _ = cv2.findContours(p['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, TIER_COLORS_BGR[p['tier']], 2)
    for a in areas:    # thick numbered outline around every problem area
        cs, _ = cv2.findContours(a['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (255, 255, 255), 7)
        cv2.drawContours(out, cs, -1, TIER_COLORS_BGR[a['tier']], 3)
        x, y = a['center_xy']
        cv2.circle(out, (x, y), 24, (255, 255, 255), -1)
        cv2.circle(out, (x, y), 24, (0, 0, 0), 2)
        cv2.putText(out, str(a['rank']), (x - 9 if a['rank'] < 10 else x - 17, y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def draw_heatmap(work, heat, veg):
    # JET runs blue (low) -> red (high); invert so red = unhealthy, blue = healthy
    color = cv2.applyColorMap(((1 - heat) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    blend = cv2.addWeighted(color, 0.5, work, 0.5, 0)
    return np.where(veg[..., None], blend, (work * 0.45).astype(np.uint8))


def report(label, heat, veg, plants, areas, gsd, site_px=None):
    H, W = heat.shape
    sep = '=' * 64
    plant_share = 100 * veg.sum() / (site_px or veg.size)
    counts = {t: sum(p['tier'] == t for p in plants) for t in TIER_ORDER}
    overall = float(heat[veg].mean()) if veg.any() else float('nan')
    lines = [sep, 'LEAF GUARDIAN SITE HEALTH REPORT (area mode, neural network)', f'Site: {label}',
             f'Date: {datetime.now():%Y-%m-%d %H:%M}',
             f'Plant cover: {plant_share:.0f}% of the image  |  {len(plants)} plants / plant patches found',
             f'Overall plant health score: {overall:.2f} / 1.00', sep, 'PLANTS BY TIER']
    for t in TIER_ORDER:
        lines.append(f'  {t + ":":15s} {counts[t]}')
    lines += [sep, 'WHERE TO FOCUS (problem areas, most urgent first)']
    if not areas:
        lines.append('  No Action Needed or Critical areas found. Keep the regular monitoring schedule.')
    for a in areas:
        lines += [f"  #{a['rank']}  {a['location'].upper()}: {a['tier']} (health {a['score']:.2f}), {a['size']}",
                  f"      Action: {get_recommendation(a['tier'])}"]
    watch = [p for p in plants if p['tier'] == TIER_MONITOR]
    if watch:
        lines += ['', f'  Also keep an eye on {len(watch)} plant(s) in the Monitor tier: '
                      + ', '.join(f"#{p['id']} ({p['location']})" for p in watch[:10])]
    lines += [sep, 'METHOD',
              '  A neural network trained on healthy vs. stressed vegetation was slid across the image in',
              '  overlapping windows at two scales to build a health heatmap. Plants were found from color and',
              '  separated with a watershed split; problem areas are connected plant regions scoring below',
              f'  {PROBLEM_BELOW:.2f}. Visible light only: confirm flagged areas on the ground.'
              + ('' if gsd else '\n  Tip: pass --gsd <cm per pixel> to get areas in square meters.'), sep]
    return '\n'.join(lines)


def analyze(composite, model, meta, label='site', gsd=None, kind='site', work_size=None, scales=None, sparse=False):
    """Run the full area analysis on one BGR image. Used by main() and by the web app (app.py).

    work_size / scales override the working resolution and window sizes (for large mosaics, where the
    default 1600 px would blur plants away). Empty (black) mosaic areas are left out of all percentages.
    kind: 'site' (drone survey / stitched image, many plants) or 'closeup' (one plant fills the photo).
    Returns a dict with the working image, heatmap, vegetation mask, plants, problem areas,
    rendered map / heatmap images, the text report, and a JSON-ready summary.
    """
    h, w = composite.shape[:2]
    scale = min(1.0, (work_size or WORK_SIZE) / max(h, w))
    work = cv2.resize(composite, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    site_px = int((work.max(2) > 12).sum())          # photographed ground; black = gaps in a mosaic
    with torch.no_grad():
        heat = health_heatmap(model, meta, work, scales or SCALES[kind])
    veg = vegetation_mask(work, sparse)
    px_per_m2 = (100 / (gsd / scale)) ** 2 if gsd else None
    plants = plants_table(split_plants(veg), heat, px_per_m2, site_px)
    areas = problem_areas(heat, veg, px_per_m2, site_px)
    strip = lambda d: {k: v for k, v in d.items() if k != 'mask'}   # noqa: E731
    return {
        'work': work, 'heat': heat, 'veg': veg, 'plants': plants, 'areas': areas,
        'map_img': draw_map(work, veg, plants, areas),
        'heat_img': draw_heatmap(work, heat, veg),
        'report': report(label, heat, veg, plants, areas, gsd, site_px),
        'summary': {
            'site': label, 'model': meta['model'], 'kind': kind,
            'overall_health': float(heat[veg].mean()) if veg.any() else None,
            'plant_cover': float(veg.sum() / max(1, site_px)),
            'tier_counts': {t: sum(p['tier'] == t for p in plants) for t in TIER_ORDER},
            'plants': [strip(p) for p in plants], 'problem_areas': [strip(x) for x in areas],
        },
    }


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('site', help='stitched composite image, or a folder of row.col.jpg photos')
    ap.add_argument('--run', default='health_v3', help='trained model run in ml/runs/')
    ap.add_argument('--gsd', type=float, default=None,
                    help='ground sample distance of the ORIGINAL image in cm per pixel (for m² areas)')
    ap.add_argument('--closeup', action='store_true', help='image is a close-up of one plant, not a site survey')
    ap.add_argument('--work-size', type=int, default=None, help='working long side in px (default 1600; use ~4000 for mosaics)')
    ap.add_argument('--windows', type=float, nargs='+', default=None,
                    help='window sizes as fractions of the short side, e.g. 0.083 0.042 for mosaics')
    ap.add_argument('--sparse', action='store_true',
                    help='fine-grained vegetation (seedlings, grass): map vegetated zones instead of solid plants')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    composite, _, _ = load_site(a.site)
    model, meta = load_model(os.path.join('ml', 'runs', a.run, 'best.pt'))
    label = os.path.basename(os.path.normpath(a.site if os.path.isdir(a.site) else os.path.splitext(a.site)[0]))
    r = analyze(composite, model, meta, label, a.gsd, 'closeup' if a.closeup else 'site', a.work_size,
                tuple(a.windows) if a.windows else None, a.sparse)

    base = a.site if os.path.isdir(a.site) else os.path.dirname(a.site)
    out = a.out or os.path.join(base, 'nn_results')
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, f'area_map_{label}.jpg'), r['map_img'], [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(out, f'area_heatmap_{label}.jpg'), r['heat_img'], [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(os.path.join(out, f'area_report_{label}.txt'), 'w', encoding='utf-8') as f:
        f.write(r['report'] + '\n')
    json.dump(r['summary'], open(os.path.join(out, f'area_{label}.json'), 'w'), indent=2)
    print(r['report'])
    print('saved to', out)


if __name__ == '__main__':
    main()
