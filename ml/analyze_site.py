"""
Analyze a full stitched site image with the neural network and report where to focus.

Given one stitched composite (or a folder of <row>.<col>.jpg survey photos, which are
stitched first), this script:

  1. splits the site into a grid of zones and scores each zone with the neural network
     (score = probability the zone shows healthy vegetation, 0-1)
  2. marks zones with little or no vegetation (soil, paths, water) as "No plants"
  3. assigns each plant zone a tier: Healthy / Monitor / Action Needed / Critical
  4. groups neighbouring Action Needed / Critical zones into FOCUS AREAS, ranks them,
     and describes where they are on the site and what to do
  5. writes an annotated map (PNG), a plain-text report, and a JSON file

Run from the repo root:
    .venv/Scripts/python ml/analyze_site.py data/drone_imagery/grid_test
    .venv/Scripts/python ml/analyze_site.py path/to/composite.png --grid 8
"""

import argparse
import json
import os
import sys
from datetime import datetime

import cv2
import numpy as np

sys.path.insert(0, os.path.join('software', 'ndvi_pipeline'))
from rgb_health import (TIER_COLORS_BGR, TIER_CRITICAL, TIER_HEALTHY, TIER_MONITOR,   # noqa: E402
                        TIER_STRESSED, classify_tier, get_recommendation)
from stitch_grid import scan_grid_folder, stitch_composite   # noqa: E402
from health_model import load_model, score_grid, vegetation_fraction   # noqa: E402

NO_PLANTS = 'No plants'
MIN_VEG = 0.15            # below this share of vegetation pixels, a zone is "No plants"
TIER_ORDER = [TIER_CRITICAL, TIER_STRESSED, TIER_MONITOR, TIER_HEALTHY]
COLORS = dict(TIER_COLORS_BGR, **{NO_PLANTS: (130, 130, 130)})


def load_site(path, grid):
    """Return (composite BGR image, rows, cols)."""
    if os.path.isdir(path):
        tiles, gr, gc = scan_grid_folder(path)
        composite, _, _ = stitch_composite(tiles, gr, gc)
        rows, cols = (grid, grid) if grid else (gr * 3, gc * 3)
    else:
        composite = cv2.imread(path)
        if composite is None:
            raise FileNotFoundError(path)
        h, w = composite.shape[:2]
        n = grid or 8   # ~8 zones along the long side, roughly square zones
        rows, cols = (n, max(1, round(n * w / h))) if h >= w else (max(1, round(n * h / w)), n)
    return composite, rows, cols


def position_name(r, c, rows, cols):
    """Describe a zone position on the site in plain words (e.g. 'upper-left')."""
    v = ['upper', 'middle', 'lower'][min(2, int(3 * r / rows))]
    h = ['left', 'center', 'right'][min(2, int(3 * c / cols))]
    if v == 'middle' and h == 'center':
        return 'center'
    return f'{v}-{h}' if v != 'middle' else f'middle-{h}'


def focus_areas(tiers, scores, problem=(TIER_STRESSED, TIER_CRITICAL)):
    """Group 4-connected problem zones into areas, ranked by severity x size."""
    rows, cols = len(tiers), len(tiers[0])
    seen, areas = set(), []
    for r in range(rows):
        for c in range(cols):
            if (r, c) in seen or tiers[r][c] not in problem:
                continue
            stack, cells = [(r, c)], []
            seen.add((r, c))
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < rows and 0 <= nx < cols and (ny, nx) not in seen and tiers[ny][nx] in problem:
                        seen.add((ny, nx))
                        stack.append((ny, nx))
            vals = [scores[y, x] for y, x in cells]
            worst = TIER_CRITICAL if any(tiers[y][x] == TIER_CRITICAL for y, x in cells) else TIER_STRESSED
            cy = np.mean([y for y, _ in cells])
            cx = np.mean([x for _, x in cells])
            areas.append({
                'zones': sorted((y + 1, x + 1) for y, x in cells),
                'size': len(cells),
                'mean_score': float(np.mean(vals)),
                'worst_tier': worst,
                'location': position_name(cy, cx, rows, cols),
                'priority': float(sum(1 - v for v in vals)),
            })
    areas.sort(key=lambda a: -a['priority'])
    for i, a in enumerate(areas, 1):
        a['rank'] = i
    return areas


def annotate(composite, scores, tiers, areas, rows, cols):
    h, w = composite.shape[:2]
    scale = 1600 / max(h, w)
    img = cv2.resize(composite, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    ch, cw = H / rows, W / cols
    overlay = img.copy()
    for r in range(rows):
        for c in range(cols):
            p0, p1 = (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch))
            cv2.rectangle(overlay, p0, p1, COLORS[tiers[r][c]], -1)
    img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    for r in range(rows):
        for c in range(cols):
            p0, p1 = (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch))
            cv2.rectangle(img, p0, p1, COLORS[tiers[r][c]], 2)
            label = '--' if tiers[r][c] == NO_PLANTS else f'{scores[r, c]:.2f}'
            cv2.putText(img, label, (p0[0] + 6, p0[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
    # Outline and number each focus area
    for a in areas:
        mask = np.zeros((H, W), np.uint8)
        for (r, c) in a['zones']:
            cv2.rectangle(mask, (int((c - 1) * cw), int((r - 1) * ch)), (int(c * cw), int(r * ch)), 255, -1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (255, 255, 255), 6)
        cv2.drawContours(img, contours, -1, (0, 0, 0), 2)
        r0, c0 = a['zones'][0]
        center = (int((c0 - 0.5) * cw), int((r0 - 0.5) * ch))
        cv2.circle(img, center, 22, (255, 255, 255), -1)
        cv2.circle(img, center, 22, (0, 0, 0), 2)
        cv2.putText(img, str(a['rank']), (center[0] - 8, center[1] + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 2, cv2.LINE_AA)
    return img


def write_report(path, label, scores, tiers, areas, rows, cols, model_meta):
    plant = [(r, c) for r in range(rows) for c in range(cols) if tiers[r][c] != NO_PLANTS]
    counts = {t: sum(tiers[r][c] == t for r in range(rows) for c in range(cols)) for t in TIER_ORDER + [NO_PLANTS]}
    overall = float(np.mean([scores[r, c] for r, c in plant])) if plant else float('nan')
    sep = '=' * 60
    lines = [
        sep, 'LEAF GUARDIAN SITE HEALTH REPORT (neural network)',
        f'Site: {label}',
        f'Date: {datetime.now():%Y-%m-%d %H:%M}',
        f'Grid: {rows} x {cols} zones ({len(plant)} with plants, {counts[NO_PLANTS]} without)',
        sep, 'SUMMARY',
    ]
    for t in TIER_ORDER:
        pct = counts[t] / len(plant) * 100 if plant else 0
        lines.append(f'  {t + ":":15s} {counts[t]:3d} zones ({pct:.0f}% of plant zones)')
    lines += [f'  Overall plant health score: {overall:.2f} / 1.00', sep, 'WHERE TO FOCUS']
    if not areas:
        lines.append('  No Action Needed or Critical zones. Keep the regular monitoring schedule.')
    for a in areas:
        zones = ', '.join(f'({r},{c})' for r, c in a['zones'][:8]) + (' ...' if a['size'] > 8 else '')
        lines += [
            f"  #{a['rank']}  {a['location'].upper()} area: {a['size']} zone(s), worst tier {a['worst_tier']}, "
            f"avg score {a['mean_score']:.2f}",
            f'      Zones (row,col): {zones}',
            f"      Action: {get_recommendation(a['worst_tier'])}",
        ]
    monitor = [(r + 1, c + 1) for r in range(rows) for c in range(cols) if tiers[r][c] == TIER_MONITOR]
    if monitor:
        lines += ['', f'  Also keep an eye on {len(monitor)} Monitor zone(s): '
                      + ', '.join(f'({r},{c})' for r, c in monitor[:12]) + (' ...' if len(monitor) > 12 else '')]
    lines += [
        sep, 'METHOD',
        f"  Each zone scored by a {model_meta['model']} neural network fine-tuned to tell healthy",
        '  from stressed vegetation (disease, nutrient deficiency, wilting). Score = probability the',
        f'  zone is healthy. Zones with under {MIN_VEG:.0%} vegetation pixels are marked "No plants".',
        '  Focus areas are groups of neighbouring Action Needed / Critical zones, ranked by',
        '  severity x size. Visible-light only: confirm flagged areas on the ground.',
        sep,
    ]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return '\n'.join(lines)


def main():
    sys.stdout.reconfigure(encoding='utf-8')   # report contains non-ASCII punctuation
    ap = argparse.ArgumentParser()
    ap.add_argument('site', help='stitched composite image, or a folder of row.col.jpg photos')
    ap.add_argument('--grid', type=int, default=None, help='zones per side (default: 3 per photo)')
    ap.add_argument('--run', default='health_v1', help='trained model run in ml/runs/')
    ap.add_argument('--out', default=None, help='output folder (default: <site>/nn_results)')
    a = ap.parse_args()

    composite, rows, cols = load_site(a.site, a.grid)
    model, meta = load_model(os.path.join('ml', 'runs', a.run, 'best.pt'))
    scores = score_grid(model, meta, composite, rows, cols)
    veg = vegetation_fraction(composite, rows, cols)
    tiers = [[NO_PLANTS if veg[r, c] < MIN_VEG else classify_tier(scores[r, c]) for c in range(cols)]
             for r in range(rows)]
    areas = focus_areas(tiers, scores)

    base = a.site if os.path.isdir(a.site) else os.path.dirname(a.site)
    label = os.path.basename(os.path.normpath(a.site if os.path.isdir(a.site) else os.path.splitext(a.site)[0]))
    out = a.out or os.path.join(base, 'nn_results')
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, f'nn_health_map_{label}.png'), annotate(composite, scores, tiers, areas, rows, cols))
    print(write_report(os.path.join(out, f'nn_health_report_{label}.txt'), label, scores, tiers, areas,
                       rows, cols, meta))
    json.dump({'site': label, 'rows': rows, 'cols': cols, 'scores': scores.round(4).tolist(),
               'vegetation_fraction': veg.round(3).tolist(), 'tiers': tiers, 'focus_areas': areas,
               'model': meta['model']},
              open(os.path.join(out, f'nn_health_{label}.json'), 'w'), indent=2)
    print('saved to', out)


if __name__ == '__main__':
    main()
