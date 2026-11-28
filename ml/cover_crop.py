"""
Cover crop mode: track growth stage across flights and say when to terminate.

Cover crops (cereal grains, brassicas) are usually terminated (mowed / chopped / crimped) at a
growth stage, before they set seed and while they still hold water and nutrients:
  - cereals (rye, oats, barley, wheat): around boot-heading, ~18-24 in tall for rye
  - brassicas (mustard, radish, canola): once flowering starts
As they mature they dry down, which shows up as falling greenness and rising straw/tan color.

For each overhead image this measures (over the plot):
  green cover      share of the image covered by green plants
  greenness        mean VARI index of the vegetation (falls as plants mature and dry)
  flowering        share of bright yellow / white flower pixels (brassicas)
  mature / drying  share of straw-colored vegetation (cereal heads, senescence)

With several flights of the same plot (ordered by photo date), it also tracks the trend:
growth slowing (cover stops increasing), greenness past its peak, and flowering onset, and gives
a termination recommendation. Height can't be measured from one overhead photo; see the note in
the report.

Run from the repo root:
    .venv/Scripts/python ml/cover_crop.py path/to/flight_images/         # several dated images
    .venv/Scripts/python ml/cover_crop.py path/to/one_image.jpg --crop brassica
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS

WORK_SIZE = 1600
FLOWER_START = 0.02        # >= 2% of the image in flower -> flowering has started
MATURE_START = 0.25        # >= 25% of the vegetation straw-colored -> drying down / heading
ESTABLISHED = 0.30         # below 30% green cover the stand is still establishing; straw color is just soil
SLOW_GROWTH = 0.02         # green cover rising < 2 points between flights -> growth has slowed
CLOSED_CANOPY = 0.85       # cover above this can't rise much further
GREENNESS_DROP = 0.10      # greenness 10% below its peak -> past peak


def photo_date(path, img):
    exif = img.getexif()
    for k, v in exif.items():
        if TAGS.get(k) in ('DateTimeOriginal', 'DateTime'):
            try:
                return datetime.strptime(str(v), '%Y:%m:%d %H:%M:%S')
            except ValueError:
                pass
    sub = exif.get_ifd(0x8769)   # Exif sub-IFD holds DateTimeOriginal on most phones and drones
    if 36867 in sub:
        try:
            return datetime.strptime(str(sub[36867]), '%Y:%m:%d %H:%M:%S')
        except ValueError:
            pass
    # Fall back to a date in the filename, e.g. plot_2026-03-14.jpg or DJI_20260314_101500.JPG
    m = re.search(r'(?<!\d)(20\d\d)[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?!\d)', os.path.basename(path))
    if m:
        try:
            return datetime(int(m[1]), int(m[2]), int(m[3]))
        except ValueError:   # e.g. Feb 30
            pass
    return None


def load(path):
    img = ImageOps.exif_transpose(Image.open(path))
    date = photo_date(path, img)
    bgr = cv2.cvtColor(np.asarray(img.convert('RGB')), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    s = min(1.0, WORK_SIZE / max(h, w))
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), date


def measure(bgr):
    """Stage indicators for one image. Returns metrics and pixel masks (for the overlay)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = [hsv[..., i].astype(int) for i in range(3)]
    green = (h >= 33) & (h <= 85) & (s > 40) & (v > 35)
    yellow_flower = (h >= 20) & (h <= 34) & (s > 120) & (v > 160)
    near_plants = cv2.dilate(green.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool)
    white_flower = (s < 35) & (v > 215) & near_plants          # radish / white mustard flowers
    straw = (h >= 12) & (h <= 30) & (s >= 40) & (s <= 150) & (v >= 110) & ~yellow_flower
    straw &= cv2.dilate((green | yellow_flower).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    veg = green | straw | yellow_flower | white_flower
    f = bgr.astype(float) / 255
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    vari = np.clip((G - R) / (G + R - B + 1e-6), -1, 1)
    return {
        'green_cover': float(green.mean()),
        'greenness': float(vari[veg].mean()) if veg.any() else 0.0,
        'flowering': float((yellow_flower | white_flower).mean()),
        'yellow_flowers': float(yellow_flower.mean()),
        'white_flowers': float(white_flower.mean()),
        'mature': float(straw.sum() / max(1, veg.sum())),
    }, {'green': green, 'flower': yellow_flower | white_flower, 'straw': straw}


def stage(m, crop):
    if crop in ('brassica', 'mix') and m['flowering'] >= FLOWER_START:
        return 'Flowering', 'Terminate now: brassicas are flowering. Cut before seed set.'
    # A young stand is mostly bare soil, and tan soil looks like straw (seen on the first real field,
    # 28 Nov 2026: 7% green cover, 56-97% "straw"). Drying only means something once the canopy has filled in.
    if m['green_cover'] < ESTABLISHED:
        return 'Establishing', 'Seedlings are still establishing. Keep growing and re-fly in about 2 weeks.'
    if crop in ('cereal', 'mix') and m['mature'] >= MATURE_START:
        return 'Heading / drying down', 'Terminate soon (within ~1 week): plants are heading and drying.'
    return 'Vegetative', 'Keep growing. Re-fly in 1-2 weeks.'


def trend(series, crop):
    """Termination signals from a time series of measurements (oldest first)."""
    notes, urgent = [], False
    last = series[-1]['metrics']
    if len(series) >= 2:
        prev = series[-2]['metrics']
        d_cover = last['green_cover'] - prev['green_cover']
        days = (series[-1]['date'] - series[-2]['date']).days if series[-1]['date'] and series[-2]['date'] else None
        per = f' over {days} days' if days else ''
        if d_cover < SLOW_GROWTH:
            notes.append(f'Growth has slowed: green cover changed {d_cover * 100:+.1f} points{per}.')
            urgent = True
        else:
            notes.append(f'Still growing: green cover up {d_cover * 100:.1f} points{per}.')
        peak = max(s['metrics']['greenness'] for s in series)
        # VARI can go negative, so compare in index units (a ratio would give nonsense like "107% below")
        if peak - last['greenness'] > max(0.03, GREENNESS_DROP * abs(peak)):
            notes.append(f"Greenness has dropped from its peak of {peak:.2f} to {last['greenness']:.2f}: plants are "
                         'maturing and drying (water content falling).')
            urgent = True
    if last['green_cover'] >= CLOSED_CANOPY:
        notes.append('Canopy has closed (cover above 85%); cover alone can no longer show growth.')
    first_flower = next((s for s in series if s['metrics']['flowering'] >= FLOWER_START), None)
    if crop in ('brassica', 'mix') and first_flower:
        notes.append(f"Flowering first detected in {first_flower['name']}.")
        urgent = True
    return notes, urgent


def overlay(bgr, masks):
    out = (bgr * 0.55).astype(np.uint8)
    out[masks['green']] = bgr[masks['green']]
    out[masks['straw']] = (0.4 * bgr[masks['straw']] + 0.6 * np.array([60, 170, 230])).astype(np.uint8)
    out[masks['flower']] = (0.3 * bgr[masks['flower']] + 0.7 * np.array([200, 60, 230])).astype(np.uint8)
    return out


def analyze_cover_crop(images, crop='mix', label='cover_crop'):
    """images: list of (name, bgr, date). Returns metrics per flight, a chart, overlays, and a report."""
    series = []
    for name, bgr, date in images:
        m, masks = measure(bgr)
        st, action = stage(m, crop)
        series.append({'name': name, 'date': date, 'metrics': m, 'stage': st, 'action': action,
                       'overlay': overlay(bgr, masks)})
    series.sort(key=lambda s: (s['date'] is None, s['date'] or datetime.min, s['name']))
    notes, urgent = trend(series, crop)
    last = series[-1]
    if last['stage'] != 'Vegetative':
        decision = last['action']
    elif urgent:
        decision = 'Schedule termination within ~1-2 weeks: growth is slowing and/or plants are drying down.'
    else:
        decision = last['action']
    chart = draw_chart(series) if len(series) > 1 else None
    rep = report(label, crop, series, notes, decision)
    return {'series': series, 'chart': chart, 'decision': decision, 'notes': notes, 'report': rep,
            'summary': {'site': label, 'mode': 'cover_crop', 'crop': crop, 'decision': decision, 'notes': notes,
                        'flights': [{'name': s['name'], 'date': s['date'].isoformat() if s['date'] else None,
                                     'stage': s['stage'], **{k: round(v, 4) for k, v in s['metrics'].items()}}
                                    for s in series]}}


def draw_chart(series):
    x = list(range(len(series)))
    labels = [s['date'].strftime('%b %d') if s['date'] else s['name'][:10] for s in series]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(x, [100 * s['metrics']['green_cover'] for s in series], 'o-', color='#2e7d4f', label='Green cover (%)')
    ax.plot(x, [100 * s['metrics']['flowering'] for s in series], 's-', color='#b03ad6', label='Flowering (%)')
    ax.plot(x, [100 * s['metrics']['mature'] for s in series], '^-', color='#d8962a', label='Straw / drying (% of plants)')
    ax2 = ax.twinx()
    ax2.plot(x, [s['metrics']['greenness'] for s in series], 'd--', color='#1f6feb', label='Greenness (VARI)')
    ax2.set_ylabel('greenness', color='#1f6feb')
    ax.set_xticks(x, labels)
    ax.set_ylabel('%')
    ax.grid(alpha=.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc='upper left')
    ax.set_title('Cover crop growth across flights')
    plt.tight_layout()
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR)
    plt.close(fig)
    return img


def report(label, crop, series, notes, decision):
    sep = '=' * 64
    lines = [sep, 'LEAF GUARDIAN COVER CROP REPORT', f'Plot: {label}   |   crop type: {crop}',
             f'Date: {datetime.now():%Y-%m-%d %H:%M}   |   flights analyzed: {len(series)}', sep,
             'RECOMMENDATION', f'  {decision}']
    for n in notes:
        lines.append(f'  - {n}')
    lines += [sep, 'FLIGHTS (oldest first)',
              '  date        green cover  greenness  flowering  straw/drying  stage']
    for s in series:
        m = s['metrics']
        d = s['date'].strftime('%Y-%m-%d') if s['date'] else s['name'][:10]
        lines.append(f"  {d:11s} {100 * m['green_cover']:9.0f}%  {m['greenness']:9.2f}  {100 * m['flowering']:8.1f}%"
                     f"  {100 * m['mature']:11.0f}%   {s['stage']}")
    lines += [sep, 'NOTES',
              '  Termination timing: cereals around boot-heading (~18-24 in for rye); brassicas at first flowering.',
              '  Height cannot be measured from a single overhead photo. To track height, fly overlapping photos',
              '  and build a 3D canopy height model (e.g. with OpenDroneMap), or photograph a marked pole in the plot.',
              '  Flowering detection looks for bright yellow (mustard, canola) and white (radish) flowers.', sep]
    return '\n'.join(lines)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('path', help='an image, or a folder of images of the same plot from different dates')
    ap.add_argument('--crop', choices=['cereal', 'brassica', 'mix'], default='mix')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    paths = [a.path] if os.path.isfile(a.path) else sorted(set(
        p for e in ('jpg', 'jpeg', 'png', 'JPG') for p in glob.glob(os.path.join(a.path, f'*.{e}'))))
    images = [(os.path.splitext(os.path.basename(p))[0], *load(p)) for p in paths]
    label = os.path.basename(os.path.normpath(a.path if os.path.isdir(a.path) else os.path.splitext(a.path)[0]))
    r = analyze_cover_crop(images, a.crop, label)
    out = a.out or os.path.join(a.path if os.path.isdir(a.path) else os.path.dirname(a.path), 'nn_results')
    os.makedirs(out, exist_ok=True)
    if r['chart'] is not None:
        cv2.imwrite(os.path.join(out, f'covercrop_chart_{label}.png'), r['chart'])
    for s in r['series']:
        cv2.imwrite(os.path.join(out, f"covercrop_overlay_{s['name']}.jpg"), s['overlay'], [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(out, f'covercrop_report_{label}.txt'), 'w', encoding='utf-8') as f:
        f.write(r['report'] + '\n')
    json.dump(r['summary'], open(os.path.join(out, f'covercrop_{label}.json'), 'w'), indent=2)
    print(r['report'])
    print('saved to', out)


if __name__ == '__main__':
    main()
