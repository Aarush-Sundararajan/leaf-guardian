"""
Label grid cells from survey photos to build LEAF Guardian's own training dataset.

Splits every photo in a folder into a grid, shows one cell at a time (with the full
photo for context), and records a label for each keypress:

    H = healthy     S = stressed (yellowing, wilting, spots)     D = dead / dry
    N = no plants (soil, path, rock, water)      SPACE = skip      B = back      Q = quit

Labels are appended to <folder>/labels.csv, and each labeled cell is saved as a JPEG under
ml/data/labeled/<label>/, ready to merge into training. Already-labeled cells are skipped,
so you can stop and resume any time.

Run from the repo root:
    .venv/Scripts/python ml/label_tool.py data/drone_imagery/grid_test --grid 4
"""

import argparse
import csv
import glob
import os

import cv2

KEYS = {ord('h'): 'healthy', ord('s'): 'stressed', ord('d'): 'dead', ord('n'): 'no_plants'}
OUT_DIR = os.path.join('ml', 'data', 'labeled')


def load_done(csv_path):
    if not os.path.exists(csv_path):
        return {}
    with open(csv_path, newline='') as f:
        return {(r['photo'], int(r['row']), int(r['col'])): r['label'] for r in csv.DictReader(f)}


def cells_of(img, n):
    h, w = img.shape[:2]
    ch, cw = h // n, w // n
    for i in range(n):
        for j in range(n):
            yield i, j, (j * cw, i * ch, cw, ch)


def show(photo, img, rect, idx, total, n):
    x, y, cw, ch = rect
    ctx = img.copy()
    cv2.rectangle(ctx, (x, y), (x + cw, y + ch), (0, 255, 255), max(4, img.shape[1] // 300))
    ctx = cv2.resize(ctx, (600, int(600 * img.shape[0] / img.shape[1])))
    cell = cv2.resize(img[y:y + ch, x:x + cw], (600, int(600 * ch / cw)))
    canvas_h = max(ctx.shape[0], cell.shape[0]) + 60
    canvas = cv2.copyMakeBorder(cv2.hconcat([_pad(ctx, canvas_h - 60), _pad(cell, canvas_h - 60)]),
                                0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(canvas, f'{os.path.basename(photo)}  cell {idx}/{total}   '
                        f'H=healthy S=stressed D=dead N=no plants  SPACE=skip B=back Q=quit',
                (10, canvas_h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imshow('LEAF Guardian labeler', canvas)


def _pad(im, h):
    return cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--grid', type=int, default=4, help='cells per side for each photo')
    a = ap.parse_args()

    photos = sorted(set(glob.glob(os.path.join(a.folder, '*.jpg')) + glob.glob(os.path.join(a.folder, '*.JPG'))))
    csv_path = os.path.join(a.folder, 'labels.csv')
    done = load_done(csv_path)
    queue = [(p, i, j, r) for p in photos for (i, j, r) in cells_of(cv2.imread(p), a.grid)
             if (os.path.basename(p), i + 1, j + 1) not in done]
    print(f'{len(photos)} photos, {len(done)} cells already labeled, {len(queue)} to go')

    new = not os.path.exists(csv_path)
    f = open(csv_path, 'a', newline='')
    w = csv.writer(f)
    if new:
        w.writerow(['photo', 'row', 'col', 'grid', 'label'])

    cache, k, history = {}, 0, []
    while k < len(queue):
        photo, i, j, rect = queue[k]
        img = cache.setdefault(photo, cv2.imread(photo))
        show(photo, img, rect, k + 1, len(queue), a.grid)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        if key == ord('b') and history:
            k = history.pop()   # re-label: the newer row in labels.csv wins
            continue
        if key in KEYS:
            label = KEYS[key]
            x, y, cw, ch = rect
            d = os.path.join(OUT_DIR, label)
            os.makedirs(d, exist_ok=True)
            stem = os.path.splitext(os.path.basename(photo))[0]
            folder = os.path.basename(os.path.normpath(a.folder))
            cv2.imwrite(os.path.join(d, f'{folder}__{stem}_r{i+1}c{j+1}.jpg'), img[y:y + ch, x:x + cw])
            w.writerow([os.path.basename(photo), i + 1, j + 1, a.grid, label])
            f.flush()
        history.append(k)
        k += 1

    f.close()
    cv2.destroyAllWindows()
    print('labels saved to', csv_path)


if __name__ == '__main__':
    main()
