"""
Build a mock orchard image with a known answer, to test orchard mode's dieback-pattern logic.

No public labeled Eutypa imagery exists, so this is a LOGIC test, not a disease test: 16 round tree
crowns cut from real overhead canopy photos (held-out soybean UAV test images) on a dry-soil background.
Each crown is given one condition:

  healthy          unchanged (8 trees)
  limb dieback     one 120-degree wedge recolored to dry brown leaves, at different sides (4 trees)
  whole-canopy     pale / yellowed foliage with scattered brown patches all around (2 trees)
  severe decline   most of the crown recolored brown (2 trees)

Writes ml/test_samples/orchard/mock_orchard.jpg and mock_orchard_answer_key.json.

Run from the repo root:
    .venv/Scripts/python ml/make_mock_orchard.py
"""

import glob
import json
import os
import random

import cv2
import numpy as np

OUT = os.path.join('ml', 'test_samples', 'orchard')
CROWN, GAP, N = 300, 110, 4
LAYOUT = [['healthy', 'limb', 'healthy', 'whole'],
          ['healthy', 'healthy', 'limb', 'healthy'],
          ['severe', 'limb', 'healthy', 'healthy'],
          ['healthy', 'whole', 'limb', 'severe']]
LIMB_SIDES = iter(['upper-right', 'left', 'lower', 'upper-left'])
SIDE_ANGLE = {'right': 0, 'lower-right': 45, 'lower': 90, 'lower-left': 135, 'left': 180,
              'upper-left': 225, 'upper': 270, 'upper-right': 315}


def brown(img, mask, rng):
    """Recolor foliage to dry, curled brown leaves: hue -> tan/brown, less saturation, keep leaf texture."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = np.where(mask, rng.uniform(10, 18), hsv[..., 0])
    hsv[..., 1] = np.where(mask, np.clip(hsv[..., 1] * 0.75 + 30, 60, 200), hsv[..., 1])
    hsv[..., 2] = np.where(mask, np.clip(hsv[..., 2] * 0.85 + 10, 60, 220), hsv[..., 2])
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def main():
    rng = np.random.default_rng(5)
    random.seed(5)
    tiles = sorted(glob.glob('ml/data/processed/test/healthy/MH_SoyaHealthVision_disease_classification_uav__*.jpg'))
    random.shuffle(tiles)
    size = N * CROWN + (N + 1) * GAP
    # dry soil background: tan, low-to-moderate saturation, fine noise
    soil = np.zeros((size, size, 3), np.float32)
    soil[...] = (110, 150, 175)
    soil += rng.normal(0, 14, soil.shape)
    soil = cv2.GaussianBlur(soil, (0, 0), 1.2)
    canvas = np.clip(soil, 0, 255).astype(np.uint8)

    yy, xx = np.mgrid[0:CROWN, 0:CROWN]
    c = (CROWN - 1) / 2
    r = np.hypot(yy - c, xx - c)
    ang = (np.degrees(np.arctan2(yy - c, xx - c)) + 360) % 360
    disc = r <= CROWN / 2 - 2 + rng.normal(0, 3, r.shape)          # slightly ragged crown edge
    key = []
    for i in range(N):
        for j in range(N):
            cond = LAYOUT[i][j]
            t = cv2.imread(tiles[i * N + j])
            h, w = t.shape[:2]
            s = min(h, w)
            crown = cv2.resize(t[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2], (CROWN, CROWN))
            side = None
            if cond == 'limb':
                side = next(LIMB_SIDES)
                a0 = SIDE_ANGLE[side]
                d = np.abs(((ang - a0) + 180) % 360 - 180)
                crown = brown(crown, disc & (d <= 60) & (r > CROWN * 0.12), rng)
            elif cond == 'whole':
                hsv = cv2.cvtColor(crown, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[..., 0] = np.clip(hsv[..., 0] - 9, 0, 179)           # yellowing
                hsv[..., 1] *= 0.8
                crown = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
                noise = cv2.GaussianBlur(rng.normal(0, 1, (CROWN, CROWN)).astype(np.float32), (0, 0), 9)
                spots = noise > noise.std() * 0.55          # ~30% of the crown in scattered brown patches
                crown = brown(crown, disc & spots, rng)
            elif cond == 'severe':
                keep = (np.abs(((ang - rng.uniform(0, 360)) + 180) % 360 - 180) <= 25)
                crown = brown(crown, disc & ~keep, rng)
            y0, x0 = GAP + i * (CROWN + GAP), GAP + j * (CROWN + GAP)
            region = canvas[y0:y0 + CROWN, x0:x0 + CROWN]
            region[disc] = crown[disc]
            key.append({'row': i + 1, 'col': j + 1, 'condition': cond, 'damaged_side': side,
                        'center_xy': [x0 + CROWN // 2, y0 + CROWN // 2]})
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, 'mock_orchard.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump({'crown_diameter_px': CROWN, 'trees': key}, open(os.path.join(OUT, 'mock_orchard_answer_key.json'), 'w'),
              indent=2)
    print('wrote', os.path.join(OUT, 'mock_orchard.jpg'))


if __name__ == '__main__':
    main()
