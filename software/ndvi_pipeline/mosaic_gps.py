"""
Build a site mosaic from overlapping straight-down DJI photos, using each photo's GPS position,
heading and altitude (read from its EXIF / XMP metadata).

Unlike stitch_grid.py, which tiles photos edge to edge, this places every photo where it was
actually taken, at its true ground scale. Overlapping ground is shown once, so plants are not
counted twice, and photos taken at different heights line up.

  1. Read GPS, relative altitude and heading from every photo (sorted by file name = flight order).
  2. Ground resolution of each photo = altitude x sensor width / (focal length x image width).
  3. Place photos on a canvas at a fixed resolution (default 1 cm per pixel), rotated so the
     flight direction of the first leg points up.
  4. Refine: GPS is only good to about a meter, so each photo is nudged to line up with the
     overlapping photos already placed, by matching image features (ORB). If too few features
     match, the GPS position is kept.
  5. Where photos overlap, each mosaic pixel comes from the photo whose center is nearest.

Also writes the photos as <row>.<col>.jpg tiles (row 1 = top) for the grid tools, given the
flight pattern: columns left to right, first column flown bottom to top, then zigzag.

Run from the repo root:
    python software/ndvi_pipeline/mosaic_gps.py <photo folder> <output folder> --rows 4
"""

import argparse
import glob
import json
import os
import re

import cv2
import numpy as np
from PIL import Image

SENSOR_WIDTH_MM = 6.17      # 1/2.3" sensor (DJI Mini 2 SE / Mini 4K, FC7703)
MATCH_RES = 0.04            # meters per pixel used for feature matching
MAX_SHIFT_M = 3.0           # largest GPS correction accepted
MIN_MATCHES = 12


def read_meta(path):
    """GPS (lat, lon), relative altitude (m), heading (deg), focal length (mm), image width."""
    img = Image.open(path)
    exif = img.getexif()
    g = exif.get_ifd(0x8825)
    dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600   # noqa: E731
    lat = dms(g[2]) * (-1 if g.get(1) == 'S' else 1)
    lon = dms(g[4]) * (-1 if g.get(3) == 'W' else 1)
    focal = float(exif.get_ifd(0x8769).get(37386, 4.49))
    head = open(path, 'rb').read(200000).decode('latin1')   # DJI XMP block sits near the file start
    xmp = lambda k: float(re.search(k + r'="([-+\d.]+)"', head)[1])   # noqa: E731
    return {'path': path, 'lat': lat, 'lon': lon, 'alt': xmp('RelativeAltitude'),
            'yaw': xmp('FlightYawDegree'), 'focal': focal, 'width': img.size[0], 'height': img.size[1]}


def layout(metas, res):
    """Canvas placement of each photo from GPS alone: center (m, in the rotated site frame), scale, rotation."""
    lat0, lon0 = metas[0]['lat'], metas[0]['lon']
    yaw0 = np.radians(metas[0]['yaw'])
    up = np.array([np.sin(yaw0), np.cos(yaw0)])        # flight direction, as (east, north)
    right = np.array([np.cos(yaw0), -np.sin(yaw0)])
    for m in metas:
        e = (m['lon'] - lon0) * 111320 * np.cos(np.radians(lat0))
        n = (m['lat'] - lat0) * 110540
        m['x_m'], m['y_m'] = float(np.dot([e, n], right)), float(-np.dot([e, n], up))   # y grows downward
        m['gsd'] = m['alt'] * SENSOR_WIDTH_MM / (m['focal'] * m['width'])              # meters per pixel
        m['rot'] = float(np.radians(m['yaw']) - yaw0)                                   # clockwise, radians


def affine(m, res, origin):
    """2x3 matrix mapping photo pixels to canvas pixels at `res` meters per pixel."""
    s = m['gsd'] / res
    c, sn = np.cos(m['rot']) * s, np.sin(m['rot']) * s
    cx, cy = (m['x_m'] - origin[0]) / res, (m['y_m'] - origin[1]) / res
    w2, h2 = m['width'] / 2, m['height'] / 2
    return np.array([[c, -sn, cx - c * w2 + sn * h2], [sn, c, cy - sn * w2 - c * h2]], np.float32)


def bounds(metas):
    xs, ys = [], []
    for m in metas:
        half = np.hypot(m['width'], m['height']) / 2 * m['gsd']
        xs += [m['x_m'] - half, m['x_m'] + half]
        ys += [m['y_m'] - half, m['y_m'] + half]
    return min(xs), min(ys), max(xs), max(ys)


def refine(metas, images):
    """Nudge each photo (in flight order) onto the photos already placed, by ORB feature matching."""
    orb = cv2.ORB_create(4000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    feats, report = [], []
    for k, m in enumerate(metas):
        s = m['gsd'] / MATCH_RES
        small = cv2.resize(cv2.cvtColor(images[k], cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kp, des = orb.detectAndCompute(small, None)
        # keypoint offsets from the photo center, in meters, in the site frame
        pts = (np.array([p.pt for p in kp], np.float32) - [small.shape[1] / 2, small.shape[0] / 2]) * MATCH_RES
        c, sn = np.cos(m['rot']), np.sin(m['rot'])
        pts = pts @ np.array([[c, sn], [-sn, c]], np.float32)
        feats.append((pts, des))
        if k == 0 or des is None:
            continue
        votes = []
        for j in range(k):                               # every earlier photo that may overlap
            o = metas[j]
            if abs(o['x_m'] - m['x_m']) > 14 or abs(o['y_m'] - m['y_m']) > 9 or feats[j][1] is None:
                continue
            for mt in bf.match(des, feats[j][1]):
                # shift that would put this photo's keypoint on top of the earlier photo's keypoint
                d = (feats[j][0][mt.trainIdx] + [o['x_m'], o['y_m']]) - (pts[mt.queryIdx] + [m['x_m'], m['y_m']])
                if abs(d[0]) < MAX_SHIFT_M and abs(d[1]) < MAX_SHIFT_M:
                    votes.append(d)
        shift, n = (0.0, 0.0), 0
        if len(votes) >= MIN_MATCHES:
            v = np.array(votes)
            hist, xe, ye = np.histogram2d(v[:, 0], v[:, 1], bins=int(2 * MAX_SHIFT_M / 0.15),
                                          range=[[-MAX_SHIFT_M, MAX_SHIFT_M]] * 2)
            hist = cv2.blur(hist.astype(np.float32), (3, 3)) * 9
            i, jx = np.unravel_index(hist.argmax(), hist.shape)
            near = np.hypot(v[:, 0] - (xe[i] + xe[i + 1]) / 2, v[:, 1] - (ye[jx] + ye[jx + 1]) / 2) < 0.3
            n = int(near.sum())
            if n >= MIN_MATCHES and n > 4 * np.median(hist[hist > 0]):   # a clear peak, not background noise
                shift = tuple(float(a) for a in v[near].mean(0))
        m['x_m'] += shift[0]
        m['y_m'] += shift[1]
        report.append({'photo': os.path.basename(m['path']), 'matches': n,
                       'shift_m': [round(shift[0], 2), round(shift[1], 2)]})
    return report


def build(metas, images, res):
    x0, y0, x1, y1 = bounds(metas)
    W, H = int((x1 - x0) / res) + 1, int((y1 - y0) / res) + 1
    canvas = np.zeros((H, W, 3), np.uint8)
    best = np.full((H, W), np.inf, np.float32)
    for m, img in zip(metas, images):
        A = affine(m, res, (x0, y0))
        warped = cv2.warpAffine(img, A, (W, H), flags=cv2.INTER_AREA if m['gsd'] < res else cv2.INTER_LINEAR)
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
        # distance from the photo center, normalised so the photo edge is ~1 in both directions
        dist = np.maximum(np.abs(xx - img.shape[1] / 2) / (img.shape[1] / 2), np.abs(yy - img.shape[0] / 2) / (img.shape[0] / 2))
        dw = cv2.warpAffine(dist, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=np.inf)
        take = dw < best
        canvas[take] = warped[take]
        best[take] = dw[take]
    return canvas, np.isfinite(best), (x0, y0)


def write_tiles(metas, images, out_dir, rows):
    """Zigzag flight order -> <row>.<col>.jpg (row 1 = top, column 1 = left)."""
    os.makedirs(out_dir, exist_ok=True)
    for i, img in enumerate(images):
        col, k = divmod(i, rows)
        from_bottom = k if col % 2 == 0 else rows - 1 - k
        small = cv2.resize(img, (2000, round(2000 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out_dir, f'{rows - from_bottom}.{col + 1}.jpg'), small, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', help='folder of DJI photos, file names in flight order')
    ap.add_argument('out', help='output folder')
    ap.add_argument('--res', type=float, default=1.0, help='mosaic resolution in cm per pixel')
    ap.add_argument('--rows', type=int, default=None, help='photos per column; also writes row.col.jpg tiles')
    ap.add_argument('--no-refine', action='store_true', help='place photos by GPS only')
    a = ap.parse_args()
    res = a.res / 100
    paths = sorted(set(glob.glob(os.path.join(a.folder, '*.JPG')) + glob.glob(os.path.join(a.folder, '*.jpg'))))
    metas = [read_meta(p) for p in paths]
    images = [cv2.imread(p) for p in paths]
    layout(metas, res)
    report = [] if a.no_refine else refine(metas, images)
    mosaic, covered, origin = build(metas, images, res)
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(os.path.join(a.out, 'mosaic.jpg'), mosaic, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if a.rows:
        write_tiles(metas, images, os.path.join(a.out, 'tiles'), a.rows)
    alts = [m['alt'] for m in metas]
    info = {'photos': len(metas), 'resolution_cm_per_px': a.res, 'size_px': [mosaic.shape[1], mosaic.shape[0]],
            'size_m': [round(mosaic.shape[1] * res, 1), round(mosaic.shape[0] * res, 1)],
            'covered_area_m2': round(float(covered.sum()) * res * res, 1),
            'altitude_m': [min(alts), max(alts)], 'heading_deg': metas[0]['yaw'],
            'center_lat_lon': [round(float(np.mean([m['lat'] for m in metas])), 6),
                               round(float(np.mean([m['lon'] for m in metas])), 6)],
            'refinement': report,
            'placements': [{'photo': os.path.basename(m['path']), 'x_m': round(m['x_m'] - origin[0], 2),
                            'y_m': round(m['y_m'] - origin[1], 2), 'alt_m': m['alt'],
                            'gsd_cm': round(m['gsd'] * 100, 3)} for m in metas]}
    json.dump(info, open(os.path.join(a.out, 'mosaic.json'), 'w'), indent=2)
    ok = sum(r['matches'] >= MIN_MATCHES and r['shift_m'] != [0.0, 0.0] for r in report)
    print(f"{len(metas)} photos -> {info['size_m'][0]} x {info['size_m'][1]} m mosaic, "
          f"{info['covered_area_m2']} m2 covered, altitude {min(alts)}-{max(alts)} m; "
          f"{ok}/{len(report)} photos aligned by image matching")


if __name__ == '__main__':
    main()
