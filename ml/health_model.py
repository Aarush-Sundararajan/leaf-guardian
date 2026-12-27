"""
Load the trained plant-health model and score images or grid cells with it.

    from health_model import load_model, score_grid
    model, meta = load_model('ml/runs/health_v3/best.pt')
    scores = score_grid(model, meta, bgr_image, rows=6, cols=6)   # P(healthy) per cell

Scores are the model's probability that a cell shows healthy vegetation (0-1), so
they slot into the same 0-1 scale and tier thresholds as rgb_health.py.
"""

import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def eval_transform(img):
    return transforms.Compose([
        transforms.Resize(img),
        transforms.CenterCrop(img),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_model(path, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = timm.create_model(ckpt['model'], pretrained=False, num_classes=len(ckpt['classes']))
    model.load_state_dict(ckpt['state_dict'])
    model.eval().to(device)
    meta = {k: ckpt[k] for k in ('model', 'img', 'classes', 'val_acc')}
    meta['device'] = device
    return model, meta


@torch.no_grad()
def score_crops(model, meta, crops_rgb):
    """P(healthy) for a list of RGB PIL images."""
    tf = transforms.Compose([
        transforms.Resize((meta['img'], meta['img'])),   # cells keep their full extent, no center crop
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    x = torch.stack([tf(c) for c in crops_rgb]).to(meta['device'])
    probs = torch.softmax(model(x).float(), 1)
    return probs[:, meta['classes'].index('healthy')].cpu().numpy()


def score_grid(model, meta, bgr, rows, cols):
    """Split a BGR (OpenCV) image into rows x cols cells and return P(healthy) per cell."""
    h, w = bgr.shape[:2]
    ch, cw = h // rows, w // cols
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    crops = [Image.fromarray(rgb[i*ch:(i+1)*ch, j*cw:(j+1)*cw]) for i in range(rows) for j in range(cols)]
    return score_crops(model, meta, crops).reshape(rows, cols)


def vegetation_fraction(bgr, rows, cols):
    """Share of each cell's pixels that look like vegetation. Used to flag cells with no plants,
    which the model wasn't trained on.

    Green hues count even when fairly desaturated, because badly wilted foliage turns grey-green
    (a lower threshold here once hid the most-wilted zone). Yellow/brown hues need strong
    saturation, so dull soil, concrete and paths are excluded. Strongly orange surfaces (e.g. walls
    under the Tello's warm color cast) still pass; a learned "no plants" class is the real fix.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (h >= 33) & (h <= 85) & (s > 30)
    yellow_brown = (h >= 20) & (h < 33) & (s > 120) & (v > 110)   # bright yellowing leaves, not tan soil
    veg = (green | yellow_brown) & (v > 30)
    H, W = veg.shape
    ch, cw = H // rows, W // cols
    return np.array([[veg[i*ch:(i+1)*ch, j*cw:(j+1)*cw].mean() for j in range(cols)] for i in range(rows)])
