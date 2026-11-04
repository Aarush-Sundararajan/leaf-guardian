"""
Fine-tune a pretrained CNN to classify plant images as healthy vs. stressed.

Transfer learning: start from an ImageNet-pretrained ConvNeXt-Tiny, train only the
new classifier head for a couple of epochs, then unfreeze and fine-tune the whole
network with a small learning rate.

Run from the repo root (after ml/prepare_data.py):
    .venv/Scripts/python ml/train.py
Outputs go to ml/runs/<run name>/: best weights, training log, metrics.
"""

import argparse
import json
import os
import time
from collections import Counter

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA = 'ml/data/processed'
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='convnext_tiny.fb_in22k_ft_in1k')
    p.add_argument('--img', type=int, default=224)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--head-epochs', type=int, default=2)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--run', default='health_v2')
    return p.parse_args()


class RandomRot90:
    """Rotate by 0/90/180/270 degrees. Overhead drone photos have no 'up', so the model
    should give the same answer whichever way the drone was facing."""

    def __call__(self, img):
        k = int(torch.randint(4, (1,)))
        return img.rotate(90 * k, expand=True) if k else img


def loaders(img, batch, workers):
    train_tf = transforms.Compose([
        RandomRot90(),
        # Wide crop range so the model also learns from partial views, like a drone grid cell
        transforms.RandomResizedCrop(img, scale=(0.25, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        # Lighting / white-balance variation (drone cameras differ a lot from phones)
        transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.03),
        transforms.RandomApply([transforms.GaussianBlur(5)], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(img),
        transforms.CenterCrop(img),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    ds = {s: datasets.ImageFolder(os.path.join(DATA, s), train_tf if s == 'train' else eval_tf)
          for s in ('train', 'val', 'test')}
    dl = {s: DataLoader(d, batch_size=batch, shuffle=(s == 'train'), num_workers=workers,
                        pin_memory=True, persistent_workers=workers > 0)
          for s, d in ds.items()}
    return ds, dl


def run_epoch(model, dl, crit, opt, scaler, device, train):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(x)
                loss = crit(out, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total


def main():
    a = get_args()
    torch.backends.cudnn.benchmark = True
    device = 'cuda'
    out_dir = os.path.join('ml', 'runs', a.run)
    os.makedirs(out_dir, exist_ok=True)

    ds, dl = loaders(a.img, a.batch, a.workers)
    classes = ds['train'].classes
    counts = Counter(ds['train'].targets)
    print('classes', classes, 'train counts', dict(counts),
          'val', len(ds['val']), 'test', len(ds['test']))

    # Class weights so the larger class doesn't dominate
    w = torch.tensor([len(ds['train']) / (len(classes) * counts[i]) for i in range(len(classes))],
                     dtype=torch.float, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    model = timm.create_model(a.model, pretrained=True, num_classes=len(classes)).to(device)
    scaler = torch.amp.GradScaler()
    log, best = [], 0.0

    def save_best(val_acc, epoch):
        nonlocal best
        if val_acc > best:
            best = val_acc
            torch.save({'model': a.model, 'img': a.img, 'classes': classes,
                        'state_dict': model.state_dict(), 'epoch': epoch, 'val_acc': val_acc},
                       os.path.join(out_dir, 'best.pt'))

    # Phase 1: train only the new head
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.get_classifier().parameters(), lr=1e-3, weight_decay=0.01)
    for ep in range(a.head_epochs):
        t = time.time()
        tl, ta = run_epoch(model, dl['train'], crit, opt, scaler, device, True)
        vl, va = run_epoch(model, dl['val'], crit, None, scaler, device, False)
        log.append(dict(phase='head', epoch=ep + 1, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        print(f'[head {ep+1}] train {ta:.3f}  val {va:.3f}  ({time.time()-t:.0f}s)')
        save_best(va, f'head{ep+1}')

    # Phase 2: fine-tune everything
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl['train']),
                                                pct_start=0.1)
    for ep in range(a.epochs):
        t = time.time()
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in dl['train']:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        tl, ta = loss_sum / total, correct / total
        vl, va = run_epoch(model, dl['val'], crit, None, scaler, device, False)
        log.append(dict(phase='finetune', epoch=ep + 1, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        print(f'[ft {ep+1}/{a.epochs}] train {ta:.3f}  val {va:.3f}  ({time.time()-t:.0f}s)')
        save_best(va, ep + 1)

    json.dump({'args': vars(a), 'classes': classes, 'best_val_acc': best, 'log': log},
              open(os.path.join(out_dir, 'train_log.json'), 'w'), indent=2)
    print(f'best val acc {best:.4f} -> {out_dir}/best.pt')


if __name__ == '__main__':
    main()
