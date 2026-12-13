# metrics/miou.py
import numpy as np
import torch

NUM_CLASSES, IGNORE = 19, 255

def new_confusion(num_classes=NUM_CLASSES, device='cpu'):
    return torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)

@torch.no_grad()
def update_confusion(conf, pred, target, num_classes=NUM_CLASSES, ignore=IGNORE):
    # conf[hàng = nhãn thật, cột = dự đoán]; pred, target: (B,H,W)
    mask = target != ignore
    t, p = target[mask].long(), pred[mask].long()      # .long() tránh tràn kiểu uint8
    assert t.numel() == 0 or (t.min() >= 0 and t.max() < num_classes), 'nhãn ngoài [0, C-1] và khác ignore'
    assert p.numel() == 0 or (p.min() >= 0 and p.max() < num_classes), 'dự đoán ngoài [0, C-1]'
    idx = t * num_classes + p
    conf += torch.bincount(idx, minlength=num_classes ** 2).view(num_classes, num_classes)
    return conf

@torch.no_grad()
def per_image_confusion(pred, target, num_classes=NUM_CLASSES, ignore=IGNORE, region=None):
    # pred, target: (H,W). region: mask bool (H,W) để chỉ tính trong vùng (ví dụ dải biên), hoặc None
    if region is not None:
        target = torch.where(region, target, torch.full_like(target, ignore))
    c = new_confusion(num_classes, pred.device)
    return update_confusion(c, pred[None], target[None], num_classes, ignore)

def iou_from_confusion(conf):
    conf = conf.double()
    tp = conf.diag()
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    union = tp + fp + fn
    return torch.where(union > 0, tp / union.clamp(min=1), torch.full_like(tp, float('nan')))

def miou(conf):
    # D12: trung bình IoU trên các lớp có GT > 0; trả (mIoU, IoU 19 lớp, số lớp có mặt)
    iou = iou_from_confusion(conf)
    present = conf.sum(1) > 0
    n = int(present.sum())
    m = iou[present].mean().item() if n > 0 else float('nan')
    return m, iou, n

def pixel_acc(conf):
    return (conf.diag().sum().double() / conf.sum().clamp(min=1)).item()

def mean_acc(conf):
    tp, gt = conf.diag().double(), conf.sum(1).double()
    present = gt > 0
    return (tp[present] / gt[present]).mean().item() if bool(present.any()) else float('nan')
