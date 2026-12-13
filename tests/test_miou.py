# tests/test_miou.py
import torch, pytest
from metrics.miou import new_confusion, update_confusion, per_image_confusion, miou, pixel_acc

def _conf(pred, target, c):
    return update_confusion(new_confusion(c), torch.tensor([[pred]]), torch.tensor([[target]]), num_classes=c)

def _rand(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 3, (4, 8, 8), generator=g), torch.randint(0, 3, (4, 8, 8), generator=g)

def test_hand_computed():
    c = _conf([0, 1, 1, 1], [0, 0, 1, 1], 2)          # IoU0 = 1/2, IoU1 = 2/3
    m, _, n = miou(c)
    assert n == 2 and m == pytest.approx((0.5 + 2 / 3) / 2)
    assert pixel_acc(c) == pytest.approx(3 / 4)

def test_ignore_pixels_do_not_count():
    assert _conf([0, 1, 1, 1, 0], [0, 0, 1, 1, 255], 2).sum().item() == 4

def test_accumulation_equals_single_pass():
    t, p = _rand(0)
    a = update_confusion(new_confusion(3), p, t, num_classes=3)
    b = new_confusion(3)
    update_confusion(b, p[:2], t[:2], num_classes=3); update_confusion(b, p[2:], t[2:], num_classes=3)
    assert torch.equal(a, b)

def test_absent_gt_excluded():
    c = _conf([0, 1, 1, 2], [0, 0, 1, 1], 3)          # lớp 2 không có GT nhưng bị dự đoán
    m, iou, n = miou(c)
    assert n == 2 and m == pytest.approx((0.5 + 1 / 3) / 2) and iou[2].item() == 0.0

def test_per_image_sum_equals_total():
    t, p = _rand(1)
    total = update_confusion(new_confusion(3), p, t, num_classes=3)
    assert torch.equal(total, sum(per_image_confusion(p[i], t[i], num_classes=3) for i in range(4)))

def test_gt_as_prediction_is_one():
    t, _ = _rand(2)
    assert miou(update_confusion(new_confusion(3), t, t, num_classes=3))[0] == pytest.approx(1.0)

def test_label_oob_asserts():
    bad = torch.full((1, 2, 2), 7, dtype=torch.long)
    with pytest.raises(AssertionError):
        update_confusion(new_confusion(3), torch.zeros(1, 2, 2, dtype=torch.long), bad, num_classes=3)

def test_region_mask_restricts_pixels():
    t = torch.tensor([[0, 0, 1, 1]]); p = torch.tensor([[0, 1, 1, 1]])
    region = torch.tensor([[True, False, True, False]])
    assert per_image_confusion(p, t, num_classes=2, region=region).sum().item() == 2
