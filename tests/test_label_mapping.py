"""Test 7, 8, 10 của mục 5.7 (W2-01) + test bộ quét Cityscapes trên dữ liệu giả."""
import numpy as np
import pytest

from data.label_mapping import (CLASS_NAMES, build_lut, labelid_to_trainid, validate_label,
                                count_cityscapes, scan_labels, report)

# Bản chép độc lập từ mục 4.3 (không import từ mã) để test bắt lỗi gõ nhầm trong bảng ánh xạ.
SPEC_43 = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10,
           24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}


def test_label_mapping():                       # test 8
    lut = build_lut()
    assert lut.dtype == np.uint8 and lut.shape == (256,)
    for k in range(256):
        assert lut[k] == SPEC_43.get(k, 255), f'labelId {k}'
    assert sorted(set(lut.tolist()) - {255}) == list(range(19))
    assert len(CLASS_NAMES) == 19
    img = np.array([[7, 26, 0], [33, 1, 255]], dtype=np.uint8)
    out = labelid_to_trainid(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.tolist() == [[0, 13, 255], [18, 255, 255]]


def test_label_oob_asserts():                   # test 7 (D19: giá trị lạ phải làm assert nổ)
    assert validate_label(np.array([0, 18, 255], dtype=np.uint8)).tolist() == [0, 18, 255]
    for bad in (19, 100, 254):
        with pytest.raises(AssertionError):
            validate_label(np.array([0, bad], dtype=np.uint8))


def test_pad_ignore():                          # test 10: vùng pad nhãn 255 không ảnh hưởng metric
    torch = pytest.importorskip('torch')
    from metrics.miou import new_confusion, update_confusion, per_image_confusion, miou
    g = torch.Generator().manual_seed(0)
    t = torch.randint(0, 19, (2, 6, 8), generator=g)
    p = torch.randint(0, 19, (2, 6, 8), generator=g)
    t_pad = torch.full((2, 10, 12), 255, dtype=torch.uint8)       # nhãn pad bằng 255, kiểu uint8
    t_pad[:, 2:8, 2:10] = t.to(torch.uint8)
    p_pad = torch.randint(0, 19, (2, 10, 12), generator=g)        # dự đoán rác trong vùng pad
    p_pad[:, 2:8, 2:10] = p
    a = update_confusion(new_confusion(19), p, t)
    b = update_confusion(new_confusion(19), p_pad, t_pad)
    assert torch.equal(a, b)
    assert miou(a)[0] == pytest.approx(miou(b)[0])
    assert torch.equal(per_image_confusion(p[0], t[0]), per_image_confusion(p_pad[0], t_pad[0]))


def _make_tree(root, spec):
    cv2 = pytest.importorskip('cv2')
    rng = np.random.default_rng(0)
    refs = {}
    for split, items in spec.items():
        for city, name, has_lbl in items:
            (root / 'leftImg8bit' / split / city).mkdir(parents=True, exist_ok=True)
            (root / 'gtFine' / split / city).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / 'leftImg8bit' / split / city / f'{name}_leftImg8bit.png'),
                        np.zeros((4, 8, 3), np.uint8))
            if has_lbl:
                lab = rng.choice([0, 1, 3, 7, 8, 11, 24, 26, 33, 255], size=(4, 8)).astype(np.uint8)
                refs[(split, f'{city}/{name}')] = lab
                cv2.imwrite(str(root / 'gtFine' / split / city / f'{name}_gtFine_labelIds.png'), lab)
    return refs


def test_scan_matches_reference(tmp_path):
    refs = _make_tree(tmp_path, {'train': [('aachen', 'aachen_000000_000019', True),
                                           ('bochum', 'bochum_000000_000313', True)],
                                 'val': [('lindau', 'lindau_000000_000019', True)]})
    c = count_cityscapes(tmp_path, ('train', 'val'))
    assert (c['train']['n_img'], c['train']['n_lbl'], c['train']['n_match']) == (2, 2, 2)
    r = scan_labels(tmp_path, 'train', log_every=0)
    ref = np.concatenate([v.ravel() for (s, _), v in refs.items() if s == 'train'])
    assert np.array_equal(r['raw_hist'], np.bincount(ref, minlength=256))
    exp = np.array([SPEC_43.get(int(x), 255) for x in ref])
    assert np.array_equal(r['mapped_hist'], np.bincount(exp, minlength=256))
    assert r['shapes'] == {(4, 8): 2}


def test_report_flags_missing_label_and_wrong_count(tmp_path, capsys):
    _make_tree(tmp_path, {'train': [('aachen', 'aachen_000000_000019', True),
                                    ('aachen', 'aachen_000000_000020', False)],
                          'val': [('lindau', 'lindau_000000_000019', True)]})
    assert report(tmp_path, ('train', 'val'), {'train': 2, 'val': 1, 'test': 0}, log_every=0) is False
    out = capsys.readouterr().out
    assert 'ảnh không nhãn' in out and 'KHÔNG ĐẠT' in out


def test_report_passes_when_consistent(tmp_path):
    _make_tree(tmp_path, {'train': [('aachen', 'aachen_000000_000019', True)],
                          'val': [('lindau', 'lindau_000000_000019', True)]})
    assert report(tmp_path, ('train', 'val'), {'train': 1, 'val': 1, 'test': 0}, log_every=0) is True
