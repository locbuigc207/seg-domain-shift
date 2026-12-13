"""data/label_mapping.py: ánh xạ labelId Cityscapes -> trainId 19 lớp (4.3, D19) và quét toàn bộ nhãn (4.1, 4.8).

Phần 1 là mã chuẩn Phụ lục C.1 (giữ nguyên). Phần 2 thêm cho W2-01: đếm ảnh/nhãn từng split
và np.unique trên TOÀN BỘ nhãn. Chạy:
    python -m data.label_mapping --root D:\\datasets\\cityscapes
(không có --root thì dùng biến môi trường CITYSCAPES_DATASET, D21).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- Phần 1: Phụ lục C.1
CLASS_NAMES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign',
               'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train',
               'motorcycle', 'bicycle']
CS_LABELID_TO_TRAINID = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10,
                         24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
IGNORE = 255


def build_lut():
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for k, v in CS_LABELID_TO_TRAINID.items():
        lut[k] = v
    return lut


def labelid_to_trainid(arr):
    # arr: ndarray uint8 chứa labelId -> trainId (0..18, 255)
    return build_lut()[arr]


def validate_label(arr):
    vals = np.unique(arr)
    bad = [int(v) for v in vals if not (0 <= v <= 18 or v == IGNORE)]
    assert not bad, f'nhãn có giá trị lạ: {bad}'
    return vals


# ---------------------------------------------------------------- Phần 2: W2-01
CS_SPLITS = ('train', 'val', 'test')
CS_EXPECTED = {'train': 2975, 'val': 500, 'test': 1525}   # D.4 Session 1 (đối chiếu, không dùng để lọc)
KNOWN_LABELIDS = set(range(34)) | {IGNORE}                # labelId Cityscapes 0..33; 255 = -1 lưu uint8 [XÁC MINH]
_IMG_SUFFIX = '_leftImg8bit.png'
_LBL_SUFFIX = '_gtFine_labelIds.png'


def _read_gray(path):
    """Đọc PNG nhãn 1 kênh uint8, không đổi giá trị (IMREAD_UNCHANGED). Dùng imdecode để chạy được cả
    khi đường dẫn có ký tự không phải ASCII trên Windows."""
    import cv2
    arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError(f'không đọc được {path}')
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f'{path}: cần ảnh 1 kênh uint8, nhận shape={arr.shape} dtype={arr.dtype}')
    return arr


def cityscapes_keys(root, split):
    """Trả về (khóa ảnh, khóa nhãn) dạng 'thành_phố/tên_không_hậu_tố' để ghép 1-1."""
    root = Path(root)
    imgs = {f'{p.parent.name}/{p.name[:-len(_IMG_SUFFIX)]}': p
            for p in (root / 'leftImg8bit' / split).glob('*/*' + _IMG_SUFFIX)}
    lbls = {f'{p.parent.name}/{p.name[:-len(_LBL_SUFFIX)]}': p
            for p in (root / 'gtFine' / split).glob('*/*' + _LBL_SUFFIX)}
    return imgs, lbls


def count_cityscapes(root, splits=CS_SPLITS):
    out = {}
    for s in splits:
        imgs, lbls = cityscapes_keys(root, s)
        out[s] = dict(n_img=len(imgs), n_lbl=len(lbls), n_match=len(imgs.keys() & lbls.keys()),
                      only_img=sorted(imgs.keys() - lbls.keys()), only_lbl=sorted(lbls.keys() - imgs.keys()),
                      cities=sorted({k.split('/')[0] for k in imgs}))
    return out


def scan_labels(root, split, log_every=500):
    """Đọc TOÀN BỘ nhãn labelIds của một split; trả histogram 256 giá trị trước và sau ánh xạ."""
    lut = build_lut()
    _, lbls = cityscapes_keys(root, split)
    raw_hist = np.zeros(256, dtype=np.int64)
    mapped_hist = np.zeros(256, dtype=np.int64)
    shapes = {}
    for i, key in enumerate(sorted(lbls), 1):
        arr = _read_gray(lbls[key])
        shapes[arr.shape] = shapes.get(arr.shape, 0) + 1
        raw_hist += np.bincount(arr.ravel(), minlength=256)
        mapped = lut[arr]
        validate_label(mapped)                      # D19, từng ảnh
        mapped_hist += np.bincount(mapped.ravel(), minlength=256)
        if log_every and i % log_every == 0:
            print(f'  [{split}] đã quét {i}/{len(lbls)}', flush=True)
    return dict(n=len(lbls), raw_hist=raw_hist, mapped_hist=mapped_hist, shapes=shapes)


def parse_expect(text):
    if not text:
        return dict(CS_EXPECTED)
    return {kv.split('=')[0]: int(kv.split('=')[1]) for kv in text.split(',')}


def report(root, scan_splits=('train', 'val'), expect=None, log_every=500):
    """In báo cáo W2-01; trả True nếu mọi kiểm tra cứng đạt."""
    expect = expect or dict(CS_EXPECTED)
    ok = True
    counts = count_cityscapes(root)
    print(f'== Cityscapes: {root}')
    for s, c in counts.items():
        flag = 'KHỚP D.4' if expect.get(s) == c['n_img'] == c['n_lbl'] else f'LỆCH (D.4 = {expect.get(s)})'
        print(f'{s:5s}: ảnh {c["n_img"]}, nhãn {c["n_lbl"]}, ghép 1-1 {c["n_match"]}, '
              f'thành phố {len(c["cities"])} -> {flag}')
        if c['only_img'] or c['only_lbl']:
            print(f'   ảnh không nhãn: {c["only_img"][:5]} ... nhãn không ảnh: {c["only_lbl"][:5]} ...')
        ok &= (expect.get(s) == c['n_img'] == c['n_lbl'] == c['n_match'])
    for s in scan_splits:
        r = scan_labels(root, s, log_every)
        raw = np.flatnonzero(r['raw_hist']).tolist()
        mapped = np.flatnonzero(r['mapped_hist']).tolist()
        unknown = [v for v in raw if v not in KNOWN_LABELIDS]
        missing = [CLASS_NAMES[c] for c in range(19) if r['mapped_hist'][c] == 0]
        total = int(r['mapped_hist'].sum())
        ratio255 = 100.0 * r['mapped_hist'][IGNORE] / max(total, 1)
        valid = all((0 <= v <= 18) or v == IGNORE for v in mapped)
        print(f'-- {s}: {r["n"]} nhãn, kích thước {r["shapes"]}')
        print(f'   labelId gốc (np.unique toàn bộ): {raw}')
        print(f'   labelId lạ ngoài 0..33/255: {unknown}')
        print(f'   trainId sau ánh xạ (np.unique toàn bộ): {mapped}  ⊆ {{0..18,255}}: {valid}')
        print(f'   lớp không xuất hiện: {missing}; pixel 255 = {ratio255:.2f}%')
        ok &= valid and not unknown
    print('KẾT LUẬN:', 'ĐẠT' if ok else 'KHÔNG ĐẠT (xem các dòng LỆCH/lạ ở trên)')
    return ok


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):          # Windows: tránh UnicodeEncodeError với tiếng Việt
        sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='W2-01: đếm và quét nhãn Cityscapes (labelIds -> trainId)')
    ap.add_argument('--root', default=os.environ.get('CITYSCAPES_DATASET'))
    ap.add_argument('--splits', nargs='+', default=['train', 'val'], help='split cần quét toàn bộ nhãn')
    ap.add_argument('--expect', default='', help='vd train=2975,val=500,test=1525 (mặc định theo D.4)')
    a = ap.parse_args(argv)
    if not a.root:
        ap.error('thiếu --root hoặc biến môi trường CITYSCAPES_DATASET')
    return 0 if report(a.root, tuple(a.splits), parse_expect(a.expect)) else 1


if __name__ == '__main__':
    sys.exit(main())
