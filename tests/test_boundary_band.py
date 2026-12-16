import numpy as np
from metrics.boundary import boundary_band


def test_boundary_band():
    # Nhãn 8x8 nửa trái 0 (cột 0..3), nửa phải 1 (cột 4..7), width=1 -> dải biên rộng 4 cột (cột 2..5 = 32 px)
    lbl = np.zeros((8, 8), dtype=np.uint8)
    lbl[:, 4:] = 1
    band = boundary_band(lbl, width=1, ignore=255)
    assert band.dtype == bool
    assert int(band.sum()) == 32
    assert np.all(band[:, 2:6])
    assert not np.any(band[:, :2])
    assert not np.any(band[:, 6:])


def test_boundary_band_excludes_ignore_255():
    lbl = np.zeros((10, 10), dtype=np.uint8)
    lbl[:, 5:] = 1
    lbl[2:5, :] = 255
    band = boundary_band(lbl, width=2, ignore=255)
    assert not np.any(band[lbl == 255])
