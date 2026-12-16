import cv2
import numpy as np


def boundary_band(label, width=4, ignore=255):
    # label: (H,W) uint8 trong {0..18, 255}; trả mask bool: pixel cách biên GT <= width px, bỏ 255
    lbl = label.astype(np.int16)
    h, w = lbl.shape
    pad = np.pad(lbl, 1, mode="edge")
    edge = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = pad[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            edge |= (nb != lbl) & (nb != ignore) & (lbl != ignore)
    band = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=width).astype(bool)
    return band & (lbl != ignore)
