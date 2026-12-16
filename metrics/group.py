import numpy as np

# 7 lớp an toàn (mục 2.2): traffic light (6), traffic sign (7), person (11), rider (12), car (13), truck (14), bus (15)
SAFETY_CLASS_IDS = [6, 7, 11, 12, 13, 14, 15]

# Nhóm người tham gia giao thông dễ tổn thương VRU (mục 2.2): person (11), rider (12), motorcycle (17), bicycle (18)
VRU_CLASS_IDS = [11, 12, 17, 18]


def group_iou_from_vector(iou_19, class_ids):
    arr = np.asarray(iou_19, dtype=np.float64)
    vals = arr[class_ids]
    valid = vals[~np.isnan(vals)]
    return float(valid.mean()) if valid.size > 0 else float("nan")


def d13_sample_tier(n_images):
    if n_images >= 100:
        return "standard"
    if n_images >= 30:
        return "reference_ci"
    return "list_only"
