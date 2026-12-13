"""Cố định seed (D10). Chỉ ghi "seed cố định", GPU không hoàn toàn tất định."""
import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> int:
    os.environ["PYTHONHASHSEED"] = str(seed)  # chỉ có tác dụng với tiến trình con
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed
