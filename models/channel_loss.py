"""Independent, full-channel loss for the non-progressive U20 and Random20 models."""
import numpy as np
import torch


def mask_channels(y_hat, rates, skip):
    n, c = y_hat.shape[:2]
    keep = np.ones((n, c), dtype=np.bool_)
    for i in range(n):
        if np.random.rand() > skip:
            p = np.random.choice(rates)
            keep[i] = np.random.rand(c) >= p
    mask = torch.as_tensor(keep, dtype=y_hat.dtype, device=y_hat.device)
    return y_hat * mask[:, :, None, None], mask
