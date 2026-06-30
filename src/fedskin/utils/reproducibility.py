"""Reproducibility helpers."""

from __future__ import annotations

import os
import random
import warnings

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    """Set common random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve a configured device string to a PyTorch device."""

    if device == "auto":
        return torch.device("cuda" if _cuda_is_usable() else "cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not _cuda_is_usable():
        raise RuntimeError(
            "CUDA was requested, but the installed PyTorch build cannot run "
            "basic CUDA convolution on this GPU. Use device: cpu in the config "
            "or install a PyTorch version compatible with your GPU."
        )
    return resolved


def _cuda_is_usable() -> bool:
    if not torch.cuda.is_available():
        return False

    try:
        x = torch.randn(1, 1, 3, 3, device="cuda")
        weight = torch.randn(1, 1, 3, 3, device="cuda")
        F.conv2d(x, weight)
        torch.cuda.synchronize()
    except Exception as exc:
        warnings.warn(
            "CUDA is visible but not usable by the installed PyTorch build. "
            f"Falling back to CPU. Original error: {exc}",
            RuntimeWarning,
        )
        return False

    return True


__all__ = ["resolve_device", "set_seed"]
