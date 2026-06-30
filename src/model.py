"""Backward-compatible model imports.

The canonical CNN implementation lives in ``src/fedskin/models/cnn.py``.
This module keeps older imports such as ``from src.model import SmallCNN``
working while the project structure is still evolving.
"""

from src.fedskin.models.cnn import (
    ConvBlock,
    ModelConfig,
    SmallCNN,
    build_model,
    count_parameters,
)

__all__ = [
    "ConvBlock",
    "ModelConfig",
    "SmallCNN",
    "build_model",
    "count_parameters",
]
