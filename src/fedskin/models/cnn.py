"""CNN baselines for FedSkin-Open."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    """Configuration used to construct a CNN model."""

    name: str = "small_cnn"
    input_channels: int = 3
    num_classes: int = 7
    dropout: float = 0.25


class ConvBlock(nn.Module):
    """Two convolution layers followed by pooling and dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SmallCNN(nn.Module):
    """Simple CNN baseline for DermaMNIST.

    Default input shape: ``(batch_size, 3, 28, 28)``.
    Default output shape: ``(batch_size, 7)``.
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 7,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        _validate_model_args(input_channels, num_classes, dropout)

        self.features = nn.Sequential(
            ConvBlock(input_channels, 32, dropout),
            ConvBlock(32, 64, dropout),
            ConvBlock(64, 128, dropout),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

        self.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        return self.classifier(features)

    def reset_parameters(self) -> None:
        """Initialize model weights with common CNN defaults."""

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)


def build_model(config: Mapping[str, Any] | ModelConfig | None = None) -> nn.Module:
    """Build a model from a mapping, usually the ``model`` section of YAML."""

    model_config = _coerce_model_config(config)
    if model_config.name != "small_cnn":
        raise ValueError(
            f"Unsupported model '{model_config.name}'. "
            "Currently supported models: small_cnn."
        )

    return SmallCNN(
        input_channels=model_config.input_channels,
        num_classes=model_config.num_classes,
        dropout=model_config.dropout,
    )


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters."""

    parameters = model.parameters()
    if trainable_only:
        parameters = (parameter for parameter in parameters if parameter.requires_grad)
    return sum(parameter.numel() for parameter in parameters)


def _coerce_model_config(config: Mapping[str, Any] | ModelConfig | None) -> ModelConfig:
    if config is None:
        return ModelConfig()
    if isinstance(config, ModelConfig):
        return config

    return ModelConfig(
        name=str(config.get("name", "small_cnn")),
        input_channels=int(config.get("input_channels", 3)),
        num_classes=int(config.get("num_classes", 7)),
        dropout=float(config.get("dropout", 0.25)),
    )


def _validate_model_args(input_channels: int, num_classes: int, dropout: float) -> None:
    if input_channels <= 0:
        raise ValueError("input_channels must be positive.")
    if num_classes <= 1:
        raise ValueError("num_classes must be greater than 1.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in the range [0.0, 1.0).")


__all__ = [
    "ConvBlock",
    "ModelConfig",
    "SmallCNN",
    "build_model",
    "count_parameters",
]
