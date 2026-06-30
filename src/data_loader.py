"""Dataset loading utilities for FedSkin-Open.

This module provides the first project dataset pipeline: DermaMNIST from the
MedMNIST benchmark. It returns standard PyTorch ``Dataset`` and ``DataLoader``
objects that can be reused by centralized and federated experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for loading a MedMNIST dataset."""

    name: str = "dermamnist"
    source: str = "medmnist"
    data_root: str = "data"
    image_size: int = 28
    channels: int = 3
    num_classes: int = 7
    download: bool = True
    normalize: bool = True


@dataclass(frozen=True)
class DataLoaderConfig:
    """Configuration for PyTorch dataloaders."""

    batch_size: int = 128
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False


@dataclass(frozen=True)
class DatasetBundle:
    """Container for dataset splits and metadata."""

    train: Dataset
    val: Dataset
    test: Dataset
    class_names: list[str]
    num_classes: int


@dataclass(frozen=True)
class DataLoaderBundle:
    """Container for dataloaders and metadata."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: list[str]
    num_classes: int


def load_dermamnist_datasets(
    config: Mapping[str, Any] | DatasetConfig | None = None,
) -> DatasetBundle:
    """Load DermaMNIST train, validation, and test splits.

    Args:
        config: Dataset configuration mapping, usually read from YAML.

    Returns:
        A ``DatasetBundle`` containing official MedMNIST splits.
    """

    dataset_config = _coerce_dataset_config(config)
    _validate_dermamnist_config(dataset_config)

    medmnist_module, info = _load_medmnist_metadata(dataset_config.name)
    dataset_class = getattr(medmnist_module, info["python_class"])
    transform = build_image_transform(dataset_config)

    root_path = Path(dataset_config.data_root).expanduser()
    root_path.mkdir(parents=True, exist_ok=True)
    root = str(root_path)
    common_kwargs = {
        "root": root,
        "transform": transform,
        "target_transform": _target_to_long,
        "download": dataset_config.download,
        "size": dataset_config.image_size,
    }

    train_dataset = dataset_class(split="train", **common_kwargs)
    val_dataset = dataset_class(split="val", **common_kwargs)
    test_dataset = dataset_class(split="test", **common_kwargs)

    class_names = _extract_class_names(info)

    return DatasetBundle(
        train=train_dataset,
        val=val_dataset,
        test=test_dataset,
        class_names=class_names,
        num_classes=len(class_names),
    )


def create_dermamnist_dataloaders(
    dataset_config: Mapping[str, Any] | DatasetConfig | None = None,
    dataloader_config: Mapping[str, Any] | DataLoaderConfig | None = None,
) -> DataLoaderBundle:
    """Create PyTorch dataloaders for DermaMNIST official splits."""

    datasets = load_dermamnist_datasets(dataset_config)
    loader_config = _coerce_dataloader_config(dataloader_config)

    train_loader = DataLoader(
        datasets.train,
        batch_size=loader_config.batch_size,
        shuffle=True,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        drop_last=loader_config.drop_last,
    )
    val_loader = DataLoader(
        datasets.val,
        batch_size=loader_config.batch_size,
        shuffle=False,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        datasets.test,
        batch_size=loader_config.batch_size,
        shuffle=False,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        drop_last=False,
    )

    return DataLoaderBundle(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        class_names=datasets.class_names,
        num_classes=datasets.num_classes,
    )


def create_dataloaders_from_config(config: Mapping[str, Any]) -> DataLoaderBundle:
    """Create dataloaders from the project-level YAML config dictionary."""

    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    dataloader_config = {
        "batch_size": training_config.get("batch_size", 128),
        "num_workers": training_config.get("num_workers", 0),
        "pin_memory": training_config.get("pin_memory", False),
        "drop_last": training_config.get("drop_last", False),
    }
    return create_dermamnist_dataloaders(dataset_config, dataloader_config)


def build_image_transform(config: DatasetConfig) -> transforms.Compose:
    """Build image transforms for DermaMNIST.

    DermaMNIST images are RGB images. Normalization to mean/std 0.5 maps tensor
    values from approximately ``[0, 1]`` to ``[-1, 1]``.
    """

    transform_steps: list[Any] = []

    if config.image_size != 28:
        transform_steps.append(transforms.Resize((config.image_size, config.image_size)))

    if config.channels == 1:
        transform_steps.append(transforms.Grayscale(num_output_channels=1))

    transform_steps.append(transforms.ToTensor())

    if config.normalize:
        mean = [0.5] * config.channels
        std = [0.5] * config.channels
        transform_steps.append(transforms.Normalize(mean=mean, std=std))

    return transforms.Compose(transform_steps)


def _target_to_long(target: Any) -> torch.Tensor:
    """Convert MedMNIST labels to scalar ``torch.long`` tensors."""

    return torch.as_tensor(target, dtype=torch.long).view(-1)[0]


def _load_medmnist_metadata(dataset_name: str) -> tuple[Any, dict[str, Any]]:
    try:
        import medmnist
        from medmnist import INFO
    except ImportError as exc:
        raise ImportError(
            "MedMNIST is required to load DermaMNIST. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    if dataset_name not in INFO:
        available = ", ".join(sorted(INFO))
        raise ValueError(f"Unknown MedMNIST dataset '{dataset_name}'. Available: {available}")

    return medmnist, INFO[dataset_name]


def _extract_class_names(info: Mapping[str, Any]) -> list[str]:
    labels = info.get("label", {})
    if not labels:
        raise ValueError("MedMNIST metadata does not contain class labels.")

    return [labels[str(index)] for index in sorted(int(key) for key in labels)]


def _coerce_dataset_config(config: Mapping[str, Any] | DatasetConfig | None) -> DatasetConfig:
    if config is None:
        return DatasetConfig()
    if isinstance(config, DatasetConfig):
        return config

    return DatasetConfig(
        name=str(config.get("name", "dermamnist")),
        source=str(config.get("source", "medmnist")),
        data_root=str(config.get("data_root", "data")),
        image_size=int(config.get("image_size", 28)),
        channels=int(config.get("channels", 3)),
        num_classes=int(config.get("num_classes", 7)),
        download=bool(config.get("download", True)),
        normalize=bool(config.get("normalize", True)),
    )


def _coerce_dataloader_config(
    config: Mapping[str, Any] | DataLoaderConfig | None,
) -> DataLoaderConfig:
    if config is None:
        return DataLoaderConfig()
    if isinstance(config, DataLoaderConfig):
        return config

    return DataLoaderConfig(
        batch_size=int(config.get("batch_size", 128)),
        num_workers=int(config.get("num_workers", 2)),
        pin_memory=bool(config.get("pin_memory", False)),
        drop_last=bool(config.get("drop_last", False)),
    )


def _validate_dermamnist_config(config: DatasetConfig) -> None:
    if config.source != "medmnist":
        raise ValueError("Only source='medmnist' is supported in the first version.")
    if config.name != "dermamnist":
        raise ValueError("Only name='dermamnist' is supported in the first version.")
    if config.image_size not in {28, 64, 128, 224}:
        raise ValueError("MedMNIST image_size must be one of: 28, 64, 128, 224.")
    if config.channels not in {1, 3}:
        raise ValueError("channels must be 1 or 3.")
    if config.num_classes != 7:
        raise ValueError("DermaMNIST has 7 classes.")


__all__ = [
    "DataLoaderBundle",
    "DataLoaderConfig",
    "DatasetBundle",
    "DatasetConfig",
    "build_image_transform",
    "create_dataloaders_from_config",
    "create_dermamnist_dataloaders",
    "load_dermamnist_datasets",
]
