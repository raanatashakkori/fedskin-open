"""Train a centralized DermaMNIST baseline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from tqdm import tqdm

from src.data_loader import create_dataloaders_from_config
from src.fedskin.evaluation.metrics import compute_classification_metrics
from src.fedskin.models.cnn import build_model, count_parameters
from src.fedskin.utils.config import ensure_output_dirs, load_config
from src.fedskin.utils.reproducibility import resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train centralized FedSkin baseline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/centralized_config.yaml",
        help="Path to YAML experiment config.",
    )
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device)
        targets = targets.to(device).long()

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_samples += batch_size

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": total_correct / max(total_samples, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true_batches: list[np.ndarray] = []
    y_pred_batches: list[np.ndarray] = []
    y_prob_batches: list[np.ndarray] = []

    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = images.to(device)
        targets = targets.to(device).long()

        logits = model(images)
        loss = criterion(logits, targets)
        probabilities = torch.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1)

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        y_true_batches.append(targets.cpu().numpy())
        y_pred_batches.append(predictions.cpu().numpy())
        y_prob_batches.append(probabilities.cpu().numpy())

    y_true = np.concatenate(y_true_batches)
    y_pred = np.concatenate(y_pred_batches)
    y_prob = np.concatenate(y_prob_batches)
    metrics = compute_classification_metrics(y_true, y_pred, y_prob, num_classes)
    metrics["loss"] = total_loss / max(total_samples, 1)
    return metrics


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)

    experiment_config = config.get("experiment", {})
    training_config = config.get("training", {})
    outputs_config = config.get("outputs", {})

    seed = int(experiment_config.get("seed", 42))
    set_seed(seed)
    device = resolve_device(str(experiment_config.get("device", "auto")))

    print(f"Experiment: {experiment_config.get('name', 'centralized')}")
    print(f"Device: {device}")
    print("Loading DermaMNIST...")
    dataloaders = create_dataloaders_from_config(config)

    model = build_model(config.get("model", {})).to(device)
    print(f"Model: {config.get('model', {}).get('name', 'small_cnn')}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(
        model.parameters(),
        lr=float(training_config.get("learning_rate", 0.001)),
        weight_decay=float(training_config.get("weight_decay", 0.0)),
    )

    epochs = int(training_config.get("epochs", 10))
    run_dir = Path(outputs_config.get("run_dir", "results/centralized"))
    metrics_path = run_dir / "metrics.json"
    history_path = run_dir / "history.csv"
    checkpoint_path = Path(outputs_config.get("checkpoints_dir", "results/checkpoints"))
    checkpoint_path = checkpoint_path / f"{experiment_config.get('name', 'centralized')}.pt"

    best_val_f1 = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        train_metrics = train_one_epoch(
            model,
            dataloaders.train,
            criterion,
            optimizer,
            device,
        )
        val_metrics = evaluate(
            model,
            dataloaders.val,
            criterion,
            device,
            dataloaders.num_classes,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_multiclass_auc": val_metrics["multiclass_auc"],
        }
        history.append(row)

        print(
            "train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            "val_loss={val_loss:.4f} val_acc={val_accuracy:.4f} "
            "val_f1={val_macro_f1:.4f}".format(**row)
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            best_epoch = epoch
            if outputs_config.get("save_checkpoint", True):
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": config,
                        "val_metrics": val_metrics,
                    },
                    checkpoint_path,
                )

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(
        model,
        dataloaders.test,
        criterion,
        device,
        dataloaders.num_classes,
    )

    final_report = {
        "experiment": experiment_config,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "class_names": dataloaders.class_names,
        "checkpoint": str(checkpoint_path) if checkpoint_path.exists() else None,
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(final_report, file, indent=2)

    with history_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    print("\nTraining complete.")
    print(f"Best validation macro F1: {best_val_f1:.4f} at epoch {best_epoch}")
    print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"History saved to: {history_path}")


if __name__ == "__main__":
    main()
