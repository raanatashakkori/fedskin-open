# Experiment Design

## Objective

FedSkin-Open is designed as a reproducible benchmark for comparing centralized training and simulated federated learning for skin lesion classification.

The main experimental question is:

> How does federated learning compare with centralized training under IID and non-IID client data distributions, and how does noise-based privacy protection affect model utility?

## Experimental Settings

The initial benchmark includes four main settings:

| Experiment | Description | Config |
| --- | --- | --- |
| Centralized baseline | A CNN trained on pooled training data. | `configs/centralized_dermamnist.yaml` |
| FedAvg IID | Federated Averaging with approximately IID client data. | `configs/fedavg_iid.yaml` |
| FedAvg non-IID | Federated Averaging with label-skewed client data. | `configs/fedavg_noniid.yaml` |
| FedAvg + noise | FedAvg with Gaussian noise applied to client updates. | `configs/fedavg_dp_noise.yaml` |

## Centralized Baseline

The centralized baseline trains one model using the full training split. This setting provides a reference point for evaluating the performance loss that may occur when training is distributed across simulated clients.

The baseline should be interpreted as an experimental comparison, not as a clinically validated model.

## Federated Learning Simulation

The federated setting simulates multiple clients using partitions of the training data. Each client trains a local model for a small number of local epochs. The server then aggregates client updates using Federated Averaging.

Initial federated parameters:

| Parameter | Default |
| --- | --- |
| Number of clients | 5 |
| Client fraction | 1.0 |
| Communication rounds | 20 |
| Local epochs | 1 |
| Aggregation | Weighted average |

Weighted aggregation accounts for the number of samples held by each client.

## IID Partitioning

In the IID setting, training samples are shuffled and distributed approximately evenly across clients. This setting is useful as a simpler federated baseline.

Expected behavior:

- client datasets should have similar class distributions;
- FedAvg should be relatively stable compared with non-IID training;
- performance may approach the centralized baseline if optimization is well tuned.

## Non-IID Partitioning

In the non-IID setting, clients receive label-skewed data. For example, each client may receive samples from only a subset of classes.

This is important because healthcare data are often heterogeneous across institutions. Differences may arise from patient demographics, clinical workflows, imaging devices, referral patterns, or disease prevalence.

Expected behavior:

- client class distributions may differ substantially;
- local updates may conflict more strongly;
- convergence may be slower or less stable than IID FedAvg;
- macro F1-score may reveal class imbalance effects more clearly than accuracy alone.

## Privacy Experiment

The privacy experiment adds Gaussian noise to client model updates before server aggregation. This is intended to study the privacy-utility trade-off in a simple and transparent way.

This mechanism should not be described as a complete formal differential privacy guarantee unless formal clipping, privacy accounting, and threat modeling are implemented.

## Metrics

The project reports:

- accuracy;
- macro F1-score;
- multi-class AUC;
- confusion matrix.

Macro F1-score is included because dermatology datasets often have class imbalance. Accuracy alone may hide poor performance on minority classes.

## Reproducibility Controls

Experiments should use:

- fixed random seeds;
- YAML configuration files;
- saved metrics;
- saved plots;
- clear train, validation, and test separation;
- documented software dependencies.

Each experiment should save its outputs under the `results/` directory.

## Reporting Guidelines

Results should be reported conservatively. Do not claim clinical usefulness based only on benchmark performance.

Recommended result table:

| Experiment | Accuracy | Macro F1 | AUC | Notes |
| --- | ---: | ---: | ---: | --- |
| Centralized | TBD | TBD | TBD | Reference baseline |
| FedAvg IID | TBD | TBD | TBD | Simulated IID clients |
| FedAvg non-IID | TBD | TBD | TBD | Label-skewed clients |
| FedAvg + noise | TBD | TBD | TBD | Privacy-utility experiment |

Use `TBD` until experiments have actually been run.
