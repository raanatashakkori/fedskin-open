# FedSkin-Open

**A reproducible federated learning benchmark for privacy-preserving skin lesion classification.**

FedSkin-Open is an open-source research project for studying federated learning in medical image classification, with an initial focus on skin lesion classification using accessible dermatology datasets. The project is designed to compare centralized training with simulated federated learning under IID and non-IID client data distributions, and to evaluate the privacy-utility trade-off introduced by noise-based privacy mechanisms.

This repository is intended for research, education, and reproducible experimentation. It is **not** a clinical diagnostic system and should not be used for medical decision-making.

## Research Motivation

Skin cancer diagnosis is a clinically important application area for medical image analysis. However, real-world healthcare data are often distributed across hospitals, clinics, or institutions and cannot be freely shared because of privacy, governance, and ethical constraints.

Federated learning offers a possible approach for training models across distributed data sources without directly centralizing patient-level data. In practice, federated learning faces several challenges, including non-IID data distributions, communication constraints, model instability, and privacy-utility trade-offs.

FedSkin-Open provides a small but extensible benchmark to explore these issues in a transparent and reproducible way.

## Research Question

> How does federated learning perform compared with centralized training for skin lesion classification under IID and non-IID client data distributions, and what is the privacy-utility trade-off when noise-based privacy protection is applied?

## Initial Dataset

The first version of this project uses **DermaMNIST**, a skin lesion classification dataset from the MedMNIST benchmark.

DermaMNIST is selected for the initial release because it is:

- easy to access through the `medmnist` Python package;
- lightweight enough for reproducible experiments on modest hardware;
- suitable for multi-class dermatology image classification;
- provided with standardized train, validation, and test splits.

Future versions may include larger dermatology datasets such as HAM10000 or ISIC datasets, depending on access requirements, licensing, and reproducibility considerations.

## Planned Features

- Centralized CNN baseline for skin lesion classification
- Federated learning simulation with multiple clients
- IID and non-IID client partitioning
- Federated Averaging, or FedAvg
- Noise-based privacy mechanism for client updates
- Evaluation with accuracy, macro F1-score, AUC, and confusion matrix
- Configurable experiments using YAML files
- Reproducible random seeds
- Saved metrics, plots, and result summaries
- Clear documentation for datasets, experiments, limitations, and future work

## Repository Structure

```text
fedskin-open/
├── README.md
├── LICENSE
├── requirements.txt
├── configs/
│   ├── centralized_dermamnist.yaml
│   ├── fedavg_iid.yaml
│   ├── fedavg_noniid.yaml
│   └── fedavg_dp_noise.yaml
├── src/
│   └── fedskin/
│       ├── data/
│       ├── models/
│       ├── training/
│       ├── privacy/
│       ├── evaluation/
│       └── utils/
├── scripts/
├── notebooks/
├── results/
├── docs/
└── tests/
```

## Installation

Clone the repository:

```bash
git clone https://github.com/raanatashakkori/fedskin-open.git
cd fedskin-open
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

This project supports CPU execution by default. CUDA is optional and depends on the user's hardware and PyTorch installation.

## Running Experiments

Run the centralized DermaMNIST baseline:

```bash
python src/train_centralized.py --config configs/centralized_config.yaml
```

The first run downloads DermaMNIST into the local `data/` directory. Training outputs are saved under `results/`.

Expected output files:

```text
results/centralized_dermamnist_baseline/metrics.json
results/centralized_dermamnist_baseline/history.csv
results/checkpoints/centralized_dermamnist_baseline.pt
```

Inspect the saved metrics:

```bash
python -m json.tool results/centralized_dermamnist_baseline/metrics.json
head results/centralized_dermamnist_baseline/history.csv
```

Federated learning experiments are planned for the next development stage:

```bash
python scripts/run_federated.py --config configs/fedavg_iid.yaml
python scripts/run_federated.py --config configs/fedavg_noniid.yaml
python scripts/run_federated.py --config configs/fedavg_dp_noise.yaml
```

## Initial Baseline Result

The centralized CNN baseline was evaluated on DermaMNIST. In an initial run, the model achieved:

| Metric | Value |
| --- | ---: |
| Test accuracy | 0.7217 |
| Test macro F1-score | 0.3630 |
| Test multi-class AUC | 0.8991 |

The gap between accuracy and macro F1-score suggests class imbalance effects. Therefore, FedSkin-Open reports class-aware metrics such as macro F1-score and confusion matrix in addition to accuracy.

These results are preliminary and should not be interpreted as clinical validation.

## Evaluation

The project reports the following metrics:

- accuracy
- macro F1-score
- multi-class AUC
- confusion matrix

Results are saved under:

```text
results/
├── metrics/
├── plots/
└── checkpoints/
```

## Experiment Design

The initial benchmark compares four settings:

| Setting | Description |
| --- | --- |
| Centralized | A model trained on pooled training data |
| FedAvg IID | Federated training with approximately balanced client distributions |
| FedAvg non-IID | Federated training with label-skewed client distributions |
| FedAvg + Noise | Federated training with Gaussian noise added to client updates |

The goal is not to claim clinical superiority, but to provide a transparent comparison of learning settings under controlled simulation.

## Privacy Considerations

This project studies privacy-preserving machine learning from a research perspective. The initial privacy mechanism is based on adding Gaussian noise to client model updates before aggregation.

This should be interpreted as a simplified privacy experiment, not a full production-grade privacy guarantee. Formal differential privacy requires careful accounting of privacy budgets, clipping strategies, threat models, and composition across training rounds.

## Ethical Considerations

FedSkin-Open is designed for reproducible research and education. Important limitations include:

- The model is not validated for clinical deployment.
- Dataset labels and image distributions may not represent all populations.
- Simulated clients are not equivalent to real hospitals or clinical institutions.
- Performance metrics should not be interpreted as clinical safety evidence.
- Any future use with real patient data would require appropriate ethical review, governance, and privacy safeguards.

## Roadmap

- [x] Implement centralized DermaMNIST baseline
- [ ] Add IID and non-IID client partitioning
- [ ] Implement FedAvg simulation
- [ ] Add privacy noise mechanism
- [x] Save experiment metrics
- [ ] Save experiment plots
- [x] Add documentation for dataset and experiment design
- [ ] Add tests for partitioning, aggregation, and metrics
- [ ] Extend benchmark to HAM10000 or ISIC datasets

## Author

**Raana Tashakkori**  
Software Engineer and AI for Healthcare Researcher  

Research interests: federated learning, privacy-preserving machine learning, medical image analysis, and clinical informatics.

## Citation

If you use this repository in your work, please cite the project and the original dataset sources. A formal citation entry will be added after the first stable release.

```bibtex
@misc{fedskinopen2026,
  title = {FedSkin-Open: A Reproducible Federated Learning Benchmark for Privacy-Preserving Skin Lesion Classification},
  author = {Raana Tashakkori},
  year = {2026},
  url = {https://github.com/raanatashakkori/fedskin-open}
}
```

## License

This project is released for research and educational use. Please also review and respect the licenses of any datasets used with this repository.

## Disclaimer

FedSkin-Open is a research benchmark. It is not intended to diagnose, treat, or guide clinical decisions. Any clinical translation would require rigorous validation, regulatory review, and evaluation by qualified healthcare professionals.
