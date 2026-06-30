# Dataset

## Initial Dataset: DermaMNIST

The first version of FedSkin-Open uses **DermaMNIST**, a dermatology image classification dataset distributed through the MedMNIST benchmark.

DermaMNIST is a practical choice for the initial release because it is lightweight, easy to access through Python, and already organized for reproducible experimentation. This allows the project to focus on the main research questions: centralized versus federated training, IID versus non-IID client simulation, and privacy-utility trade-offs.

## Why DermaMNIST First?

DermaMNIST is selected for version 1 for the following reasons:

- It is openly accessible through the `medmnist` package.
- It provides standardized train, validation, and test splits.
- It is small enough to run on modest hardware.
- It supports multi-class skin lesion classification.
- It avoids the access barriers associated with restricted clinical datasets.

Larger dermatology datasets, such as HAM10000 or ISIC datasets, may be added in later versions once preprocessing, storage, licensing, and reproducibility requirements are handled carefully.

## Dataset Access

Install the required package:

```bash
pip install medmnist
```

The project configuration uses:

```yaml
dataset:
  name: dermamnist
  source: medmnist
  data_root: data
  image_size: 28
  channels: 3
  num_classes: 7
  download: true
```

The `download: true` option allows the dataset loader to download the dataset automatically when the experiment is run for the first time.

## Data Splits

FedSkin-Open uses the official MedMNIST splits when available:

- training split for model optimization;
- validation split for model selection and early stopping;
- test split for final reporting.

The test split should not be used during training or hyperparameter selection.

## Use In Federated Simulation

FedSkin-Open does not assume that DermaMNIST was collected from multiple hospitals. Instead, it uses DermaMNIST to simulate multiple federated clients.

Two partitioning settings are planned:

| Setting | Description |
| --- | --- |
| IID | Samples are distributed approximately evenly across clients. |
| non-IID label-skew | Each client receives data biased toward a smaller subset of classes. |

The non-IID setting is intended to approximate one common challenge in healthcare: different institutions may observe different patient populations, disease prevalence, imaging protocols, or referral patterns.

## Ethical And Licensing Notes

Users must review and respect the license and terms of use of any dataset used with this repository. FedSkin-Open does not redistribute dataset files.

This project is intended for research and education only. Dataset experiments should not be interpreted as clinical validation.

## Future Dataset Extensions

Possible future extensions include:

- HAM10000 for larger-scale skin lesion classification experiments;
- ISIC challenge datasets for more realistic dermatology benchmarking;
- cross-dataset evaluation to study distribution shift;
- metadata-aware experiments when clinically appropriate and ethically justified.
