# Limitations

FedSkin-Open is intentionally designed as a reproducible research benchmark. It is not a clinical product and should not be interpreted as evidence of diagnostic safety.

## Dataset Limitations

The first version uses DermaMNIST, which is useful for controlled experimentation but limited compared with real-world clinical deployment settings.

Important limitations include:

- images are resized and standardized;
- metadata may be limited or unused;
- dataset distributions may not represent all patient populations;
- class imbalance may affect model behavior;
- benchmark splits do not replace external clinical validation.

## Simulation Limitations

The federated learning setup uses simulated clients created from one dataset. These clients are not real hospitals or clinics.

Simulated client heterogeneity can approximate some research conditions, but it cannot fully capture:

- institutional differences in imaging devices;
- clinical workflow differences;
- patient demographic variation;
- annotation policies;
- local data governance rules;
- missing data and operational constraints.

## Privacy Limitations

Federated learning does not automatically guarantee privacy. Model updates can leak information under some attack scenarios.

The initial noise-based mechanism in this project is not a complete formal differential privacy guarantee unless privacy accounting, clipping, and threat modeling are implemented and reported.

## Model Limitations

The initial model is expected to be a small CNN baseline. This is appropriate for a reproducible first version but may not match the performance of larger transfer learning models.

Potential model limitations:

- limited capacity;
- sensitivity to class imbalance;
- possible overfitting;
- limited robustness to distribution shift;
- no calibration analysis in the first version.

## Evaluation Limitations

Accuracy, macro F1-score, AUC, and confusion matrices are useful benchmark metrics, but they are not sufficient for clinical deployment.

Additional clinical evaluation would require:

- external validation;
- subgroup analysis;
- calibration;
- uncertainty estimation;
- expert review;
- prospective or retrospective clinical study design;
- regulatory and ethical review.

## Scope Boundaries

This project does not claim:

- clinical diagnostic readiness;
- regulatory approval;
- real-world hospital deployment;
- complete differential privacy;
- fairness across all demographic groups;
- superiority over dermatologists or clinical workflows.

The project is best understood as an open-source research and engineering benchmark for reproducible experimentation.

## Future Work

Future improvements may include:

- HAM10000 or ISIC dataset support;
- transfer learning baselines;
- formal differential privacy;
- secure aggregation simulation;
- client sampling experiments;
- personalization methods;
- fairness and subgroup evaluation;
- model calibration and uncertainty estimation.
